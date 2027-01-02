"""Checks for the headline metric, the harder unanswerable set and both baselines."""
import pytest

from common import REFUSAL, build_messages


def example(question, passages, gold, answer="It does. [1]"):
    return {"id": question, "answerable": bool(gold), "gold_passage_ids": gold,
            "messages": build_messages(passages, question, answer if gold else REFUSAL)}


@pytest.mark.parametrize("answerable, abstained, cited, gold, expected", [
    (True, False, {2}, {2}, True),
    (True, False, {2, 3}, {2}, False),
    (True, False, set(), {2}, False),
    (True, True, {2}, {2}, False),
    (False, True, set(), set(), True),
    (False, False, set(), set(), False),
])
def test_is_grounded(answerable, abstained, cited, gold, expected):
    from metrics import is_grounded

    assert is_grounded(answerable, abstained, cited, gold) is expected


def test_pick_hard_passages():
    from make_dataset import pick_hard_passages

    qa = {"text": "GOLD", "quote": "the key evidence", "question": "q", "answer": "a"}
    texts = ["p1", "GOLD", "overlaps with The Key, evidence here", "leaks", "p2", "p2", "p3", "p4"]
    assert pick_hard_passages(texts, qa, lambda qa, t: t == "leaks", k=3) == ["p1", "p2", "p3"]
    assert pick_hard_passages(texts, qa, lambda qa, t: t == "leaks", k=5) is None


def test_few_shot():
    pytest.importorskip("torch")
    from eval import add_few_shot, few_shot_turns

    train = [example(f"q{i}", ["p"], [1] if i % 3 else []) for i in range(30)]
    shots = few_shot_turns(train, 4, seed=42)
    assert shots == few_shot_turns(train, 4, seed=42)
    assert sum(m["content"] == REFUSAL for m in shots) == 1
    prompt = example("new", ["p"], [1])["messages"][:-1]
    roles = [m["role"] for m in add_few_shot(shots, prompt)]
    assert roles == ["system"] + ["user", "assistant"] * 4 + ["user"]
    assert add_few_shot([], prompt) == prompt
    merged = [m for m in prompt if m["role"] == "user"]  # Mistral has no system turn
    assert [m["role"] for m in add_few_shot(merged + [{"role": "assistant", "content": "x"}], merged)] == ["user", "assistant", "user"]


def test_overlap_baseline():
    from overlap_baseline import answer, fit_threshold, parse_prompt

    passages = ["Place cells fire in one location.", "Birds sing. Grid cells form hexagonal patterns."]
    easy = example("Which patterns do grid cells form?", passages, [2])
    off_topic = example("What is the boiling point of mercury?", passages, [])
    assert parse_prompt(easy) == (passages, "Which patterns do grid cells form?")
    threshold = fit_threshold([easy, off_topic])
    assert answer(easy, threshold) == "Grid cells form hexagonal patterns. [2]"
    assert answer(off_topic, threshold) == REFUSAL
