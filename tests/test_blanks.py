"""Checks for each blank. Run `pytest -rs`, or one at a time with `pytest -k blank_03`."""
import random
from types import SimpleNamespace

import pytest


def test_blank_01_split_documents():
    from make_dataset import split_documents

    docs = [f"doc{i:02d}" for i in range(36)]
    splits = split_documents(docs, 5, 7, seed=42)
    assert {s: len(d) for s, d in splits.items()} == {"train": 24, "val": 5, "test": 7}
    assert sorted(sum(splits.values(), [])) == docs, "every document in exactly one split"
    assert split_documents(docs[::-1], 5, 7, seed=42) == splits, "input order must not matter"
    assert split_documents(docs, 5, 7, seed=1) != splits, "the seed must matter"


@pytest.mark.parametrize("gold_was_retrieved", [True, False])
def test_blank_02_answerable(gold_was_retrieved):
    from make_dataset import build_passages

    retrieved = ["p1", "GOLD", "p3", "p4", "p5"] if gold_was_retrieved else ["p1", "p2", "p3", "p4", "p5"]
    before, positions, rng = list(retrieved), set(), random.Random(0)
    for _ in range(200):
        passages, gold_ids = build_passages(retrieved, "GOLD", True, rng)
        assert len(passages) == 5 and len(gold_ids) == 1
        assert passages[gold_ids[0] - 1] == "GOLD", "ids are 1-based"
        assert passages.count("GOLD") == 1
        if not gold_was_retrieved:
            assert "p5" not in passages, "give up the weakest match, not a stronger one"
        positions.add(gold_ids[0])
    assert positions == {1, 2, 3, 4, 5}, "gold should appear in every position"
    assert retrieved == before, "do not modify the input"


def test_blank_02_unanswerable():
    from make_dataset import build_passages

    retrieved = ["p1", "p2", "p3", "p4", "p5"]
    passages, gold_ids = build_passages(retrieved, "GOLD", False, random.Random(0))
    assert gold_ids == [] and sorted(passages) == retrieved


def test_blank_03_token_f1():
    from metrics import token_f1

    assert token_f1("The grid cells [2]", "grid cells") == 1.0
    assert token_f1("place cells", "grid neurons") == 0.0
    assert token_f1("", "grid cells") == 0.0
    assert token_f1("grid cells fire", "grid cells") == pytest.approx(0.8)
    assert token_f1("grid grid grid", "grid cells") == pytest.approx(0.4), "repeats must not count extra"


def test_blank_04_citation_scores():
    from metrics import citation_scores

    assert citation_scores({2}, {2}) == (1.0, 1.0)
    assert citation_scores({1, 2}, {2}) == (0.5, 1.0)
    assert citation_scores({1}, {2, 3}) == (0.0, 0.0)
    assert citation_scores({2}, {2, 3}) == (1.0, 0.5)
    assert citation_scores(set(), {2}) == (None, 0.0)


def test_blank_05_abstention_rates():
    from metrics import abstention_rates

    def rows(*pairs):
        return [{"answerable": a, "abstained": b} for a, b in pairs]

    got = abstention_rates(rows((True, True), (True, False), (True, False), (True, False), (False, True), (False, False)))
    assert got == {"abstention_accuracy": 0.5, "false_abstention_rate": 0.25}
    assert abstention_rates(rows((True, True), (False, True))) == {"abstention_accuracy": 1.0, "false_abstention_rate": 1.0}
    assert abstention_rates(rows((True, False)))["abstention_accuracy"] is None


def test_blank_06_generate_batch():
    torch = pytest.importorskip("torch")
    from eval import generate_batch

    class Inputs(dict):
        def to(self, device):
            return self

        __getattr__ = dict.__getitem__

    class Tokenizer:
        pad_token_id = 0

        def apply_chat_template(self, messages, **kwargs):
            return messages[-1]["content"]

        def __call__(self, texts, **kwargs):
            ids = torch.tensor([[0, 11, 12], [13, 14, 15]])
            return Inputs(input_ids=ids, attention_mask=(ids != 0).long())

        def decode(self, ids, skip_special_tokens=False):
            assert skip_special_tokens
            return " " + " ".join(str(int(i)) for i in ids) + " "

        def batch_decode(self, batch, skip_special_tokens=False):
            return [self.decode(ids, skip_special_tokens) for ids in batch]

    def generate(input_ids=None, attention_mask=None, **kwargs):
        assert attention_mask is not None, "pass the attention mask, or padding is read as text"
        assert kwargs.get("do_sample") is False, "greedy decoding"
        assert kwargs["max_new_tokens"] == 2
        return torch.cat([input_ids, torch.tensor([[21, 22], [23, 24]])], dim=1)

    model = SimpleNamespace(device="cpu", generate=generate)
    prompts = [[{"role": "user", "content": "a"}], [{"role": "user", "content": "b"}]]
    assert generate_batch(model, Tokenizer(), prompts, 2) == ["21 22", "23 24"]


def test_blank_07_to_prompt_completion():
    pytest.importorskip("trl")
    from train_lora import to_prompt_completion

    messages = [{"role": r, "content": r} for r in ("system", "user", "assistant")]
    got = to_prompt_completion({"id": "x", "messages": messages})
    assert got == {"prompt": messages[:2], "completion": messages[2:]}


def test_blank_08_set_unanswerable_share():
    pytest.importorskip("trl")
    from train_lora import set_unanswerable_share

    pool = [{"id": i, "answerable": i >= 30} for i in range(100)]
    for share, expected in [(0.0, 0), (0.15, 10), (0.3, 21)]:
        chosen = set_unanswerable_share(pool, share, 70, seed=42)
        assert len(chosen) == 70 == len({e["id"] for e in chosen})
        assert sum(not e["answerable"] for e in chosen) == expected
    flags = [e["answerable"] for e in chosen]
    assert flags != sorted(flags) and flags != sorted(flags, reverse=True), "shuffle the result"
    assert chosen == set_unanswerable_share(pool, 0.3, 70, seed=42)
    with pytest.raises(ValueError):
        set_unanswerable_share(pool, 0.0, 71, seed=42)


def test_blank_09_lora_config():
    pytest.importorskip("trl")
    from train_lora import lora_config

    config = lora_config(8)
    assert (config.r, config.lora_alpha, config.lora_dropout) == (8, 16, 0.05)
    assert config.task_type == "CAUSAL_LM"
    linear = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
    targets = config.target_modules
    assert targets == "all-linear" or set(targets) == linear


def test_blank_10_hyperparameters():
    pytest.importorskip("trl")
    from train_lora import hyperparameters

    h = hyperparameters()
    assert set(h) == {"learning_rate", "num_train_epochs", "lr_scheduler_type", "warmup_steps", "max_length"}
    assert 5e-5 <= h["learning_rate"] <= 5e-4
    assert 2 <= h["num_train_epochs"] <= 3
    assert h["lr_scheduler_type"] == "cosine"
    assert h["warmup_steps"] > 0
    assert h["max_length"] > 1024


def test_blank_11_accumulation_steps():
    pytest.importorskip("trl")
    from train_lora import accumulation_steps

    assert accumulation_steps(16, 4, world_size=1) == 4
    assert accumulation_steps(16, 4, world_size=2) == 2
    for bad in [(16, 5, 1), (4, 4, 2)]:
        with pytest.raises(ValueError):
            accumulation_steps(*bad)
