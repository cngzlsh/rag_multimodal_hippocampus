"""A baseline with no model: cite the passage that shares the most words with the question.

It refuses when the overlap is low. The cut-off is chosen on the training set. If this rule scores
well on a set, that set is easy.

  python scripts/overlap_baseline.py --split val
"""
import argparse
import re
import sys

from common import DATA_DIR, EVAL_SPLITS, REFUSAL, RESULTS_DIR, read_jsonl, write_json, write_jsonl
from metrics import is_grounded, load_verified, score_example, summarise


def words(text):
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 3}


def parse_prompt(example):
    """Recover (passages, question) from an example's user message."""
    body, question = example["messages"][1]["content"].rsplit("\n\nQuestion: ", 1)
    return [line.split("] ", 1)[1] for line in body.split("\n")[1:]], question


def best_match(question, texts):
    """Returns (share of the question's words found, index) for the best text."""
    q = words(question)
    shares = [len(q & words(t)) / max(1, len(q)) for t in texts]
    best = max(shares)
    return best, shares.index(best)


def fit_threshold(examples):
    """The cut-off with the highest grounded accuracy."""
    scored = [(e, *best_match(*reversed(parse_prompt(e)))) for e in examples]

    def accuracy(threshold):
        return sum(
            is_grounded(e["answerable"], share < threshold, {i + 1}, set(e["gold_passage_ids"])) for e, share, i in scored
        )

    return max((t / 50 for t in range(51)), key=accuracy)


def answer(example, threshold):
    passages, question = parse_prompt(example)
    share, i = best_match(question, passages)
    if share < threshold:
        return REFUSAL
    sentences = re.split(r"(?<=[.!?])\s", passages[i])
    return f"{sentences[best_match(question, sentences)[1]]} [{i + 1}]"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=EVAL_SPLITS, default="val")
    args = parser.parse_args()
    out_dir = RESULTS_DIR / "word_overlap" / args.split
    if args.split.startswith("test") and (out_dir / "metrics.json").exists():
        sys.exit(f"{out_dir} already has test results. The test set is run once per configuration.")

    threshold = fit_threshold(read_jsonl(DATA_DIR / "train.jsonl"))
    examples = read_jsonl(DATA_DIR / f"{args.split}.jsonl")
    outputs = {e["id"]: answer(e, threshold) for e in examples}

    def score(e, reference=None):
        # A copied sentence could look like a refusal, so say which outputs really are refusals.
        return score_example(e, outputs[e["id"]], reference, abstained=outputs[e["id"]] == REFUSAL)

    rows = [score(e) for e in examples]
    metrics = {"config": {"threshold": threshold, "split": args.split}, "all": summarise(rows)}
    verified = load_verified() if args.split == "test" else {}
    checked = [score(e, verified[e["id"]]) for e in examples if e["id"] in verified]
    if checked:
        metrics["verified"] = summarise(checked)
    write_jsonl(out_dir / "predictions.jsonl", rows)
    write_json(out_dir / "metrics.json", metrics)
    print(f"threshold {threshold}")
    for name, value in metrics["all"].items():
        print(f"{name:24} {value if value is None or isinstance(value, int) else round(value, 3)}")


if __name__ == "__main__":
    main()
