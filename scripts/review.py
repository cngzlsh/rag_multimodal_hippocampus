"""Hand-check generated examples in the terminal. Progress is saved after every answer.

  python scripts/review.py --split train   check data quality before training
  python scripts/review.py --split test    build the hand-verified test subset
  python scripts/review.py --split val_hard --n 20    check that no passage answers the question
"""
import argparse
import json
import random

from common import DATA_DIR, SEED, read_jsonl


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=["train", "test", "val_hard", "test_hard"], required=True)
    parser.add_argument("--n", type=int, default=50)
    args = parser.parse_args()

    examples = read_jsonl(DATA_DIR / f"{args.split}.jsonl")
    sample = random.Random(SEED).sample(examples, min(args.n, len(examples)))
    path = DATA_DIR / f"review_{args.split}.jsonl"
    done = {r["id"]: r for r in read_jsonl(path)} if path.exists() else {}

    for i, example in enumerate(sample, 1):
        if example["id"] in done:
            continue
        print(f"\n{'=' * 90}\n{i}/{len(sample)}  {example['id']}  gold: {example['gold_passage_ids'] or 'unanswerable'}\n")
        print(example["messages"][1]["content"])
        print(f"\nREFERENCE: {example['messages'][2]['content']}\n")
        choice = ""
        while choice not in ("a", "r", "e", "q"):
            choice = input("[a]ccept, [r]eject, [e]dit answer, [q]uit: ").strip().lower()
        if choice == "q":
            break
        row = {"id": example["id"], "verdict": {"a": "accept", "r": "reject", "e": "edit"}[choice]}
        if choice == "e":
            row["answer"] = input("Corrected answer, with citation: ").strip()
        if choice != "a":
            row["note"] = input("What was wrong? ").strip()
        done[row["id"]] = row
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    if done:
        wrong = sum(r["verdict"] != "accept" for r in done.values())
        print(f"\nReviewed {len(done)}. Error rate: {wrong}/{len(done)} = {wrong / len(done):.0%}")


if __name__ == "__main__":
    main()
