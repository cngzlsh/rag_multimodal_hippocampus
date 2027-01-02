"""Recompute metrics from saved predictions after a change to metrics.py. Needs no GPU or model.

  python scripts/rescore.py --run-name base --split val
"""
import argparse
import json

from common import EVAL_SPLITS, RESULTS_DIR, read_jsonl, write_json, write_jsonl
from metrics import load_verified, score_example, summarise


def rescore(out_dir, verified):
    """Rewrite metrics.json and predictions.jsonl in out_dir. Returns (old, new) metrics."""
    old = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    saved = read_jsonl(out_dir / "predictions.jsonl")
    rows = [score_example(r, r["output"], r["reference"]) for r in saved]
    new = {"config": old["config"], "all": summarise(rows)}
    checked = [score_example(r, r["output"], verified[r["id"]] or r["reference"]) for r in saved if r["id"] in verified]
    if checked:
        new["verified"] = summarise(checked)
    write_jsonl(out_dir / "predictions.jsonl", rows)
    write_json(out_dir / "metrics.json", new)
    return old, new


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--split", choices=EVAL_SPLITS, default="val")
    args = parser.parse_args()

    verified = load_verified() if args.split == "test" else {}
    old, new = rescore(RESULTS_DIR / args.run_name / args.split, verified)
    for subset in ("all", "verified"):
        for name, value in new.get(subset, {}).items():
            before = old.get(subset, {}).get(name)
            show = [v if v is None or isinstance(v, int) else round(v, 3) for v in (before, value)]
            print(f"{subset:9} {name:24} {show[0]} -> {show[1]}")


if __name__ == "__main__":
    main()
