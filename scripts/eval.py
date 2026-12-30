"""Evaluate the base model, or the base model plus a LoRA adapter, with greedy decoding.

Writes results/<run-name>/<split>/metrics.json and predictions.jsonl (gitignored).
"""
import argparse
import sys

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM

from common import (
    DATA_DIR, RESULTS_DIR, STUDENT_MODEL, adapt_to_template, load_tokenizer, read_jsonl, write_json, write_jsonl,
)
from metrics import score_example, summarise


# --- Chunk 1: load the model ------------------------------------------------------------------

def load_model(model_name, adapter):
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    # Batched generation continues from the last position, so padding has to go on the left.
    tokenizer = load_tokenizer(model_name, padding_side="left")
    dtype = torch.float32 if device == "cpu" else torch.float16
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype)
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
    # Qwen ships repetition_penalty=1.1, which applies even to greedy decoding and would
    # discourage copying terms from the passages.
    model.generation_config.repetition_penalty = 1.0
    return model.to(device).eval(), tokenizer


# --- Chunk 2: generate ------------------------------------------------------------------------

@torch.inference_mode()
def generate_batch(model, tokenizer, prompts, max_new_tokens):
    """prompts: a list of message lists without the assistant turn. Returns a list of strings."""
    texts = [tokenizer.apply_chat_template(p, tokenize=False, add_generation_prompt=True) for p in prompts]
    inputs = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)

    output = model.generate(
        **inputs,
        do_sample=False,
        max_new_tokens=max_new_tokens,
        pad_token_id=tokenizer.pad_token_id,
    )
    new_tokens = output[:, inputs["input_ids"].shape[1] :]
    return [t.strip() for t in tokenizer.batch_decode(new_tokens, skip_special_tokens=True)]


# --- Chunk 3: score and save ------------------------------------------------------------------

def load_verified():
    """Hand-checked test examples from review.py, as {id: corrected answer or None}."""
    path = DATA_DIR / "review_test.jsonl"
    if not path.exists():
        return {}
    return {r["id"]: r.get("answer") for r in read_jsonl(path) if r["verdict"] != "reject"}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-name", required=True, help="for example: base, or lora_main")
    parser.add_argument("--adapter", help="adapter folder; leave out to evaluate the base model")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--model", default=STUDENT_MODEL)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--limit", type=int, help="only the first N examples, for a quick trial on val")
    args = parser.parse_args()
    if args.limit and args.split == "test":
        sys.exit("--limit is for trial runs on val only.")

    out_dir = RESULTS_DIR / args.run_name / args.split
    if args.split == "test" and (out_dir / "metrics.json").exists():
        sys.exit(f"{out_dir} already has test results. The test set is run once per configuration.")

    examples = read_jsonl(DATA_DIR / f"{args.split}.jsonl")[: args.limit]
    model, tokenizer = load_model(args.model, args.adapter)
    examples = adapt_to_template(tokenizer, examples)
    verified = load_verified() if args.split == "test" else {}

    rows, verified_rows = [], []
    for start in tqdm(range(0, len(examples), args.batch_size), desc="Generating"):
        batch = examples[start : start + args.batch_size]
        outputs = generate_batch(model, tokenizer, [e["messages"][:-1] for e in batch], args.max_new_tokens)
        for example, output in zip(batch, outputs):
            rows.append(score_example(example, output))
            if example["id"] in verified:
                verified_rows.append(score_example(example, output, verified[example["id"]]))

    metrics = {"config": vars(args), "all": summarise(rows)}
    if verified_rows:
        metrics["verified"] = summarise(verified_rows)
    write_jsonl(out_dir / "predictions.jsonl", rows)
    write_json(out_dir / "metrics.json", metrics)
    for subset in ("all", "verified"):
        for name, value in metrics.get(subset, {}).items():
            print(f"{subset:9} {name:24} {value if value is None or isinstance(value, int) else round(value, 3)}")


if __name__ == "__main__":
    main()
