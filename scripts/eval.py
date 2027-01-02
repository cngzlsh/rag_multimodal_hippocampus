"""Evaluate the base model, with or without a LoRA adapter or worked examples, with greedy decoding.

Writes results/<run-name>/<split>/metrics.json and predictions.jsonl (gitignored).
"""
import argparse
import random
import sys

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM

from common import (
    DATA_DIR, EVAL_SPLITS, RESULTS_DIR, SEED, STUDENT_MODEL, adapt_to_template, load_tokenizer, read_jsonl, write_json, write_jsonl,
)
from metrics import load_verified, score_example, summarise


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


def few_shot_turns(train_examples, n, seed):
    """Messages for n worked examples from the training papers, about 30% of them unanswerable."""
    rng = random.Random(seed)
    n_unanswerable = max(1, round(0.3 * n))
    chosen = rng.sample([e for e in train_examples if e["answerable"]], n - n_unanswerable)
    chosen += rng.sample([e for e in train_examples if not e["answerable"]], n_unanswerable)
    rng.shuffle(chosen)
    return [message for e in chosen for message in e["messages"]]


def add_few_shot(shots, prompt):
    """Put the worked examples before the prompt, keeping only the first system message."""
    messages = shots + prompt
    return messages[:1] + [m for m in messages[1:] if m["role"] != "system"]


# --- Chunk 3: score and save ------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-name", required=True, help="for example: base, or lora_main")
    parser.add_argument("--adapter", help="adapter folder; leave out to evaluate the base model")
    parser.add_argument("--split", choices=EVAL_SPLITS, default="val")
    parser.add_argument("--few-shot", type=int, default=0, help="show this many training examples in the prompt")
    parser.add_argument("--model", default=STUDENT_MODEL)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--limit", type=int, help="only the first N examples, for a quick trial on val")
    args = parser.parse_args()
    if args.few_shot == 1 or args.few_shot < 0:
        sys.exit("--few-shot needs at least 2: one answerable and one unanswerable example.")
    if args.limit and args.split.startswith("test"):
        sys.exit("--limit is for trial runs on val only.")

    out_dir = RESULTS_DIR / args.run_name / args.split
    if args.split.startswith("test") and (out_dir / "metrics.json").exists():
        sys.exit(f"{out_dir} already has test results. The test set is run once per configuration.")

    examples = read_jsonl(DATA_DIR / f"{args.split}.jsonl")[: args.limit]
    model, tokenizer = load_model(args.model, args.adapter)
    examples = adapt_to_template(tokenizer, examples)
    shots = []
    if args.few_shot:
        train = adapt_to_template(tokenizer, read_jsonl(DATA_DIR / "train.jsonl"))
        shots = few_shot_turns(train, args.few_shot, SEED)
    verified = load_verified() if args.split == "test" else {}

    rows, verified_rows = [], []
    for start in tqdm(range(0, len(examples), args.batch_size), desc="Generating"):
        batch = examples[start : start + args.batch_size]
        outputs = generate_batch(model, tokenizer, [add_few_shot(shots, e["messages"][:-1]) for e in batch], args.max_new_tokens)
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
