"""LoRA fine-tuning with TRL, on one GPU or several with DDP.

One GPU:   python scripts/train_lora.py --run-name lora_main
Two GPUs:  torchrun --standalone --nproc_per_node=2 scripts/train_lora.py --run-name lora_main

torchrun starts one copy of this script per GPU. Each copy holds a full model, sees a different
slice of every batch, and DDP averages the gradients so that all copies stay identical.
"""
import argparse
import os
import random
import sys

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM
from trl import SFTConfig, SFTTrainer

from common import (
    DATA_DIR, OUTPUTS_DIR, RESULTS_DIR, SEED, STUDENT_MODEL, adapt_to_template, load_tokenizer, read_jsonl, write_json,
)


# --- Chunk 1: data ----------------------------------------------------------------------------

def to_prompt_completion(example):
    """Convert {"messages": [system, user, assistant]} to {"prompt": [...], "completion": [...]}.

    For this format TRL computes the loss on the completion only.
    """
    return {"prompt": example["messages"][:-1], "completion": example["messages"][-1:]}


def set_unanswerable_share(examples, share, total, seed):
    """Ablation: choose `total` examples, of which round(total * share) are unanswerable.

    Return them in shuffled order. Raise ValueError if there are not enough of either kind.
    """
    unanswerable = [e for e in examples if not e["answerable"]]
    answerable = [e for e in examples if e["answerable"]]
    n_unanswerable = round(total * share)
    rng = random.Random(seed)
    # rng.sample raises ValueError itself if there are too few examples
    chosen = rng.sample(unanswerable, n_unanswerable) + rng.sample(answerable, total - n_unanswerable)
    rng.shuffle(chosen)
    return chosen


# --- Chunk 2: LoRA and hyperparameters --------------------------------------------------------

def lora_config(rank):

    # "all-linear" covers attention and MLP layers but skips the output head.
    return LoraConfig(
        r=rank,
        lora_alpha=2 * rank,
        lora_dropout = 0.05,
        target_modules='all-linear',
        task_type='CAUSAL_LM'
        )


def hyperparameters():
    """Settings passed on to SFTConfig."""
    return {
        "learning_rate": 2e-4,
        "num_train_epochs": 3,
        "lr_scheduler_type": "cosine",
        "warmup_steps": 0.05,
        "max_length": 3072,
    }


def accumulation_steps(global_batch_size, per_device_batch_size, world_size):
    """How many batches each GPU processes before one optimiser step."""
    per_step = per_device_batch_size * world_size
    if global_batch_size % per_step != 0:
        raise ValueError(f'{global_batch_size} is not a multiple of {per_step}')
    return global_batch_size // per_step


# --- Chunk 3: hardware ------------------------------------------------------------------------

def precision_flags():
    """A100s support bf16 natively. V100s do not, so they use fp16 with loss scaling."""
    if not torch.cuda.is_available():
        return {"bf16": False, "fp16": False}
    bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    return {"bf16": bf16, "fp16": not bf16}


def check_lengths(tokenizer, examples, max_length):
    """Stop if any example would be truncated, because that would cut off its answer."""
    texts = [tokenizer.apply_chat_template(e["messages"], tokenize=False) for e in examples]
    longest = max(len(ids) for ids in tokenizer(texts, add_special_tokens=False)["input_ids"])
    if int(os.environ.get("RANK", 0)) == 0:
        print(f"Longest example: {longest} tokens (max_length={max_length})")
    if longest > max_length:
        sys.exit("max_length is too small: some answers would be cut off.")


# --- Chunk 4: train ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--model", default=STUDENT_MODEL)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--global-batch-size", type=int, default=16)
    parser.add_argument("--per-device-batch-size", type=int, default=4)
    parser.add_argument("--unanswerable-share", type=float, help="ablation, for example 0, 0.15 or 0.3")
    parser.add_argument("--train-size", type=int, help="required with --unanswerable-share; same for every run")
    parser.add_argument("--max-steps", type=int, default=-1, help="stop early, for a smoke test")
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--cpu", action="store_true", help="for testing without a GPU")
    args = parser.parse_args()
    if (args.unanswerable_share is None) != (args.train_size is None):
        parser.error("use --unanswerable-share and --train-size together")

    out_dir = OUTPUTS_DIR / args.run_name
    if (out_dir / "adapter").exists():
        sys.exit(f"{out_dir} already has an adapter. Choose another --run-name.")

    world_size = int(os.environ.get("WORLD_SIZE", 1))  # set by torchrun
    train_rows, val_rows = read_jsonl(DATA_DIR / "train.jsonl"), read_jsonl(DATA_DIR / "val.jsonl")
    if args.unanswerable_share is not None:
        train_rows = set_unanswerable_share(train_rows, args.unanswerable_share, args.train_size, SEED)
    else:
        random.Random(SEED).shuffle(train_rows)

    hparams = hyperparameters()
    tokenizer = load_tokenizer(args.model)
    train_rows, val_rows = adapt_to_template(tokenizer, train_rows), adapt_to_template(tokenizer, val_rows)
    check_lengths(tokenizer, train_rows + val_rows, hparams["max_length"])

    precision = {"bf16": False, "fp16": False} if args.cpu else precision_flags()
    # Frozen base weights can stay in half precision. PEFT keeps the trainable LoRA weights in
    # float32, which fp16 loss scaling needs.
    dtype = torch.bfloat16 if precision["bf16"] else torch.float16 if precision["fp16"] else torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype)

    config = SFTConfig(
        output_dir=str(out_dir / "checkpoints"),
        run_name=args.run_name,
        per_device_train_batch_size=args.per_device_batch_size,
        per_device_eval_batch_size=args.per_device_batch_size,
        gradient_accumulation_steps=accumulation_steps(
            args.global_batch_size, args.per_device_batch_size, world_size
        ),
        # Trade some speed for memory; needed for long examples on a 16 GB V100.
        gradient_checkpointing=True,
        ddp_find_unused_parameters=False,
        max_steps=args.max_steps,
        # Validate every epoch, and keep the adapter with the lowest validation loss.
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        save_total_limit=1,
        logging_steps=5,
        report_to="wandb" if args.wandb else "none",
        seed=SEED,
        use_cpu=args.cpu,
        **precision,
        **hparams,
    )
    trainer = SFTTrainer(
        model=model,
        args=config,
        train_dataset=Dataset.from_list([to_prompt_completion(e) for e in train_rows]),
        eval_dataset=Dataset.from_list([to_prompt_completion(e) for e in val_rows]),
        processing_class=tokenizer,
        peft_config=lora_config(args.rank),
    )
    if trainer.is_world_process_zero():
        trainer.model.print_trainable_parameters()

    result = trainer.train()
    trainer.save_model(str(out_dir / "adapter"))  # for a PEFT model this saves the adapter only

    # Every process runs this script, but only one should write the summary.
    if trainer.is_world_process_zero():
        write_json(RESULTS_DIR / args.run_name / "train.json", {
            "config": vars(args),
            "hyperparameters": hparams,
            "world_size": world_size,
            "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
            "precision": precision,
            "n_train": len(train_rows),
            "n_train_unanswerable": sum(not e["answerable"] for e in train_rows),
            "train_samples_per_second": result.metrics["train_samples_per_second"],
            "peak_memory_gb_rank0": torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else None,
            "log_history": trainer.state.log_history,
        })


if __name__ == "__main__":
    main()
