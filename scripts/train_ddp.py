"""The same LoRA fine-tuning as train_lora.py, but with the DDP loop written by hand.

  torchrun --standalone --nproc_per_node=2 scripts/train_ddp.py --run-name ddp_2gpu

train_lora.py is the version for the reported results. This one shows what Trainer does for you,
and measures how well training scales from one GPU to two.

Vocabulary: world size = number of processes (one per GPU); rank = this process's number across
all nodes; local rank = its number on this node, which is also the GPU it should use.
"""
import argparse
import math
import os
import random
import sys
import time
from contextlib import nullcontext

import torch
import torch.distributed as dist
from peft import get_peft_model
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
from transformers import AutoModelForCausalLM, get_scheduler

from common import (
    DATA_DIR, OUTPUTS_DIR, RESULTS_DIR, SEED, STUDENT_MODEL, adapt_to_template, load_tokenizer, read_jsonl, write_json,
)
from train_lora import (
    accumulation_steps, check_lengths, hyperparameters, lora_config, precision_flags, to_prompt_completion,
)


# --- Chunk 1: join the process group ----------------------------------------------------------

def setup_distributed(use_cpu):
    """Connect this process to the others. Returns (rank, world_size, device)."""
    dist.init_process_group("gloo" if use_cpu else "nccl")
    if use_cpu:
        device = torch.device('cpu')
    else:
        device = torch.device("cuda", int(os.environ['LOCAL_RANK']))
        torch.cuda.set_device(device)
    return dist.get_rank(), dist.get_world_size(), device


# --- Chunk 2: data ----------------------------------------------------------------------------

def tokenise(tokenizer, example):
    """Token ids, plus labels that are -100 (ignored by the loss) everywhere but the answer."""
    pair = to_prompt_completion(example)
    prompt = tokenizer.apply_chat_template(pair["prompt"], tokenize=False, add_generation_prompt=True)
    full = tokenizer.apply_chat_template(pair["prompt"] + pair["completion"], tokenize=False)
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    full_ids = tokenizer(full, add_special_tokens=False)["input_ids"]
    return {"input_ids": full_ids, "labels": [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]}


def collate(batch, pad_id):
    """Pad on the right to the longest example in the batch."""
    width = max(len(x["input_ids"]) for x in batch)

    def pad(rows, value):
        return torch.tensor([r + [value] * (width - len(r)) for r in rows])

    return {
        "input_ids": pad([x["input_ids"] for x in batch], pad_id),
        "labels": pad([x["labels"] for x in batch], -100),
        "attention_mask": pad([[1] * len(x["input_ids"]) for x in batch], 0),
    }


def make_loader(dataset, batch_size, rank, world_size, collate_fn, train):
    """Give each process its own share of the data. Returns (loader, sampler)."""
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank,
                                 shuffle=train, seed=SEED)
    loader = DataLoader(dataset, batch_size=batch_size, sampler=sampler,
                        collate_fn=collate_fn, drop_last=train)
    return loader, sampler


# --- Chunk 3: model ---------------------------------------------------------------------------

def wrap_model(model, device):
    """Wrap the model so that gradients are averaged across processes during backward()."""
    model = model.to(device)
    return DDP(model, device_ids=[device.index] if device.type == "cuda" else None)


# --- Chunk 4: one optimiser step --------------------------------------------------------------

def backward_accumulated(model, micro_batches, scaler, autocast):
    """Forward and backward over several micro-batches. Returns their mean loss, detached.

    scaler:   a GradScaler (does nothing unless training in fp16)
    autocast: a function returning a new autocast context, used as `with autocast():`
    """
    total = 0.0
    for i, batch in enumerate(micro_batches):
        is_last = i == len(micro_batches) - 1
        # only sync gradient across GPUs on the last microbatch 
        with nullcontext() if is_last else model.no_sync():
            with autocast():
                loss = model(**batch).loss / len(micro_batches)
            scaler.scale(loss).backward()
        total += loss.detach()
    return total

# --- Chunk 5: validation ----------------------------------------------------------------------

def global_mean(loss_sum, token_count, device):
    """Combine per-process sums into one mean loss per token over *all* processes."""
    totals = torch.tensor([loss_sum, token_count], dtype=torch.float32,
                          device=device)
    dist.all_reduce(totals)
    return (totals[0] / totals[1]).item()
    


@torch.no_grad()
def validate(model, loader, device, autocast):
    model.eval()
    loss_sum, token_count = 0.0, 0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        n = (batch["labels"][:, 1:] != -100).sum().item()
        with autocast():
            loss_sum += model(**batch).loss.item() * n
        token_count += n
    model.train()
    return global_mean(loss_sum, token_count, device)


# --- Chunk 6: save ----------------------------------------------------------------------------

def save_adapter(model, path, rank):
    """Save the LoRA adapter once, and make every process wait until it is written."""
    if rank == 0:
        model.module.save_pretrained(path)
    dist.barrier()

# --- Chunk 7: the training loop ---------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--model", default=STUDENT_MODEL)
    parser.add_argument("--rank", type=int, default=16, help="LoRA rank, not the process rank")
    parser.add_argument("--global-batch-size", type=int, default=16)
    parser.add_argument("--per-device-batch-size", type=int, default=4)
    parser.add_argument("--max-steps", type=int, help="stop early, for a smoke test or a speed test")
    parser.add_argument("--cpu", action="store_true", help="for testing without a GPU")
    args = parser.parse_args()
    if "RANK" not in os.environ:
        sys.exit("Start this script with torchrun; see the top of the file.")
    out_dir = OUTPUTS_DIR / args.run_name
    if (out_dir / "adapter").exists():
        sys.exit(f"{out_dir} already has an adapter. Choose another --run-name.")

    rank, world_size, device = setup_distributed(args.cpu)
    torch.manual_seed(SEED)  # same seed everywhere, so every process creates the same LoRA weights
    hparams = hyperparameters()
    accum = accumulation_steps(args.global_batch_size, args.per_device_batch_size, world_size)

    tokenizer = load_tokenizer(args.model)
    train_rows, val_rows = read_jsonl(DATA_DIR / "train.jsonl"), read_jsonl(DATA_DIR / "val.jsonl")
    train_rows, val_rows = adapt_to_template(tokenizer, train_rows), adapt_to_template(tokenizer, val_rows)
    random.Random(SEED).shuffle(train_rows)
    check_lengths(tokenizer, train_rows + val_rows, hparams["max_length"])

    def loader_for(rows, train):
        data = [tokenise(tokenizer, e) for e in rows]
        return make_loader(data, args.per_device_batch_size, rank, world_size,
                           lambda b: collate(b, tokenizer.pad_token_id), train)

    train_loader, train_sampler = loader_for(train_rows, train=True)
    val_loader, _ = loader_for(val_rows, train=False)

    precision = {"bf16": False, "fp16": False} if args.cpu else precision_flags()
    dtype = torch.bfloat16 if precision["bf16"] else torch.float16 if precision["fp16"] else torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype)
    model.config.use_cache = False
    model.gradient_checkpointing_enable({"use_reentrant": False})
    model = wrap_model(get_peft_model(model, lora_config(args.rank)), device)

    def autocast():
        return torch.autocast(device.type, dtype=dtype, enabled=dtype != torch.float32)

    scaler = torch.amp.GradScaler(device.type, enabled=precision["fp16"])
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=hparams["learning_rate"], weight_decay=0.0)

    steps_per_epoch = len(train_loader) // accum
    total_steps = steps_per_epoch * hparams["num_train_epochs"]
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)
    if total_steps == 0:
        sys.exit("Not enough training examples for one optimiser step.")
    warmup = hparams["warmup_steps"]
    warmup = math.ceil(total_steps * warmup) if warmup < 1 else int(warmup)
    scheduler = get_scheduler(hparams["lr_scheduler_type"], optimizer, warmup, total_steps)

    model.train()
    step, epoch, train_seconds, log = 0, 0, 0.0, []
    while step < total_steps:
        train_sampler.set_epoch(epoch)  # without this, every epoch uses the same order
        batches = iter(train_loader)
        for _ in range(min(steps_per_epoch, total_steps - step)):
            start = time.perf_counter()
            micro = [{k: v.to(device) for k, v in next(batches).items()} for _ in range(accum)]
            loss = backward_accumulated(model, micro, scaler, autocast)
            scaler.unscale_(optimizer)  # clip the real gradients, not the fp16-scaled ones
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            if device.type == "cuda":
                torch.cuda.synchronize()  # GPU work is asynchronous; wait before reading the clock
            step += 1
            if step > 1:  # the first step includes one-off setup costs
                train_seconds += time.perf_counter() - start
            if rank == 0 and (step % 5 == 0 or step == total_steps):
                print(f"step {step}/{total_steps}  loss {loss.item():.4f} (rank 0 only)")
        epoch += 1
        val_loss = validate(model, val_loader, device, autocast)
        log.append({"epoch": epoch, "step": step, "val_loss": val_loss})
        if rank == 0:
            print(f"epoch {epoch}  validation loss {val_loss:.4f}")

    save_adapter(model, out_dir / "adapter", rank)
    if rank == 0:
        write_json(RESULTS_DIR / args.run_name / "train.json", {
            "config": vars(args),
            "hyperparameters": hparams,
            "world_size": world_size,
            "accumulation_steps": accum,
            "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None,
            "precision": precision,
            "train_samples_per_second": (step - 1) * args.global_batch_size / train_seconds if step > 1 else None,
            "peak_memory_gb_rank0": torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else None,
            "validation": log,
        })
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
