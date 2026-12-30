# rag-hippocampus-multimodal

A fully local RAG (retrieval-augmented generation) assistant for querying a collection of neuroscience papers on hippocampal and entorhinal spatial coding. No cloud APIs: embeddings, vector store and LLM all run on your machine.

**Stack:** Hugging Face embeddings (`BAAI/bge-small-en-v1.5`), ChromaDB, Ollama (default `qwen2.5:7b`), Gradio.

## Setup

```powershell
conda env create -f environment.yml
conda activate rag
ollama pull qwen2.5:7b
```

`environment.yml` installs Python 3.11 plus the packages in `requirements.txt`. To reproduce the exact versions last used (Windows), create the environment from `environment.lock.yml` instead.

## Usage

1. Put PDFs in `docs/` (subfolders are fine, e.g. a Zotero storage folder), or pass another folder with `--docs-dir papers`.
2. Build the index:
   ```powershell
   python ingest.py --reset
   ```
   Use `--reset` when re-indexing; without it, existing chunks are added again. Run `python ingest.py --help` for chunking and model options.
3. Start the web UI and open `http://127.0.0.1:7860`:
   ```powershell
   python app.py
   ```

## Features

- **Chat**: streamed answers grounded in retrieved chunks, with paper and page citations.
- **Semantic search**: inspect raw matches and relevance scores without calling the LLM.
- **Settings**: choose any installed Ollama model, retrieval depth, temperature and system prompt.

`docs/`, `papers/` and `chroma_db/` are gitignored, so papers and the index stay local.

## Repository structure

```text
app.py                    Gradio chat and semantic search
ingest.py                 PDFs -> chunks -> embeddings -> ChromaDB
environment.yml           conda environment for the app (requirements.txt)
requirements-train.txt    extra packages for fine-tuning and evaluation
scripts/
  common.py               shared prompt, paths, seed and tokenizer handling
  make_dataset.py         split papers, generate questions, assemble examples
  review.py               hand-check generated examples in the terminal
  metrics.py              answer, citation and abstention metrics
  eval.py                 score the base model or an adapter on val or test
  train_lora.py           LoRA fine-tuning with TRL (used for reported results)
  train_ddp.py            the same training with a hand-written DDP loop
  lora_scratch.py         LoRA layer from scratch, for learning only
slurm/
  gpu_job.sbatch          run any command on one GPU
  train_ddp.sbatch        run a training script on two GPUs with torchrun
tests/                    unit tests for the data, metrics, LoRA and DDP code

Created locally, never published:
docs/, papers/, chroma_db/, data/, outputs/, logs/, results/**/predictions.jsonl
```

## Fine-tuning for grounded answers (in progress)

LoRA fine-tuning of [`Mistral-7B-Instruct-v0.3`](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3) so that it answers from retrieved passages, cites the right one, and says when the answer is missing.

**Status:** no training runs or results yet. The SLURM jobs have not been run on a cluster. `train_ddp.py` is unfinished: two of its tests still fail.

### Method

1. **Split by paper.** Each paper belongs to train, validation (5 papers) or test (7 papers), never more than one.
2. **Generate questions.** A local teacher model (`qwen3.8` through Ollama) writes one question and answer per chunk. Vague questions, and answers whose supporting quote is not in the chunk, are dropped.
3. **Assemble examples.** The app's retriever supplies five passages per question. In 30% of examples the source paper is left out, and the correct response is to say the answer is missing.
4. **Train.** LoRA (rank 16, alpha 32, dropout 0.05, all linear layers) for 3 epochs at learning rate 2e-4, with a global batch of 16. Only the answer contributes to the loss. DDP runs one copy of the model per GPU.
5. **Evaluate.** The base and fine-tuned models see the same prompts and passages. Metrics are token F1, exact match, citation precision and recall, abstention accuracy, false abstention rate and format validity.

### 1. Build the dataset (local, needs Ollama and the index)

```bash
conda activate rag
pip install -r requirements-train.txt
pytest -rs
ollama pull qwen3.8

python scripts/make_dataset.py splits        # assign papers to train, val and test
python scripts/make_dataset.py qa            # slow; rerun to continue after stopping
python scripts/make_dataset.py build         # write data/{train,val,test}.jsonl
python scripts/review.py --split train       # hand-check 50 examples
python scripts/review.py --split test        # build the hand-verified test subset
```

### 2. Train and tune (SLURM)

Copy `data/` to the cluster separately, because it is not in git. Set the partition in both `slurm/*.sbatch` files, then submit from the repository root:

```bash
conda create -n rag-train python=3.11 && conda activate rag-train
pip install -r requirements-train.txt
mkdir -p logs
MODEL=mistralai/Mistral-7B-Instruct-v0.3

# Baseline, before any training
sbatch slurm/gpu_job.sbatch python scripts/eval.py --model $MODEL --run-name base --split val

# Short trial, then the full run on two GPUs
sbatch slurm/train_ddp.sbatch scripts/train_lora.py --model $MODEL --run-name smoke --max-steps 5
sbatch slurm/train_ddp.sbatch scripts/train_lora.py --model $MODEL --run-name lora_main

# After training finishes
sbatch slurm/gpu_job.sbatch python scripts/eval.py --model $MODEL --run-name lora_main --adapter outputs/lora_main/adapter --split val
```

Always pass `--model`: the scripts default to the smaller `Qwen2.5-1.5B-Instruct`.

### 3. Final test

Make every choice on validation. Then run each final configuration once with `--split test`; `eval.py` refuses to repeat a test run. Scores are written to `results/<run-name>/test/metrics.json`.

The dataset is derived from copyrighted papers, so the data and per-example outputs are not published.
