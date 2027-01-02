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
  overlap_baseline.py     word-overlap rule, a baseline with no model
  rescore.py              recompute metrics from saved predictions, without a GPU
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

**Status:** no training runs or results yet. The SLURM jobs have not been run on a cluster.

### Why not train on the papers directly?

Training on the raw text would teach the model to continue sentences from these papers. It might memorise some passages, but that would not teach it to answer from evidence, cite a source or admit that an answer is missing. Memorised facts are also hard to trace to a source, and new papers would need more training.

Here the two jobs are kept apart:

- **Retrieval supplies the facts.** Relevant passages are placed in the prompt, so adding a paper only means re-indexing.
- **Fine-tuning teaches the behaviour:** read the passages, answer from them, cite the right one, or decline.

The model is therefore tested on papers it never saw in training. Memorising the training papers does not help there; only the behaviour carries over.

### How the training data is made

The papers do not come with questions and answers, so a larger **teacher** model writes them and the **student** (Mistral-7B) learns from them.

1. **Split by paper.** Each paper belongs to train, validation (5 papers) or test (7 papers), never more than one.
2. **Generate questions.** The teacher (`qwen3.8`, running locally through Ollama) reads one chunk and writes a question, a one-sentence answer and a supporting quote copied from the chunk.
3. **Filter.** Drop vague questions ("What did this study find?"), and any example whose quote is not in the chunk.
4. **Add realistic context.** The app's own retriever finds five passages for each question. The source chunk is added if it was missed, and the passages are shuffled so that its position gives nothing away.
5. **Add unanswerable questions.** For 30% of examples, passages come only from other papers and the target is a refusal. Without these, the model would learn that there is always an answer.
6. **Check by hand.** A sample is reviewed, and the reviewed test examples are also scored separately.

An invented example, shortened to three passages:

```text
Prompt
  Answer using only the numbered passages. Cite passages like [1].
  If the passages do not contain the answer, say so.

  Passages:
  [1] Place cells were recorded while rats ran on a linear track...
  [2] Lesions of the medial septum abolished the periodic firing of grid cells...
  [3] Head direction cells kept their tuning in darkness...

  Question: How do medial septum lesions affect grid cells?

Target, if answerable        Medial septum lesions abolish their periodic firing. [2]
Target, if [2] is missing    The passages do not contain the answer.
```

### How LoRA trains the model

The student sees the prompt and is trained to produce the target. The loss covers **only the target**, so it is not trained to reproduce the passages.

LoRA freezes the original weights `W` and learns a small correction beside each linear layer:

```text
output = W x + (alpha / r) * B A x        W frozen, A and B trained
```

`A` and `B` are narrow matrices of rank `r = 16`. For a 4096 x 4096 layer, that is 131,072 trainable numbers instead of 16.8 million. Over the whole model it is about 42 million, or 0.6% of the weights. `B` starts at zero, so training begins from the unchanged base model. The result is a small adapter file, loaded on top of the original model.

| Setting | Value |
|---|---|
| LoRA | rank 16, alpha 32, dropout 0.05, all linear layers except the output head |
| Training | 3 epochs, learning rate 2e-4, cosine schedule, global batch of 16 |
| Model selection | the epoch with the lowest validation loss |
| Hardware | 2 GPUs with DDP: each holds a full copy of the model, processes different examples and shares gradients |

### How it is evaluated

The base and fine-tuned models get the same questions, passages and prompt from the held-out test papers:

- **Grounded accuracy (headline):** the share of questions where the model cites exactly the source passage, or declines if the question is unanswerable
- **Correctness:** token F1 and exact match against the reference answer
- **Citations:** precision and recall against the source passage
- **Abstention:** how often it declines unanswerable questions, and how often it wrongly declines answerable ones
- **Format validity:** whether answers cite a real passage and refusals cite none

Two baselines show how much fine-tuning adds: the base model with worked examples in its prompt (`eval.py --few-shot 4`), and a word-overlap rule that uses no model (`overlap_baseline.py`).

The standard unanswerable questions use passages from other papers, which are often plainly off-topic. The `val_hard` and `test_hard` sets ask the same questions with passages from the **same paper**. The source passage is removed, and the teacher model screens out any other passage that still answers the question.

**Limitations:** the questions and reference answers come from a model, so they can contain errors and favour its style. The passages in the hard sets were screened by a model, so a few may still contain an answer. The test set covers only 7 papers.

### 1. Build the dataset (local, needs Ollama and the index)

```bash
conda activate rag
pip install -r requirements-train.txt
pytest -rs
ollama pull qwen3.8

python scripts/make_dataset.py splits        # assign papers to train, val and test
python scripts/make_dataset.py qa            # slow; rerun to continue after stopping
python scripts/make_dataset.py build         # write data/{train,val,test}.jsonl
python scripts/make_dataset.py hard          # harder unanswerable questions for val and test
python scripts/review.py --split train       # hand-check 50 examples
python scripts/review.py --split test        # build the hand-verified test subset
```

### 2. Train and tune (SLURM)

Copy `data/` to the cluster separately, because it is not in git. The `slurm/*.sbatch` files request A100s on UCL Myriad; change `--gres` and the modules for another cluster. Submit from the repository root:

```bash
module load python/3.11.6/gcc-12.3.0
python -m venv ~/venvs/rag-train
source ~/venvs/rag-train/bin/activate
pip install -r requirements-train.txt
hf download mistralai/Mistral-7B-Instruct-v0.3 --exclude "consolidated*"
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
