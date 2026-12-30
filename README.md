# rag-hippocampus-multimodal

A fully local RAG (retrieval-augmented generation) assistant for querying a collection of neuroscience papers on hippocampal and entorhinal spatial coding. No cloud APIs: embeddings, vector store and LLM all run on your machine.

**Stack:** Hugging Face embeddings (`BAAI/bge-small-en-v1.5`), ChromaDB, Ollama (default `qwen2.5:3b`), Gradio.

## Setup

```powershell
conda env create -f environment.yml
conda activate rag
ollama pull qwen2.5:3b
```

`environment.yml` installs Python 3.11 plus the packages in `requirements.txt`. To reproduce the exact versions last used (Windows), create the environment from `environment.lock.yml` instead.

## Usage

1. Put PDFs in `docs/` (subfolders are fine, e.g. a Zotero storage folder).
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

`docs/` and `chroma_db/` are gitignored, so papers and the index stay local.
