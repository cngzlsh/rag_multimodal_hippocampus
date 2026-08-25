# Local Paper RAG System

A local Retrieval-Augmented Generation (RAG) system with Hugging Face embeddings, ChromaDB vector store, Ollama open-weight LLMs, and a Gradio web interface.

## Prerequisites & Environment

Activate the `rag` conda virtual environment:
```powershell
conda activate rag
```

Ensure Ollama is running with your preferred model (e.g. `qwen2.5:3b`):
```powershell
ollama run qwen2.5:3b
```

## Ingesting Documents

Place your PDF files inside the `docs/` folder (subfolders are supported). Then run:
```powershell
python ingest.py
```

### Ingestion CLI Options
- `--reset`: Wipe existing Chroma database and re-embed all documents.
- `--docs-dir <path>`: Specify a custom documents directory (default: `docs`).
- `--model <name>`: Embedding model (default: `BAAI/bge-small-en-v1.5`).
- `--chunk-size <int>`: Chunk character size (default: `1000`).
- `--chunk-overlap <int>`: Chunk overlap characters (default: `150`).

Example:
```powershell
python ingest.py --reset --chunk-size 1000 --chunk-overlap 150
```

## Running the Web Interface

Launch the Gradio web UI:
```powershell
python app.py
```

Once started, open your web browser at:
`http://127.0.0.1:7860`

### Features
- **Streaming Chat Assistant**: Real-time token streaming with conversation history and context grounding.
- **Source Inspection**: Expandable citations showing retrieved paper titles, page numbers, and preview excerpts.
- **Configuration Sidebar**: Dynamically choose installed Ollama models, retrieval depth ($k$), temperature, and system prompt.
- **Semantic Search Explorer**: Inspect raw Chroma DB matches and relevance scores without calling the LLM.
- **Database Stats**: Check indexed chunk count and configuration details.
