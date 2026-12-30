"""Walk docs/**/*.pdf, chunk, embed, and persist to a local Chroma vector store."""
import argparse
import glob
import os
import shutil
import sys
from typing import List

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from tqdm import tqdm

DEFAULT_DOCS_DIR = "docs"
DEFAULT_PERSIST_DIR = "chroma_db"
DEFAULT_COLLECTION_NAME = "papers"
DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 150


def load_documents(docs_dir: str) -> List[Document]:
    """Recursively find and load all PDF documents in the given directory."""
    pdf_paths = glob.glob(os.path.join(docs_dir, "**", "*.pdf"), recursive=True)
    print(f"Found {len(pdf_paths)} PDF(s) in '{docs_dir}'")
    
    docs: List[Document] = []
    failed = 0
    for path in tqdm(pdf_paths, desc="Loading PDFs"):
        try:
            source_name = os.path.splitext(os.path.basename(path))[0]
            loader = PyPDFLoader(path)
            loaded = loader.load()
            for doc in loaded:
                doc.metadata["source"] = source_name
                doc.metadata["file_path"] = os.path.normpath(path)
            docs.extend(loaded)
        except Exception as e:
            failed += 1
            print(f"\n[Warning] Failed to load {path}: {e}", file=sys.stderr)
            
    print(f"Successfully loaded {len(docs)} pages from {len(pdf_paths) - failed} PDF files.")
    return docs


def reset_database(persist_dir: str) -> None:
    """Delete an existing Chroma database, refusing to delete any other kind of folder."""
    if not os.path.isdir(persist_dir) or not os.listdir(persist_dir):
        return
    if not os.path.isfile(os.path.join(persist_dir, "chroma.sqlite3")):
        sys.exit(f"Refusing to reset '{persist_dir}': it does not look like a Chroma database.")
    print(f"Resetting existing database at '{persist_dir}'...")
    shutil.rmtree(persist_dir)


def ingest_documents(
    docs_dir: str = DEFAULT_DOCS_DIR,
    persist_dir: str = DEFAULT_PERSIST_DIR,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    reset: bool = False,
    batch_size: int = 500,
):
    """Chunk, embed, and persist documents to Chroma DB."""
    docs = load_documents(docs_dir)
    if not docs:
        print("No documents found to ingest. Any existing database was left unchanged.")
        return

    print(f"Splitting documents (chunk_size={chunk_size}, chunk_overlap={chunk_overlap})...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    print(f"Generated {len(chunks)} text chunks.")
    if not chunks:
        print("No text could be extracted. Any existing database was left unchanged.")
        return

    print(f"Initializing embedding model: '{embedding_model}'...")
    embeddings = HuggingFaceEmbeddings(model_name=embedding_model)

    # Reset only once the new chunks and embedding model are ready, so that a mistyped
    # docs folder or a failed model download cannot wipe the existing index.
    if reset:
        reset_database(persist_dir)

    print(f"Persisting chunks to Chroma collection '{collection_name}' at '{persist_dir}'...")
    vectorstore = Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=persist_dir,
    )

    # Ingest in batches for better progress visibility and memory efficiency
    for i in tqdm(range(0, len(chunks), batch_size), desc="Embedding & Storing"):
        batch = chunks[i : i + batch_size]
        vectorstore.add_documents(batch)

    count = vectorstore._collection.count()
    print(f"Done! Vector store now contains {count} chunks at ./{persist_dir}")


def main():
    parser = argparse.ArgumentParser(description="Ingest PDFs into Chroma DB for RAG")
    parser.add_argument("--docs-dir", default=DEFAULT_DOCS_DIR, help="Directory containing PDF files")
    parser.add_argument("--persist-dir", default=DEFAULT_PERSIST_DIR, help="Directory to store Chroma DB")
    parser.add_argument("--collection", default=DEFAULT_COLLECTION_NAME, help="Chroma collection name")
    parser.add_argument("--model", default=DEFAULT_EMBEDDING_MODEL, help="Hugging Face embedding model name")
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE, help="Chunk size in characters")
    parser.add_argument("--chunk-overlap", type=int, default=DEFAULT_CHUNK_OVERLAP, help="Chunk overlap in characters")
    parser.add_argument("--reset", action="store_true", help="Clear existing Chroma DB before ingesting")
    parser.add_argument("--batch-size", type=int, default=500, help="Batch size for adding documents")

    args = parser.parse_args()
    ingest_documents(
        docs_dir=args.docs_dir,
        persist_dir=args.persist_dir,
        collection_name=args.collection,
        embedding_model=args.model,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        reset=args.reset,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
