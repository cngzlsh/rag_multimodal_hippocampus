"""Walk docs/*/*.pdf, chunk, embed, and persist to a local Chroma vector store."""
import glob
import os

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

DOCS_DIR = "docs"
PERSIST_DIR = "chroma_db"
COLLECTION_NAME = "papers"
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"


def load_documents():
    pdf_paths = glob.glob(os.path.join(DOCS_DIR, "*", "*.pdf"))
    print(f"Found {len(pdf_paths)} PDFs")
    docs = []
    for path in pdf_paths:
        source_name = os.path.splitext(os.path.basename(path))[0]
        loaded = PyPDFLoader(path).load()
        for doc in loaded:
            doc.metadata["source"] = source_name
        docs.extend(loaded)
    return docs


def main():
    docs = load_documents()

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    chunks = splitter.split_documents(docs)
    print(f"Split into {len(chunks)} chunks")

    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        persist_directory=PERSIST_DIR,
    )
    print(f"Persisted vector store to ./{PERSIST_DIR}")


if __name__ == "__main__":
    main()
