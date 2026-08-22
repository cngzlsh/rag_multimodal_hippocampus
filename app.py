"""Gradio chat UI for the local RAG system backed by Chroma + a local Ollama model."""
import gradio as gr
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama

PERSIST_DIR = "chroma_db"
COLLECTION_NAME = "papers"
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
LLM_MODEL = "qwen2.5:3b"
TOP_K = 5

embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
vectorstore = Chroma(
    collection_name=COLLECTION_NAME,
    embedding_function=embeddings,
    persist_directory=PERSIST_DIR,
)
retriever = vectorstore.as_retriever(search_kwargs={"k": TOP_K})

llm = ChatOllama(model=LLM_MODEL, temperature=0)

SYSTEM_PROMPT = (
    "You are a research assistant answering questions about a collection of "
    "neuroscience papers. Use only the provided context to answer. If the "
    "context doesn't contain the answer, say so. Cite sources by their name "
    "in brackets, e.g. [Lee et al. - 2025 - ...]."
)


def format_context(docs):
    parts = []
    for doc in docs:
        source = doc.metadata.get("source", "unknown")
        parts.append(f"[{source}]\n{doc.page_content}")
    return "\n\n---\n\n".join(parts)


def respond(message, history):
    docs = retriever.invoke(message)
    context = format_context(docs)

    messages = [("system", SYSTEM_PROMPT)]
    for turn in history:
        messages.append((turn["role"], turn["content"]))
    messages.append(("user", f"Context:\n{context}\n\nQuestion: {message}"))

    response = llm.invoke(messages)
    return response.content


demo = gr.ChatInterface(
    fn=respond,
    type="messages",
    title="Local Paper RAG",
    description="Ask questions about the papers in docs/",
)

if __name__ == "__main__":
    demo.launch()
