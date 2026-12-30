"""Gradio Web UI for Local RAG powered by Hugging Face Embeddings, Chroma DB, and Ollama LLM."""
import os
import sys
from typing import Generator, List, Tuple

import gradio as gr
import ollama
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama

PERSIST_DIR = "chroma_db"
COLLECTION_NAME = "papers"
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_LLM_MODEL = "qwen2.5:7b"

DEFAULT_SYSTEM_PROMPT = (
    "You are an expert research assistant answering questions about a collection of "
    "neuroscience and computational biology papers.\n"
    "Guidelines:\n"
    "1. Answer strictly based on the provided context.\n"
    "2. If the context does not contain enough information to answer, state clearly that "
    "the papers in the database do not contain this information.\n"
    "3. Cite your sources using bracketed paper names and page numbers where available, "
    "e.g. [Lee et al. - 2025, p. 3]."
)

REWRITE_HISTORY_MESSAGES = 4
REWRITE_PROMPT = (
    "Rewrite the user's latest question as one standalone question for searching a "
    "collection of neuroscience papers. Use the conversation only to resolve references "
    "such as 'it', 'they' or 'what about'. If the latest question names a new brain region, "
    "cell type or method, use it in place of the old one instead of combining them. If the "
    "question already stands alone or changes topic, repeat it unchanged. Do not answer it. "
    "Output only the question."
)


def get_available_models() -> List[str]:
    """Retrieve list of locally installed Ollama models."""
    try:
        models_info = ollama.list().get("models", [])
        model_names = [m.get("model") or m.get("name") for m in models_info if m]
        if model_names:
            return model_names
    except Exception as e:
        print(f"Warning: Could not connect to Ollama to list models: {e}", file=sys.stderr)
    return [DEFAULT_LLM_MODEL]


def initialize_vectorstore():
    """Load Chroma vector store with Hugging Face embeddings."""
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=PERSIST_DIR,
    )
    return vectorstore


vectorstore = initialize_vectorstore()


def format_context_and_sources(docs: List[Document]):
    """Format retrieved document chunks for the LLM prompt and prepare source markdown."""
    context_parts = []
    source_items = []

    for i, doc in enumerate(docs, 1):
        source = doc.metadata.get("source", "Unknown Document")
        page = doc.metadata.get("page")
        page_str = f" (Page {page + 1})" if page is not None else ""
        content = doc.page_content.strip()

        context_parts.append(f"--- Document {i}: [{source}{page_str}] ---\n{content}")
        preview = content[:200].replace("\n", " ") + ("..." if len(content) > 200 else "")
        source_items.append(f"**{i}. [{source}{page_str}]**\n> {preview}\n")

    context_text = "\n\n".join(context_parts)
    sources_markdown = (
        "\n\n<details><summary><b>📚 Retrieved Sources ("
        + str(len(docs))
        + ")</b></summary>\n\n"
        + "\n".join(source_items)
        + "\n</details>"
    )
    return context_text, sources_markdown


def clean_history(history: List[dict]) -> List[Tuple[str, str]]:
    """Convert Gradio chat history to (role, text) pairs, without the appended sources."""
    messages = []
    for turn in history:
        role = turn.get("role")
        content = turn.get("content") or ""
        # Gradio 6 passes content as a list of blocks rather than a plain string
        if isinstance(content, list):
            content = "\n".join(
                block.get("text") or "" for block in content if isinstance(block, dict)
            )
        if role == "assistant":
            content = content.split("<details>")[0]
        content = content.strip()
        if role in ("user", "assistant") and content:
            messages.append((role, content))
    return messages


def rewrite_query(message: str, past_messages: List[Tuple[str, str]], model_name: str) -> str:
    """Rewrite a follow-up question as a standalone search query using recent chat history."""
    if not past_messages:
        return message
    transcript = "\n".join(
        f"{role}: {text[:1000]}" for role, text in past_messages[-REWRITE_HISTORY_MESSAGES:]
    )
    prompt = f"Conversation:\n{transcript}\n\nLatest question: {message}\n\nStandalone question:"
    try:
        llm = ChatOllama(model=model_name or DEFAULT_LLM_MODEL, temperature=0)
        reply = llm.invoke([("system", REWRITE_PROMPT), ("user", prompt)]).content
        # Drop any inline reasoning, then collapse to a single line
        query = " ".join(reply.split("</think>")[-1].split()).strip("\"' ")
    except Exception as e:
        print(f"Warning: could not rewrite follow-up question: {e}", file=sys.stderr)
        return message
    # An empty or very long reply is not a usable query
    return query if 0 < len(query) <= 500 else message


def respond(
    message: str,
    history: List[dict],
    model_name: str,
    top_k: int,
    temperature: float,
    system_prompt: str,
    include_sources: bool,
) -> Generator[str, None, None]:
    """Streaming response generator for Gradio ChatInterface."""
    if not message.strip():
        yield "Please enter a question."
        return

    # Check if vectorstore has documents
    try:
        doc_count = vectorstore._collection.count()
        if doc_count == 0:
            yield "⚠️ The vector database is empty. Please run `python ingest.py` first to index your PDF documents."
            return
    except Exception as e:
        yield f"⚠️ Error accessing vector database: {e}"
        return

    try:
        past_messages = clean_history(history)
        search_query = rewrite_query(message, past_messages, model_name)

        # Retrieve relevant chunks
        docs = vectorstore.similarity_search(search_query, k=int(top_k))
        if not docs:
            yield "No relevant documents found for your query in the database."
            return

        context_text, sources_markdown = format_context_and_sources(docs)

        # Build message history for LangChain
        messages = [("system", system_prompt or DEFAULT_SYSTEM_PROMPT)]
        messages.extend(past_messages)

        user_prompt = f"Context from documents:\n{context_text}\n\nUser Question: {message}"
        messages.append(("user", user_prompt))

        # Stream response from Ollama
        llm = ChatOllama(model=model_name or DEFAULT_LLM_MODEL, temperature=temperature)

        accumulated_text = ""
        for chunk in llm.stream(messages):
            accumulated_text += chunk.content
            yield accumulated_text

        # Append source references if enabled
        if include_sources:
            final_response = accumulated_text + sources_markdown
            if search_query != message:
                final_response += f"\n\n*Searched for: {search_query}*"
            yield final_response

    except Exception as e:
        yield f"❌ Error generating response: {str(e)}\n\nPlease ensure Ollama is running (`ollama serve`) and model '{model_name}' is available."


def search_documents(query: str, top_k: int) -> str:
    """Direct semantic search in Chroma DB without calling the LLM."""
    if not query.strip():
        return "Please enter a search query."
    try:
        results = vectorstore.similarity_search_with_relevance_scores(query, k=int(top_k))
        if not results:
            return "No matching chunks found."

        output = []
        for i, (doc, score) in enumerate(results, 1):
            source = doc.metadata.get("source", "Unknown Document")
            page = doc.metadata.get("page")
            page_str = f" | Page: {page + 1}" if page is not None else ""
            relevance = f"{score:.4f}" if score is not None else "N/A"
            output.append(
                f"### Result {i} (Relevance Score: {relevance})\n"
                f"**Source:** `{source}`{page_str}\n\n"
                f"```text\n{doc.page_content}\n```\n"
            )
        return "\n---\n".join(output)
    except Exception as e:
        return f"Error during search: {e}"


def get_db_stats() -> str:
    """Get database statistics."""
    try:
        count = vectorstore._collection.count()
        return (
            f"**Database Path:** `{os.path.abspath(PERSIST_DIR)}`\n\n"
            f"**Collection Name:** `{COLLECTION_NAME}`\n\n"
            f"**Embedding Model:** `{EMBEDDING_MODEL}`\n\n"
            f"**Total Indexed Chunks:** `{count}`\n\n"
            f"**Docs Directory:** `{os.path.abspath('docs')}`"
        )
    except Exception as e:
        return f"Error reading database info: {e}"


# Build Gradio UI
available_models = get_available_models()
default_model = DEFAULT_LLM_MODEL if DEFAULT_LLM_MODEL in available_models else (available_models[0] if available_models else DEFAULT_LLM_MODEL)

with gr.Blocks(title="Neuroscience Papers RAG Assistant") as demo:
    gr.Markdown("# 🧠 Neuroscience Paper RAG Assistant")
    gr.Markdown("Query and explore your local neuroscience research paper collection using local Hugging Face embeddings, ChromaDB, and Ollama.")

    with gr.Tabs():
        with gr.Tab("💬 Chat Assistant"):
            with gr.Sidebar(label="⚙️ Configuration"):
                model_dropdown = gr.Dropdown(
                    choices=available_models,
                    value=default_model,
                    label="Ollama LLM Model",
                    info="Locally installed models",
                )
                top_k_slider = gr.Slider(
                    minimum=1,
                    maximum=15,
                    value=5,
                    step=1,
                    label="Top-K Retrieved Chunks",
                    info="Number of document chunks to pass to LLM",
                )
                temperature_slider = gr.Slider(
                    minimum=0.0,
                    maximum=1.0,
                    value=0.0,
                    step=0.1,
                    label="Temperature",
                    info="0 = strictly factual, 1 = creative",
                )
                include_sources_checkbox = gr.Checkbox(
                    value=True,
                    label="Show Retrieved Sources",
                    info="Appends collapsible citation block to answers",
                )
                system_prompt_box = gr.Textbox(
                    value=DEFAULT_SYSTEM_PROMPT,
                    label="System Prompt",
                    lines=5,
                )

            gr.ChatInterface(
                fn=respond,
                additional_inputs=[
                    model_dropdown,
                    top_k_slider,
                    temperature_slider,
                    system_prompt_box,
                    include_sources_checkbox,
                ],
                examples=[
                    ["What are the key differences between place cells and grid cells?"],
                    ["How does the Tolman-Eichenbaum Machine unify space and relational memory?"],
                    ["What evidence is there for path integration in the medial entorhinal cortex?"],
                ],
            )

        with gr.Tab("🔍 Semantic Search Explorer"):
            gr.Markdown("Search the Chroma vector database directly to inspect raw document chunks and similarity scores without LLM generation.")
            with gr.Row():
                search_input = gr.Textbox(
                    placeholder="Enter keywords or concepts (e.g. 'theta oscillations CA1')...",
                    label="Search Query",
                    scale=4,
                )
                search_k = gr.Slider(
                    minimum=1,
                    maximum=20,
                    value=5,
                    step=1,
                    label="Number of Results",
                    scale=1,
                )
            search_btn = gr.Button("Search Vector Store", variant="primary")
            search_output = gr.Markdown()
            search_btn.click(
                fn=search_documents,
                inputs=[search_input, search_k],
                outputs=[search_output],
            )
            search_input.submit(
                fn=search_documents,
                inputs=[search_input, search_k],
                outputs=[search_output],
            )

        with gr.Tab("📊 Database Info"):
            gr.Markdown("### Vector Store Status")
            stats_box = gr.Markdown(value=get_db_stats())
            refresh_btn = gr.Button("🔄 Refresh Database Stats")
            refresh_btn.click(fn=get_db_stats, outputs=[stats_box])

if __name__ == "__main__":
    demo.launch(theme=gr.themes.Soft())
