# 18.3 RAG Chat App with File Upload
# Run with: streamlit run "18.3 RAG Chat App with File Upload.py"
import os
import uuid
from collections.abc import Generator

import chromadb
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

st.set_page_config(page_title="RAG Chat", page_icon="📚", layout="wide")
st.title("Chat with Your Documents")


# ── Clients ───────────────────────────────────────────────────────────────────
@st.cache_resource
def get_client() -> OpenAI:
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY belum disetel di .env atau environment.")
    return OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
    )


@st.cache_resource
def get_vector_store():
    chroma_client = chromadb.Client()
    return chroma_client.get_or_create_collection(
        "uploaded_docs", metadata={"hnsw:space": "cosine"}
    )


client = get_client()
collection = get_vector_store()

CHAT_MODEL = (
    os.environ.get("OPENROUTER_CHAT_MODEL", "nvidia/nemotron-3.5-lightning:free")
    .removeprefix("openrouter/")
    .strip()
)
EMBED_MODEL = os.environ.get(
    "OPENROUTER_EMBEDDING_MODEL", "nvidia/nemotron-3.5-embed-1b:free"
).strip()

# ── Session state ─────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "indexed_files" not in st.session_state:
    st.session_state.indexed_files = []
if "doc_counter" not in st.session_state:
    st.session_state.doc_counter = 0
if "rag_session_id" not in st.session_state:
    st.session_state.rag_session_id = uuid.uuid4().hex
if "upload_widget_version" not in st.session_state:
    st.session_state.upload_widget_version = 0


# ── Helpers ───────────────────────────────────────────────────────────────────
def chunk_text(text: str, size: int = 500, overlap: int = 50) -> list[str]:
    if size < 1:
        raise ValueError("size must be at least 1.")
    if overlap < 0 or overlap >= size:
        raise ValueError("overlap must be between 0 and size - 1.")

    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        chunks.append(text[start:end])
        if end == len(text):
            break
        start += size - overlap
    return chunks


def embed(texts: list[str]) -> list[list[float]]:
    resp = client.embeddings.create(model=EMBED_MODEL, input=texts)
    return [e.embedding for e in sorted(resp.data, key=lambda x: x.index)]


def index_document(text: str, filename: str) -> int:
    chunks = chunk_text(text)
    if not chunks:
        return 0
    embeddings = embed(chunks)
    doc_id = f"{st.session_state.rag_session_id}_doc_{st.session_state.doc_counter}"
    st.session_state.doc_counter += 1
    collection.add(
        ids=[f"{doc_id}_chunk_{i}" for i in range(len(chunks))],
        documents=chunks,
        embeddings=embeddings,
        metadatas=[
            {
                "filename": filename,
                "chunk": i,
                "session_id": st.session_state.rag_session_id,
            }
            for i in range(len(chunks))
        ],
    )
    return len(chunks)


def retrieve(query: str, k: int = 4) -> list[str]:
    session_filter = {"session_id": st.session_state.rag_session_id}
    session_count = len(collection.get(where=session_filter, include=[])["ids"])
    if session_count == 0:
        return []
    q_emb = embed([query])[0]
    results = collection.query(
        query_embeddings=[q_emb],
        n_results=min(k, session_count),
        where=session_filter,
        include=["documents", "metadatas"],
    )
    return results["documents"][0]


def stream_text(stream) -> Generator[str, None, None]:
    for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            yield chunk.choices[0].delta.content


# ── Sidebar: file upload ──────────────────────────────────────────────────────
with st.sidebar:
    st.header("Upload Documents")
    uploaded = st.file_uploader(
        "Upload .txt or .md files",
        type=["txt", "md"],
        accept_multiple_files=True,
        key=f"uploaded_files_{st.session_state.upload_widget_version}",
    )
    if uploaded:
        for file in uploaded:
            if file.name not in st.session_state.indexed_files:
                with st.spinner(f"Indexing {file.name}..."):
                    text = file.read().decode("utf-8", errors="ignore")
                    n = index_document(text, file.name)
                    st.session_state.indexed_files.append(file.name)
                    st.success(f"{file.name}: {n} chunks indexed")

    if st.session_state.indexed_files:
        st.subheader("Indexed files")
        for f in st.session_state.indexed_files:
            st.caption(f"✓ {f}")

    st.divider()
    k = st.slider("Chunks to retrieve", 1, 8, 4)
    show_src = st.checkbox("Show retrieved context", value=False)
    if st.button("Clear all"):
        collection.delete(
            where={"session_id": st.session_state.rag_session_id}
        )
        st.session_state.messages = []
        st.session_state.indexed_files = []
        st.session_state.doc_counter = 0
        st.session_state.upload_widget_version += 1
        st.rerun()

# ── Main chat ─────────────────────────────────────────────────────────────────
col_chat, col_context = st.columns([3, 1]) if show_src else (st.container(), None)

with col_chat:
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if user_input := st.chat_input("Ask about your documents..."):
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        chunks = retrieve(user_input, k=k)
        context = "\n\n---\n\n".join(chunks) if chunks else "No documents indexed yet."

        if show_src and col_context is not None:
            with col_context:
                st.subheader("Retrieved context")
                for i, chunk in enumerate(chunks, 1):
                    with st.expander(f"Chunk {i}"):
                        st.caption(chunk[:300])

        system = f"""Answer the user's question using ONLY the context below.
If the context does not contain the answer, say so clearly.

Context:
{context}"""

        api_messages = [{"role": "system", "content": system}] + st.session_state.messages

        with st.chat_message("assistant"):
            stream = client.chat.completions.create(
                model=CHAT_MODEL,
                max_tokens=1024,
                messages=api_messages,
                stream=True,
            )
            reply = st.write_stream(stream_text(stream))

        st.session_state.messages.append({"role": "assistant", "content": reply})
