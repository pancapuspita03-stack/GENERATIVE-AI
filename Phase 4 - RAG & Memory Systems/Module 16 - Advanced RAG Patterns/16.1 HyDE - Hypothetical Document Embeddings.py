import os
from dataclasses import dataclass
from typing import Any, Protocol

from openai import APIStatusError, OpenAI
from dotenv import load_dotenv

load_dotenv()

openrouter_api_key = os.environ.get("OPENROUTER_API_KEY")
if not openrouter_api_key:
    raise RuntimeError("OPENROUTER_API_KEY belum disetel di file .env atau environment.")

# Konsisten dengan pola OpenRouter di Phase 2 dan Phase 3.
openrouter_client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=openrouter_api_key,
)

DEFAULT_CHAT_MODEL = "openai/gpt-4o-mini"
DEFAULT_EMBEDDING_MODEL = "nvidia/nemotron-3.5-embed-1b:free"


def embed_texts(
    texts: list[str],
    model: str | None = None,
) -> list[list[float]]:
    """Embed texts with the same OpenRouter client used by Module 16."""
    if not texts:
        return []

    response = openrouter_client.embeddings.create(
        model=model or os.environ.get("OPENROUTER_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL),
        input=texts,
    )
    return [
        item.embedding
        for item in sorted(response.data, key=lambda result: result.index)
    ]


def generate_hypothetical_document(
    query: str,
    model: str | None = None,
) -> str:
    """
    Ask the LLM via OpenRouter to write a short passage that WOULD answer this query.
    This passage is then used for retrieval instead of the query itself.
    """
    response = openrouter_client.chat.completions.create(
        model=model or os.environ.get("OPENROUTER_CHAT_MODEL", DEFAULT_CHAT_MODEL),
        max_tokens=300,
        messages=[
            {
                "role": "system",
                "content": """Write a short, factual passage (3-5 sentences) that would directly answer
the given question. Write as if you are the ideal document that should be retrieved.
Be specific and informative. Do not say 'this passage' - just write the content.""",
            },
            {"role": "user", "content": f"Question: {query}"},
        ],
    )
    content = response.choices[0].message.content
    if not content or not content.strip():
        raise RuntimeError("Model returned an empty hypothetical document.")
    return content.strip()


@dataclass
class RetrievedChunk:
    text: str
    doc_id: str
    chunk_index: int
    score: float
    metadata: dict[str, Any]


class RAGRetriever(Protocol):
    _collection: Any


def hyde_retrieve(
    query: str,
    retriever: RAGRetriever,
    k: int = 5,
    use_both: bool = True,
) -> list[RetrievedChunk]:
    """
    HyDE retrieval:
    1. Generate a hypothetical answer document
    2. Embed the hypothesis
    3. Retrieve using the hypothesis embedding
    If use_both=True, also retrieve with the original query and merge results.
    """
    if not query.strip():
        raise ValueError("query must not be empty.")
    if k < 1:
        raise ValueError("k must be greater than zero.")

    collection_count = retriever._collection.count()
    if collection_count == 0:
        return []

    # Generate hypothesis
    hypothesis = generate_hypothetical_document(query)
    print(f"Hypothesis: {hypothesis[:100]}...")

    # Embed hypothesis for retrieval
    h_embedding = embed_texts([hypothesis])[0]
    query_embeddings = [h_embedding]
    if use_both:
        query_embeddings.append(embed_texts([query])[0])

    h_results = retriever._collection.query(
        query_embeddings=query_embeddings,
        n_results=min(k, collection_count),
        include=["documents", "distances", "metadatas"],
    )

    chunks: list[RetrievedChunk] = []
    seen_ids: set[str] = set()

    for ids, documents, distances, metadatas in zip(
        h_results["ids"],
        h_results["documents"],
        h_results["distances"],
        h_results["metadatas"],
    ):
        for chunk_id, text, distance, metadata in zip(
            ids,
            documents,
            distances,
            metadatas,
        ):
            if chunk_id in seen_ids:
                continue
            seen_ids.add(chunk_id)
            meta = metadata or {}
            chunks.append(
                RetrievedChunk(
                    text=text,
                    doc_id=str(meta.get("doc_id", "")),
                    chunk_index=int(meta.get("chunk_index", 0)),
                    score=round(1 - distance / 2, 4),
                    metadata=meta,
                )
            )

    return sorted(chunks, key=lambda c: c.score, reverse=True)[:k]


def main() -> None:
    import chromadb
    from types import SimpleNamespace

    persist_dir = "/tmp/rag_index"
    collection_name = "rag_demo"
    query = "Apa itu Retrieval-Augmented Generation?"

    chroma = chromadb.PersistentClient(path=persist_dir)
    collection_names = {item.name for item in chroma.list_collections()}
    if collection_name not in collection_names:
        available = ", ".join(sorted(collection_names)) or "(tidak ada)"
        raise RuntimeError(
            f"Koleksi {collection_name!r} tidak ditemukan di {persist_dir!r}. "
            "Jalankan indexing di Module 15.3 terlebih dahulu. "
            f"Koleksi yang tersedia: {available}"
        )

    collection = chroma.get_collection(name=collection_name)
    if collection.count() == 0:
        raise RuntimeError(
            f"Koleksi {collection_name!r} masih kosong. "
            "Jalankan indexing di Module 15.3 terlebih dahulu."
        )

    print(f"Query: {query}")
    try:
        results = hyde_retrieve(
            query,
            SimpleNamespace(_collection=collection),
            k=3,
        )
    except APIStatusError as exc:
        if exc.status_code != 402:
            raise
        print(
            "\nHyDE tidak dapat dijalankan: akun OpenRouter tidak memiliki "
            "kredit yang cukup untuk membuat hypothetical document."
        )
        raise SystemExit(1) from exc

    print("\nHasil retrieval:")
    if not results:
        print("Tidak ada chunk yang ditemukan.")
    for rank, chunk in enumerate(results, start=1):
        print(
            f"\n{rank}. [score={chunk.score:.4f}] "
            f"{chunk.doc_id}, chunk {chunk.chunk_index}"
        )
        print(chunk.text)


if __name__ == "__main__":
    main()