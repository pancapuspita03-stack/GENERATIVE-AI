import os
from dataclasses import dataclass

import chromadb
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
openrouter_api_key = os.environ.get("OPENROUTER_API_KEY")
if not openrouter_api_key:
    raise RuntimeError("OPENROUTER_API_KEY belum disetel di file .env atau environment.")

openai_client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=openrouter_api_key,
)


def embed_texts(
    texts: list[str],
    model: str = "nvidia/nemotron-3.5-embed-1b:free",
) -> list[list[float]]:
    """Embed a list of texts using OpenRouter."""
    if not texts:
        return []

    response = openai_client.embeddings.create(model=model, input=texts)
    return [
        embedding.embedding
        for embedding in sorted(response.data, key=lambda item: item.index)
    ]


@dataclass
class RetrievedChunk:
    text: str
    doc_id: str
    chunk_index: int
    score: float
    metadata: dict

class RAGRetriever:
    """
    Retrieves relevant chunks from a ChromaDB collection.
    Supports semantic search and metadata pre-filtering.
    """
    def __init__(self, collection):
        self._collection = collection

    def retrieve(
        self,
        query: str,
        k: int = 5,
        metadata_filter: dict | None = None,
    ) -> list[RetrievedChunk]:
        """Embed the query and return the top-k most relevant chunks."""
        q_embedding = embed_texts([query])[0]
        query_kwargs: dict = {
            "query_embeddings": [q_embedding],
            "n_results": min(k, self._collection.count()),
            "include": ["documents", "distances", "metadatas"],
        }
        if metadata_filter:
            query_kwargs["where"] = metadata_filter

        results = self._collection.query(**query_kwargs)
        chunks = []
        for text, dist, meta in zip(
            results["documents"][0],
            results["distances"][0],
            results["metadatas"][0],
        ):
            # ChromaDB cosine distance: 0 = identical, 2 = opposite
            # Convert to similarity score in [0, 1]
            similarity = 1 - (dist / 2)
            chunks.append(RetrievedChunk(
                text=text,
                doc_id=meta.get("doc_id", ""),
                chunk_index=meta.get("chunk_index", 0),
                score=round(similarity, 4),
                metadata=meta,
            ))
        return sorted(chunks, key=lambda c: c.score, reverse=True)


if __name__ == "__main__":
    client = chromadb.PersistentClient(path="/tmp/rag_index")
    collection = client.get_or_create_collection(
        name="rag_demo",
        metadata={"hnsw:space": "cosine"},
    )

    if collection.count() == 0:
        print("Collection masih kosong. Jalankan 15.3 Embedding and Indexing Pipeline.py terlebih dahulu.")
    else:
        retriever = RAGRetriever(collection)
        query = "Apa itu Retrieval-Augmented Generation?"
        results = retriever.retrieve(query, k=3)

        print(f"Query: {query}")
        if not results:
            print("Tidak ada chunk yang cocok dengan query.")
        for result in results:
            print(f"\nScore: {result.score}")
            print(f"Dokumen: {result.doc_id}, chunk: {result.chunk_index}")
            print(result.text)