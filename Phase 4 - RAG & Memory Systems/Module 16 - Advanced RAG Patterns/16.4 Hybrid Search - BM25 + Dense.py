import re
import numpy as np
from rank_bm25 import BM25Okapi
from dataclasses import dataclass, field


@dataclass
class HybridDocument:
    id: str
    text: str
    embedding: list[float] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)

def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())

class HybridSearchEngine:
    """
    Combines BM25 sparse retrieval with dense embedding retrieval.
    alpha controls the blend: 1.0 = pure dense, 0.0 = pure BM25.
    """
    def __init__(self, alpha: float = 0.5):
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be between 0 and 1")
        self.alpha = alpha
        self._docs: list[HybridDocument] = []
        self._bm25: BM25Okapi | None = None
        self._matrix: np.ndarray | None = None  # (n, dim) normalised embeddings

    def add_documents(self, docs: list[HybridDocument]) -> None:
        if not docs:
            raise ValueError("docs must contain at least one document.")
        if any(not doc.id for doc in docs):
            raise ValueError("Every document must have a non-empty id.")
        if len({doc.id for doc in docs}) != len(docs):
            raise ValueError("Document IDs must be unique.")

        embeddings = [np.asarray(doc.embedding, dtype=np.float32) for doc in docs]
        dimensions = {embedding.size for embedding in embeddings}
        if 0 in dimensions or len(dimensions) != 1:
            raise ValueError("Every document must have a non-empty embedding of equal size.")
        if any(not np.all(np.isfinite(embedding)) for embedding in embeddings):
            raise ValueError("Embeddings must contain only finite numbers.")

        self._docs = docs
        # Build BM25 index
        self._bm25 = BM25Okapi([tokenize(d.text) for d in docs])
        # Build dense matrix
        embs = np.stack(embeddings)
        norms = np.linalg.norm(embs, axis=1, keepdims=True)
        self._matrix = embs / np.where(norms == 0, 1, norms)

    def search(self, query: str, query_embedding: list[float], k: int = 5) -> list[tuple[HybridDocument, float]]:
        if not self._docs or self._bm25 is None:
            raise RuntimeError("No documents indexed.")
        if not query.strip():
            raise ValueError("query must not be empty.")
        if k < 1:
            raise ValueError("k must be greater than zero.")

        # BM25 scores may be negative for very common terms; min-max scale them.
        bm25_raw = np.array(self._bm25.get_scores(tokenize(query)), dtype=np.float32)
        bm25_min = float(bm25_raw.min())
        bm25_range = float(bm25_raw.max()) - bm25_min
        bm25_scores = (
            (bm25_raw - bm25_min) / bm25_range
            if bm25_range > 0
            else np.zeros_like(bm25_raw)
        )

        # Dense scores - cosine similarity (dot product of normalised vectors)
        q_vec = np.array(query_embedding, dtype=np.float32)
        if q_vec.ndim != 1 or q_vec.size != self._matrix.shape[1]:
            raise ValueError(
                f"query_embedding must have {self._matrix.shape[1]} dimensions."
            )
        if not np.all(np.isfinite(q_vec)):
            raise ValueError("query_embedding must contain only finite numbers.")
        q_norm = np.linalg.norm(q_vec)
        q_vec = q_vec / q_norm if q_norm > 0 else q_vec
        dense_scores = self._matrix @ q_vec
        dense_scores = (dense_scores + 1.0) / 2.0  # shift [-1,1] -> [0,1]

        # Weighted combination
        final_scores = self.alpha * dense_scores + (1 - self.alpha) * bm25_scores
        top_idx = np.argsort(-final_scores, kind="stable")[:k]
        return [(self._docs[int(i)], float(final_scores[i])) for i in top_idx]


def main() -> None:
    rng = np.random.default_rng(42)
    dim = 8  # small illustrative vectors; use real embedding vectors in production
    corpus_texts = [
        "RAG combines retrieval and generation for question answering",
        "BM25 is a sparse retrieval algorithm based on term frequency inverse document frequency",
        "Vector databases store dense embeddings for semantic similarity search",
        "Hybrid search blends BM25 keyword matching with dense embedding retrieval",
        "Chunking splits documents into pieces small enough to embed accurately",
    ]

    docs = [
        HybridDocument(
            id=f"d{i}",
            text=text,
            embedding=rng.standard_normal(dim).tolist(),
        )
        for i, text in enumerate(corpus_texts)
    ]

    engine = HybridSearchEngine(alpha=0.4)  # 40% dense, 60% BM25
    engine.add_documents(docs)

    query = "how to blend keyword and semantic search"
    q_embed = rng.standard_normal(dim).tolist()
    results = engine.search(query, q_embed, k=3)
    print(f"Query: {query}")
    print("Hybrid search results (illustrative random embeddings):")
    for doc, score in results:
        print(f" [{score:.4f}] {doc.id}: {doc.text}")


if __name__ == "__main__":
    main()