import os
import tempfile
import time
import uuid
from pathlib import Path

import chromadb
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

openrouter_api_key = os.environ.get("OPENROUTER_API_KEY")
if not openrouter_api_key:
    raise RuntimeError("OPENROUTER_API_KEY belum disetel di file .env atau environment.")

openrouter_client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=openrouter_api_key,
)

DEFAULT_EMBEDDING_MODEL = "nvidia/nemotron-3.5-embed-1b:free"


def embed(texts: list[str], model: str | None = None) -> list[list[float]]:
    if not texts:
        return []
    if any(not text.strip() for text in texts):
        raise ValueError("texts must not contain empty strings.")

    resp = openrouter_client.embeddings.create(
        model=model or os.environ.get("OPENROUTER_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL),
        input=texts,
    )
    return [e.embedding for e in sorted(resp.data, key=lambda x: x.index)]


class VectorMemory:
    """
    Stores all conversation turns as embeddings.
    At query time, retrieves only the most semantically relevant past turns.
    Scales to thousands of turns without cost proportional to history length.
    """

    def __init__(
        self,
        session_id: str,
        persist_dir: str | None = None,
    ):
        if not session_id.strip():
            raise ValueError("session_id must not be empty.")
        self.session_id = session_id
        target_dir = persist_dir or str(Path(tempfile.gettempdir()) / "vector_memory")
        chroma = chromadb.PersistentClient(path=target_dir)
        self._collection = chroma.get_or_create_collection(
            name=f"memory_{session_id.replace('-', '_')}",
            metadata={"hnsw:space": "cosine"},
        )

    def add_turn(self, role: str, content: str) -> None:
        """Embed and store a single message turn."""
        if role not in {"user", "assistant", "system"}:
            raise ValueError("role must be 'user', 'assistant', or 'system'.")
        if not content.strip():
            raise ValueError("content must not be empty.")

        embedding = embed([content])[0]
        self._collection.add(
            ids=[str(uuid.uuid4())],
            documents=[content],
            embeddings=[embedding],
            metadatas=[
                {
                    "role": role,
                    "session": self.session_id,
                    "timestamp": time.time(),
                }
            ],
        )

    def recall(
        self,
        query: str,
        k: int = 5,
        role_filter: str | None = None,
    ) -> list[dict]:
        """Return the k most relevant past turns for a query."""
        if not query.strip():
            raise ValueError("query must not be empty.")
        if k < 1:
            raise ValueError("k must be greater than zero.")
        if role_filter is not None and role_filter not in {"user", "assistant", "system"}:
            raise ValueError("role_filter must be 'user', 'assistant', or 'system'.")

        n = min(k, self._collection.count())
        if n == 0:
            return []
        q_embedding = embed([query])[0]
        where = {"role": {"$eq": role_filter}} if role_filter else None
        kwargs: dict = {
            "query_embeddings": [q_embedding],
            "n_results": n,
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            kwargs["where"] = where
        results = self._collection.query(**kwargs)
        return [
            {
                "content": doc,
                "role": meta["role"],
                "timestamp": meta["timestamp"],
                "relevance": round(1 - dist / 2, 4),
            }
            for doc, meta, dist in zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0],
            )
        ]

    def get_relevant_context(self, current_query: str, k: int = 4) -> str:
        """Format recalled memories as a context string for the LLM."""
        memories = self.recall(current_query, k=k)
        if not memories:
            return ""
        # Sort by timestamp to restore chronological order
        memories.sort(key=lambda m: m["timestamp"])
        lines = ["Relevant conversation history:"]
        for m in memories:
            lines.append(f"{m['role'].upper()}: {m['content'][:120]}")
        return "\n".join(lines)

    @property
    def size(self) -> int:
        return self._collection.count()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="vector_memory_test_") as test_dir:
        vm = VectorMemory("session_test_001", persist_dir=test_dir)
        turns = [
            ("user", "I'm building a RAG system. What vector database should I use?"),
            ("assistant", "For development, start with ChromaDB. For production, consider Pinecone or Weaviate."),
            ("user", "What embedding model do you recommend?"),
            ("assistant", "text-embedding-3-small from OpenAI is a great balance of quality and cost."),
            ("user", "How should I chunk my documents?"),
            ("assistant", "Use RecursiveCharacterTextSplitter with chunk_size=512 and overlap=64 for most cases."),
            ("user", "What LLM should I use for generation?"),
            ("assistant", "Claude Sonnet 4.5 or GPT-4o are both excellent for RAG generation tasks."),
            ("user", "I'm worried about hallucination."),
            ("assistant", "Add a faithfulness score check after generation using LLM-as-judge."),
        ]
        for role, content in turns:
            vm.add_turn(role, content)

        print(f"Stored {vm.size} turns\n")
        new_query = "Remind me what you said about vector databases?"
        context = vm.get_relevant_context(new_query, k=3)
        print(context)
