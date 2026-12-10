import json
import os
from dataclasses import dataclass
from typing import Any, Protocol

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


@dataclass
class RetrievedChunk:
    text: str
    doc_id: str
    chunk_index: int
    score: float
    metadata: dict[str, Any]


class RAGRetriever(Protocol):
    def retrieve(self, query: str, k: int = 5) -> list[RetrievedChunk]:
        ...


def extract_follow_up_queries(
    original_question: str,
    retrieved_context: str,
    answer_so_far: str,
    model: str | None = None,
) -> dict[str, bool | list[str]]:
    """
    After a first retrieval round, ask the LLM via OpenRouter if additional queries
    are needed to fully answer the question.
    """
    if not original_question.strip():
        raise ValueError("original_question must not be empty.")

    response = openrouter_client.chat.completions.create(
        model=model or os.environ.get("OPENROUTER_CHAT_MODEL", "openai/gpt-4o-mini"),
        max_tokens=256,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": """Analyse whether the retrieved context fully answers the question.
If additional information is needed, return follow-up search queries.
Return JSON:
{"needs_more": true|false, "follow_up_queries": ["query1", "query2"]}""",
            },
            {
                "role": "user",
                "content": f"""Original question: {original_question}

Retrieved context:
{retrieved_context}

Partial answer: {answer_so_far}

Does the context fully answer the question? If not, what else needs to be retrieved?""",
            },
        ],
    )
    content = response.choices[0].message.content
    if not content:
        raise RuntimeError("The follow-up query model returned an empty response.")
    try:
        data = json.loads(content)
    except json.JSONDecodeError as exc:
        raise RuntimeError("The follow-up query model returned invalid JSON.") from exc

    if not isinstance(data, dict) or not isinstance(data.get("needs_more"), bool):
        raise RuntimeError("The follow-up response must contain a boolean 'needs_more'.")
    follow_up_queries = data.get("follow_up_queries", [])
    if not isinstance(follow_up_queries, list) or any(
        not isinstance(query, str) or not query.strip()
        for query in follow_up_queries
    ):
        raise RuntimeError(
            "The follow-up response must contain a list of non-empty query strings."
        )
    if data["needs_more"] and not follow_up_queries:
        raise RuntimeError(
            "The model requested more context but returned no follow-up queries."
        )
    return {
        "needs_more": data["needs_more"],
        "follow_up_queries": [query.strip() for query in follow_up_queries],
    }


def multi_hop_rag(
    question: str,
    retriever: RAGRetriever,
    max_hops: int = 3,
    k_per_hop: int = 3,
) -> dict[str, Any]:
    """
    Multi-hop RAG: iteratively retrieve and check if more context is needed.
    Hop 1: Retrieve for original question
    Hop 2+: Use LLM to decide if more retrieval is needed and what to search for
    """
    if not question.strip():
        raise ValueError("question must not be empty.")
    if max_hops < 1:
        raise ValueError("max_hops must be at least 1.")
    if k_per_hop < 1:
        raise ValueError("k_per_hop must be greater than zero.")

    all_chunks: list[RetrievedChunk] = []
    seen_ids: set[str] = set()
    queries_used = [question]

    for hop, current_query in enumerate(queries_used):
        new_chunks = retriever.retrieve(current_query, k=k_per_hop)
        for chunk in new_chunks:
            chunk_id = f"{chunk.doc_id}::{chunk.chunk_index}"
            if chunk_id not in seen_ids:
                seen_ids.add(chunk_id)
                all_chunks.append(chunk)

        if hop >= max_hops - 1:
            break  # last hop - skip follow-up check

        # Check if we need another hop
        context_so_far = "\n\n".join(c.text for c in all_chunks)
        check = extract_follow_up_queries(
            original_question=question,
            retrieved_context=context_so_far[:2000],  # truncate for the check
            answer_so_far="[not yet generated]",
        )
        follow_up_queries = check["follow_up_queries"]
        if not check["needs_more"] or not follow_up_queries:
            break
        next_query = follow_up_queries[0]
        if next_query.casefold() in {used.casefold() for used in queries_used}:
            break
        queries_used.append(next_query)
        print(f" Hop {hop + 2}: searching for '{next_query}'")

    return {
        "chunks": all_chunks,
        "hops": len(queries_used),
        "queries_used": queries_used,
    }


class _DemoRetriever:
    """Small deterministic retriever used only by the runnable example."""

    def __init__(self) -> None:
        self._chunks = [
            RetrievedChunk(
                text=(
                    "RAG retrieves relevant documents from a knowledge base, then "
                    "uses those documents as context to generate a grounded answer."
                ),
                doc_id="rag_intro",
                chunk_index=0,
                score=0.91,
                metadata={},
            ),
            RetrievedChunk(
                text=(
                    "A multi-hop question may require facts from multiple sources. "
                    "Follow-up retrieval searches for missing facts before answering."
                ),
                doc_id="multi_hop_guide",
                chunk_index=0,
                score=0.86,
                metadata={},
            ),
        ]

    def retrieve(self, query: str, k: int = 5) -> list[RetrievedChunk]:
        terms = set(query.casefold().split())
        ranked_chunks = sorted(
            self._chunks,
            key=lambda chunk: len(
                terms.intersection(chunk.text.casefold().split())
            ),
            reverse=True,
        )
        return ranked_chunks[:k]


if __name__ == "__main__":
    question = "Bagaimana multi-hop RAG mengumpulkan konteks untuk menjawab?"
    print(f"Question: {question}")
    result = multi_hop_rag(question, _DemoRetriever(), max_hops=3, k_per_hop=2)
    print(f"\nHops used: {result['hops']}")
    print("Queries:")
    for query in result["queries_used"]:
        print(f"- {query}")
    print("\nRetrieved context:")
    for chunk in result["chunks"]:
        print(f"- [{chunk.doc_id}] {chunk.text}")