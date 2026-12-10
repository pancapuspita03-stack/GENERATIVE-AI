import os
import json
from dataclasses import dataclass
from typing import Protocol

from openai import APIStatusError, OpenAI
from dotenv import load_dotenv

load_dotenv()
openrouter_api_key = os.environ.get("OPENROUTER_API_KEY")
if not openrouter_api_key:
    raise RuntimeError("OPENROUTER_API_KEY belum disetel di file .env atau environment.")
client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=openrouter_api_key,
)


@dataclass
class RetrievedChunk:
    text: str
    doc_id: str
    chunk_index: int
    score: float
    metadata: dict


class RAGRetriever(Protocol):
    def retrieve(
        self,
        query: str,
        k: int = 5,
        metadata_filter: dict | None = None,
    ) -> list[RetrievedChunk]:
        ...


def llm_rerank(
    query: str,
    chunks: list[RetrievedChunk],
    top_k: int = 3,
) -> list[RetrievedChunk]:
    """
    Use an LLM to score each candidate chunk's relevance to the query.
    More accurate than embedding similarity but ~5-10x more expensive.
    Use for top-k=20 -> rerank -> return top-3.
    """
    if not chunks:
        return []
    if top_k < 0:
        raise ValueError("top_k must not be negative.")
    if top_k == 0:
        return []

    # Format candidates for scoring
    candidate_texts = "\n\n".join(
        f"[Candidate {i+1}]\n{chunk.text}"
        for i, chunk in enumerate(chunks)
    )

    prompt = f"""Score each candidate's relevance to the query on a scale of 0-10.
Return a JSON object with a "scores" array of integers, one per candidate, in order.

Query: {query}

Candidates:
{candidate_texts}

Return format: {{"scores": [score1, score2, ...]}}"""

    response = client.chat.completions.create(
        model="openai/gpt-4o-mini",  # cheap model fine for scoring
        max_tokens=256,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": "Return only valid JSON."},
            {"role": "user", "content": prompt},
        ],
    )

    content = response.choices[0].message.content
    if not content:
        raise RuntimeError("Model returned an empty reranking response.")
    try:
        raw = json.loads(content)
        scores = raw["scores"]
        if not isinstance(scores, list) or len(scores) != len(chunks):
            raise ValueError("The score count does not match the candidate count.")
        scores = [float(score) for score in scores]
        if any(score < 0 or score > 10 for score in scores):
            raise ValueError("Reranking scores must be between 0 and 10.")
    except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        raise RuntimeError("Model returned an invalid reranking response.") from exc

    # Apply LLM scores and sort
    scored = [
        (chunk, llm_score)
        for chunk, llm_score in zip(chunks, scores)
    ]
    scored.sort(key=lambda x: x[1], reverse=True)

    # Return top_k chunks with updated scores
    reranked = []
    for chunk, llm_score in scored[:top_k]:
        chunk.score = llm_score / 10.0  # normalise to [0, 1]
        reranked.append(chunk)
    return reranked

# Retrieval pipeline with reranking
def retrieve_and_rerank(
    query: str,
    retriever: "RAGRetriever",
    first_pass_k: int = 10,
    final_k: int = 3,
    metadata_filter: dict | None = None,
) -> list[RetrievedChunk]:
    """Two-stage retrieval: fetch more than needed, then rerank."""
    candidates = retriever.retrieve(
        query,
        k=first_pass_k,
        metadata_filter=metadata_filter,
    )
    if len(candidates) <= final_k:
        return candidates
    return llm_rerank(query, candidates, top_k=final_k)


if __name__ == "__main__":
    query = "Apa manfaat reranking dalam sistem RAG?"
    candidates = [
        RetrievedChunk(
            text="Reranking menilai ulang dokumen hasil pencarian berdasarkan relevansinya "
            "terhadap pertanyaan, lalu menempatkan hasil paling relevan di urutan teratas.",
            doc_id="rag_guide",
            chunk_index=0,
            score=0.72,
            metadata={},
        ),
        RetrievedChunk(
            text="Chunking membagi dokumen panjang menjadi bagian-bagian kecil sebelum "
            "dokumen diubah menjadi embedding.",
            doc_id="rag_guide",
            chunk_index=1,
            score=0.81,
            metadata={},
        ),
        RetrievedChunk(
            text="Reranking dapat meningkatkan kualitas konteks yang diberikan ke model "
            "bahasa, meskipun menambah latensi dan biaya pemrosesan.",
            doc_id="rag_guide",
            chunk_index=2,
            score=0.68,
            metadata={},
        ),
    ]

    print(f"Query: {query}")
    print(f"Kandidat sebelum reranking: {len(candidates)}")
    try:
        reranked_chunks = llm_rerank(query, candidates, top_k=2)
        result_label = "Hasil reranking LLM"
    except APIStatusError as exc:
        if exc.status_code != 402:
            raise
        print(
            "\nReranking LLM tidak dijalankan: akun OpenRouter tidak memiliki "
            "kredit yang cukup. Menampilkan kandidat berdasarkan skor retrieval "
            "awal sebagai fallback."
        )
        reranked_chunks = sorted(
            candidates,
            key=lambda chunk: chunk.score,
            reverse=True,
        )[:2]
        result_label = "Kandidat fallback (skor retrieval, bukan skor LLM)"

    print(f"\n{result_label}:")
    for rank, chunk in enumerate(reranked_chunks, start=1):
        print(
            f"{rank}. [score={chunk.score:.2f}] "
            f"{chunk.doc_id}, chunk {chunk.chunk_index}: {chunk.text}"
        )