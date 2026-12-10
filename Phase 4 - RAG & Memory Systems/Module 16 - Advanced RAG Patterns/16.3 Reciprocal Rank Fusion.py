from collections import defaultdict
from dataclasses import dataclass

@dataclass
class RankedResult:
    id: str
    text: str
    score: float

def reciprocal_rank_fusion(
    ranked_lists: list[list[RankedResult]],
    k: int = 60,  # RRF constant - higher k reduces impact of top ranks
    top_n: int = 5,
) -> list[RankedResult]:
    """
    Merge multiple ranked result lists using RRF.
    RRF score = sum(1 / (k + rank)) across all lists.
    Works well even when individual list scores are on different scales.

    Args:
        ranked_lists: Each inner list is a ranked list of results
        k: Smoothing constant (60 is the standard default)
        top_n: Number of results to return
    """
    if k < 1:
        raise ValueError("k must be greater than zero.")
    if top_n < 0:
        raise ValueError("top_n must not be negative.")
    if top_n == 0:
        return []

    rrf_scores: dict[str, float] = defaultdict(float)
    result_lookup: dict[str, RankedResult] = {}

    for ranked_list in ranked_lists:
        seen_ids: set[str] = set()
        for rank, result in enumerate(ranked_list, start=1):
            if not result.id:
                raise ValueError("Every ranked result must have a non-empty id.")
            if result.id in seen_ids:
                continue
            seen_ids.add(result.id)
            rrf_scores[result.id] += 1.0 / (k + rank)
            result_lookup.setdefault(result.id, result)

    # Sort by RRF score descending
    sorted_ids = sorted(rrf_scores, key=lambda rid: rrf_scores[rid], reverse=True)
    merged = []
    for rid in sorted_ids[:top_n]:
        result = result_lookup[rid]
        merged.append(RankedResult(
            id=rid, text=result.text, score=round(rrf_scores[rid], 6)
        ))
    return merged

if __name__ == "__main__":
    bm25_results = [
        RankedResult("d3", "BM25 is a keyword retrieval algorithm", 0.91),
        RankedResult("d1", "RAG combines retrieval and generation", 0.78),
        RankedResult("d5", "Hybrid search blends BM25 and vector search", 0.65),
        RankedResult("d2", "Vector databases store embeddings", 0.40),
    ]
    vector_results = [
        RankedResult("d1", "RAG combines retrieval and generation", 0.95),
        RankedResult("d5", "Hybrid search blends BM25 and vector search", 0.88),
        RankedResult("d4", "Chunking splits documents into smaller pieces", 0.72),
        RankedResult("d2", "Vector databases store embeddings", 0.61),
    ]

    merged = reciprocal_rank_fusion([bm25_results, vector_results], k=60, top_n=4)
    print("RRF merged results:")
    for result in merged:
        print(f" [{result.score:.6f}] {result.id}: {result.text}")