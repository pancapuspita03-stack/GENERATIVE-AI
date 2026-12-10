import json
import os
import sys
from importlib.util import module_from_spec, spec_from_file_location
from openai import OpenAI
from dataclasses import dataclass
from typing import Any, Protocol
from dotenv import load_dotenv
from pathlib import Path

load_dotenv()

openrouter_api_key = os.environ.get("OPENROUTER_API_KEY")
if not openrouter_api_key:
    raise RuntimeError("OPENROUTER_API_KEY belum disetel di file .env atau environment.")

openrouter_client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=openrouter_api_key,
)

DEFAULT_CHAT_MODEL = "openai/gpt-4o-mini"


def resolve_chat_model(model: str | None) -> str:
    return model or os.environ.get("OPENROUTER_CHAT_MODEL", DEFAULT_CHAT_MODEL)


def _evaluate_score(
    system_prompt: str,
    user_prompt: str,
    model: str | None,
) -> float:
    response = openrouter_client.chat.completions.create(
        model=resolve_chat_model(model),
        max_tokens=128,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    content = response.choices[0].message.content
    if not content:
        raise RuntimeError("The evaluation model returned an empty response.")
    try:
        data = json.loads(content)
        score = float(data["score"])
    except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        raise RuntimeError(
            "The evaluation model returned invalid JSON or a missing score."
        ) from exc
    if not 0.0 <= score <= 1.0:
        raise RuntimeError(f"The evaluation score must be between 0 and 1, got {score}.")
    return score


@dataclass
class RAGEvalResult:
    question: str
    answer: str
    context: str
    ground_truth: str
    faithfulness: float      # 0-1: answer supported by context
    answer_relevance: float  # 0-1: answer addresses the question
    context_recall: float    # 0-1: context contains ground truth info

def evaluate_faithfulness(answer: str, context: str, model: str | None = None) -> float:
    """
    Score how faithfully the answer is grounded in the context.
    1.0 = every claim in the answer is supported by context
    0.0 = answer contains claims not in context
    """
    return _evaluate_score(
        """Score how faithfully the answer is grounded in the context.
Return JSON: {"score": <float 0.0-1.0>, "reason": "<one sentence>"}""",
        f"Context:\n{context}\n\nAnswer:\n{answer}",
        model,
    )


def evaluate_answer_relevance(
    question: str,
    answer: str,
    model: str | None = None,
) -> float:
    """Score how well the answer addresses the question."""
    return _evaluate_score(
        'Score how well the answer addresses the question. Return JSON: '
        '{"score": <float 0.0-1.0>, "reason": "<one sentence>"}',
        f"Question: {question}\n\nAnswer: {answer}",
        model,
    )


def evaluate_context_recall(
    context: str,
    ground_truth: str,
    model: str | None = None,
) -> float:
    """Score whether the context contains the key information from ground truth."""
    return _evaluate_score(
        'Score how much of the ground truth information is present in the context. '
        'Return JSON: {"score": <float 0.0-1.0>, "reason": "<one sentence>"}',
        f"Ground truth: {ground_truth}\n\nContext: {context}",
        model,
    )


class RAGPipeline(Protocol):
    def query(self, question: str) -> dict[str, Any]:
        ...


def run_rag_eval(
    test_cases: list[dict[str, str]],
    pipeline: RAGPipeline,
) -> list[RAGEvalResult]:
    """
    Run evaluation across a test set.
    Each test case: {"question": str, "ground_truth": str}
    """
    results = []
    for case in test_cases:
        output = pipeline.query(case["question"])
        sources = output.get("sources", [])
        context = "\n\n".join(
            source.get("text") or source.get("doc_id", "")
            for source in sources
        )
        faithfulness = evaluate_faithfulness(output["answer"], context)
        answer_relevance = evaluate_answer_relevance(case["question"], output["answer"])
        context_recall = evaluate_context_recall(context, case["ground_truth"])

        results.append(RAGEvalResult(
            question=case["question"],
            answer=output["answer"],
            context=context,
            ground_truth=case["ground_truth"],
            faithfulness=faithfulness,
            answer_relevance=answer_relevance,
            context_recall=context_recall,
        ))
    return results

def print_eval_report(results: list[RAGEvalResult]) -> None:
    if not results:
        print("No evaluation results to report.")
        return

    print(f"{'Metric':<22}{'Mean':>8}{'Min':>8}{'Max':>8}")
    print("-" * 50)
    for metric in ["faithfulness", "answer_relevance", "context_recall"]:
        scores = [getattr(r, metric) for r in results]
        print(f"{metric:<22}{sum(scores)/len(scores):>8.3f}{min(scores):>8.3f}{max(scores):>8.3f}")
    print(f"\nTotal evaluated: {len(results)} questions")


def _load_rag_pipeline_module():
    module_path = (
        Path(__file__).resolve().parent.parent
        / "Module 15 - RAG Fundamentals"
        / "15.7 End-to-End RAG Pipeline.py"
    )
    spec = spec_from_file_location("module15_rag_pipeline", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load the RAG pipeline module: {module_path}")

    module = module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def main() -> None:
    rag_module = _load_rag_pipeline_module()
    persist_dir = "/tmp/rag_eval_demo"
    collection_name = "rag_eval_demo"

    indexer = rag_module.RAGIndexer(
        collection_name=collection_name,
        persist_dir=persist_dir,
    )
    retriever = rag_module.RAGRetriever(indexer.collection)
    pipeline = rag_module.RAGPipeline(
        indexer=indexer,
        retriever=retriever,
        use_reranking=False,
        final_k=2,
    )

    pipeline.add_documents(
        texts=[
            (
                "Retrieval-Augmented Generation (RAG) retrieves relevant information "
                "from a document collection and provides it to a language model as "
                "context. The model uses that context to generate a grounded answer."
            ),
            (
                "In RAG, chunking divides long documents into smaller text segments. "
                "An embedding model converts each segment into a vector so a retriever "
                "can find semantically relevant content."
            ),
        ],
        doc_ids=["rag_eval_intro", "rag_eval_chunking"],
        strategy="recursive",
        chunk_size=300,
        overlap=40,
    )

    test_cases = [
        {
            "question": "How does RAG use retrieved documents to answer a question?",
            "ground_truth": (
                "RAG retrieves relevant document content and gives it to a language "
                "model as context, which the model uses to generate a grounded answer."
            ),
        },
    ]

    print("Running RAG evaluation (requires OpenRouter API access and credits)...")
    results = run_rag_eval(test_cases, pipeline)
    print_eval_report(results)
    for result in results:
        print(f"\nQuestion: {result.question}")
        print(f"Answer: {result.answer}")


if __name__ == "__main__":
    main()