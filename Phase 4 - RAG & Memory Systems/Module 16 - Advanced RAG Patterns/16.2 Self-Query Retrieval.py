import os
from typing import Any, Literal
from openai import OpenAI
from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv()

openrouter_api_key = os.environ.get("OPENROUTER_API_KEY")
if not openrouter_api_key:
    raise RuntimeError("OPENROUTER_API_KEY belum disetel di file .env atau environment.")

openrouter_client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=openrouter_api_key,
)

class MetadataFilter(BaseModel):
    field: str = Field(description="Metadata field name to filter on")
    operator: Literal["eq", "ne", "gt", "gte", "lt", "lte", "in"] = Field(
        description="Comparison operator"
    )
    value: Any = Field(description="Value to compare against")

class ParsedQuery(BaseModel):
    semantic_query: str = Field(description="The core semantic search query, stripped of filter conditions")
    filters: list[MetadataFilter] = Field(description="Metadata filters to apply before semantic search")
    explanation: str = Field(description="Brief explanation of what was extracted")

def self_query_parse(
    natural_language_query: str,
    available_metadata_fields: dict[str, str],
    model: str | None = None,
) -> ParsedQuery:
    """
    Parse a natural language query into a semantic query + metadata filters via OpenRouter.
    Args:
        natural_language_query: The user's raw query
        available_metadata_fields: Dict of {field_name: description}
    """
    if not natural_language_query.strip():
        raise ValueError("natural_language_query must not be empty.")
    if not available_metadata_fields:
        raise ValueError("available_metadata_fields must not be empty.")

    fields_desc = "\n".join(
        f" - {name}: {desc}" for name, desc in available_metadata_fields.items()
    )

    response = openrouter_client.chat.completions.create(
        model=model or os.environ.get("OPENROUTER_CHAT_MODEL", "openai/gpt-4o-mini"),
        max_tokens=512,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": f"""You parse natural language queries into structured search queries.
Extract the core semantic intent and any metadata filters.

Available metadata fields:
{fields_desc}

Return JSON matching this schema:
{{
  "semantic_query": "string - the core topic to search for",
  "filters": [
    {{"field": "field_name", "operator": "eq|ne|gt|gte|lt|lte|in", "value": <value>}}
  ],
  "explanation": "string - what you extracted"
}}""",
            },
            {"role": "user", "content": natural_language_query},
        ],
    )
    content = response.choices[0].message.content
    if not content:
        raise RuntimeError("The self-query model returned an empty response.")
    try:
        parsed = ParsedQuery.model_validate_json(content)
    except (ValueError, TypeError) as exc:
        raise RuntimeError("The self-query model returned invalid JSON or fields.") from exc

    unknown_fields = {
        metadata_filter.field
        for metadata_filter in parsed.filters
        if metadata_filter.field not in available_metadata_fields
    }
    if unknown_fields:
        raise RuntimeError(
            "The self-query model returned unavailable metadata fields: "
            + ", ".join(sorted(unknown_fields))
        )
    if not parsed.semantic_query.strip():
        raise RuntimeError("The self-query model returned an empty semantic query.")
    return parsed


def apply_filters_to_chroma(filters: list[MetadataFilter]) -> dict[str, Any] | None:
    """Convert ParsedQuery filters to ChromaDB where clause."""
    if not filters:
        return None
    op_map = {
        "eq": "$eq", "ne": "$ne",
        "gt": "$gt", "gte": "$gte",
        "lt": "$lt", "lte": "$lte",
        "in": "$in",
    }
    clauses: list[dict[str, Any]] = []
    for metadata_filter in filters:
        value = metadata_filter.value
        if metadata_filter.operator == "in":
            if not isinstance(value, list) or not value:
                raise ValueError(
                    f"Filter 'in' for {metadata_filter.field!r} requires a non-empty list."
                )
            if any(not isinstance(item, (str, int, float, bool)) for item in value):
                raise ValueError(
                    f"Filter 'in' for {metadata_filter.field!r} must contain scalar values."
                )
        elif not isinstance(value, (str, int, float, bool)):
            raise ValueError(
                f"Filter {metadata_filter.operator!r} for {metadata_filter.field!r} "
                "requires a scalar value."
            )
        clauses.append(
            {
                metadata_filter.field: {
                    op_map[metadata_filter.operator]: value,
                }
            }
        )
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}

if __name__ == "__main__":
    METADATA_FIELDS = {
        "category": "Document category: tutorial, reference, case_study, benchmark",
        "year": "Publication year as integer (e.g. 2024)",
        "language": "Programming language: python, javascript, rust, etc.",
        "difficulty": "Content difficulty: beginner, intermediate, advanced",
    }

    queries = [
        "Find Python tutorials about RAG from 2024",
        "Advanced benchmarks comparing LLM retrieval methods",
        "Beginner-friendly introduction to vector databases",
    ]

    for query in queries:
        print(f"Query: {query}")
        parsed = self_query_parse(query, METADATA_FIELDS)
        chroma_filter = apply_filters_to_chroma(parsed.filters)
        print(f"Semantic: {parsed.semantic_query}")
        print(f"Chroma filter: {chroma_filter}")
        print(f"Explanation: {parsed.explanation}")
        print()
