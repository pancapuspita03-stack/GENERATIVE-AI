import json
import os
import re
from dataclasses import dataclass, field
from typing import Any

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

DEFAULT_CHAT_MODEL = "openai/gpt-4o-mini"


@dataclass
class Entity:
    name: str
    type: str  # PERSON, ORG, PRODUCT, CONCEPT, etc.
    attributes: dict[str, Any] = field(default_factory=dict)

    def update(self, new_attributes: dict[str, Any]) -> None:
        self.attributes.update(new_attributes)

    def to_context_string(self) -> str:
        if not self.attributes:
            return f"{self.name} ({self.type})"
        attrs = "; ".join(f"{k}: {v}" for k, v in self.attributes.items())
        return f"{self.name} ({self.type}) - {attrs}"


class EntityMemory:
    """
    Extracts entities from conversation turns and maintains
    a structured fact store. Injects relevant entity facts
    into context before each LLM call.
    """

    def __init__(self, model: str | None = None):
        self.model = model or os.environ.get("OPENROUTER_CHAT_MODEL", DEFAULT_CHAT_MODEL)
        self._entities: dict[str, Entity] = {}

    def _find_entity_key(self, name: str) -> str | None:
        normalized_name = name.casefold()
        for existing_name in self._entities:
            if existing_name.casefold() == normalized_name:
                return existing_name

        if len(name.split()) == 1:
            matches = [
                existing_name
                for existing_name in self._entities
                if existing_name.casefold().split()[0] == normalized_name
            ]
            if len(matches) == 1:
                return matches[0]
        return None

    def extract_and_update(self, text: str, role: str) -> list[str]:
        """Extract entities from a message and update the store."""
        if role not in {"user", "assistant", "system"}:
            raise ValueError("role must be 'user', 'assistant', or 'system'.")
        if not text.strip():
            raise ValueError("text must not be empty.")

        response = openrouter_client.chat.completions.create(
            model=self.model,
            max_tokens=512,
            temperature=0,
            response_format={"type": "json_object"},
            messages=[
                {
                    "role": "system",
                    "content": """Extract entities and their attributes from this text.
Use the message role to interpret whose facts are being described. Attach tools,
models, preferences, and other facts to the person or organization they belong to.
For example, if the text says "Alice uses Claude for generation and
text-embedding-3-small for embeddings", return Alice as one PERSON entity with
both "generation_model": "Claude" and "embedding_model": "text-embedding-3-small".
Do not return a product as a separate entity when it is clearly an attribute
or tool used by a person or organization.
Return JSON:
{
  "entities": [
    {"name": "string", "type": "PERSON|ORG|PRODUCT|CONCEPT|PLACE", "attributes": {"key": "value"}}
  ]
}
Only include entities with at least one concrete attribute.""",
                },
                {
                    "role": "user",
                    "content": f"Message role: {role}\nMessage:\n{text}",
                },
            ],
        )
        content = response.choices[0].message.content
        if not content:
            raise RuntimeError("The entity extraction model returned an empty response.")
        try:
            data = json.loads(content)
        except json.JSONDecodeError as exc:
            raise RuntimeError("The entity extraction model returned invalid JSON.") from exc
        if not isinstance(data, dict) or not isinstance(data.get("entities"), list):
            raise RuntimeError(
                "The entity extraction response must contain an 'entities' list."
            )

        updated = []
        for raw in data.get("entities", []):
            if not isinstance(raw, dict):
                continue
            name = raw.get("name", "")
            attributes = raw.get("attributes", {})
            entity_type = raw.get("type", "UNKNOWN")
            if (
                not isinstance(name, str)
                or not name.strip()
                or not isinstance(attributes, dict)
            ):
                continue
            name = name.strip()
            entity_key = self._find_entity_key(name)
            if entity_key is not None:
                entity = self._entities[entity_key]
                entity.update(attributes)
                if entity.type == "UNKNOWN" and isinstance(entity_type, str):
                    entity.type = entity_type
            else:
                self._entities[name] = Entity(
                    name=name,
                    type=entity_type if isinstance(entity_type, str) else "UNKNOWN",
                    attributes=attributes,
                )
                entity_key = name
            updated.append(entity_key)
        return updated

    def get_relevant_context(self, text: str) -> str:
        """Return entity facts for entities mentioned in the text."""
        if not self._entities:
            return ""
        name_counts: dict[str, int] = {}
        for name in self._entities:
            first_name = name.casefold().split()[0]
            name_counts[first_name] = name_counts.get(first_name, 0) + 1

        mentioned = []
        for name in self._entities:
            if name.casefold() in text.casefold():
                mentioned.append(name)
                continue
            first_name = name.split()[0]
            if (
                len(name.split()) > 1
                and name_counts[first_name.casefold()] == 1
                and re.search(rf"\b{re.escape(first_name)}\b", text, re.IGNORECASE)
            ):
                mentioned.append(name)
        if not mentioned:
            return ""
        lines = ["Known context:"]
        for name in mentioned:
            lines.append(f"  - {self._entities[name].to_context_string()}")
        return "\n".join(lines)

    def get_all_entities(self) -> list[Entity]:
        return list(self._entities.values())


if __name__ == "__main__":
    em = EntityMemory()
    messages = [
        "I'm working with Alice Chen, our ML engineer. She's been building a RAG system using LangChain and ChromaDB.",
        "Alice prefers to use Claude for generation and text-embedding-3-small for embeddings.",
        "Our company, DataFlow AI, is a 12-person startup focused on enterprise RAG solutions.",
    ]
    for msg in messages:
        updated = em.extract_and_update(msg, role="user")
        print(f"Updated entities: {updated}")

    query = "What does Alice use for embeddings at DataFlow AI?"
    context = em.get_relevant_context(query)
    print(f"\nEntity context for query:\n{context}")
