"""Strict output and conversation state models for Query_preprocessing."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class DecomposedQuery(BaseModel):
    """Single standalone decomposed subquery with all 5 operations applied."""

    model_config = ConfigDict(extra="ignore")

    id: str = Field(min_length=1)
    query: str = Field(min_length=1)


class PreprocessedQuery(BaseModel):
    """Exact 3-field output schema for query understanding, resolution, and decomposition."""

    model_config = ConfigDict(extra="ignore")

    original_query: str
    structured_query: str
    decomposed_queries: list[DecomposedQuery] = Field(default_factory=list)

    def get_retrieval_queries(self) -> list[str]:
        """Return deduplicated standalone queries ready for RAG retrieval."""
        candidates = (
            [item.query for item in self.decomposed_queries]
            if self.decomposed_queries
            else [self.structured_query]
        )
        ordered: list[str] = []
        seen: set[str] = set()
        for q in candidates:
            cleaned = q.strip()
            key = cleaned.lower()
            if cleaned and key not in seen:
                seen.add(key)
                ordered.append(cleaned)
        return ordered


class ConversationTurn(BaseModel):
    """Compact record of one turn in conversation state."""

    original_query: str
    resolved_query: str
    entities: list[str] = Field(default_factory=list)


class ConversationState(BaseModel):
    """Bounded structured conversational state per session."""

    session_id: str = "default"
    recent_entities: list[str] = Field(default_factory=list)
    active_topics: list[str] = Field(default_factory=list)
    previous_questions: list[str] = Field(default_factory=list)
    resolved_references: dict[str, str] = Field(default_factory=dict)
    turns: list[ConversationTurn] = Field(default_factory=list)
