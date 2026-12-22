"""Compact structured conversation state manager for multi-turn RAG queries."""

from __future__ import annotations

import json
from pathlib import Path

from .models import ConversationState, ConversationTurn
from .tracing import trace_chain


class ConversationStateManager:
    """Tracks bounded recent entities, topics, questions, and resolved references per session."""

    def __init__(
        self,
        max_entities: int = 8,
        max_questions: int = 5,
        max_turns: int = 5,
        storage_path: Path | None = None,
    ) -> None:
        self.max_entities = max_entities
        self.max_questions = max_questions
        self.max_turns = max_turns
        self.storage_path = storage_path
        self._sessions: dict[str, ConversationState] = {}
        if self.storage_path and self.storage_path.exists():
            self._load_from_disk()

    def get_state(self, session_id: str = "default") -> ConversationState:
        """Return existing ConversationState or create an empty one."""
        if session_id not in self._sessions:
            self._sessions[session_id] = ConversationState(session_id=session_id)
        return self._sessions[session_id]

    def reset_session(self, session_id: str = "default") -> None:
        """Clear state for a session."""
        self._sessions.pop(session_id, None)
        self._persist()

    @trace_chain(name="ConversationStateManager.update_state")
    def update_state(
        self,
        session_id: str,
        original_query: str,
        resolved_query: str,
        entities: list[str] | None = None,
        topics: list[str] | None = None,
        resolved_references: dict[str, str] | None = None,
    ) -> ConversationState:
        """Record a resolved turn and keep state compact."""
        state = self.get_state(session_id)

        merged_entities = list(state.recent_entities)
        for ent in entities or []:
            ent_clean = ent.strip()
            if not ent_clean:
                continue
            if ent_clean in merged_entities:
                merged_entities.remove(ent_clean)
            merged_entities.append(ent_clean)
        state.recent_entities = merged_entities[-self.max_entities :]

        merged_topics = list(state.active_topics)
        for topic in topics or []:
            topic_clean = topic.strip()
            if topic_clean and topic_clean not in merged_topics:
                merged_topics.append(topic_clean)
        state.active_topics = merged_topics[-self.max_entities :]

        state.previous_questions = (state.previous_questions + [original_query])[-self.max_questions :]
        if resolved_references:
            state.resolved_references.update(resolved_references)

        state.turns = (
            state.turns
            + [
                ConversationTurn(
                    original_query=original_query,
                    resolved_query=resolved_query,
                    entities=list(entities or []),
                )
            ]
        )[-self.max_turns :]

        self._persist()
        return state

    @trace_chain(name="ConversationStateManager.format_compact_context")
    def format_compact_context(self, session_id: str = "default") -> str:
        """Serialize compact conversation state for prompt injection."""
        state = self.get_state(session_id)
        payload = {
            "recent_entities": state.recent_entities,
            "active_topics": state.active_topics,
            "previous_questions": state.previous_questions,
            "resolved_references": state.resolved_references,
            "recent_turns": [t.model_dump() for t in state.turns],
        }
        return json.dumps(payload, indent=2)

    def _persist(self) -> None:
        if not self.storage_path:
            return
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        serializable = {sid: state.model_dump() for sid, state in self._sessions.items()}
        self.storage_path.write_text(json.dumps(serializable, indent=2), encoding="utf-8")

    def _load_from_disk(self) -> None:
        raw = json.loads(self.storage_path.read_text(encoding="utf-8"))
        self._sessions = {
            sid: ConversationState.model_validate(data) for sid, data in raw.items()
        }
