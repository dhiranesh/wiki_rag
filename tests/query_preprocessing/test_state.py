"""Unit tests for structured ConversationStateManager."""

from __future__ import annotations

import json
import sys
from pathlib import Path

MODULE_ROOT = Path(__file__).resolve().parents[2] / "services/query_preprocessing"
if str(MODULE_ROOT) not in sys.path:
    sys.path.insert(0, str(MODULE_ROOT))

from services.query_preprocessing.src.state import ConversationStateManager, LastAnswerStateManager  # noqa: E402


def test_state_tracks_bounded_entities_and_persists(tmp_path: Path):
    storage = tmp_path / "conv_state.json"
    mgr = ConversationStateManager(max_entities=3, max_questions=2, max_turns=2, storage_path=storage)

    mgr.update_state(
        session_id="s1",
        original_query="Explain NVIDIA H100 architecture.",
        resolved_query="Explain NVIDIA H100 architecture.",
        entities=["NVIDIA H100", "NVLink"],
        topics=["GPU architecture"],
    )
    mgr.update_state(
        session_id="s1",
        original_query="Compare it with A100.",
        resolved_query="Compare NVIDIA H100 with NVIDIA A100.",
        entities=["NVIDIA A100", "CUDA"],
        resolved_references={"it": "NVIDIA H100"},
    )
    mgr.update_state(
        session_id="s1",
        original_query="What about KV cache?",
        resolved_query="What about KV cache?",
        entities=["KV cache"],
    )

    state = mgr.get_state("s1")
    assert len(state.recent_entities) == 3
    assert state.recent_entities[-1] == "KV cache"
    assert len(state.previous_questions) == 2
    assert len(state.turns) == 2
    assert state.resolved_references["it"] == "NVIDIA H100"

    reloaded = ConversationStateManager(storage_path=storage)
    compact = json.loads(reloaded.format_compact_context("s1"))
    assert compact["recent_entities"] == state.recent_entities
    assert compact["resolved_references"]["it"] == "NVIDIA H100"


def test_completed_turn_replaces_previous_answer_and_new_session_is_empty():
    state = LastAnswerStateManager()
    state.record_answer("a", "First question", "First answer")
    state.update_state("a", "Latest incomplete question", "Rewritten question")
    assert json.loads(state.format_compact_context("a")) == {
        "previous_question": "First question", "previous_answer": "First answer",
    }
    state.record_answer("a", "Second question", "Second answer")
    assert json.loads(state.format_compact_context("a")) == {
        "previous_question": "Second question", "previous_answer": "Second answer",
    }
    assert json.loads(state.format_compact_context("b")) == {}
    state.reset_session("a")
    assert not state.has_answer("a")
