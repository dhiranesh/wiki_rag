"""Single-call Yukta-powered RAG query understanding, resolution, and decomposition pipeline."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .config import QueryPreprocessorSettings, get_settings
from .models import DecomposedQuery, PreprocessedQuery
from .normalizer import TerminologyNormalizer
from .state import ConversationStateManager
from .tracing import init_phoenix_tracing, phoenix_session_context, set_span_session_id, trace_chain
from .yukta_client import YuktaQueryAgent

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", flags=re.DOTALL | re.IGNORECASE)
_THINK_RE = re.compile(r"<(?:think|thought)>.*?</(?:think|thought)>", flags=re.DOTALL | re.IGNORECASE)


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    """Parse JSON from raw LLM output, stripping thinking tags or markdown fences if present."""
    cleaned = _THINK_RE.sub("", raw_text).strip()
    fence_match = _FENCE_RE.search(cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        parsed = json.loads(cleaned[start : end + 1])
        if isinstance(parsed, dict):
            return parsed

    raise ValueError(f"Could not extract valid JSON object from Yukta response: {raw_text[:300]!r}")


class QueryPreprocessor:
    """Runs all 5 query operations together in 1 Yukta API call and returns the strict 3-key schema."""

    def __init__(
        self,
        settings: QueryPreprocessorSettings | None = None,
        normalizer: TerminologyNormalizer | None = None,
        state_manager: ConversationStateManager | None = None,
        yukta_agent: YuktaQueryAgent | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.normalizer = normalizer or TerminologyNormalizer(
            terminology_path=self.settings.terminology_yaml_path
        )
        self.state_manager = state_manager or ConversationStateManager()
        self._yukta_agent = yukta_agent
        if self.settings.phoenix_enabled:
            init_phoenix_tracing(
                project_name=self.settings.phoenix_project_name,
                endpoint=self.settings.phoenix_collector_endpoint,
                batch=self.settings.phoenix_batch,
                protocol=self.settings.phoenix_protocol,
                api_key=self.settings.phoenix_api_key or None,
                verbose=self.settings.phoenix_verbose,
                enabled=self.settings.phoenix_enabled,
            )

    @property
    def yukta_agent(self) -> YuktaQueryAgent:
        if self._yukta_agent is None:
            self._yukta_agent = YuktaQueryAgent(settings=self.settings)
        return self._yukta_agent

    @trace_chain(name="QueryPreprocessor.preprocess")
    def preprocess(self, query: str, session_id: str = "default") -> PreprocessedQuery:
        """Apply context resolution, decomposition, coreference, normalization, and paraphrasing in 1 call."""
        if not query or not query.strip():
            raise ValueError("Query must not be empty.")

        set_span_session_id(session_id)
        with phoenix_session_context(session_id):
            pre_normalized = self.normalizer.normalize(query)
            compact_context = self.state_manager.format_compact_context(session_id)

            raw_response = self.yukta_agent.invoke_preprocessing(
                original_query=query,
                pre_normalized_query=pre_normalized,
                protected_terms=", ".join(self.normalizer.canonical_terms),
                conversation_state_json=compact_context,
            )

            payload = _extract_json_object(raw_response)
            result = self._build_output(
                payload=payload,
                exact_original_query=query,
                fallback_query=pre_normalized,
            )

            combined_text = " ".join(
                [result.structured_query, *(d.query for d in result.decomposed_queries)]
            )
            entities = self.normalizer.detect_canonical_terms(combined_text)
            self.state_manager.update_state(
                session_id=session_id,
                original_query=query,
                resolved_query=result.structured_query,
                entities=entities,
                resolved_references=(
                    {query: result.structured_query}
                    if result.structured_query != pre_normalized
                    else None
                ),
            )
            return result

    def _build_output(
        self,
        payload: dict[str, Any],
        exact_original_query: str,
        fallback_query: str,
    ) -> PreprocessedQuery:
        structured = str(payload.get("structured_query") or fallback_query).strip()

        decomposed: list[DecomposedQuery] = []
        for idx, item in enumerate(payload.get("decomposed_queries") or [], start=1):
            if not isinstance(item, dict):
                continue
            q_text = str(item.get("query") or "").strip()
            if not q_text:
                continue
            decomposed.append(
                DecomposedQuery(
                    id=str(item.get("id") or f"q{idx}").strip(),
                    query=q_text,
                )
            )

        if not decomposed and structured:
            decomposed.append(DecomposedQuery(id="q1", query=structured))

        return PreprocessedQuery(
            original_query=exact_original_query,
            structured_query=structured,
            decomposed_queries=decomposed,
        )


def preprocess_query(
    query: str,
    session_id: str = "default",
    preprocessor: QueryPreprocessor | None = None,
    state_storage_path: Path | None = None,
) -> PreprocessedQuery:
    """Single-call integration entry point for RAG query preprocessing."""
    engine = preprocessor or QueryPreprocessor(
        state_manager=ConversationStateManager(storage_path=state_storage_path)
    )
    return engine.preprocess(query=query, session_id=session_id)
