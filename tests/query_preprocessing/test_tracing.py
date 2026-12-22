"""Offline tests for Arize Phoenix OpenTelemetry tracing integration."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

MODULE_ROOT = Path(__file__).resolve().parents[2] / "services/query_preprocessing"
YUKTA_ROOT = Path(__file__).resolve().parents[2] / "packages" / "yukta"
for p in (MODULE_ROOT, YUKTA_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from services.query_preprocessing.src import tracing  # noqa: E402
from services.query_preprocessing.src.config import QueryPreprocessorSettings  # noqa: E402
from services.query_preprocessing.src.pipeline import QueryPreprocessor  # noqa: E402
from services.query_preprocessing.src.yukta_client import YuktaQueryAgent  # noqa: E402
from yukta.core.Chat.llm_response import LLMResponse  # noqa: E402
from yukta.core.Clients.base_client import BaseLLMClient  # noqa: E402
from yukta.instrumentation.tracer import yukta_tracer  # noqa: E402

_SPAN_EXPORTER = InMemorySpanExporter()
_TEST_PROVIDER: TracerProvider | None = None


def _get_in_memory_exporter() -> InMemorySpanExporter:
    global _TEST_PROVIDER
    if _TEST_PROVIDER is None:
        current = trace.get_tracer_provider()
        if hasattr(current, "add_span_processor"):
            _TEST_PROVIDER = current  # type: ignore[assignment]
        else:
            _TEST_PROVIDER = TracerProvider()
            trace.set_tracer_provider(_TEST_PROVIDER)
        _TEST_PROVIDER.add_span_processor(SimpleSpanProcessor(_SPAN_EXPORTER))
        yukta_tracer._tracer = None
    _SPAN_EXPORTER.clear()
    return _SPAN_EXPORTER


class MockYuktaLLMClient(BaseLLMClient):
    """In-memory BaseLLMClient for tracing hierarchy verification."""

    def __init__(self, payload: dict[str, Any]) -> None:
        super().__init__(model_name="z-ai/glm-5.3-flash", base_url="https://integrate.api.nvidia.com")
        self._payload = payload

    def generate(
        self,
        messages: list[dict[str, str]],
        tools: list[dict[str, Any]] | None = None,
        stream: bool = False,
        **kwargs: Any,
    ) -> LLMResponse:
        return LLMResponse(
            content=json.dumps(self._payload),
            tool_calls=[],
            finish_reason="stop",
            usage={"prompt_tokens": 12, "completion_tokens": 18, "total_tokens": 30},
        )


def test_init_phoenix_tracing_is_idempotent_and_uses_rag_eval(monkeypatch: pytest.MonkeyPatch):
    tracing.reset_phoenix_tracing()
    calls: list[dict[str, Any]] = []
    sentinel_provider = object()

    def fake_register(**kwargs: Any) -> Any:
        calls.append(kwargs)
        return sentinel_provider

    monkeypatch.setattr(tracing, "register", fake_register)

    p1 = tracing.init_phoenix_tracing(project_name="Rag_eval", batch=False)
    p2 = tracing.init_phoenix_tracing(project_name="Rag_eval", batch=True)

    assert p1 is sentinel_provider
    assert p2 is sentinel_provider
    assert len(calls) == 1
    assert calls[0]["project_name"] == "Rag_eval"
    assert calls[0]["set_global_tracer_provider"] is True
    assert calls[0]["auto_instrument"] is False
    tracing.reset_phoenix_tracing()


def test_init_phoenix_tracing_fails_open(monkeypatch: pytest.MonkeyPatch):
    tracing.reset_phoenix_tracing()

    def broken_register(**kwargs: Any) -> Any:
        raise RuntimeError("collector unreachable")

    monkeypatch.setattr(tracing, "register", broken_register)

    provider = tracing.init_phoenix_tracing(project_name="Rag_eval")
    assert provider is None
    tracing.reset_phoenix_tracing()


def test_preprocess_emits_nested_phoenix_and_yukta_spans():
    exporter = _get_in_memory_exporter()
    tracing.reset_phoenix_tracing()

    mock_payload = {
        "original_query": "How paged atention maneg kv cach in vllm?",
        "structured_query": "How does PagedAttention manage the KV cache in vLLM?",
        "decomposed_queries": [
            {"id": "q1", "query": "How does PagedAttention manage the KV cache in vLLM?"}
        ],
    }
    settings = QueryPreprocessorSettings(phoenix_enabled=False)
    agent = YuktaQueryAgent(settings=settings, llm_client=MockYuktaLLMClient(mock_payload))
    qp = QueryPreprocessor(settings=settings, yukta_agent=agent)

    result = qp.preprocess("How paged atention maneg kv cach in vllm?", session_id="trace-sess-1")
    assert result.structured_query == "How does PagedAttention manage the KV cache in vLLM?"

    spans = exporter.get_finished_spans()
    by_name = {span.name: span for span in spans}

    expected_chains = [
        "QueryPreprocessor.preprocess",
        "TerminologyNormalizer.normalize",
        "ConversationStateManager.format_compact_context",
        "YuktaQueryAgent.invoke_preprocessing",
        "ConversationStateManager.update_state",
    ]
    for span_name in expected_chains:
        assert span_name in by_name, f"Missing expected span: {span_name}; got {list(by_name)}"
        assert dict(by_name[span_name].attributes or {}).get("openinference.span.kind") == "CHAIN"

    root_span = by_name["QueryPreprocessor.preprocess"]
    root_attrs = dict(root_span.attributes or {})
    assert root_attrs.get("session.id") == "trace-sess-1"
    assert "input.value" in root_attrs
    assert "output.value" in root_attrs

    norm_span = by_name["TerminologyNormalizer.normalize"]
    assert norm_span.parent is not None
    assert norm_span.parent.span_id == root_span.context.span_id
    assert dict(norm_span.attributes or {}).get("session.id") == "trace-sess-1"

    # Yukta's agent span nests under YuktaQueryAgent.invoke_preprocessing
    invoke_span = by_name["YuktaQueryAgent.invoke_preprocessing"]
    agent_span = by_name["agent:QueryPreprocessorAgent"]
    assert agent_span.parent is not None
    assert agent_span.parent.span_id == invoke_span.context.span_id
