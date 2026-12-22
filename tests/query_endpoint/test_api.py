"""Offline FastAPI TestClient tests for endpoint_expose."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

ENDPOINT_ROOT = Path(__file__).resolve().parents[2] / "services/query_preprocessing/endpoint"
WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
YUKTA_ROOT = WORKSPACE_ROOT / "packages" / "yukta"

for p in (ENDPOINT_ROOT, WORKSPACE_ROOT, YUKTA_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from services.query_preprocessing.src import tracing as qp_tracing  # noqa: E402
from services.query_preprocessing.src.config import QueryPreprocessorSettings  # noqa: E402
from services.query_preprocessing.src.pipeline import QueryPreprocessor  # noqa: E402
from services.query_preprocessing.src.yukta_client import YuktaQueryAgent  # noqa: E402
from yukta.core.Chat.llm_response import LLMResponse  # noqa: E402
from yukta.core.Clients.base_client import BaseLLMClient  # noqa: E402

from services.query_preprocessing.endpoint.src.app import create_app  # noqa: E402
from services.query_preprocessing.endpoint.src.config import EndpointSettings  # noqa: E402

_API_EXPORTER = InMemorySpanExporter()
_API_PROVIDER: TracerProvider | None = None


def _get_api_exporter() -> InMemorySpanExporter:
    global _API_PROVIDER
    if _API_PROVIDER is None:
        current = trace.get_tracer_provider()
        if hasattr(current, "add_span_processor"):
            _API_PROVIDER = current  # type: ignore[assignment]
        else:
            _API_PROVIDER = TracerProvider()
            trace.set_tracer_provider(_API_PROVIDER)
        _API_PROVIDER.add_span_processor(SimpleSpanProcessor(_API_EXPORTER))
    _API_EXPORTER.clear()
    return _API_EXPORTER


class MockYuktaLLMClient(BaseLLMClient):
    def __init__(self, payload: dict[str, Any]) -> None:
        super().__init__(model_name="mock-model", base_url="https://integrate.api.nvidia.com")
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
            usage={"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
        )


def _build_mock_app(api_key: str = "", phoenix_enabled: bool = False) -> TestClient:
    mock_payload = {
        "original_query": "How paged atention maneg kv cach in vllm?",
        "structured_query": "How does PagedAttention manage the KV cache in vLLM?",
        "decomposed_queries": [
            {"id": "q1", "query": "How does PagedAttention work in vLLM?"},
            {"id": "q2", "query": "How does vLLM manage the KV cache using PagedAttention?"},
        ],
    }
    qp_settings = QueryPreprocessorSettings(phoenix_enabled=False)
    agent = YuktaQueryAgent(settings=qp_settings, llm_client=MockYuktaLLMClient(mock_payload))
    qp = QueryPreprocessor(settings=qp_settings, yukta_agent=agent)
    app = create_app(
        preprocessor=qp,
        ep_settings=EndpointSettings(
            endpoint_api_key=api_key,
            nim_model_override="mock-model",
            phoenix_enabled=phoenix_enabled,
        ),
    )
    return TestClient(app)


def test_health_and_open_preprocess_post():
    client = _build_mock_app()

    h = client.get("/health")
    assert h.status_code == 200
    assert h.json()["status"] == "ok"
    assert h.json()["endpoint_api_key_required"] is False
    assert h.json()["phoenix_enabled"] is False
    assert h.json()["phoenix_project_name"] == "Rag_eval"

    res = client.post(
        "/preprocess",
        json={"query": "How paged atention maneg kv cach in vllm?", "session_id": "t1"},
    )
    assert res.status_code == 200
    body = res.json()
    assert set(body.keys()) == {"original_query", "structured_query", "decomposed_queries"}
    assert len(body["decomposed_queries"]) == 2
    assert body["structured_query"] == "How does PagedAttention manage the KV cache in vLLM?"

    rst = client.post("/session/reset", json={"session_id": "t1"})
    assert rst.status_code == 200
    assert rst.json() == {"status": "reset", "session_id": "t1"}


def test_optional_api_key_enforcement_and_validation():
    client = _build_mock_app(api_key="secret-123")

    unauth = client.post("/preprocess", json={"query": "test"})
    assert unauth.status_code == 401

    bad_key = client.post("/preprocess", json={"query": "test"}, headers={"X-API-Key": "wrong"})
    assert bad_key.status_code == 401

    ok = client.post(
        "/preprocess",
        json={"query": "How paged atention maneg kv cach in vllm?"},
        headers={"X-API-Key": "secret-123"},
    )
    assert ok.status_code == 200

    empty = client.post(
        "/preprocess",
        json={"query": ""},
        headers={"X-API-Key": "secret-123"},
    )
    assert empty.status_code == 422


def test_endpoint_emits_phoenix_chain_spans_with_session():
    exporter = _get_api_exporter()
    qp_tracing.reset_phoenix_tracing()

    with _build_mock_app(phoenix_enabled=False) as client:
        res = client.post(
            "/preprocess",
            json={"query": "How paged atention maneg kv cach in vllm?", "session_id": "api-sess-9"},
        )
        assert res.status_code == 200

    spans = exporter.get_finished_spans()
    by_name = {span.name: span for span in spans}
    assert "endpoint.preprocess" in by_name
    assert "QueryPreprocessor.preprocess" in by_name
    assert dict(by_name["endpoint.preprocess"].attributes or {}).get("session.id") == "api-sess-9"
    assert by_name["QueryPreprocessor.preprocess"].parent.span_id == by_name["endpoint.preprocess"].context.span_id


def test_endpoint_is_fail_open_when_phoenix_register_fails(monkeypatch):
    qp_tracing.reset_phoenix_tracing()

    def broken_register(**_kwargs: Any) -> Any:
        raise ConnectionError("phoenix down")

    monkeypatch.setattr(qp_tracing, "register", broken_register)

    with _build_mock_app(phoenix_enabled=True) as client:
        res = client.post(
            "/preprocess",
            json={"query": "How paged atention maneg kv cach in vllm?", "session_id": "fail-open"},
        )
        assert res.status_code == 200
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["phoenix_enabled"] is True

    qp_tracing.reset_phoenix_tracing()
