"""End-to-end FastAPI endpoint and Arize Phoenix tracing tests for _retrivel_and_reranking."""

from __future__ import annotations

from typing import Any

from fastapi.testclient import TestClient
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from src import _tracing_bridge as bridge
from src.app import create_app
from src.config import RagPipelineSettings
from src.expander import NeighborExpander
from src.generator import RagAnswerGenerator
from src.models import RetrievedRow
from src.pipeline import RagRerankAndAnswerPipeline
from src.reranker import CrossEncoderService
from yukta.core.Chat.llm_response import LLMResponse
from yukta.core.Clients.base_client import BaseLLMClient
from yukta.instrumentation.tracer import yukta_tracer

_EXPORTER = InMemorySpanExporter()
_PROVIDER: TracerProvider | None = None


def _get_exporter() -> InMemorySpanExporter:
    global _PROVIDER
    if _PROVIDER is None:
        current = trace.get_tracer_provider()
        if hasattr(current, "add_span_processor"):
            _PROVIDER = current  # type: ignore[assignment]
        else:
            _PROVIDER = TracerProvider()
            trace.set_tracer_provider(_PROVIDER)
        _PROVIDER.add_span_processor(SimpleSpanProcessor(_EXPORTER))
        yukta_tracer._tracer = None
    _EXPORTER.clear()
    return _EXPORTER


class _MockReranker:
    model_name = "mock-nemotron-rerank"

    def score(self, query: str, passages: list[str]) -> list[float]:
        return [0.95 - idx * 0.1 for idx in range(len(passages))]


class _MockStore:
    def fetch_by_ids(self, ids: list[int]) -> list[RetrievedRow]:
        return [
            RetrievedRow(id=10, title="vLLM", url="https://wiki/vllm", text="PagedAttention ", text_part_1="blocks."),
            RetrievedRow(id=11, title="vLLM", url="https://wiki/vllm", text="Reduces KV waste."),
            RetrievedRow(id=45, title="Batching", url="https://wiki/batch", text="Continuous batching."),
        ]


class _MockLLM(BaseLLMClient):
    def __init__(self) -> None:
        super().__init__(model_name="mock-nemotron-llm", base_url="https://integrate.api.nvidia.com")

    def generate(self, messages, tools=None, stream=False, **kwargs) -> LLMResponse:
        return LLMResponse(
            content="PagedAttention manages KV blocks [1], and continuous batching schedules requests [2].",
            tool_calls=[],
            finish_reason="stop",
            usage={"prompt_tokens": 30, "completion_tokens": 15, "total_tokens": 45},
        )


def _build_test_client(api_key: str = "") -> TestClient:
    settings = RagPipelineSettings(phoenix_enabled=False, endpoint_api_key=api_key, milvus_enabled=True)
    pipeline = RagRerankAndAnswerPipeline(
        settings=settings,
        reranker_service=CrossEncoderService(settings=settings, primary_reranker=_MockReranker()),
        expander=NeighborExpander(settings=settings, scalar_store=_MockStore()),
        generator=RagAnswerGenerator(settings=settings, llm_client=_MockLLM()),
    )
    return TestClient(create_app(pipeline=pipeline, settings=settings))


def _sample_payload(generate_answer: bool = True) -> dict[str, Any]:
    return {
        "session_id": "rag-sess-42",
        "original_query": "How does PagedAttention work and what is continuous batching?",
        "structured_query": "How does PagedAttention work in vLLM and how does continuous batching work?",
        "decomposed_queries": [
            {"id": "q1", "query": "How does PagedAttention work?"},
            {"id": "q2", "query": "How does continuous batching work?"},
        ],
        "subquery_candidates": {
            "q1": [{"id": 10, "title": "vLLM", "url": "https://wiki/vllm", "text": "PagedAttention", "score": 0.88}],
            "q2": [{"id": 45, "title": "Batching", "url": "https://wiki/batch", "text": "Continuous batching", "score": 0.84}],
        },
        "generate_answer": generate_answer,
    }


def test_endpoint_rerank_and_answer_emits_full_phoenix_trace():
    exporter = _get_exporter()
    bridge.reset_phoenix_tracing()

    with _build_test_client() as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["status"] == "ok"

        res = client.post("/rerank-and-answer", json=_sample_payload(generate_answer=True))
        assert res.status_code == 200
        body = res.json()
        assert "[1]" in body["answer"] and "[2]" in body["answer"]
        assert [c["citation_id"] for c in body["citations"]] == [1, 2]
        assert set(body["global_citation_map"].keys()) == {"1", "2"}

    spans = exporter.get_finished_spans()
    names = {s.name: s for s in spans}
    for expected in (
        "endpoint.rerank_and_answer",
        "rag.rerank_and_answer",
        "rag.per_query_fanout",
        "cross_encoder.rerank",
        "milvus.neighbor_lookup",
        "assembler.per_subquery",
        "assembler.global_merge",
        "rag.generate_answer",
        "agent:RagSynthesisAgent",
    ):
        assert expected in names, f"Missing span {expected}; got {list(names)}"

    assert dict(names["endpoint.rerank_and_answer"].attributes or {}).get("session.id") == "rag-sess-42"
    assert dict(names["cross_encoder.rerank"].attributes or {}).get("openinference.span.kind") == "RERANKER"
    assert dict(names["milvus.neighbor_lookup"].attributes or {}).get("openinference.span.kind") == "RETRIEVER"


def test_endpoint_prompt_only_mode_and_api_key_auth():
    with _build_test_client(api_key="top-secret") as client:
        unauth = client.post("/rerank-and-answer", json=_sample_payload(generate_answer=False))
        assert unauth.status_code == 401

        ok = client.post(
            "/rerank-and-answer",
            json=_sample_payload(generate_answer=False),
            headers={"X-API-Key": "top-secret"},
        )
        assert ok.status_code == 200
        body = ok.json()
        assert body["answer"] == ""
        assert body["assembled_prompt"] is not None
        assert "<evidence_bundle" in body["assembled_prompt"]["human"]
