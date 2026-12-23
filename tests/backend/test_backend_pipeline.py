"""Unit and FastAPI endpoint tests for the unified RAG backend."""

from __future__ import annotations

import sys
import threading
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

BACKEND_ROOT = Path(__file__).resolve().parents[2] / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from backend.api.app import create_app
from backend.config import BackendConfig
from backend.retrieval.connectors import PgvectorRetriever
from backend.models import RagQueryRequest, SubqueryItem, RetrievalCandidate
from backend.retrieval.pipeline import BackendRagPipeline


class _StubStateManager:
    def __init__(self) -> None:
        self.reset_calls: list[str] = []

    def reset_session(self, session_id: str) -> None:
        self.reset_calls.append(session_id)


class _StubPreprocessor:
    def __init__(self) -> None:
        self.state_manager = _StubStateManager()

    def preprocess(self, query: str, session_id: str = "default"):
        return SimpleNamespace(
            original_query=query,
            structured_query=f"structured: {query}",
            decomposed_queries=[
                SimpleNamespace(id="q1", query="subquery one"),
                SimpleNamespace(id="q2", query="subquery two"),
            ],
        )


class _StubEmbedder:
    is_loaded = True

    def __init__(self) -> None:
        self.received: list[str] = []

    def embed_queries(self, queries: list[str]) -> list[list[float]]:
        self.received = list(queries)
        return [[0.1] * 2048 for _ in queries]


class _FakePgvectorRetriever(PgvectorRetriever):
    def counts(self):
        return {"dense": 2433, "sparse": 2433}

    def search(self, query, vector, top_k):
        assert len(vector) == 2048
        return [RetrievalCandidate(id=f"doc{d}_{n}", document=f"chunk {d}{n}",
            doc_id=f"doc{d}", source_file=f"{d}.jsonl", chunk_index=n,
            distance=0.1, vector_score=0.9, hybrid_score=0.03-i*0.001,
            metadata={"chunk_id": str(n), "segment_index": 0, "page_numbers": [n+1]})
            for i,(d,n) in enumerate([("A",0),("A",1),("B",0)])][:top_k]

    def adjacent_segments(self, doc_id, chunk_id, segment_index, window):
        return [{"segment_index": 0, "segment_text": f"chunk {doc_id[-1]}{chunk_id}"},
                {"segment_index": 1, "segment_text": "neighbor"}]


class _StubReranker:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.queries_seen: list[str] = []
        self._lock = threading.Lock()

    def score(self, query: str, passages: list[str]) -> list[float]:
        with self._lock:
            self.queries_seen.append(query)
        if self.fail:
            raise RuntimeError("Reranker unavailable")
        if query == "subquery one":
            return [0.9, 0.4, 0.2][: len(passages)]
        return [0.8, 0.7, 0.95][: len(passages)]


def _build_test_pipeline(api_key: str = "") -> tuple[BackendRagPipeline, BackendConfig]:
    cfg = BackendConfig(
        rerank_top_n=2,
        merged_top_k=5,
        endpoint_api_key=api_key,
        phoenix_enabled=False,
    )
    pipeline = BackendRagPipeline(
        config=cfg,
        preprocessor=_StubPreprocessor(),
        embedder=_StubEmbedder(),
        retriever=_FakePgvectorRetriever(cfg),
        rerankers=[_StubReranker(fail=True), _StubReranker(fail=False)],
    )
    return pipeline, cfg


def test_backend_pipeline_parallel_execution() -> None:
    pipeline, _ = _build_test_pipeline()
    resp = pipeline.run(RagQueryRequest(query="Explain neural networks"))

    assert resp.original_query == "Explain neural networks"
    assert len(resp.decomposed_queries) == 2
    assert len(resp.subquery_results) == 2
    assert len(resp.merged_chunks) == 3
    # docA_0 matched both q1 and q2 -> hit_count=2
    by_id = {c.id: c for c in resp.merged_chunks}
    assert by_id["docA_0"].hit_count == 2
    assert by_id["docA_0"].matched_query_ids == ["q1", "q2"]
    assert pipeline.embedder.received == ["subquery one", "subquery two"]


def test_shared_query_preprocessor_is_connected_to_hybrid_pipeline() -> None:
    import json
    from services.query_preprocessing.src.config import QueryPreprocessorSettings
    from services.query_preprocessing.src.pipeline import QueryPreprocessor

    class OfflineAgent:
        def invoke_preprocessing(self, **kwargs):
            assert kwargs["original_query"] == "bm 25 and HNSW"
            assert "BM25" in kwargs["pre_normalized_query"]
            return json.dumps({"structured_query": "Compare BM25 and HNSW",
                "decomposed_queries": [{"id": "q1", "query": "Explain BM25"},
                                        {"id": "q2", "query": "Explain HNSW"}]})

    cfg = BackendConfig(phoenix_enabled=False, rerank_backend="none", neighbor_window=0)
    qp = QueryPreprocessor(settings=QueryPreprocessorSettings(phoenix_enabled=False),
                           yukta_agent=OfflineAgent())
    embedder = _StubEmbedder()
    pipeline = BackendRagPipeline(config=cfg, preprocessor=qp, embedder=embedder,
                                  retriever=_FakePgvectorRetriever(cfg), rerankers=[])
    response = pipeline.run(RagQueryRequest(query="bm 25 and HNSW", session_id="integration"))
    assert embedder.received == ["Explain BM25", "Explain HNSW"]
    assert len(response.subquery_results) == 2
    assert response.citation_map[1]["metadata"]["page_numbers"]
    assert qp.state_manager.get_state("integration").previous_questions == ["bm 25 and HNSW"]


def test_backend_fastapi_endpoints_and_auth() -> None:
    pipeline, cfg = _build_test_pipeline(api_key="secret-123")
    app = create_app(pipeline=pipeline, config=cfg)
    client = TestClient(app)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["dense_records"] == 2433

    unauth = client.post("/query", json={"query": "hello"})
    assert unauth.status_code == 401

    res = client.post(
        "/query",
        headers={"X-API-Key": "secret-123"},
        json={"query": "Explain neural networks", "session_id": "s1"},
    )
    assert res.status_code == 200
    body = res.json()
    assert len(body["merged_chunks"]) == 3
    assert "total_ms" in body["timings_ms"]

    reset = client.post(
        "/reset-session",
        headers={"X-API-Key": "secret-123"},
        json={"session_id": "s1"},
    )
    assert reset.status_code == 200
    assert pipeline.preprocessor.state_manager.reset_calls == ["s1"]


def test_phoenix_rag_eval_span_hierarchy_and_perf(monkeypatch) -> None:
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
    from openinference.instrumentation import OITracer, TraceConfig

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    oi_tracer = OITracer(provider.get_tracer("test_rag_eval"), config=TraceConfig())

    import backend.tracing as backend_tracing
    import backend.retrieval.connectors as backend_connectors
    import backend.retrieval.pipeline as backend_pipeline

    monkeypatch.setattr(backend_tracing, "is_tracing_active", lambda: True)
    monkeypatch.setattr(backend_tracing, "get_phoenix_tracer", lambda _name="": oi_tracer)

    cfg = BackendConfig(
        rerank_top_n=2,
        merged_top_k=5,
        neighbor_window=1,
        phoenix_enabled=False,
    )
    pipeline = BackendRagPipeline(
        config=cfg,
        preprocessor=_StubPreprocessor(),
        embedder=_StubEmbedder(),
        retriever=_FakePgvectorRetriever(cfg),
        rerankers=[_StubReranker(fail=False)],
    )
    monkeypatch.setattr(pipeline, "_synthesize_answer", lambda q, chunks, assembled_context=None: "Answer [1].")
    resp = pipeline.run(
        RagQueryRequest(query="Explain neural networks", session_id="phoenix-s1", generate_answer=True)
    )
    assert len(resp.merged_chunks) == 3
    assert resp.assembled_context
    assert len(resp.citation_map) == 3

    spans = exporter.get_finished_spans()
    names = [s.name for s in spans]
    assert "backend.rag_pipeline" in names
    assert "backend.query_preprocessing" in names
    assert "backend.embedding" in names
    assert "backend.hybrid_search" in names
    assert names.count("backend.hybrid_search.subquery") == 2
    assert "backend.rerank" in names
    assert names.count("backend.rerank.subquery") == 2
    assert names.count("backend.cross_encoder.score") == 2
    assert "backend.adjacent_chunks" in names
    assert "backend.query_merge" in names
    assert "backend.context_assembly" in names
    assert "backend.llm_synthesis" in names

    root = next(s for s in spans if s.name == "backend.rag_pipeline")
    assert root.attributes.get("session.id") == "phoenix-s1"
    assert "perf.total_ms" in root.attributes
    assert "perf.adjacent_chunks_ms" in root.attributes
    assert "perf.context_assembly_ms" in root.attributes
    assert "perf.hybrid_search_ms" in root.attributes
    assert "perf.rerank_ms" in root.attributes
    hybrid_sub = next(s for s in spans if s.name == "backend.hybrid_search.subquery")
    assert hybrid_sub.attributes.get("retrieval.documents.0.document.id") == "docA_0"
    assert all(s.context.trace_id == root.context.trace_id for s in spans)


def test_openai_chat_completions_endpoint(monkeypatch) -> None:
    pipeline, cfg = _build_test_pipeline(api_key="secret-123")
    monkeypatch.setattr(
        pipeline,
        "_synthesize_answer",
        lambda q, chunks, assembled_context=None: f"Synthesized answer for: {q}",
    )
    app = create_app(pipeline=pipeline, config=cfg)
    client = TestClient(app)

    models = client.get("/v1/models")
    assert models.status_code == 200
    assert models.json()["data"][0]["id"] == "wiki-rag"

    chat = client.post(
        "/v1/chat/completions",
        headers={"Authorization": "Bearer secret-123"},
        json={
            "model": "wiki-rag",
            "messages": [{"role": "user", "content": "What is backpropagation?"}],
            "stream": False,
        },
    )
    assert chat.status_code == 200
    assert chat.json()["choices"][0]["message"]["content"] == "Synthesized answer for: What is backpropagation?"
    assert chat.json()["rag"]["citation_map"]
    assert chat.json()["rag"]["answer_mode"] == "generated"
    stream_res = client.post(
        "/v1/chat/completions",
        headers={"Authorization": "Bearer secret-123"},
        json={
            "model": "wiki-rag",
            "messages": [{"role": "user", "content": "Stream test"}],
            "stream": True,
        },
    )
    assert stream_res.status_code == 200
    assert "data: [DONE]" in stream_res.text
    assert '"rag"' in stream_res.text


def test_generation_rejects_citations_outside_retrieved_evidence(monkeypatch):
    pipeline, _ = _build_test_pipeline()
    monkeypatch.setattr(
        pipeline, "_synthesize_answer", lambda *args, **kwargs: "Unsupported value [99]."
    )
    result = pipeline.run(RagQueryRequest(query="Test question", generate_answer=True))
    assert result.answer_mode == "invalid_citations"
    assert "[99]" not in result.answer
