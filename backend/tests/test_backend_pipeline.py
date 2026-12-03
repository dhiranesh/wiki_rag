"""Unit and FastAPI endpoint tests for the unified RAG backend."""

from __future__ import annotations

import sys
import threading
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

BACKEND_ROOT = Path(__file__).resolve().parent.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from src.app import create_app
from src.config import BackendConfig
from src.connectors import ChromaRetriever
from src.models import RagQueryRequest, SubqueryItem
from src.pipeline import BackendRagPipeline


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
        return [[0.1] * 1024 for _ in queries]


class _FakeChromaCollection:
    def __init__(self) -> None:
        self.calls: list[list[float]] = []
        self._lock = threading.Lock()

    def count(self) -> int:
        return 550113

    def get(self, where=None, include=None):
        return {
            "ids": ["docA_0", "docA_1", "docA_2"],
            "documents": ["chunk A0", "chunk A1", "chunk A2 neighbor"],
            "metadatas": [
                {"doc_id": "docA", "source_file": "f1.parquet", "chunk_index": 0},
                {"doc_id": "docA", "source_file": "f1.parquet", "chunk_index": 1},
                {"doc_id": "docA", "source_file": "f1.parquet", "chunk_index": 2},
            ],
        }

    def query(self, query_embeddings, n_results, include):
        with self._lock:
            self.calls.append(query_embeddings[0])
        return {
            "ids": [["docA_0", "docA_1", "docB_0"][:n_results]],
            "documents": [["chunk A0", "chunk A1", "chunk B0"][:n_results]],
            "distances": [[0.1, 0.2, 0.3][:n_results]],
            "metadatas": [
                [
                    {"doc_id": "docA", "source_file": "f1.parquet", "chunk_index": 0, "start_char": 0, "end_char": 8},
                    {"doc_id": "docA", "source_file": "f1.parquet", "chunk_index": 1, "start_char": 8, "end_char": 16},
                    {"doc_id": "docB", "source_file": "f2.parquet", "chunk_index": 0, "start_char": 0, "end_char": 8},
                ][:n_results]
            ],
        }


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
        chroma_mode="inprocess",
        rerank_top_n=2,
        merged_top_k=5,
        endpoint_api_key=api_key,
        phoenix_enabled=False,
    )
    fake_col = _FakeChromaCollection()
    pipeline = BackendRagPipeline(
        config=cfg,
        preprocessor=_StubPreprocessor(),
        embedder=_StubEmbedder(),
        retriever=ChromaRetriever(cfg, collection=fake_col),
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


def test_backend_fastapi_endpoints_and_auth() -> None:
    pipeline, cfg = _build_test_pipeline(api_key="secret-123")
    app = create_app(pipeline=pipeline, config=cfg)
    client = TestClient(app)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["chroma_records"] == 550113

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

    import src.tracing as backend_tracing
    import src.connectors as backend_connectors
    import src.pipeline as backend_pipeline

    monkeypatch.setattr(backend_tracing, "is_tracing_active", lambda: True)
    monkeypatch.setattr(backend_tracing, "get_phoenix_tracer", lambda _name="": oi_tracer)

    cfg = BackendConfig(
        chroma_mode="inprocess",
        rerank_top_n=2,
        merged_top_k=5,
        neighbor_window=1,
        phoenix_enabled=False,
    )
    fake_col = _FakeChromaCollection()
    pipeline = BackendRagPipeline(
        config=cfg,
        preprocessor=_StubPreprocessor(),
        embedder=_StubEmbedder(),
        retriever=ChromaRetriever(cfg, collection=fake_col),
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
    assert "backend.chroma_search" in names
    assert names.count("backend.chroma_search.subquery") == 2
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
    assert "perf.chroma_search_ms" in root.attributes
    assert "perf.rerank_ms" in root.attributes
    chroma_sub = next(s for s in spans if s.name == "backend.chroma_search.subquery")
    assert chroma_sub.attributes.get("retrieval.documents.0.document.id") == "docA_0"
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
