"""Unit tests for integrated_chroma_pipeline.py."""

from __future__ import annotations

import sys
import threading
from pathlib import Path
from types import SimpleNamespace

MODULE_DIR = Path(__file__).resolve().parent
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from integrated_chroma_pipeline import (
    ChromaCandidate,
    ChromaRetriever,
    IntegratedChromaRagPipeline,
    IntegratedConfig,
    QueryResultMerger,
    RerankedCandidate,
    SubqueryItem,
    SubqueryRetrievalResult,
)


class _StubPreprocessor:
    def preprocess(self, query: str, session_id: str = "default"):
        return SimpleNamespace(
            original_query=query,
            structured_query=f"structured: {query}",
            decomposed_queries=[
                SimpleNamespace(id="q1", query="first subquery"),
                SimpleNamespace(id="q2", query="second subquery"),
            ],
        )


class _StubEmbedder:
    def __init__(self) -> None:
        self.received: list[str] = []

    def embed_queries(self, queries: list[str]) -> list[list[float]]:
        self.received = list(queries)
        return [[0.1] * 1024 for _ in queries]


class _FakeChromaCollection:
    def __init__(self) -> None:
        self.calls: list[list[float]] = []
        self._lock = threading.Lock()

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
    def __init__(self, scores_by_query: dict[str, list[float]] | None = None, fail: bool = False) -> None:
        self.scores_by_query = scores_by_query or {}
        self.fail = fail
        self.queries_seen: list[str] = []
        self._lock = threading.Lock()

    def score(self, query: str, passages: list[str]) -> list[float]:
        with self._lock:
            self.queries_seen.append(query)
        if self.fail:
            raise RuntimeError("Reranker unavailable")
        return self.scores_by_query.get(query, [0.5] * len(passages))


def test_chroma_retriever_parallel_mapping() -> None:
    cfg = IntegratedConfig(chroma_mode="inprocess", max_workers=4)
    fake_col = _FakeChromaCollection()
    retriever = ChromaRetriever(cfg, collection=fake_col)

    subqueries = [
        SubqueryItem(id="q1", query="first"),
        SubqueryItem(id="q2", query="second"),
    ]
    embeddings = [[0.2] * 1024, [0.3] * 1024]
    out = retriever.search_parallel(subqueries, embeddings, top_k=3)

    assert set(out.keys()) == {"q1", "q2"}
    assert len(fake_col.calls) == 2
    assert out["q1"][0].id == "docA_0"
    assert out["q1"][0].doc_id == "docA"
    assert out["q1"][0].vector_score == 0.9


def test_query_result_merger_dedup_and_grouping() -> None:
    merger = QueryResultMerger(multi_hit_bonus=0.1)
    c_a0 = RerankedCandidate(
        id="docA_0",
        document="A0",
        distance=0.2,
        vector_score=0.8,
        doc_id="docA",
        source_file="f1.parquet",
        chunk_index=0,
        query_id="q1",
        rerank_score=0.7,
    )
    c_a1 = RerankedCandidate(
        id="docA_1",
        document="A1",
        distance=0.15,
        vector_score=0.85,
        doc_id="docA",
        source_file="f1.parquet",
        chunk_index=1,
        query_id="q2",
        rerank_score=0.6,
    )
    c_a0_dup = RerankedCandidate(
        id="docA_0",
        document="A0",
        distance=0.2,
        vector_score=0.8,
        doc_id="docA",
        source_file="f1.parquet",
        chunk_index=0,
        query_id="q2",
        rerank_score=0.75,
    )
    c_b0 = RerankedCandidate(
        id="docB_0",
        document="B0",
        distance=0.1,
        vector_score=0.9,
        doc_id="docB",
        source_file="f2.parquet",
        chunk_index=0,
        query_id="q1",
        rerank_score=0.82,
    )

    merged = merger.merge(
        [
            SubqueryRetrievalResult(query_id="q1", query_text="first", raw_hits_count=2, reranked=[c_a0, c_b0]),
            SubqueryRetrievalResult(query_id="q2", query_text="second", raw_hits_count=2, reranked=[c_a0_dup, c_a1]),
        ],
        top_k=10,
    )

    # 3 unique chunks: docA_0 (hit_count=2 -> 0.75+0.1=0.85), docA_1 (0.6), docB_0 (0.82)
    assert len(merged) == 3
    by_id = {m.id: m for m in merged}
    assert by_id["docA_0"].hit_count == 2
    assert by_id["docA_0"].matched_query_ids == ["q1", "q2"]
    assert by_id["docA_0"].merge_score == 0.85
    # docA group has max score 0.85 > docB (0.82), and docA_0 precedes docA_1 by chunk_index
    assert [m.id for m in merged] == ["docA_0", "docA_1", "docB_0"]


def test_end_to_end_pipeline_with_reranker_fallback() -> None:
    cfg = IntegratedConfig(chroma_mode="inprocess", rerank_top_n=2, merged_top_k=5)
    fake_col = _FakeChromaCollection()
    retriever = ChromaRetriever(cfg, collection=fake_col)
    embedder = _StubEmbedder()
    failing_reranker = _StubReranker(fail=True)
    working_reranker = _StubReranker(
        scores_by_query={
            "first subquery": [0.9, 0.4, 0.2],
            "second subquery": [0.3, 0.8, 0.95],
        }
    )

    pipeline = IntegratedChromaRagPipeline(
        config=cfg,
        preprocessor=_StubPreprocessor(),
        embedder=embedder,
        retriever=retriever,
        rerankers=[failing_reranker, working_reranker],
    )
    resp = pipeline.run("test query", generate_answer=False)

    assert embedder.received == ["first subquery", "second subquery"]
    assert len(resp.subquery_results) == 2
    assert len(resp.merged_chunks) == 3
    assert resp.answer == ""
    assert "total_ms" in resp.timings_ms
    assert set(working_reranker.queries_seen) == {"first subquery", "second subquery"}
