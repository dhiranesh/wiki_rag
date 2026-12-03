"""Non-invasive backup integration pipeline connecting:
1. Query_preprocessing (query understanding, resolution & decomposition)
2. bge-m3-embedding (1024-d dense embeddings for query & sub-queries)
3. G:\\embedding\\chroma_db\\chroma_db (ChromaDB fineweb_collection HNSW search)
4. reranking_and_query_merging (parallel per-subquery reranking, merging & optional LLM synthesis)

Designed to run standalone without modifying any existing module directories.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Literal, Protocol

import requests
from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

MODULE_DIR = Path(__file__).resolve().parent
WORKSPACE_ROOT = MODULE_DIR.parent
YUKTA_ROOT = WORKSPACE_ROOT / "yukta"
QP_ENV_FILE = WORKSPACE_ROOT / "Query_preprocessing" / ".env"
LOCAL_ENV_FILE = MODULE_DIR / ".env"

for _p in (WORKSPACE_ROOT, YUKTA_ROOT):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


class IntegratedConfig(BaseSettings):
    """Unified settings loaded from reranking_and_query_merging/.env and Query_preprocessing/.env."""

    model_config = SettingsConfigDict(
        env_file=(QP_ENV_FILE, LOCAL_ENV_FILE),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ChromaDB (G:\embedding\chroma_db\chroma_db)
    chroma_mode: Literal["inprocess", "http"] = "inprocess"
    chroma_db_path: Path = Path(r"G:\embedding\chroma_db\chroma_db")
    chroma_collection: str = "fineweb_collection"
    chroma_http_url: str = "http://127.0.0.1:8001/api/db/query"
    chroma_top_k: int = Field(default=50, ge=1, le=200)

    # Embedding (bge-m3-embedding)
    embed_mode: Literal["inprocess", "http"] = "inprocess"
    embed_http_url: str = "http://127.0.0.1:8003/embed"
    embed_http_api_key: str = Field(default="", repr=False)
    embed_timeout: int = 30

    # Reranker (NVIDIA NIM nemotron-3.5-rerank-8b + optional local bge-reranker fallback)
    rerank_backend: Literal["auto", "nim", "bge_endpoint", "none"] = "auto"
    nim_rerank_url: str = (
        "https://ai.api.nvidia.com/v1/retrieval/nvidia/nemotron-3.5-rerank-8b/reranking"
    )
    nim_rerank_model: str = "nvidia/nemotron-3.5-rerank-8b"
    nim_rerank_api_key: str = Field(default="", repr=False)
    nim_api_key: str = Field(default="", repr=False)
    nvidia_api_key: str = Field(default="", repr=False)
    bge_rerank_url: str = "http://127.0.0.1:8002/rerank"
    bge_rerank_model: str = "BAAI/bge-reranker-v2-m3"
    bge_rerank_api_key: str = Field(default="", repr=False)
    rerank_timeout: int = 30
    rerank_top_n: int = Field(default=8, ge=1, le=50)
    rerank_max_passage_chars: int = 1800

    # Parallelism & Merging
    max_workers: int = Field(default=6, ge=1, le=32)
    multi_hit_bonus: float = 0.05
    merged_top_k: int = Field(default=15, ge=1, le=100)

    # Optional Grounded LLM Synthesis (Yukta / NIM)
    nim_base_url: str = "https://integrate.api.nvidia.com"
    nim_endpoint: str = "/v1/chat/completions"
    nim_model: str = "z-ai/glm-5.3-flash"
    nim_temperature: float = 0.2
    nim_max_tokens: int = 1024
    nim_timeout: int = 60

    @property
    def effective_nim_rerank_key(self) -> str:
        return (
            self.nim_rerank_api_key
            or self.nvidia_api_key
            or self.nim_api_key
            or os.getenv("NVIDIA_API_KEY", "")
        ).strip()


# ---------------------------------------------------------------------------
# Data Contracts
# ---------------------------------------------------------------------------


class SubqueryItem(BaseModel):
    model_config = ConfigDict(extra="ignore")
    id: str = Field(min_length=1)
    query: str = Field(min_length=1)


class ChromaCandidate(BaseModel):
    """Single vector hit retrieved from ChromaDB fineweb_collection."""

    id: str
    document: str
    distance: float
    vector_score: float
    metadata: dict[str, Any] = Field(default_factory=dict)
    doc_id: str = ""
    source_file: str = ""
    chunk_index: int = 0
    start_char: int = 0
    end_char: int = 0

    @classmethod
    def from_chroma(
        cls,
        record_id: str,
        document: str | None,
        distance: float,
        metadata: dict[str, Any] | None,
    ) -> "ChromaCandidate":
        meta = metadata or {}
        dist = float(distance)
        return cls(
            id=record_id,
            document=document or "",
            distance=dist,
            vector_score=round(1.0 - dist, 6),
            metadata=meta,
            doc_id=str(meta.get("doc_id") or ""),
            source_file=str(meta.get("source_file") or ""),
            chunk_index=int(meta.get("chunk_index") or 0),
            start_char=int(meta.get("start_char") or 0),
            end_char=int(meta.get("end_char") or 0),
        )


class RerankedCandidate(ChromaCandidate):
    query_id: str
    rerank_score: float


class MergedChunk(BaseModel):
    """Deduplicated chunk merged across multiple decomposed sub-queries."""

    id: str
    document: str
    doc_id: str
    source_file: str
    chunk_index: int
    start_char: int
    end_char: int
    best_rerank_score: float
    merge_score: float
    vector_score: float
    matched_query_ids: list[str]
    hit_count: int


class SubqueryRetrievalResult(BaseModel):
    query_id: str
    query_text: str
    raw_hits_count: int
    reranked: list[RerankedCandidate]


class IntegratedRagResponse(BaseModel):
    original_query: str
    structured_query: str
    decomposed_queries: list[SubqueryItem]
    subquery_results: list[SubqueryRetrievalResult]
    merged_chunks: list[MergedChunk]
    answer: str = ""
    timings_ms: dict[str, float] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Stage 1: Query Preprocessing Adapter
# ---------------------------------------------------------------------------


class QueryPreprocessorProtocol(Protocol):
    def preprocess(self, query: str, session_id: str = "default") -> Any: ...


def build_default_preprocessor() -> QueryPreprocessorProtocol:
    from Query_preprocessing.src.pipeline import QueryPreprocessor

    return QueryPreprocessor()


# ---------------------------------------------------------------------------
# Stage 2: Parallel / Batched BGE-M3 Embedding Adapter
# ---------------------------------------------------------------------------


class EmbedderProtocol(Protocol):
    def embed_queries(self, queries: list[str]) -> list[list[float]]: ...


class BgeM3EmbedderAdapter:
    """Connects to bge-m3-embedding in-process (GPU batched) or via parallel HTTP /embed."""

    def __init__(self, config: IntegratedConfig, engine: Any | None = None) -> None:
        self.config = config
        self._engine = engine
        self._lock = threading.Lock()
        self._session = requests.Session()

    def _get_inprocess_engine(self) -> Any:
        if self._engine is None:
            with self._lock:
                if self._engine is None:
                    # Import from bge-m3-embedding directory (hyphenated name requires sys.path)
                    bge_root = WORKSPACE_ROOT / "bge-m3-embedding"
                    if str(bge_root) not in sys.path:
                        sys.path.insert(0, str(bge_root))
                    from src.model import BgeM3GgufEngine  # type: ignore

                    eng = BgeM3GgufEngine()
                    eng.load()
                    self._engine = eng
        return self._engine

    def _embed_single_http(self, text: str) -> list[float]:
        headers = {"Content-Type": "application/json"}
        if self.config.embed_http_api_key.strip():
            headers["X-API-Key"] = self.config.embed_http_api_key.strip()
        resp = self._session.post(
            self.config.embed_http_url,
            headers=headers,
            json={"texts": [text], "normalize": True},
            timeout=self.config.embed_timeout,
        )
        resp.raise_for_status()
        return resp.json()["embeddings"][0]

    def embed_queries(self, queries: list[str]) -> list[list[float]]:
        if not queries:
            return []

        if self.config.embed_mode == "http":
            if len(queries) == 1:
                return [self._embed_single_http(queries[0])]
            workers = min(self.config.max_workers, len(queries))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                return list(pool.map(self._embed_single_http, queries))

        # In-process CUDA FP16 engine: batch encoding all sub-queries together on GPU
        # avoids CUDA stream contention while producing identical normalized 1024-d vectors.
        engine = self._get_inprocess_engine()
        with self._lock:
            return engine.encode(queries, normalize=True)


# ---------------------------------------------------------------------------
# Stage 3: Parallel ChromaDB Retriever
# ---------------------------------------------------------------------------


class ChromaRetrieverProtocol(Protocol):
    def search_parallel(
        self,
        subqueries: list[SubqueryItem],
        embeddings: list[list[float]],
        top_k: int,
    ) -> dict[str, list[ChromaCandidate]]: ...


class ChromaRetriever:
    """Queries G:\\embedding\\chroma_db\\chroma_db (fineweb_collection) in parallel."""

    def __init__(self, config: IntegratedConfig, collection: Any | None = None) -> None:
        self.config = config
        self._collection = collection
        self._client: Any = None
        self._lock = threading.Lock()
        self._session = requests.Session()

    def _get_collection(self) -> Any:
        if self._collection is None:
            with self._lock:
                if self._collection is None:
                    import chromadb

                    db_path = Path(self.config.chroma_db_path)
                    if not db_path.exists():
                        raise FileNotFoundError(f"ChromaDB directory not found: {db_path}")
                    self._client = chromadb.PersistentClient(path=str(db_path))
                    self._collection = self._client.get_collection(self.config.chroma_collection)
        return self._collection

    def _search_one_inprocess(
        self, query_id: str, embedding: list[float], top_k: int
    ) -> tuple[str, list[ChromaCandidate]]:
        col = self._get_collection()
        raw = col.query(
            query_embeddings=[embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
        ids = (raw.get("ids") or [[]])[0]
        docs = (raw.get("documents") or [[]])[0]
        metas = (raw.get("metadatas") or [[]])[0]
        dists = (raw.get("distances") or [[]])[0]

        hits = [
            ChromaCandidate.from_chroma(
                record_id=ids[i],
                document=docs[i] if i < len(docs) else "",
                distance=dists[i] if i < len(dists) else 1.0,
                metadata=metas[i] if i < len(metas) else {},
            )
            for i in range(len(ids))
        ]
        return query_id, hits

    def _search_one_http(
        self, query_id: str, embedding: list[float], top_k: int
    ) -> tuple[str, list[ChromaCandidate]]:
        resp = self._session.post(
            self.config.chroma_http_url,
            json={"embedding": embedding, "top_k": top_k, "include_embeddings": False},
            timeout=30,
        )
        resp.raise_for_status()
        results = resp.json().get("results") or []
        hits = [
            ChromaCandidate.from_chroma(
                record_id=item["id"],
                document=item.get("document"),
                distance=item.get("distance", 1.0),
                metadata=item.get("metadata"),
            )
            for item in results
        ]
        return query_id, hits

    def search_parallel(
        self,
        subqueries: list[SubqueryItem],
        embeddings: list[list[float]],
        top_k: int,
    ) -> dict[str, list[ChromaCandidate]]:
        if len(subqueries) != len(embeddings):
            raise ValueError("subqueries and embeddings must have identical length.")
        if not subqueries:
            return {}

        fn = (
            self._search_one_http
            if self.config.chroma_mode == "http"
            else self._search_one_inprocess
        )
        if len(subqueries) == 1:
            qid, hits = fn(subqueries[0].id, embeddings[0], top_k)
            return {qid: hits}

        workers = min(self.config.max_workers, len(subqueries))
        results: dict[str, list[ChromaCandidate]] = {}
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [
                pool.submit(fn, subq.id, emb, top_k)
                for subq, emb in zip(subqueries, embeddings)
            ]
            for fut in futures:
                qid, hits = fut.result()
                results[qid] = hits
        return results


# ---------------------------------------------------------------------------
# Stage 4: Parallel Cross-Encoder Reranking (nemotron-3.5-rerank-8b + fallback)
# ---------------------------------------------------------------------------


class RerankerProtocol(Protocol):
    def score(self, query: str, passages: list[str]) -> list[float]: ...


class HttpNimReranker:
    """Client for NVIDIA NIM nemotron-3.5-rerank-8b or compatible /rerank endpoints."""

    def __init__(
        self,
        endpoint_url: str,
        model_name: str,
        api_key: str = "",
        timeout: int = 30,
    ) -> None:
        self.endpoint_url = endpoint_url
        self.model_name = model_name
        self.api_key = api_key.strip()
        self.timeout = timeout
        self._session = requests.Session()

    def score(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        headers = {
            "Accept": "application/json",
            "Content-Type": "application/json",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload = {
            "model": self.model_name,
            "query": {"text": query},
            "passages": [{"text": p} for p in passages],
        }
        resp = self._session.post(
            self.endpoint_url,
            headers=headers,
            json=payload,
            timeout=self.timeout,
        )
        resp.raise_for_status()
        body = resp.json()

        scores = [float("-inf")] * len(passages)
        for item in body.get("rankings") or []:
            idx = int(item["index"])
            val = item.get("logit", item.get("score", 0.0))
            if 0 <= idx < len(scores):
                scores[idx] = float(val)
        return scores


class VectorScorePassthroughReranker:
    """Fallback scorer when no external reranker is configured or reachable."""

    def score(self, query: str, passages: list[str]) -> list[float]:
        # Caller handles passthrough to vector_score when None/empty is returned
        return []


def build_reranker_chain(config: IntegratedConfig) -> list[RerankerProtocol]:
    """Resolve ordered rerankers according to config.rerank_backend."""
    chain: list[RerankerProtocol] = []
    mode = config.rerank_backend
    nim_key = config.effective_nim_rerank_key

    if mode in ("nim", "auto") and nim_key:
        chain.append(
            HttpNimReranker(
                endpoint_url=config.nim_rerank_url,
                model_name=config.nim_rerank_model,
                api_key=nim_key,
                timeout=config.rerank_timeout,
            )
        )
    if mode in ("bge_endpoint", "auto") and config.bge_rerank_url.strip():
        chain.append(
            HttpNimReranker(
                endpoint_url=config.bge_rerank_url.strip(),
                model_name=config.bge_rerank_model,
                api_key=config.bge_rerank_api_key,
                timeout=config.rerank_timeout,
            )
        )
    return chain


# ---------------------------------------------------------------------------
# Stage 5: Query Merging & Deduplication
# ---------------------------------------------------------------------------


class QueryResultMerger:
    """Deduplicates reranked candidates across sub-queries and aggregates relevance."""

    def __init__(self, multi_hit_bonus: float = 0.05) -> None:
        self.multi_hit_bonus = multi_hit_bonus

    def merge(
        self,
        subquery_results: list[SubqueryRetrievalResult],
        top_k: int = 15,
    ) -> list[MergedChunk]:
        by_id: dict[str, dict[str, Any]] = {}

        for sub_res in subquery_results:
            for item in sub_res.reranked:
                existing = by_id.get(item.id)
                if existing is None:
                    by_id[item.id] = {
                        "candidate": item,
                        "best_rerank_score": item.rerank_score,
                        "vector_score": item.vector_score,
                        "matched_query_ids": [sub_res.query_id],
                    }
                else:
                    if sub_res.query_id not in existing["matched_query_ids"]:
                        existing["matched_query_ids"].append(sub_res.query_id)
                    if item.rerank_score > existing["best_rerank_score"]:
                        existing["best_rerank_score"] = item.rerank_score
                    if item.vector_score > existing["vector_score"]:
                        existing["vector_score"] = item.vector_score

        merged: list[MergedChunk] = []
        for entry in by_id.values():
            cand: RerankedCandidate = entry["candidate"]
            hit_count = len(entry["matched_query_ids"])
            best_score = float(entry["best_rerank_score"])
            merge_score = best_score + self.multi_hit_bonus * (hit_count - 1)
            merged.append(
                MergedChunk(
                    id=cand.id,
                    document=cand.document,
                    doc_id=cand.doc_id,
                    source_file=cand.source_file,
                    chunk_index=cand.chunk_index,
                    start_char=cand.start_char,
                    end_char=cand.end_char,
                    best_rerank_score=round(best_score, 6),
                    merge_score=round(merge_score, 6),
                    vector_score=cand.vector_score,
                    matched_query_ids=entry["matched_query_ids"],
                    hit_count=hit_count,
                )
            )

        merged.sort(key=lambda m: (m.merge_score, m.vector_score), reverse=True)
        selected = merged[:top_k]

        # Group contiguous chunks from the same doc_id in reading order while keeping
        # higher-scoring doc_id groups first.
        doc_rank: dict[str, float] = {}
        for chunk in selected:
            key = chunk.doc_id or chunk.id
            doc_rank[key] = max(doc_rank.get(key, float("-inf")), chunk.merge_score)

        selected.sort(
            key=lambda c: (-doc_rank[c.doc_id or c.id], c.chunk_index, -c.merge_score)
        )
        return selected


# ---------------------------------------------------------------------------
# End-to-End Orchestrator
# ---------------------------------------------------------------------------


class IntegratedChromaRagPipeline:
    """Parallel end-to-end orchestrator connecting all 4 RAG modules."""

    def __init__(
        self,
        config: IntegratedConfig | None = None,
        preprocessor: QueryPreprocessorProtocol | None = None,
        embedder: EmbedderProtocol | None = None,
        retriever: ChromaRetrieverProtocol | None = None,
        rerankers: list[RerankerProtocol] | None = None,
    ) -> None:
        self.config = config or IntegratedConfig()
        self._preprocessor = preprocessor
        self._embedder = embedder or BgeM3EmbedderAdapter(self.config)
        self._retriever = retriever or ChromaRetriever(self.config)
        self._rerankers = (
            rerankers if rerankers is not None else build_reranker_chain(self.config)
        )
        self._merger = QueryResultMerger(multi_hit_bonus=self.config.multi_hit_bonus)

    @property
    def preprocessor(self) -> QueryPreprocessorProtocol:
        if self._preprocessor is None:
            self._preprocessor = build_default_preprocessor()
        return self._preprocessor

    def _rerank_subquery(
        self,
        subq: SubqueryItem,
        candidates: list[ChromaCandidate],
        top_n: int,
    ) -> SubqueryRetrievalResult:
        if not candidates:
            return SubqueryRetrievalResult(
                query_id=subq.id,
                query_text=subq.query,
                raw_hits_count=0,
                reranked=[],
            )

        max_chars = self.config.rerank_max_passage_chars
        passages = [c.document[:max_chars].strip() for c in candidates]
        scores: list[float] | None = None

        for reranker in self._rerankers:
            try:
                candidate_scores = reranker.score(subq.query, passages)
                if candidate_scores and len(candidate_scores) == len(candidates):
                    scores = candidate_scores
                    break
            except Exception as exc:
                logger.warning(
                    "Reranker %s failed for subquery %s: %s",
                    type(reranker).__name__,
                    subq.id,
                    exc,
                )

        if scores is None:
            scores = [c.vector_score for c in candidates]

        reranked = [
            RerankedCandidate(
                **cand.model_dump(),
                query_id=subq.id,
                rerank_score=round(float(sc), 6),
            )
            for cand, sc in zip(candidates, scores)
        ]
        reranked.sort(key=lambda r: (r.rerank_score, r.vector_score), reverse=True)
        return SubqueryRetrievalResult(
            query_id=subq.id,
            query_text=subq.query,
            raw_hits_count=len(candidates),
            reranked=reranked[:top_n],
        )

    def _synthesize_answer(self, original_query: str, chunks: list[MergedChunk]) -> str:
        api_key = self.config.effective_nim_rerank_key or self.config.nim_api_key.strip()
        if not api_key or not chunks:
            return ""

        from yukta.core.Clients import RemoteEndpointClient

        context_lines = []
        for idx, ch in enumerate(chunks, start=1):
            context_lines.append(
                f"[{idx}] (source={ch.source_file}, doc_id={ch.doc_id}, chunk={ch.chunk_index})\n"
                f"{ch.document}"
            )
        context_block = "\n\n".join(context_lines)
        prompt = (
            "Answer the user question using ONLY the provided context passages. "
            "Cite sources inline as [1], [2], etc. If the context does not contain "
            "enough information, say so clearly.\n\n"
            f"Question: {original_query}\n\n"
            f"Context:\n{context_block}"
        )

        client = RemoteEndpointClient(
            model_name=self.config.nim_model,
            base_url=self.config.nim_base_url,
            api_key=api_key,
            endpoint=self.config.nim_endpoint,
            temperature=self.config.nim_temperature,
            max_tokens=self.config.nim_max_tokens,
            stream=False,
            timeout=self.config.nim_timeout,
        )
        response = client.invoke(prompt)
        return str(getattr(response, "content", response)).strip()

    def run(
        self,
        query: str,
        session_id: str = "default",
        top_k: int | None = None,
        rerank_top_n: int | None = None,
        merged_top_k: int | None = None,
        generate_answer: bool = False,
    ) -> IntegratedRagResponse:
        t0 = time.perf_counter()

        # Stage 1: Query Preprocessing
        t_qp = time.perf_counter()
        preprocessed = self.preprocessor.preprocess(query=query, session_id=session_id)
        qp_ms = (time.perf_counter() - t_qp) * 1000.0

        decomposed = [
            SubqueryItem(id=d.id, query=d.query)
            for d in getattr(preprocessed, "decomposed_queries", [])
            if getattr(d, "query", "").strip()
        ]
        if not decomposed:
            decomposed = [SubqueryItem(id="q1", query=preprocessed.structured_query)]

        # Stage 2: Parallel / Batched Embedding
        t_emb = time.perf_counter()
        query_texts = [subq.query for subq in decomposed]
        embeddings = self._embedder.embed_queries(query_texts)
        emb_ms = (time.perf_counter() - t_emb) * 1000.0

        # Stage 3: Parallel ChromaDB Vector Search
        t_db = time.perf_counter()
        effective_top_k = top_k or self.config.chroma_top_k
        candidates_by_qid = self._retriever.search_parallel(
            subqueries=decomposed,
            embeddings=embeddings,
            top_k=effective_top_k,
        )
        db_ms = (time.perf_counter() - t_db) * 1000.0

        # Stage 4: Parallel Per-Subquery Reranking
        t_rr = time.perf_counter()
        effective_top_n = rerank_top_n or self.config.rerank_top_n
        if len(decomposed) == 1:
            subquery_results = [
                self._rerank_subquery(
                    decomposed[0],
                    candidates_by_qid.get(decomposed[0].id, []),
                    effective_top_n,
                )
            ]
        else:
            workers = min(self.config.max_workers, len(decomposed))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [
                    pool.submit(
                        self._rerank_subquery,
                        subq,
                        candidates_by_qid.get(subq.id, []),
                        effective_top_n,
                    )
                    for subq in decomposed
                ]
                subquery_results = [fut.result() for fut in futures]
        rr_ms = (time.perf_counter() - t_rr) * 1000.0

        # Stage 5: Query Merging & Deduplication
        t_merge = time.perf_counter()
        merged_chunks = self._merger.merge(
            subquery_results=subquery_results,
            top_k=merged_top_k or self.config.merged_top_k,
        )
        merge_ms = (time.perf_counter() - t_merge) * 1000.0

        # Stage 6: Optional Grounded Synthesis
        answer = ""
        llm_ms = 0.0
        if generate_answer:
            t_llm = time.perf_counter()
            answer = self._synthesize_answer(preprocessed.original_query, merged_chunks)
            llm_ms = (time.perf_counter() - t_llm) * 1000.0

        total_ms = (time.perf_counter() - t0) * 1000.0
        return IntegratedRagResponse(
            original_query=preprocessed.original_query,
            structured_query=preprocessed.structured_query,
            decomposed_queries=decomposed,
            subquery_results=subquery_results,
            merged_chunks=merged_chunks,
            answer=answer,
            timings_ms={
                "query_preprocessing_ms": round(qp_ms, 2),
                "embedding_ms": round(emb_ms, 2),
                "chroma_search_ms": round(db_ms, 2),
                "rerank_ms": round(rr_ms, 2),
                "merge_ms": round(merge_ms, 2),
                "llm_synthesis_ms": round(llm_ms, 2),
                "total_ms": round(total_ms, 2),
            },
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Integrated parallel RAG pipeline over G:\\embedding\\chroma_db\\chroma_db."
    )
    parser.add_argument("--query", required=True, help="User query to process.")
    parser.add_argument("--session-id", default="default", help="Session ID for Query_preprocessing.")
    parser.add_argument("--top-k", type=int, default=50, help="ChromaDB top-K per sub-query.")
    parser.add_argument("--rerank-top-n", type=int, default=8, help="Reranked top-N per sub-query.")
    parser.add_argument("--merged-top-k", type=int, default=15, help="Final merged chunks count.")
    parser.add_argument(
        "--generate",
        action="store_true",
        help="Also generate a grounded answer via Yukta/NIM.",
    )
    args = parser.parse_args()

    pipeline = IntegratedChromaRagPipeline()
    result = pipeline.run(
        query=args.query,
        session_id=args.session_id,
        top_k=args.top_k,
        rerank_top_n=args.rerank_top_n,
        merged_top_k=args.merged_top_k,
        generate_answer=args.generate,
    )
    print(json.dumps(result.model_dump(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
