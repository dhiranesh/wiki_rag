"""Connectors for query preprocessing, Qwen and PostgreSQL, and Cross-Encoder rerankers."""

from __future__ import annotations

import sys
import threading
import math
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Protocol

import requests
from opentelemetry import context as otel_context

from backend.config import BackendConfig, WORKSPACE_ROOT
from backend.models import RetrievalCandidate, SubqueryItem
from backend.tracing import safe_json_preview, set_retrieval_documents_attributes, start_oi_span

YUKTA_ROOT = WORKSPACE_ROOT / "packages" / "yukta"
for _p in (WORKSPACE_ROOT, YUKTA_ROOT):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


class QueryPreprocessorProtocol(Protocol):
    state_manager: Any

    def preprocess(self, query: str, session_id: str = "default") -> Any: ...


class EmbedderProtocol(Protocol):
    def embed_queries(self, queries: list[str]) -> list[list[float]]: ...


class HybridRetrieverProtocol(Protocol):
    def search_parallel(
        self,
        subqueries: list[SubqueryItem],
        embeddings: list[list[float]],
        top_k: int,
    ) -> dict[str, list[RetrievalCandidate]]: ...


class RerankerProtocol(Protocol):
    def score(self, query: str, passages: list[str]) -> list[float]: ...


def build_default_preprocessor(
    disable_thinking: bool = True,
    openrouter_api_key: str = "",
    openrouter_base_url: str = "https://openrouter.ai/api/v1",
    openrouter_model: str = "~recursive/flint-latest:free",
    nim_timeout: int = 30,
    phoenix_enabled: bool = False,
    config: BackendConfig | None = None,
) -> QueryPreprocessorProtocol:
    """Instantiate QueryPreprocessor with NIM primary and optional OpenRouter fallback."""
    from services.query_preprocessing.src.config import QueryPreprocessorSettings
    from services.query_preprocessing.src.pipeline import QueryPreprocessor
    from services.query_preprocessing.src.state import LastAnswerStateManager
    from services.query_preprocessing.src.yukta_client import YuktaQueryAgent
    from yukta.core.Clients import RemoteEndpointClient

    settings = {"nim_stream": False, "phoenix_enabled": phoenix_enabled}
    if config is not None:
        settings.update(config.model_dump(include={
            "local_llm_base_url", "local_llm_model", "local_llm_api_key", "local_llm_timeout",
        }))
    qp_settings = QueryPreprocessorSettings(**settings)
    if qp_settings.local_llm_enabled:
        return QueryPreprocessor(settings=qp_settings, state_manager=LastAnswerStateManager())
    extra: dict[str, Any] = {}
    if disable_thinking:
        extra["chat_template_kwargs"] = {"enable_thinking": False}

    primary_timeout = min(qp_settings.nim_timeout, nim_timeout) if openrouter_api_key.strip() else qp_settings.nim_timeout
    primary_client = RemoteEndpointClient(
        model_name=qp_settings.nim_model,
        base_url=qp_settings.nim_base_url,
        api_key=qp_settings.nim_api_key,
        endpoint=qp_settings.nim_endpoint,
        temperature=qp_settings.nim_temperature,
        top_p=qp_settings.nim_top_p,
        max_tokens=qp_settings.nim_max_tokens,
        stream=False,
        timeout=primary_timeout,
        **extra,
    )
    primary_qp = QueryPreprocessor(
        settings=qp_settings,
        state_manager=LastAnswerStateManager(),
        yukta_agent=YuktaQueryAgent(settings=qp_settings, llm_client=primary_client),
    )

    if not openrouter_api_key.strip():
        return primary_qp

    fallback_client = RemoteEndpointClient(
        model_name=openrouter_model.strip(),
        base_url=openrouter_base_url.rstrip("/"),
        api_key=openrouter_api_key.strip(),
        endpoint="/chat/completions",
        temperature=qp_settings.nim_temperature,
        max_tokens=2048,
        stream=False,
        timeout=60,
    )
    fallback_qp = QueryPreprocessor(
        settings=qp_settings,
        state_manager=primary_qp.state_manager,
        yukta_agent=YuktaQueryAgent(settings=qp_settings, llm_client=fallback_client),
    )

    class _FallbackPreprocessor:
        def __init__(self, primary: QueryPreprocessor, fallback: QueryPreprocessor) -> None:
            self._primary = primary
            self._fallback = fallback
            self.state_manager = primary.state_manager
            self.last_provider_used = "nim"

        def preprocess(self, query: str, session_id: str = "default") -> Any:
            try:
                self.last_provider_used = "nim"
                return self._primary.preprocess(query=query, session_id=session_id)
            except Exception:
                self.last_provider_used = "openrouter"
                return self._fallback.preprocess(query=query, session_id=session_id)

    return _FallbackPreprocessor(primary_qp, fallback_qp)



class QwenEmbedderAdapter:
    """Lazy, serialized access to the same local model used during ingestion."""

    def __init__(self, config: BackendConfig, engine: Any = None):
        self.config = config
        self._engine = engine
        self._lock = threading.RLock()

    @property
    def is_loaded(self) -> bool:
        return self._engine is not None

    def preload(self) -> None:
        with self._lock:
            if self._engine is None:
                from services.embeddings.qwen3_vl.model import QwenTextEmbedder
                self._engine = QwenTextEmbedder(self.config.embedding_model_path, self.config.embedding_device)

    def embed_queries(self, queries: list[str]) -> list[list[float]]:
        with self._lock:
            if not queries:
                return []
            self.preload()
            return [self._engine.embed(q) for q in queries]

    def embed_image(self, image) -> list[float]:
        with self._lock:
            self.preload()
            return self._engine.embed_image(image)


class PgvectorRetriever:
    """Query the existing indexed corpus; each concurrent query gets its own connection."""

    def __init__(self, config: BackendConfig):
        self.config = config

    def _connect(self):
        import psycopg
        from psycopg.rows import dict_row
        cfg = self.config
        return psycopg.connect(host=cfg.db_host, port=cfg.db_port, dbname=cfg.db_name,
                               user=cfg.db_user, password=os.getenv("PGPASSWORD") or cfg.db_password or None,
                               connect_timeout=5, row_factory=dict_row)

    def counts(self) -> dict[str, int]:
        with self._connect() as conn:
            result = conn.execute("""
                SELECT (SELECT count(*) FROM rag_embeddings e JOIN rag_chunks c USING(doc_id,chunk_id,source_hash)
                        WHERE e.model_key=%s) AS dense,
                       (SELECT count(*) FROM rag_sparse_segments s JOIN rag_chunks c USING(doc_id,chunk_id,source_hash)
                        WHERE s.model_key=%s) AS sparse
            """, (self.config.embedding_profile, self.config.embedding_profile)).fetchone()
        return dict(result)

    def count(self) -> int:
        return self.counts()["dense"]

    def search(self, query: str, vector: list[float], top_k: int) -> list[RetrievalCandidate]:
        if len(vector) != 2048 or not all(math.isfinite(v) for v in vector):
            raise ValueError("Expected finite 2048-dimensional Qwen embedding")
        literal = "[" + ",".join(format(v, ".9g") for v in vector) + "]"
        with self._connect() as conn:
            rows = conn.execute("""
                SELECT r.*, d.doc_name, d.source_file, c.chunk_type, c.parent_id,
                       c.payload->'page_number' AS page_numbers,
                       c.payload->>'section_title' AS section_title,
                       c.payload->'Image id' AS source_image_ids
                FROM rag_hybrid_search(%s,%s::vector,%s,%s) r
                JOIN rag_documents d USING(doc_id)
                JOIN rag_chunks c USING(doc_id,chunk_id)
                ORDER BY r.score DESC,r.doc_id,r.chunk_id,r.segment_index
            """, (query, literal, self.config.embedding_profile, top_k)).fetchall()
        result = []
        for row in rows:
            meta = {k: row[k] for k in ("doc_id", "chunk_id", "segment_index", "doc_name",
                    "source_file", "chunk_type", "parent_id", "page_numbers", "section_title")}
            if row.get("source_image_ids"):
                meta["source_image_ids"] = row["source_image_ids"]
            try:
                idx = int(row["chunk_id"])
            except ValueError:
                idx = row["segment_index"]
            result.append(RetrievalCandidate(
                id=json.dumps([row["doc_id"], row["chunk_id"], row["segment_index"]], separators=(",", ":")),
                document=row["segment_text"], doc_id=row["doc_id"], source_file=row["source_file"],
                chunk_index=idx, distance=row["dense_distance"],
                vector_score=1 - row["dense_distance"] if row["dense_distance"] is not None else 0.0,
                hybrid_score=row["score"], bm25_score=row["bm25_score"], metadata=meta))
        return result

    def search_parallel(self, subqueries, embeddings, top_k):
        if len(subqueries) != len(embeddings):
            raise ValueError("One embedding is required for each subquery")
        if not subqueries:
            return {}
        parent = otel_context.get_current()
        def one(subq, vector):
            token = otel_context.attach(parent)
            try:
                with start_oi_span("backend.hybrid_search.subquery", "RETRIEVER",
                                   attributes={"rag.query_id": subq.id, "input.value": subq.query}) as span:
                    hits = self.search(subq.query, vector, top_k)
                    if span is not None:
                        set_retrieval_documents_attributes(span, [{"id": h.id, "content": h.document,
                            "score": h.hybrid_score, "metadata": h.metadata} for h in hits])
                    return subq.id, hits
            finally:
                otel_context.detach(token)
        with ThreadPoolExecutor(max_workers=min(self.config.max_workers, len(subqueries))) as pool:
            futures = [pool.submit(one, s, v) for s, v in zip(subqueries, embeddings)]
            return dict(f.result() for f in futures)

    def adjacent_segments(self, doc_id, chunk_id, segment_index, window):
        with self._connect() as conn:
            return conn.execute("""
                SELECT s.segment_index,s.segment_text FROM rag_sparse_segments s
                JOIN rag_chunks c USING(doc_id,chunk_id,source_hash)
                WHERE s.doc_id=%s AND s.chunk_id=%s AND s.model_key=%s
                  AND s.segment_index BETWEEN %s AND %s ORDER BY s.segment_index
            """, (doc_id, chunk_id, self.config.embedding_profile,
                  max(0, segment_index-window), segment_index+window)).fetchall()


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


def build_reranker_chain(config: BackendConfig) -> list[RerankerProtocol]:
    """Resolve ordered rerankers according to config.rerank_backend."""
    chain: list[RerankerProtocol] = []
    mode = config.rerank_backend
    nim_key = config.effective_nim_key

    if mode == "bge_local":
        from .reranker import TextCrossEncoderReranker
        return [TextCrossEncoderReranker(config)]

    if mode in ("nim", "auto") and nim_key and not config.local_llm_enabled:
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
