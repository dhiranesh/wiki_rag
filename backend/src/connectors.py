"""Connectors for Query_preprocessing, bge-m3-embedding, ChromaDB, and Cross-Encoder rerankers."""

from __future__ import annotations

import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Protocol

import requests
from opentelemetry import context as otel_context

from .config import BackendConfig, WORKSPACE_ROOT
from .models import ChromaCandidate, SubqueryItem
from .tracing import safe_json_preview, set_retrieval_documents_attributes, start_oi_span

YUKTA_ROOT = WORKSPACE_ROOT / "yukta"
for _p in (WORKSPACE_ROOT, YUKTA_ROOT):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


class QueryPreprocessorProtocol(Protocol):
    state_manager: Any

    def preprocess(self, query: str, session_id: str = "default") -> Any: ...


class EmbedderProtocol(Protocol):
    def embed_queries(self, queries: list[str]) -> list[list[float]]: ...


class ChromaRetrieverProtocol(Protocol):
    def search_parallel(
        self,
        subqueries: list[SubqueryItem],
        embeddings: list[list[float]],
        top_k: int,
    ) -> dict[str, list[ChromaCandidate]]: ...


class RerankerProtocol(Protocol):
    def score(self, query: str, passages: list[str]) -> list[float]: ...


def build_default_preprocessor(
    disable_thinking: bool = True,
    openrouter_api_key: str = "",
    openrouter_base_url: str = "https://openrouter.ai/api/v1",
    openrouter_model: str = "~recursive/flint-latest:free",
    nim_timeout: int = 30,
) -> QueryPreprocessorProtocol:
    """Instantiate QueryPreprocessor with NIM primary and optional OpenRouter fallback."""
    from Query_preprocessing.src.config import QueryPreprocessorSettings
    from Query_preprocessing.src.pipeline import QueryPreprocessor
    from Query_preprocessing.src.yukta_client import YuktaQueryAgent
    from yukta.core.Clients import RemoteEndpointClient

    qp_settings = QueryPreprocessorSettings(nim_stream=False)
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


class BgeM3EmbedderAdapter:
    """Connects to bge-m3-embedding in-process (GPU batched) or via parallel HTTP /embed."""

    def __init__(self, config: BackendConfig, engine: Any | None = None) -> None:
        self.config = config
        self._engine = engine
        self._lock = threading.Lock()
        self._session = requests.Session()

    @property
    def is_loaded(self) -> bool:
        return self._engine is not None and getattr(self._engine, "is_loaded", True)

    def _get_inprocess_engine(self) -> Any:
        if self._engine is None:
            with self._lock:
                if self._engine is None:
                    import importlib.util

                    bge_src = WORKSPACE_ROOT / "bge-m3-embedding" / "src"
                    pkg_name = "_bge_m3_src"
                    if pkg_name not in sys.modules:
                        init_spec = importlib.util.spec_from_file_location(
                            pkg_name,
                            bge_src / "__init__.py",
                            submodule_search_locations=[str(bge_src)],
                        )
                        if init_spec is None or init_spec.loader is None:
                            raise ImportError(f"Could not load package from {bge_src}")
                        pkg_mod = importlib.util.module_from_spec(init_spec)
                        sys.modules[pkg_name] = pkg_mod
                        init_spec.loader.exec_module(pkg_mod)

                    model_mod_name = f"{pkg_name}.model"
                    if model_mod_name not in sys.modules:
                        model_spec = importlib.util.spec_from_file_location(
                            model_mod_name, bge_src / "model.py"
                        )
                        if model_spec is None or model_spec.loader is None:
                            raise ImportError(f"Could not load {bge_src / 'model.py'}")
                        model_mod = importlib.util.module_from_spec(model_spec)
                        sys.modules[model_mod_name] = model_mod
                        model_spec.loader.exec_module(model_mod)
                    else:
                        model_mod = sys.modules[model_mod_name]

                    eng = model_mod.BgeM3GgufEngine()
                    eng.load()
                    self._engine = eng
        return self._engine

    def preload(self) -> None:
        if self.config.embed_mode == "inprocess":
            self._get_inprocess_engine()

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

        engine = self._get_inprocess_engine()
        with self._lock:
            return engine.encode(queries, normalize=True)


class ChromaRetriever:
    """Queries G:\\embedding\\chroma_db\\chroma_db (fineweb_collection) in parallel."""

    def __init__(self, config: BackendConfig, collection: Any | None = None) -> None:
        self.config = config
        self._collection = collection
        self._client: Any = None
        self._lock = threading.Lock()
        self._session = requests.Session()

    def get_collection(self) -> Any:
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

    def count(self) -> int | None:
        if self.config.chroma_mode == "http":
            return None
        return int(self.get_collection().count())

    def _search_one_inprocess(
        self, query_id: str, embedding: list[float], top_k: int
    ) -> tuple[str, list[ChromaCandidate]]:
        col = self.get_collection()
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
        parent_ctx = otel_context.get_current()

        def _traced_search(subq: SubqueryItem, emb: list[float]) -> tuple[str, list[ChromaCandidate]]:
            token = otel_context.attach(parent_ctx)
            t0 = time.perf_counter()
            try:
                with start_oi_span(
                    "backend.chroma_search.subquery",
                    "RETRIEVER",
                    attributes={
                        "rag.query_id": subq.id,
                        "input.value": subq.query,
                        "retriever.top_k": top_k,
                        "retriever.collection": self.config.chroma_collection,
                    },
                ) as span:
                    qid, hits = fn(subq.id, emb, top_k)
                    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    if span is not None:
                        span.set_attribute("retriever.hits_count", len(hits))
                        span.set_attribute("perf.duration_ms", elapsed_ms)
                        if hits:
                            span.set_attribute("retriever.top_vector_score", hits[0].vector_score)
                        span.set_attribute(
                            "output.value",
                            safe_json_preview(
                                [
                                    {
                                        "id": h.id,
                                        "source_file": h.source_file,
                                        "doc_id": h.doc_id,
                                        "chunk_index": h.chunk_index,
                                        "vector_score": h.vector_score,
                                        "text_preview": h.document[:160],
                                    }
                                    for h in hits[:10]
                                ]
                            ),
                        )
                        set_retrieval_documents_attributes(
                            span,
                            [
                                {
                                    "id": h.id,
                                    "content": h.document,
                                    "score": h.vector_score,
                                    "metadata": h.metadata,
                                }
                                for h in hits
                            ],
                        )
                    return qid, hits
            finally:
                otel_context.detach(token)

        if len(subqueries) == 1:
            qid, hits = _traced_search(subqueries[0], embeddings[0])
            return {qid: hits}

        workers = min(self.config.max_workers, len(subqueries))
        results: dict[str, list[ChromaCandidate]] = {}
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [
                pool.submit(_traced_search, subq, emb)
                for subq, emb in zip(subqueries, embeddings)
            ]
            for fut in futures:
                qid, hits = fut.result()
                results[qid] = hits
        return results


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
