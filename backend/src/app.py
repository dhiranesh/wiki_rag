"""FastAPI application exposing the unified parallel RAG backend."""

from __future__ import annotations

import hmac
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware

from .config import BackendConfig, get_backend_config
from .models import RagQueryRequest, RagQueryResponse, ResetSessionRequest
from .pipeline import BackendRagPipeline
from .tracing import is_tracing_active, shutdown_phoenix_tracing


def create_app(
    pipeline: BackendRagPipeline | None = None,
    config: BackendConfig | None = None,
) -> FastAPI:
    cfg = config or get_backend_config()
    rag_pipeline = pipeline or BackendRagPipeline(config=cfg)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if cfg.preload_on_startup:
            if hasattr(rag_pipeline.embedder, "preload"):
                rag_pipeline.embedder.preload()
            if hasattr(rag_pipeline.retriever, "get_collection"):
                rag_pipeline.retriever.get_collection()
        yield
        if cfg.phoenix_enabled:
            shutdown_phoenix_tracing()

    app = FastAPI(
        title="Unified RAG Backend API",
        version="1.0.0",
        description=(
            "Parallel RAG pipeline connecting Query_preprocessing, bge-m3-embedding, "
            "ChromaDB (fineweb_collection), and Cross-Encoder reranking + merging."
        ),
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def _verify_api_key(x_api_key: str | None = Header(default=None, alias="X-API-Key")) -> None:
        expected = cfg.endpoint_api_key.strip()
        if not expected:
            return
        if not x_api_key or not hmac.compare_digest(x_api_key.strip(), expected):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or missing X-API-Key header.",
            )

    @app.get("/")
    def root() -> dict[str, Any]:
        return {
            "service": "unified-rag-backend",
            "docs": "/docs",
            "health": "/health",
            "query": "POST /query",
            "reset_session": "POST /reset-session",
        }

    @app.get("/health")
    def health() -> dict[str, Any]:
        chroma_count = None
        if hasattr(rag_pipeline.retriever, "count"):
            try:
                chroma_count = rag_pipeline.retriever.count()
            except Exception:
                chroma_count = None

        return {
            "status": "ok",
            "chroma_mode": cfg.chroma_mode,
            "chroma_collection": cfg.chroma_collection,
            "chroma_records": chroma_count,
            "embed_mode": cfg.embed_mode,
            "embed_loaded": getattr(rag_pipeline.embedder, "is_loaded", False),
            "rerank_backend": cfg.rerank_backend,
            "rerankers_configured": len(rag_pipeline.rerankers),
            "phoenix_enabled": cfg.phoenix_enabled,
            "phoenix_project_name": cfg.phoenix_project_name,
            "phoenix_active": is_tracing_active(),
        }

    @app.post(
        "/query",
        response_model=RagQueryResponse,
        dependencies=[Depends(_verify_api_key)],
    )
    def query_rag(request: RagQueryRequest) -> RagQueryResponse:
        return rag_pipeline.run(request)

    @app.post(
        "/reset-session",
        dependencies=[Depends(_verify_api_key)],
    )
    def reset_session(request: ResetSessionRequest) -> dict[str, str]:
        rag_pipeline.reset_session(request.session_id)
        return {"status": "reset", "session_id": request.session_id}

    return app


app = create_app()
