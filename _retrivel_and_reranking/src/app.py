"""Exposed FastAPI REST endpoint accepting external DiskANN Top-50 candidates for rerank & answer."""

from __future__ import annotations

import hmac
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware

from ._tracing_bridge import (
    init_phoenix_tracing,
    phoenix_session_context,
    shutdown_phoenix_tracing,
    trace_chain,
)
from .config import RagPipelineSettings, get_rag_settings
from .models import RagPipelineRequest, RagPipelineResponse
from .pipeline import RagRerankAndAnswerPipeline


def _ensure_phoenix(cfg: RagPipelineSettings) -> None:
    if not cfg.phoenix_enabled:
        return
    init_phoenix_tracing(
        project_name=cfg.phoenix_project_name,
        endpoint=cfg.phoenix_collector_endpoint,
        batch=cfg.phoenix_batch,
        protocol=cfg.phoenix_protocol,
        api_key=cfg.phoenix_api_key or None,
        verbose=cfg.phoenix_verbose,
        enabled=cfg.phoenix_enabled,
    )


def create_app(
    pipeline: RagRerankAndAnswerPipeline | None = None,
    settings: RagPipelineSettings | None = None,
) -> FastAPI:
    """Create the FastAPI application wrapping RagRerankAndAnswerPipeline."""
    cfg = settings or get_rag_settings()
    _ensure_phoenix(cfg)
    engine = pipeline or RagRerankAndAnswerPipeline(settings=cfg)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        _ensure_phoenix(cfg)
        try:
            yield
        finally:
            if cfg.phoenix_enabled:
                shutdown_phoenix_tracing()

    app = FastAPI(
        title="RAG Reranking, Expansion & Master Prompt API",
        version="1.0.0",
        description=(
            "Accepts external DiskANN Top-50 search results per decomposed subquery, "
            "runs Cross-Encoder reranking, conditional neighbor expansion, two-phase "
            "per-subquery assembly, and Yukta grounded synthesis."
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
            "service": "rag-reranking-and-assembly-api",
            "docs": "/docs",
            "health": "/health",
            "rerank_and_answer": "POST /rerank-and-answer",
        }

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "rerank_backend": cfg.rerank_backend,
            "rerank_model": cfg.bge_rerank_model if cfg.rerank_backend in ("bge_endpoint", "auto") else cfg.nim_rerank_model,
            "bge_rerank_url": cfg.bge_rerank_url,
            "llm_model": cfg.nim_model,
            "milvus_enabled": cfg.milvus_enabled,
            "endpoint_api_key_required": bool(cfg.endpoint_api_key.strip()),
            "phoenix_enabled": cfg.phoenix_enabled,
            "phoenix_project_name": cfg.phoenix_project_name,
        }

    @trace_chain(name="endpoint.rerank_and_answer")
    def _run_endpoint(request: RagPipelineRequest) -> RagPipelineResponse:
        return engine.run(request)

    @app.post(
        "/rerank-and-answer",
        response_model=RagPipelineResponse,
        dependencies=[Depends(_verify_api_key)],
    )
    def rerank_and_answer_endpoint(request: RagPipelineRequest) -> RagPipelineResponse:
        try:
            with phoenix_session_context(request.session_id):
                return _run_endpoint(request)
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"RAG rerank-and-answer upstream error: {exc}",
            ) from exc

    return app


app = create_app()
