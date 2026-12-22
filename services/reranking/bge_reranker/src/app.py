"""FastAPI microservice exposing BAAI/bge-reranker-v2-m3 with NIM-compatible /rerank schema."""

from __future__ import annotations

import hmac
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, status
from pydantic import BaseModel, ConfigDict, Field

from .config import BgeRerankerSettings, get_bge_settings
from .model import BaseRerankEngine, BgeRerankerEngine


class QueryInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1)


class PassageInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(default="")


class RerankRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str | None = None
    query: QueryInput
    passages: list[PassageInput] = Field(default_factory=list)


class RankingItem(BaseModel):
    index: int
    logit: float
    score: float


class RerankResponse(BaseModel):
    model: str
    rankings: list[RankingItem]


def create_app(
    engine: BaseRerankEngine | None = None,
    settings: BgeRerankerSettings | None = None,
) -> FastAPI:
    """Create the BAAI/bge-reranker-v2-m3 FastAPI application."""
    cfg = settings or get_bge_settings()
    rerank_engine: BaseRerankEngine = engine or BgeRerankerEngine(settings=cfg)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if cfg.preload_on_startup and not rerank_engine.is_loaded:
            rerank_engine.load()
        yield

    app = FastAPI(
        title="BGE Reranker v2-m3 Service",
        version="1.0.0",
        description="Local text-only cross-encoder scoring query/passage pairs; no visual inputs.",
        lifespan=lifespan,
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

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "model": rerank_engine.model_id,
            "loaded": rerank_engine.is_loaded,
            "device": rerank_engine.device,
            "dtype": rerank_engine.dtype_name,
            "weights_available": getattr(rerank_engine, "weights_available", None),
            "modality": "text_only",
        }

    @app.post(
        "/rerank",
        response_model=RerankResponse,
        dependencies=[Depends(_verify_api_key)],
    )
    def rerank(request: RerankRequest) -> RerankResponse:
        passages = [p.text for p in request.passages]
        if not passages:
            return RerankResponse(model=rerank_engine.model_id, rankings=[])
        try:
            rankings = rerank_engine.rank(request.query.text, passages)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail="Local text reranker weights are missing") from exc
        return RerankResponse(
            model=rerank_engine.model_id,
            rankings=[RankingItem(**item) for item in rankings],
        )

    return app


app = create_app()
