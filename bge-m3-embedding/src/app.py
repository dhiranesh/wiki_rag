"""Exposed FastAPI embedding service (OpenAI /v1/embeddings + /embed + /health)."""

from __future__ import annotations

import hmac
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field

from .config import BgeM3EmbeddingSettings, get_embedding_settings
from .model import BaseEmbeddingEngine, BgeM3GgufEngine


class EmbedRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    texts: list[str] = Field(min_length=1)
    normalize: bool = True


class EmbedResponse(BaseModel):
    model: str
    dimensions: int
    embeddings: list[list[float]]


class OpenAIEmbeddingRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    input: str | list[str]
    model: str | None = None
    normalize: bool = True


class OpenAIEmbeddingItem(BaseModel):
    object: str = "embedding"
    index: int
    embedding: list[float]


class OpenAIEmbeddingResponse(BaseModel):
    object: str = "list"
    model: str
    data: list[OpenAIEmbeddingItem]


def create_app(
    engine: BaseEmbeddingEngine | None = None,
    settings: BgeM3EmbeddingSettings | None = None,
) -> FastAPI:
    """Create the exposed BGE-M3 GGUF FastAPI embedding service."""
    cfg = settings or get_embedding_settings()
    embed_engine: BaseEmbeddingEngine = engine or BgeM3GgufEngine(settings=cfg)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if cfg.preload_on_startup and not embed_engine.is_loaded:
            embed_engine.load()
        yield

    app = FastAPI(
        title="BGE-M3 GGUF Embedding API",
        version="1.0.0",
        description="Exposed CUDA fp16 1024-d embedding endpoint backed by local bge-m3-FP16.gguf.",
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
            "service": "bge-m3-gguf-embedding-api",
            "docs": "/docs",
            "health": "/health",
            "embed": "POST /embed",
            "openai_embeddings": "POST /v1/embeddings",
        }

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "model": embed_engine.model_name,
            "loaded": embed_engine.is_loaded,
            "device": embed_engine.device,
            "dtype": embed_engine.dtype_name,
            "dimensions": embed_engine.embedding_dim,
            "endpoint_api_key_required": bool(cfg.endpoint_api_key.strip()),
        }

    @app.post(
        "/embed",
        response_model=EmbedResponse,
        dependencies=[Depends(_verify_api_key)],
    )
    def embed(request: EmbedRequest) -> EmbedResponse:
        vectors = embed_engine.encode(request.texts, normalize=request.normalize)
        return EmbedResponse(
            model=embed_engine.model_name,
            dimensions=embed_engine.embedding_dim,
            embeddings=vectors,
        )

    @app.post(
        "/v1/embeddings",
        response_model=OpenAIEmbeddingResponse,
        dependencies=[Depends(_verify_api_key)],
    )
    def openai_embeddings(request: OpenAIEmbeddingRequest) -> OpenAIEmbeddingResponse:
        texts = [request.input] if isinstance(request.input, str) else request.input
        if not texts:
            raise HTTPException(status_code=400, detail="input must not be empty.")
        vectors = embed_engine.encode(texts, normalize=request.normalize)
        return OpenAIEmbeddingResponse(
            model=embed_engine.model_name,
            data=[
                OpenAIEmbeddingItem(index=idx, embedding=vec)
                for idx, vec in enumerate(vectors)
            ],
        )

    return app


app = create_app()
