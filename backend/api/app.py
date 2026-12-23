"""FastAPI application exposing the unified parallel RAG backend."""

from __future__ import annotations

import hmac
import json
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from backend.config import BackendConfig, get_backend_config
from backend.models import RagQueryRequest, RagQueryResponse, ResetSessionRequest
from backend.retrieval.pipeline import BackendRagPipeline
from backend.retrieval.image_search import ImageRetriever, ImageInputError, ImageIndexUnavailable
from backend.tracing import is_tracing_active, shutdown_phoenix_tracing


class ChatMessageInput(BaseModel):
    model_config = ConfigDict(extra="ignore")
    role: str
    content: Any


class OpenAIChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    model: str = "wiki-rag"
    messages: list[ChatMessageInput] = Field(min_length=1)
    stream: bool = False
    user: str | None = None


def _extract_user_input(messages: list[ChatMessageInput]) -> tuple[str, str | None]:
    for msg in reversed(messages):
        if msg.role == "user":
            image = None
            if isinstance(msg.content, str):
                text = msg.content.strip()
            elif isinstance(msg.content, list):
                text = " ".join(
                    str(part.get("text", ""))
                    for part in msg.content
                    if isinstance(part, dict)
                ).strip()
                images = [part.get("image_url", {}).get("url") for part in msg.content
                          if isinstance(part, dict) and part.get("type") == "image_url"
                          and isinstance(part.get("image_url"), dict)]
                if len(images) > 1:
                    raise HTTPException(status_code=400, detail="Provide at most one image")
                if images:
                    image = images[0]
                    if not isinstance(image, str) or not image.startswith("data:image/"):
                        raise HTTPException(status_code=400, detail="Only inline base64 images are supported")
            else:
                text = str(msg.content).strip()
            if text or image:
                return text, image
    raise HTTPException(status_code=400, detail="No non-empty user message found in messages.")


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
            if hasattr(rag_pipeline.retriever, "count"):
                rag_pipeline.retriever.count()
        yield
        if cfg.phoenix_enabled:
            shutdown_phoenix_tracing()

    app = FastAPI(
        title="Unified RAG Backend API",
        version="1.0.0",
        description=(
            "Query preprocessing, Qwen3-VL embeddings, PostgreSQL HNSW + BM25, "
            "RRF fusion, optional reranking and evidence assembly."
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
        counts = None
        try:
            counts = rag_pipeline.retriever.counts()
        except Exception:
            pass
        try:
            image_counts = ImageRetriever(cfg).counts()
        except Exception:
            image_counts = None

        return {
            "status": "ok" if counts is not None else "degraded",
            "database": "postgresql",
            "retrieval": "hnsw+bm25+rrf",
            "dense_records": counts["dense"] if counts else None,
            "sparse_records": counts["sparse"] if counts else None,
            "image_index": image_counts,
            "embedding_model": "Qwen3-VL-Embedding-2B",
            "embedding_device": cfg.embedding_device,
            "query_preprocessing": "integrated",
            "embed_loaded": getattr(rag_pipeline.embedder, "is_loaded", False),
            "rerank_backend": cfg.rerank_backend,
            "rerankers_configured": len(rag_pipeline.rerankers),
            "reranking_modality": "text_only",
            "reranker_weights_available": next((r.weights_available for r in rag_pipeline.rerankers if hasattr(r, "weights_available")), None),
            "reranker_loaded": any(getattr(r, "is_loaded", False) for r in rag_pipeline.rerankers),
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
        try:
            return rag_pipeline.run(request)
        except ImageInputError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except ImageIndexUnavailable as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.get("/images/{image_id}", response_class=Response, dependencies=[Depends(_verify_api_key)])
    def get_image(image_id: str) -> Response:
        crop = ImageRetriever(cfg).original_crop(image_id)
        if crop is None:
            raise HTTPException(status_code=404, detail="Image not found")
        return Response(crop, media_type="image/png", headers={"Cache-Control": "private, no-store"})

    @app.post(
        "/reset-session",
        dependencies=[Depends(_verify_api_key)],
    )
    def reset_session(request: ResetSessionRequest) -> dict[str, str]:
        rag_pipeline.reset_session(request.session_id)
        return {"status": "reset", "session_id": request.session_id}

    @app.get("/v1/models")
    def list_models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [
                {
                    "id": "wiki-rag",
                    "object": "model",
                    "created": int(time.time()),
                    "owned_by": "wiki_rag",
                }
            ],
        }

    @app.post("/v1/chat/completions")
    def openai_chat_completions(
        request: OpenAIChatCompletionRequest,
        authorization: str | None = Header(default=None),
        x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    ) -> Any:
        expected = cfg.endpoint_api_key.strip()
        if expected:
            bearer = ""
            if authorization and authorization.lower().startswith("bearer "):
                bearer = authorization[7:].strip()
            candidate = (x_api_key or bearer).strip()
            if not candidate or not hmac.compare_digest(candidate, expected):
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail="Invalid or missing API key.",
                )

        query_text, image = _extract_user_input(request.messages)
        session_id = (request.user or "").strip() or uuid.uuid4().hex
        rag_resp = query_rag(
            RagQueryRequest(
                query=query_text,
                image_base64=image,
                session_id=session_id,
                generate_answer=True,
            )
        )
        answer_text = rag_resp.answer or (
            "\n\n".join(f"[{i+1}] {c.document}" for i, c in enumerate(rag_resp.merged_chunks))
        )
        completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())
        rag_metadata = {
            "answer_images": [image.model_dump(mode="json") for image in rag_resp.answer_images],
            "citation_map": rag_resp.citation_map,
            "trace_id": rag_resp.trace_id,
            "answer_mode": rag_resp.answer_mode,
        }

        if request.stream:
            def _event_stream():
                first_chunk = {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": request.model,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"role": "assistant", "content": answer_text},
                            "finish_reason": None,
                        }
                    ],
                }
                yield f"data: {json.dumps(first_chunk, ensure_ascii=False)}\n\n"
                stop_chunk = {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": request.model,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    "rag": rag_metadata,
                }
                yield f"data: {json.dumps(stop_chunk)}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(_event_stream(), media_type="text/event-stream")

        return {
            "id": completion_id,
            "object": "chat.completion",
            "created": created,
            "model": request.model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": answer_text},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            "rag": rag_metadata,
        }

    return app


app = create_app()
