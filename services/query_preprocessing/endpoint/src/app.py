"""Network-exposed FastAPI REST API wrapping Query_preprocessing."""

from __future__ import annotations

import hmac
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from uuid import uuid4

from fastapi import Depends, FastAPI, Header, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

ENDPOINT_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = ENDPOINT_ROOT.parents[2]
YUKTA_ROOT = WORKSPACE_ROOT / "packages" / "yukta"

for p in (WORKSPACE_ROOT, YUKTA_ROOT):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from services.query_preprocessing.src.config import QueryPreprocessorSettings  # noqa: E402
from services.query_preprocessing.src.models import PreprocessedQuery  # noqa: E402
from services.query_preprocessing.src.pipeline import QueryPreprocessor, preprocess_query  # noqa: E402
from services.query_preprocessing.src.state import LastAnswerStateManager  # noqa: E402
from services.query_preprocessing.src.tracing import (  # noqa: E402
    init_phoenix_tracing,
    phoenix_session_context,
    shutdown_phoenix_tracing,
    trace_chain,
)
from services.query_preprocessing.src.yukta_client import YuktaQueryAgent  # noqa: E402
from yukta.core.Clients import RemoteEndpointClient  # noqa: E402

from .config import EndpointSettings, get_endpoint_settings  # noqa: E402


class PreprocessRequest(BaseModel):
    query: str = Field(min_length=1, max_length=10000)
    session_id: str = Field(default_factory=lambda: uuid4().hex, min_length=1, max_length=128)


class ResetSessionRequest(BaseModel):
    session_id: str = Field(default="default", min_length=1, max_length=128)


def _ensure_phoenix(ep_settings: EndpointSettings) -> None:
    if not ep_settings.phoenix_enabled:
        return
    init_phoenix_tracing(
        project_name=ep_settings.phoenix_project_name,
        endpoint=ep_settings.phoenix_collector_endpoint,
        batch=ep_settings.phoenix_batch,
        protocol=ep_settings.phoenix_protocol,
        api_key=ep_settings.phoenix_api_key or None,
        verbose=ep_settings.phoenix_verbose,
        enabled=ep_settings.phoenix_enabled,
    )


def _build_default_preprocessor(ep_settings: EndpointSettings) -> QueryPreprocessor:
    qp_settings = QueryPreprocessorSettings(
        phoenix_enabled=ep_settings.phoenix_enabled,
        phoenix_project_name=ep_settings.phoenix_project_name,
        phoenix_collector_endpoint=ep_settings.phoenix_collector_endpoint,
        phoenix_protocol=ep_settings.phoenix_protocol,
        phoenix_batch=ep_settings.phoenix_batch,
        phoenix_api_key=ep_settings.phoenix_api_key,
        phoenix_verbose=ep_settings.phoenix_verbose,
    )
    if not qp_settings.local_llm_enabled and ep_settings.nim_model_override.strip():
        qp_settings = qp_settings.model_copy(update={
            "nim_model": ep_settings.nim_model_override.strip(),
            "nim_timeout": ep_settings.nim_timeout_override or qp_settings.nim_timeout,
        })
        extra: dict[str, Any] = {}
        if ep_settings.nim_disable_thinking:
            extra["chat_template_kwargs"] = {"enable_thinking": False}
        client = RemoteEndpointClient(
            model_name=ep_settings.nim_model_override.strip(),
            base_url=qp_settings.nim_base_url,
            api_key=qp_settings.nim_api_key,
            endpoint=qp_settings.nim_endpoint,
            temperature=qp_settings.nim_temperature,
            top_p=qp_settings.nim_top_p,
            max_tokens=qp_settings.nim_max_tokens,
            stream=False,
            timeout=qp_settings.nim_timeout,
            **extra,
        )
        return QueryPreprocessor(
            settings=qp_settings,
            yukta_agent=YuktaQueryAgent(settings=qp_settings, llm_client=client),
        )
    return QueryPreprocessor(settings=qp_settings, state_manager=LastAnswerStateManager())


def create_app(
    preprocessor: QueryPreprocessor | None = None,
    ep_settings: EndpointSettings | None = None,
) -> FastAPI:
    cfg = ep_settings or get_endpoint_settings()
    _ensure_phoenix(cfg)
    engine = preprocessor or _build_default_preprocessor(cfg)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        _ensure_phoenix(cfg)
        try:
            yield
        finally:
            if cfg.phoenix_enabled:
                shutdown_phoenix_tracing()

    app = FastAPI(
        title="Query Preprocessing REST API",
        version="1.0.0",
        description="Yukta-powered query understanding, resolution, and decomposition API.",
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
            "service": "query-preprocessing-api",
            "docs": "/docs",
            "health": "/health",
            "preprocess": "POST /preprocess",
        }

    @app.get("/health")
    def health() -> dict[str, Any]:
        active_model = (
            engine.settings.local_llm_model if engine.settings.local_llm_enabled
            else cfg.nim_model_override.strip() or engine.settings.nim_model
        )
        return {
            "status": "ok",
            "model": active_model,
            "nim_api_key_configured": engine.settings.api_key_configured,
            "endpoint_api_key_required": bool(cfg.endpoint_api_key.strip()),
            "phoenix_enabled": cfg.phoenix_enabled,
            "phoenix_project_name": cfg.phoenix_project_name,
        }

    @trace_chain(name="endpoint.preprocess")
    def _run_endpoint_preprocess(query: str, session_id: str) -> PreprocessedQuery:
        return preprocess_query(
            query=query,
            session_id=session_id,
            preprocessor=engine,
        )

    @app.post(
        "/preprocess",
        response_model=PreprocessedQuery,
        dependencies=[Depends(_verify_api_key)],
    )
    def preprocess_endpoint(request: PreprocessRequest) -> PreprocessedQuery:
        try:
            with phoenix_session_context(request.session_id):
                return _run_endpoint_preprocess(
                    query=request.query,
                    session_id=request.session_id,
                )
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"Query preprocessing upstream error: {exc}",
            ) from exc

    @app.post("/session/reset", dependencies=[Depends(_verify_api_key)])
    def reset_session(request: ResetSessionRequest) -> dict[str, str]:
        engine.state_manager.reset_session(request.session_id)
        return {"status": "reset", "session_id": request.session_id}

    return app


app = create_app()
