"""Configuration for the unified RAG backend connecting preprocessing, BGE-M3, ChromaDB, and reranking."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = BACKEND_ROOT.parent
LOCAL_ENV_FILE = BACKEND_ROOT / ".env"
QP_ENV_FILE = WORKSPACE_ROOT / "Query_preprocessing" / ".env"


class BackendConfig(BaseSettings):
    """Unified settings loaded from backend/.env with fallback to Query_preprocessing/.env."""

    model_config = SettingsConfigDict(
        env_file=(QP_ENV_FILE, LOCAL_ENV_FILE),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # FastAPI Server
    host: str = "0.0.0.0"
    port: int = 8000
    endpoint_api_key: str = Field(default="", repr=False)
    preload_on_startup: bool = False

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

    # Parallelism, Adjacent Expansion & Query Merging
    max_workers: int = Field(default=6, ge=1, le=32)
    neighbor_window: int = Field(default=1, ge=0, le=3)
    multi_hit_bonus: float = 0.05
    merged_top_k: int = Field(default=15, ge=1, le=100)

    # Optional Grounded LLM Synthesis (Yukta / NIM)
    nim_base_url: str = "https://integrate.api.nvidia.com"
    nim_endpoint: str = "/v1/chat/completions"
    nim_model: str = "z-ai/glm-5.3-flash"
    nim_temperature: float = 0.2
    nim_max_tokens: int = 1024
    nim_timeout: int = 30
    nim_disable_thinking: bool = True

    # OpenRouter Fallback for LLM stages (preprocessing & synthesis)
    openrouter_api_key: str = Field(default="", repr=False)
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    openrouter_model: str = "~recursive/flint-latest:free"

    # Arize Phoenix Observability (Rag_eval)
    phoenix_enabled: bool = True
    phoenix_project_name: str = "Rag_eval"
    phoenix_collector_endpoint: str | None = "http://localhost:6006/v1/traces"
    phoenix_protocol: Literal["http/protobuf", "grpc"] | None = "http/protobuf"
    phoenix_batch: bool = False
    phoenix_api_key: str = Field(default="", repr=False)
    phoenix_verbose: bool = False

    @property
    def effective_nim_key(self) -> str:
        return (
            self.nim_rerank_api_key
            or self.nvidia_api_key
            or self.nim_api_key
            or os.getenv("NVIDIA_API_KEY", "")
        ).strip()


@lru_cache(maxsize=1)
def get_backend_config() -> BackendConfig:
    return BackendConfig()
