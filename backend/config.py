"""Configuration for query preprocessing, Qwen and PostgreSQL hybrid retrieval."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import SettingsConfigDict
from packages.shared.local_llm import LocalLLMSettings

BACKEND_ROOT = Path(__file__).resolve().parent
WORKSPACE_ROOT = BACKEND_ROOT.parent
LOCAL_ENV_FILE = BACKEND_ROOT / ".env"
QP_ENV_FILE = WORKSPACE_ROOT / "services" / "query_preprocessing" / ".env"


class BackendConfig(LocalLLMSettings):
    """Unified settings loaded from backend/.env with fallback to services/query_preprocessing/.env."""

    model_config = SettingsConfigDict(
        env_file=(QP_ENV_FILE, LOCAL_ENV_FILE),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # FastAPI Server
    host: str = "127.0.0.1"
    port: int = 8000
    endpoint_api_key: str = Field(default="", repr=False)
    preload_on_startup: bool = False

    db_host: str = "127.0.0.1"
    db_port: int = Field(default=5432, ge=1, le=65535)
    db_name: str = "rag_system"
    db_user: str = "postgres"
    db_password: str = Field(default="", repr=False)
    retrieval_top_k: int = Field(default=20, ge=1, le=100)

    embedding_model_path: Path = WORKSPACE_ROOT / "models" / "qwen3_vl_embedding_2b"
    embedding_device: Literal["cuda", "cpu"] = "cuda"
    embedding_profile: str = "qwen3-vl-embedding-2b:2048:text-last-token:v1:1024:64"

    # Text-only cross-encoder. CPU avoids sharing the 6 GiB GPU with Qwen.
    rerank_backend: Literal["bge_local", "auto", "nim", "bge_endpoint", "none"] = "bge_local"
    rerank_model_path: Path = WORKSPACE_ROOT / "models" / "bge_reranker_v2_m3"
    rerank_device: Literal["cpu", "cuda"] = "cpu"
    rerank_batch_size: int = Field(default=4, ge=1, le=32)
    rerank_max_length: int = Field(default=1024, ge=64, le=2048)
    rerank_required: bool = False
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
    rerank_max_passage_chars: int = Field(default=12000, ge=128, le=100000)

    # Parallelism, Adjacent Expansion & Query Merging
    max_workers: int = Field(default=6, ge=1, le=32)
    neighbor_window: int = Field(default=1, ge=0, le=3)
    multi_hit_bonus: float = 0.002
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
    phoenix_enabled: bool = False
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
