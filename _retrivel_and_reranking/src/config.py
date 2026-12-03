"""Configuration and YAML prompt loader for _retrivel_and_reranking."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

MODULE_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = MODULE_ROOT.parent
DEFAULT_ENV_FILE = MODULE_ROOT / ".env"
FALLBACK_QP_ENV_FILE = WORKSPACE_ROOT / "Query_preprocessing" / ".env"
DEFAULT_PROMPT_YAML = MODULE_ROOT / "configs" / "prompt.yaml"


class RagPipelineSettings(BaseSettings):
    """Production settings for reranking, Milvus expansion, packing, LLM generation, and Phoenix."""

    model_config = SettingsConfigDict(
        env_file=(FALLBACK_QP_ENV_FILE, DEFAULT_ENV_FILE),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # API Server
    host: str = "0.0.0.0"
    port: int = 8001
    endpoint_api_key: str = Field(default="", repr=False)

    # Cross-Encoder Reranker (Primary: local bge-reranker endpoint, Fallback: NVIDIA NIM / local)
    rerank_backend: Literal["bge_endpoint", "nim", "local", "auto"] = "auto"
    bge_rerank_url: str = "http://127.0.0.1:8002/rerank"
    bge_rerank_model: str = "BAAI/bge-reranker-v2-m3"
    bge_rerank_timeout: int = 30
    bge_rerank_api_key: str = Field(default="", repr=False)
    nim_rerank_api_key: str = Field(default="", repr=False)
    nim_api_key: str = Field(default="", repr=False)
    nim_rerank_url: str = "https://ai.api.nvidia.com/v1/retrieval/nvidia/nemotron-3.5-rerank-8b/reranking"
    nim_rerank_model: str = "nvidia/nemotron-3.5-rerank-8b"
    nim_rerank_timeout: int = 30
    rerank_max_passage_chars: int = 1800
    local_cross_encoder_model: str = "BAAI/bge-reranker-base"
    top_k_anchors: int = Field(default=6, ge=1, le=20)

    # Milvus Conditional Neighbor Lookup (Step 3)
    milvus_enabled: bool = True
    milvus_uri: str = "http://127.0.0.1:19530"
    milvus_token: str = Field(default="", repr=False)
    milvus_collection_name: str = "wikipedia_en"
    neighbor_window: int = Field(default=1, ge=0, le=5)

    # Context Packing & Token Budget
    model_context_limit: int = 8192
    reserved_output_tokens: int = 1024
    safety_margin_tokens: int = 64
    min_partial_block_tokens: int = 120
    multi_span_bonus: float = 0.05
    tokenizer_model_name: str = ""
    max_subquery_workers: int = Field(default=6, ge=1, le=32)

    # Generation LLM (Yukta + NVIDIA NIM)
    nim_base_url: str = "https://integrate.api.nvidia.com"
    nim_endpoint: str = "/v1/chat/completions"
    nim_model: str = "nvidia/nemotron-3.5-lightning-30b-a3b"
    nim_temperature: float = 0.2
    nim_top_p: float = 1.0
    nim_max_tokens: int = 1024
    nim_timeout: int = 60
    nim_disable_thinking: bool = True
    prompt_yaml_path: Path = DEFAULT_PROMPT_YAML

    # Arize Phoenix Observability
    phoenix_enabled: bool = True
    phoenix_project_name: str = "Rag_eval"
    phoenix_collector_endpoint: str | None = None
    phoenix_protocol: Literal["http/protobuf", "grpc"] | None = None
    phoenix_batch: bool = True
    phoenix_api_key: str = Field(default="", repr=False)
    phoenix_verbose: bool = False

    @property
    def effective_rerank_api_key(self) -> str:
        return (self.nim_rerank_api_key or self.nim_api_key).strip()

    @property
    def effective_llm_api_key(self) -> str:
        return self.nim_api_key.strip()


@lru_cache(maxsize=1)
def get_rag_settings() -> RagPipelineSettings:
    """Return cached pipeline settings."""
    return RagPipelineSettings()


def load_master_prompt_templates(
    path: Path | None = None,
    section: str = "rag_master_prompt",
) -> dict[str, str]:
    """Load the structured YAML master prompt templates."""
    target = path or DEFAULT_PROMPT_YAML
    data: dict[str, Any] = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
    block = data.get(section)
    if not isinstance(block, dict) or "system" not in block or "human" not in block:
        raise ValueError(f"Invalid prompt YAML at {target}: missing '{section}.system' or '{section}.human'")
    return {
        "system": str(block["system"]).strip(),
        "human": str(block["human"]).strip(),
    }
