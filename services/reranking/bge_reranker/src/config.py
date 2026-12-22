"""Configuration for the BAAI/bge-reranker-v2-m3 FastAPI service."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

MODULE_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ENV_FILE = MODULE_ROOT / ".env"


class BgeRerankerSettings(BaseSettings):
    """Settings loaded from services/reranking/bge_reranker/.env or environment variables."""

    model_config = SettingsConfigDict(
        env_file=DEFAULT_ENV_FILE,
        env_file_encoding="utf-8",
        extra="ignore",
    )

    host: str = "127.0.0.1"
    port: int = 8002
    model_id: str = "BAAI/bge-reranker-v2-m3"
    model_path: Path = MODULE_ROOT.parents[2] / "models" / "bge_reranker_v2_m3"
    device: Literal["auto", "cpu", "cuda"] = "cpu"
    use_fp16: bool = True
    batch_size: int = Field(default=4, ge=1, le=128)
    max_length: int = Field(default=1024, ge=64, le=2048)
    preload_on_startup: bool = False
    endpoint_api_key: str = Field(default="", repr=False)


@lru_cache(maxsize=1)
def get_bge_settings() -> BgeRerankerSettings:
    return BgeRerankerSettings()
