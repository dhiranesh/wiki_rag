"""Configuration for the local bge-m3-FP16.gguf FastAPI embedding service."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

MODULE_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ENV_FILE = MODULE_ROOT / ".env"
DEFAULT_MODEL_DIR = MODULE_ROOT / "models"
DEFAULT_GGUF_PATH = DEFAULT_MODEL_DIR / "bge-m3-FP16.gguf"


class BgeM3EmbeddingSettings(BaseSettings):
    """Settings loaded from services/embeddings/bge_m3/.env or environment variables."""

    model_config = SettingsConfigDict(
        env_file=DEFAULT_ENV_FILE,
        env_file_encoding="utf-8",
        extra="ignore",
    )

    host: str = "0.0.0.0"
    port: int = 8003
    model_name: str = "gpustack/bge-m3-GGUF (bge-m3-FP16.gguf)"
    model_dir: Path = DEFAULT_MODEL_DIR
    gguf_path: Path = DEFAULT_GGUF_PATH
    use_fp16: bool = True
    batch_size: int = Field(default=32, ge=1, le=256)
    max_length: int = Field(default=512, ge=32, le=8192)
    normalize_embeddings: bool = True
    preload_on_startup: bool = True
    endpoint_api_key: str = Field(default="", repr=False)


@lru_cache(maxsize=1)
def get_embedding_settings() -> BgeM3EmbeddingSettings:
    return BgeM3EmbeddingSettings()
