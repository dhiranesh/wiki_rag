"""Configuration for the local Query Preprocessing REST API."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ENDPOINT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ENV_FILE = ENDPOINT_ROOT / ".env"


class EndpointSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=DEFAULT_ENV_FILE,
        env_file_encoding="utf-8",
        extra="ignore",
    )

    host: str = "127.0.0.1"
    port: int = Field(default=8004, ge=1, le=65535)
    endpoint_api_key: str = Field(default="", repr=False)

    nim_model_override: str = ""
    nim_disable_thinking: bool = True
    nim_timeout_override: int | None = Field(default=None, ge=1, le=300)

    phoenix_enabled: bool = True
    phoenix_project_name: str = "Rag_eval"
    phoenix_collector_endpoint: str | None = None
    phoenix_protocol: Literal["http/protobuf", "grpc"] | None = None
    phoenix_batch: bool = True
    phoenix_api_key: str = Field(default="", repr=False)
    phoenix_verbose: bool = False


@lru_cache(maxsize=1)
def get_endpoint_settings() -> EndpointSettings:
    return EndpointSettings()
