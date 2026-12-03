"""Configuration and YAML loaders for Query_preprocessing."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

MODULE_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ENV_FILE = MODULE_ROOT / ".env"
DEFAULT_PROMPT_YAML = MODULE_ROOT / "configs" / "prompt.yaml"
DEFAULT_TERMINOLOGY_YAML = MODULE_ROOT / "configs" / "terminology.yaml"


class QueryPreprocessorSettings(BaseSettings):
    """Settings loaded from Query_preprocessing/.env."""

    model_config = SettingsConfigDict(
        env_file=DEFAULT_ENV_FILE,
        env_file_encoding="utf-8",
        extra="ignore",
    )

    nim_api_key: str = Field(default="", repr=False)
    nim_base_url: str = "https://integrate.api.nvidia.com"
    nim_endpoint: str = "/v1/chat/completions"
    nim_model: str = "z-ai/glm-5.3-flash"

    nim_temperature: float = 0.5
    nim_top_p: float = 1.0
    nim_max_tokens: int = 1024
    nim_frequency_penalty: float = 0.0
    nim_presence_penalty: float = 0.0
    nim_seed: int = 0
    nim_stream: bool = True
    nim_timeout: int = 120

    prompt_yaml_path: Path = DEFAULT_PROMPT_YAML
    terminology_yaml_path: Path = DEFAULT_TERMINOLOGY_YAML

    phoenix_enabled: bool = True
    phoenix_project_name: str = "Rag_eval"
    phoenix_collector_endpoint: str | None = None
    phoenix_protocol: Literal["http/protobuf", "grpc"] | None = None
    phoenix_batch: bool = False
    phoenix_api_key: str = Field(default="", repr=False)
    phoenix_verbose: bool = False

    @property
    def api_key_configured(self) -> bool:
        return bool(self.nim_api_key and self.nim_api_key.strip())


@lru_cache(maxsize=1)
def get_settings() -> QueryPreprocessorSettings:
    return QueryPreprocessorSettings()

# LOADING THE PROMPT AND TERMINOLOGY YAML FILES TO THE SETTINGS 
# OBJECT IS HANDLED IN HERE
def load_prompt_templates(
    path: Path | None = None,
    section: str = "query_preprocessing",
) -> dict[str, str]:
    """Load prompt templates for a section from configs/prompt.yaml."""
    target = path or DEFAULT_PROMPT_YAML
    data: dict[str, Any] = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
    block = data.get(section)
    if not isinstance(block, dict) or "system" not in block:
        raise ValueError(f"Invalid prompt YAML at {target}: missing '{section}.system'")
    result = {"system": str(block["system"]).strip()}
    if "human" in block:
        result["human"] = str(block["human"]).strip()
    return result


def load_terminology(path: Path | None = None) -> tuple[list[str], dict[str, str]]:
    """Load canonical protected terms and typo alias mappings from configs/terminology.yaml."""
    target = path or DEFAULT_TERMINOLOGY_YAML
    data: dict[str, Any] = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
    canonical = [str(term).strip() for term in data.get("canonical_terms", []) if str(term).strip()]
    aliases = {
        str(k).strip().lower(): str(v).strip()
        for k, v in (data.get("typo_aliases", {}) or {}).items()
        if str(k).strip() and str(v).strip()
    }
    return canonical, aliases
