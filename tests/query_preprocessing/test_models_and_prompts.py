"""Unit tests for strict 3-field schemas, prompt.yaml, and terminology.yaml loading."""

from __future__ import annotations

import sys
from pathlib import Path

MODULE_ROOT = Path(__file__).resolve().parents[2] / "services/query_preprocessing"
if str(MODULE_ROOT) not in sys.path:
    sys.path.insert(0, str(MODULE_ROOT))

from services.query_preprocessing.src.config import QueryPreprocessorSettings, load_prompt_templates, load_terminology  # noqa: E402
from services.query_preprocessing.src.models import DecomposedQuery, PreprocessedQuery  # noqa: E402


def test_prompt_and_terminology_yaml_load():
    templates = load_prompt_templates()
    assert "system" in templates and "human" in templates
    assert "{original_query}" in templates["human"]
    assert "{conversation_state_json}" in templates["human"]

    terms, aliases = load_terminology()
    assert "PagedAttention" in terms
    assert "KV cache" in terms
    assert aliases["paged atention"] == "PagedAttention"
    assert "CAG" in terms and "pgvector" in terms


def test_model_yaml_and_env_override(monkeypatch):
    for key in ("NIM_MODEL", "NIM_TEMPERATURE", "NIM_MAX_TOKENS", "NIM_STREAM", "NIM_TIMEOUT"):
        monkeypatch.delenv(key, raising=False)
    settings = QueryPreprocessorSettings(_env_file=None)
    assert settings.nim_model == "z-ai/glm-5.3-flash"
    assert settings.nim_temperature == 0.1
    assert settings.nim_max_tokens == 2048
    assert settings.nim_stream is False
    monkeypatch.setenv("NIM_MODEL", "test-model")
    assert QueryPreprocessorSettings(_env_file=None).nim_model == "test-model"


def test_strict_schema_and_get_retrieval_queries():
    simple = PreprocessedQuery(
        original_query="How does it work?",
        structured_query="How does PagedAttention work in vLLM?",
        decomposed_queries=[],
    )
    assert set(simple.model_dump().keys()) == {
        "original_query",
        "structured_query",
        "decomposed_queries",
    }
    assert simple.get_retrieval_queries() == ["How does PagedAttention work in vLLM?"]

    complex_q = PreprocessedQuery(
        original_query="Explain vLLM KV cache and PagedAttention.",
        structured_query="How does vLLM manage the KV cache and how does PagedAttention work?",
        decomposed_queries=[
            DecomposedQuery(id="q1", query="How does vLLM manage the KV cache?"),
            DecomposedQuery(id="q2", query="How does PagedAttention work in vLLM?"),
            DecomposedQuery(id="q3", query="How does PagedAttention work in vLLM?"),
        ],
    )
    assert complex_q.get_retrieval_queries() == [
        "How does vLLM manage the KV cache?",
        "How does PagedAttention work in vLLM?",
    ]
