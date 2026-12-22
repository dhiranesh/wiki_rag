"""Unit tests for deterministic technical terminology normalization."""

from __future__ import annotations

import sys
from pathlib import Path

MODULE_ROOT = Path(__file__).resolve().parents[2] / "services/query_preprocessing"
if str(MODULE_ROOT) not in sys.path:
    sys.path.insert(0, str(MODULE_ROOT))

from services.query_preprocessing.src.normalizer import TerminologyNormalizer  # noqa: E402


def test_fixes_plan_example_typos_and_preserves_casing():
    norm = TerminologyNormalizer()
    out = norm.normalize("How paged atention maneg kv cach in vllm?")
    assert "PagedAttention" in out
    assert "manage" in out
    assert "KV cache" in out
    assert "vLLM" in out


def test_preserves_valid_technical_identifiers():
    norm = TerminologyNormalizer()
    query = "Compare FlashAttention, CUDA, NVLink, RDMA, SGLang, Prefill, and Decode."
    out = norm.normalize(query)
    for term in ["FlashAttention", "CUDA", "NVLink", "RDMA", "SGLang", "Prefill", "Decode"]:
        assert term in out


def test_detect_canonical_terms_orders_and_deduplicates():
    norm = TerminologyNormalizer()
    detected = norm.detect_canonical_terms("vllm uses pagedattention and kv cache, plus vllm continuous batching")
    assert "PagedAttention" in detected
    assert "vLLM" in detected
    assert "KV cache" in detected
    assert detected.count("vLLM") == 1
