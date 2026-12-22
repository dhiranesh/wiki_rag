"""Optional live integration test calling NVIDIA NIM through Yukta."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

MODULE_ROOT = Path(__file__).resolve().parents[2] / "services/query_preprocessing"
if str(MODULE_ROOT) not in sys.path:
    sys.path.insert(0, str(MODULE_ROOT))

from services.query_preprocessing.src.config import get_settings  # noqa: E402
from services.query_preprocessing.src.pipeline import preprocess_query  # noqa: E402


@pytest.mark.live
def test_live_yukta_preprocessing():
    if os.getenv("RUN_LIVE_YUKTA") != "1":
        pytest.skip("Set RUN_LIVE_YUKTA=1 to run live NVIDIA NIM test via Yukta.")
    settings = get_settings()
    if not settings.api_key_configured:
        pytest.skip("NIM_API_KEY not configured in services/query_preprocessing/.env")

    res = preprocess_query(
        "How paged atention maneg kv cach in vllm?",
        session_id="live-smoke",
    )
    assert res.original_query == "How paged atention maneg kv cach in vllm?"
    assert "PagedAttention" in res.structured_query
    assert "vLLM" in res.structured_query
    assert len(res.decomposed_queries) >= 1
    assert len(res.get_retrieval_queries()) >= 1
