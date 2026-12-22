"""Offline and live GPU tests for the BAAI/bge-reranker-v2-m3 FastAPI service."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

MODULE_ROOT = Path(__file__).resolve().parents[2] / "services/reranking/bge_reranker"
if str(MODULE_ROOT) not in sys.path:
    sys.path.insert(0, str(MODULE_ROOT))

from services.reranking.bge_reranker.src.app import create_app  # noqa: E402
from services.reranking.bge_reranker.src.config import BgeRerankerSettings  # noqa: E402
from services.reranking.bge_reranker.src.model import BgeRerankerEngine  # noqa: E402


class _MockEngine:
    model_id = "BAAI/bge-reranker-v2-m3"
    device = "cuda"
    dtype_name = "float16"
    is_loaded = False

    def load(self) -> None:
        self.is_loaded = True

    def rank(self, query: str, passages: list[str]) -> list[dict[str, Any]]:
        # Rank passages mentioning "PagedAttention" highest
        scored = [
            (idx, 5.0 if "PagedAttention" in p else -1.0)
            for idx, p in enumerate(passages)
        ]
        scored.sort(key=lambda x: (-x[1], x[0]))
        return [
            {"index": idx, "logit": logit, "score": 0.99 if logit > 0 else 0.27}
            for idx, logit in scored
        ]


def test_bge_health_and_rerank_offline():
    engine = _MockEngine()
    app = create_app(
        engine=engine,
        settings=BgeRerankerSettings(preload_on_startup=True, endpoint_api_key=""),
    )
    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["loaded"] is True
        assert h.json()["device"] == "cuda"

        res = client.post(
            "/rerank",
            json={
                "model": "BAAI/bge-reranker-v2-m3",
                "query": {"text": "How does PagedAttention work?"},
                "passages": [
                    {"text": "Cooking pasta requires boiling water."},
                    {"text": "PagedAttention partitions the KV cache into blocks."},
                ],
            },
        )
        assert res.status_code == 200
        body = res.json()
        assert body["rankings"][0]["index"] == 1
        assert body["rankings"][0]["logit"] > body["rankings"][1]["logit"]


def test_bge_optional_api_key_auth():
    app = create_app(
        engine=_MockEngine(),
        settings=BgeRerankerSettings(preload_on_startup=False, endpoint_api_key="secret-bge"),
    )
    with TestClient(app) as client:
        unauth = client.post(
            "/rerank",
            json={"query": {"text": "test"}, "passages": [{"text": "abc"}]},
        )
        assert unauth.status_code == 401

        ok = client.post(
            "/rerank",
            json={"query": {"text": "test"}, "passages": [{"text": "abc"}]},
            headers={"X-API-Key": "secret-bge"},
        )
        assert ok.status_code == 200


@pytest.mark.live
def test_live_bge_reranker_v2_m3_on_gpu():
    engine = BgeRerankerEngine(
        settings=BgeRerankerSettings(use_fp16=True, batch_size=16, max_length=512)
    )
    app = create_app(
        engine=engine,
        settings=BgeRerankerSettings(preload_on_startup=True),
    )
    with TestClient(app) as client:
        h = client.get("/health").json()
        print("\nLIVE BGE HEALTH:", h)
        assert h["loaded"] is True

        res = client.post(
            "/rerank",
            json={
                "model": "BAAI/bge-reranker-v2-m3",
                "query": {"text": "How does PagedAttention manage KV cache in vLLM?"},
                "passages": [
                    {"text": "Bananas are a good source of potassium."},
                    {"text": "vLLM uses PagedAttention to partition the KV cache into non-contiguous memory blocks."},
                    {"text": "Apache HTTP Server is a web server."},
                ],
            },
        )
        assert res.status_code == 200
        rankings = res.json()["rankings"]
        print("LIVE BGE RANKINGS:", rankings)
        assert rankings[0]["index"] == 1
        assert rankings[0]["logit"] > rankings[1]["logit"]
