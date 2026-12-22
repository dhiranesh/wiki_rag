"""Offline and live CUDA GPU tests for the bge-m3-FP16.gguf FastAPI embedding service."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

MODULE_ROOT = Path(__file__).resolve().parents[2] / "services/embeddings/bge_m3"
if str(MODULE_ROOT) not in sys.path:
    sys.path.insert(0, str(MODULE_ROOT))

from services.embeddings.bge_m3.src.app import create_app  # noqa: E402
from services.embeddings.bge_m3.src.config import BgeM3EmbeddingSettings  # noqa: E402
from services.embeddings.bge_m3.src.model import BgeM3GgufEngine  # noqa: E402


class _MockEmbeddingEngine:
    model_name = "gpustack/bge-m3-GGUF (bge-m3-FP16.gguf)"
    device = "cuda"
    dtype_name = "float16"
    embedding_dim = 1024
    is_loaded = False

    def load(self) -> None:
        self.is_loaded = True

    def encode(self, texts: list[str], normalize: bool = True) -> list[list[float]]:
        out = []
        for idx, _t in enumerate(texts):
            vec = [0.0] * 1024
            vec[idx % 1024] = 1.0
            out.append(vec)
        return out


def test_bge_m3_endpoints_offline():
    app = create_app(
        engine=_MockEmbeddingEngine(),
        settings=BgeM3EmbeddingSettings(preload_on_startup=True, endpoint_api_key=""),
    )
    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["loaded"] is True
        assert h.json()["dimensions"] == 1024

        r1 = client.post("/embed", json={"texts": ["hello", "world"], "normalize": True})
        assert r1.status_code == 200
        b1 = r1.json()
        assert b1["dimensions"] == 1024
        assert len(b1["embeddings"]) == 2
        assert len(b1["embeddings"][0]) == 1024

        r2 = client.post("/v1/embeddings", json={"input": "single text"})
        assert r2.status_code == 200
        b2 = r2.json()
        assert b2["object"] == "list"
        assert len(b2["data"]) == 1
        assert len(b2["data"][0]["embedding"]) == 1024


def test_bge_m3_optional_api_key():
    app = create_app(
        engine=_MockEmbeddingEngine(),
        settings=BgeM3EmbeddingSettings(preload_on_startup=False, endpoint_api_key="embed-secret"),
    )
    with TestClient(app) as client:
        assert client.post("/embed", json={"texts": ["x"]}).status_code == 401
        ok = client.post("/embed", json={"texts": ["x"]}, headers={"X-API-Key": "embed-secret"})
        assert ok.status_code == 200


@pytest.mark.live
def test_live_bge_m3_fp16_gguf_on_gpu():
    engine = BgeM3GgufEngine(settings=BgeM3EmbeddingSettings(use_fp16=True, batch_size=16))
    app = create_app(
        engine=engine,
        settings=BgeM3EmbeddingSettings(preload_on_startup=True),
    )
    with TestClient(app) as client:
        health = client.get("/health").json()
        print("\nLIVE BGE-M3 HEALTH:", health)
        assert health["loaded"] is True
        assert health["dimensions"] == 1024

        sentences = [
            "That is a happy person",
            "That is a very happy person",
            "Today is a sunny day",
        ]
        res = client.post("/embed", json={"texts": sentences, "normalize": True})
        assert res.status_code == 200
        embs = res.json()["embeddings"]
        assert len(embs) == 3
        assert all(len(v) == 1024 for v in embs)

        def _dot(a: list[float], b: list[float]) -> float:
            return sum(x * y for x, y in zip(a, b))

        # Normalized unit vectors + semantic similarity sanity check
        norm0 = math.sqrt(_dot(embs[0], embs[0]))
        sim_happy = _dot(embs[0], embs[1])
        sim_sunny = _dot(embs[0], embs[2])
        print(f"norm={norm0:.4f} | sim(happy, very happy)={sim_happy:.4f} | sim(happy, sunny)={sim_sunny:.4f}")
        assert abs(norm0 - 1.0) < 1e-3
        assert sim_happy > sim_sunny
