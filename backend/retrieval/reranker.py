"""Text-pair scoring adapter. No images, visual tokens, or embedding vectors."""
from __future__ import annotations

import math


def scores_in_input_order(rankings: list[dict], count: int) -> list[float]:
    """Restore original passage order and reject incomplete/non-finite rankings."""
    scores: list[float | None] = [None] * count
    for item in rankings:
        idx = item["index"]
        score = float(item["score"])
        if type(idx) is not int or not 0 <= idx < count or scores[idx] is not None:
            raise ValueError("Invalid or duplicate cross-encoder passage index")
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Invalid cross-encoder relevance score")
        scores[idx] = score
    if any(score is None for score in scores):
        raise ValueError("Missing cross-encoder passage score")
    return [float(score) for score in scores]


class TextCrossEncoderReranker:
    """Adapt the existing local BGE sequence classifier to the backend protocol."""

    def __init__(self, config, engine=None):
        if engine is None:
            from services.reranking.bge_reranker.src.config import BgeRerankerSettings
            from services.reranking.bge_reranker.src.model import BgeRerankerEngine
            engine = BgeRerankerEngine(BgeRerankerSettings(
                model_path=config.rerank_model_path, model_id=config.bge_rerank_model,
                device=config.rerank_device, batch_size=config.rerank_batch_size,
                max_length=config.rerank_max_length, preload_on_startup=False,
            ))
        self._engine = engine
        self.model_name = engine.model_id

    @property
    def is_loaded(self):
        return self._engine.is_loaded

    @property
    def weights_available(self):
        return self._engine.weights_available

    def score(self, query: str, passages: list[str]) -> list[float]:
        if not isinstance(query, str) or not query.strip() or any(not isinstance(p, str) for p in passages):
            raise TypeError("Text-only cross-encoder accepts a text query and text passages")
        if not passages:
            return []
        return scores_in_input_order(self._engine.rank(query, passages), len(passages))
