"""Step 2: Cross-Encoder reranking (NVIDIA NIM nemotron-3.5-rerank-8b + local fallback)."""

from __future__ import annotations

import logging
from typing import Any, Protocol

import requests

from ._tracing_bridge import start_oi_span
from .config import RagPipelineSettings, get_rag_settings
from .models import AnchorHit, DiskannCandidate

logger = logging.getLogger(__name__)


class BaseReranker(Protocol):
    """Protocol for scoring (query, passage) pairs."""

    model_name: str

    def score(self, query: str, passages: list[str]) -> list[float]:
        """Return relevance scores aligned 1:1 with passages."""


class HttpCrossEncoderReranker:
    """Shared HTTP client for NIM-compatible rerank endpoints (bge-reranker & NVIDIA NIM)."""

    def __init__(
        self,
        endpoint_url: str,
        model_name: str,
        api_key: str = "",
        timeout: int = 30,
        session: requests.Session | None = None,
    ) -> None:
        self.api_key = api_key.strip()
        self.endpoint_url = endpoint_url
        self.model_name = model_name
        self.timeout = timeout
        self._session = session or requests.Session()

    def score(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []

        payload = {
            "model": self.model_name,
            "query": {"text": query},
            "passages": [{"text": p} for p in passages],
        }
        headers = {
            "Accept": "application/json",
            "Content-Type": "application/json",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        resp = self._session.post(
            self.endpoint_url,
            headers=headers,
            json=payload,
            timeout=self.timeout,
        )
        resp.raise_for_status()
        body: dict[str, Any] = resp.json()

        scores = [float("-inf")] * len(passages)
        for item in body.get("rankings") or []:
            idx = int(item["index"])
            val = item.get("logit", item.get("score", 0.0))
            if 0 <= idx < len(scores):
                scores[idx] = float(val)
        return scores


class BgeEndpointReranker(HttpCrossEncoderReranker):
    """Primary local BAAI/bge-reranker-v2-m3 FastAPI endpoint client."""

    def __init__(
        self,
        endpoint_url: str = "http://127.0.0.1:8002/rerank",
        model_name: str = "BAAI/bge-reranker-v2-m3",
        api_key: str = "",
        timeout: int = 30,
        session: requests.Session | None = None,
    ) -> None:
        super().__init__(
            endpoint_url=endpoint_url,
            model_name=model_name,
            api_key=api_key,
            timeout=timeout,
            session=session,
        )


class NimCrossEncoderReranker(HttpCrossEncoderReranker):
    """NVIDIA NIM Cross-Encoder client for nvidia/nemotron-3.5-rerank-8b."""

    def __init__(
        self,
        api_key: str,
        endpoint_url: str = "https://ai.api.nvidia.com/v1/retrieval/nvidia/nemotron-3.5-rerank-8b/reranking",
        model_name: str = "nvidia/nemotron-3.5-rerank-8b",
        timeout: int = 30,
        session: requests.Session | None = None,
    ) -> None:
        if not api_key.strip():
            raise ValueError("NIM API key is required for NimCrossEncoderReranker.")
        super().__init__(
            endpoint_url=endpoint_url,
            model_name=model_name,
            api_key=api_key,
            timeout=timeout,
            session=session,
        )


class LocalCrossEncoderReranker:
    """Local sentence-transformers CrossEncoder fallback."""

    def __init__(self, model_name: str = "BAAI/bge-reranker-base") -> None:
        self.model_name = model_name
        self._model: Any = None

    def _get_model(self) -> Any:
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name)
        return self._model

    def score(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        model = self._get_model()
        pairs = [(query, p) for p in passages]
        raw_scores = model.predict(pairs)
        return [float(s) for s in raw_scores]


def format_rerank_passage(candidate: DiskannCandidate, max_chars: int = 1800) -> str:
    """Format '{title} — {text}' bounded to max_chars for fast cross-encoder scoring."""
    title = candidate.title.strip()
    text = candidate.text.strip()
    combined = f"{title} — {text}" if title else text
    if len(combined) <= max_chars:
        return combined
    return combined[:max_chars].rstrip()


class CrossEncoderService:
    """Scores external DiskANN Top-50 candidates and returns Top 5-8 AnchorHits."""

    def __init__(
        self,
        settings: RagPipelineSettings | None = None,
        primary_reranker: BaseReranker | None = None,
        fallback_reranker: BaseReranker | None = None,
    ) -> None:
        self.settings = settings or get_rag_settings()
        self._primary = primary_reranker
        self._fallback = fallback_reranker

    def _resolve_rerankers(self) -> list[BaseReranker]:
        if self._primary is not None:
            return [r for r in (self._primary, self._fallback) if r is not None]

        rerankers: list[BaseReranker] = []
        mode = self.settings.rerank_backend
        api_key = self.settings.effective_rerank_api_key

        if mode in ("bge_endpoint", "auto") and self.settings.bge_rerank_url.strip():
            rerankers.append(
                BgeEndpointReranker(
                    endpoint_url=self.settings.bge_rerank_url.strip(),
                    model_name=self.settings.bge_rerank_model,
                    api_key=self.settings.bge_rerank_api_key,
                    timeout=self.settings.bge_rerank_timeout,
                )
            )
        if mode in ("nim", "auto") and api_key:
            rerankers.append(
                NimCrossEncoderReranker(
                    api_key=api_key,
                    endpoint_url=self.settings.nim_rerank_url,
                    model_name=self.settings.nim_rerank_model,
                    timeout=self.settings.nim_rerank_timeout,
                )
            )
        if mode in ("local", "auto"):
            rerankers.append(
                self._fallback
                or LocalCrossEncoderReranker(model_name=self.settings.local_cross_encoder_model)
            )

        if not rerankers:
            raise RuntimeError(
                "No reranker configured: set NIM_API_KEY/NIM_RERANK_API_KEY or rerank_backend='local'."
            )
        return rerankers

    def _score_with_fallback(self, query_text: str, passages: list[str]) -> tuple[list[float], str]:
        last_exc: Exception | None = None
        for reranker in self._resolve_rerankers():
            try:
                return reranker.score(query_text, passages), reranker.model_name
            except Exception as exc:
                last_exc = exc
                logger.warning("Reranker %s failed (%s); trying fallback if available.", reranker.model_name, exc)
        raise RuntimeError(f"All cross-encoder rerankers failed: {last_exc}") from last_exc

    def rerank_candidates(
        self,
        query_id: str,
        query_text: str,
        candidates: list[DiskannCandidate],
        top_k: int | None = None,
    ) -> list[AnchorHit]:
        """Score candidates for one subquery and return top_k AnchorHits descending."""
        if not candidates:
            return []

        k = top_k or self.settings.top_k_anchors
        passages = [
            format_rerank_passage(c, max_chars=self.settings.rerank_max_passage_chars)
            for c in candidates
        ]

        with start_oi_span(
            "cross_encoder.rerank",
            span_kind="RERANKER",
            attributes={
                "input.value": query_text,
                "reranker.query_id": query_id,
                "reranker.candidate_count": len(candidates),
                "reranker.top_k": k,
            },
        ) as span:
            scores, model_used = self._score_with_fallback(query_text, passages)
            scored = [
                AnchorHit(
                    query_id=query_id,
                    id=cand.id,
                    title=cand.title,
                    url=cand.url,
                    text=cand.text,
                    vector_score=cand.score,
                    rerank_score=float(score),
                )
                for cand, score in zip(candidates, scores)
            ]
            scored.sort(key=lambda h: (-h.rerank_score, h.id))
            anchors = scored[:k]

            if span is not None:
                span.set_attribute("reranker.model_name", model_used)
                span.set_attribute("reranker.anchor_ids", [a.id for a in anchors])
                span.set_attribute("output.value", f"Selected {len(anchors)} anchors")
            return anchors
