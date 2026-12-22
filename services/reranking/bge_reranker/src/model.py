"""Text-only, thread-safe local BAAI/bge-reranker-v2-m3 cross-encoder."""

from __future__ import annotations

import logging
import math
import threading
from typing import Any, Protocol

from .config import BgeRerankerSettings, get_bge_settings

logger = logging.getLogger(__name__)


class BaseRerankEngine(Protocol):
    """Protocol for scoring (query, passages) into sorted rankings."""

    model_id: str
    device: str
    dtype_name: str
    is_loaded: bool

    def load(self) -> None: ...

    def rank(self, query: str, passages: list[str]) -> list[dict[str, Any]]: ...


class BgeRerankerEngine:
    """Loads AutoTokenizer + AutoModelForSequenceClassification once and batches safely."""

    def __init__(self, settings: BgeRerankerSettings | None = None) -> None:
        self.settings = settings or get_bge_settings()
        self.model_id = self.settings.model_id
        self._lock = threading.Lock()
        self._tokenizer: Any = None
        self._model: Any = None
        self._device: str = "cpu"
        self._dtype_name: str = "float32"

    @property
    def device(self) -> str:
        return self._device

    @property
    def dtype_name(self) -> str:
        return self._dtype_name

    @property
    def is_loaded(self) -> bool:
        return self._model is not None and self._tokenizer is not None

    @property
    def weights_available(self) -> bool:
        path = self.settings.model_path
        return (path / "config.json").is_file() and any(
            p.is_file() and p.stat().st_size > 1024 * 1024
            for pattern in ("*.safetensors", "pytorch_model*.bin") for p in path.glob(pattern)
        )

    def load(self) -> None:
        """Load tokenizer and sequence classification model into GPU/CPU memory once."""
        if self.is_loaded:
            return

        with self._lock:
            if self.is_loaded:
                return

            if not self.weights_available:
                raise FileNotFoundError(f"Local text reranker weights are missing: {self.settings.model_path}")

            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            use_cuda = torch.cuda.is_available()
            target_device = ("cuda" if use_cuda else "cpu") if self.settings.device == "auto" else self.settings.device
            if target_device == "cuda" and not use_cuda:
                raise RuntimeError("CUDA requested for text reranker but unavailable")
            use_fp16 = bool(target_device == "cuda" and self.settings.use_fp16)
            torch_dtype = torch.float16 if use_fp16 else torch.float32

            logger.info(
                "Loading %s on device=%s (dtype=%s)...",
                self.model_id,
                target_device,
                "float16" if use_fp16 else "float32",
            )
            tokenizer = AutoTokenizer.from_pretrained(str(self.settings.model_path), local_files_only=True)
            model = AutoModelForSequenceClassification.from_pretrained(
                str(self.settings.model_path),
                local_files_only=True,
                torch_dtype=torch_dtype,
            )
            model.to(target_device)
            model.eval()

            self._tokenizer = tokenizer
            self._model = model
            self._device = target_device
            self._dtype_name = "float16" if use_fp16 else "float32"
            logger.info("Loaded %s successfully on %s.", self.model_id, self._device)

    def rank(self, query: str, passages: list[str]) -> list[dict[str, Any]]:
        """Score all (query, passage) pairs and return rankings sorted descending by logit."""
        if not isinstance(query, str) or not query.strip() or any(not isinstance(p, str) for p in passages):
            raise TypeError("Cross-encoder requires a non-empty text query and text passages")
        if not passages:
            return []

        if not self.is_loaded:
            self.load()

        import torch

        logits_all: list[float] = []
        batch_size = self.settings.batch_size
        max_len = self.settings.max_length

        with self._lock, torch.inference_mode():
            for start in range(0, len(passages), batch_size):
                batch_passages = passages[start : start + batch_size]
                pairs = [[query, p] for p in batch_passages]
                inputs = self._tokenizer(
                    pairs,
                    padding=True,
                    truncation=True,
                    max_length=max_len,
                    return_tensors="pt",
                )
                inputs = {k: v.to(self._device) for k, v in inputs.items()}
                outputs = self._model(**inputs, return_dict=True)
                batch_logits = outputs.logits.view(-1).float().cpu().tolist()
                logits_all.extend(float(val) for val in batch_logits)

        rankings = [
            {
                "index": idx,
                "logit": logit,
                "score": 1.0 / (1.0 + math.exp(-max(min(logit, 60.0), -60.0))),
            }
            for idx, logit in enumerate(logits_all)
        ]
        rankings.sort(key=lambda r: (-r["logit"], r["index"]))
        return rankings
