"""Thread-safe CUDA fp16 embedding engine loading weights directly from bge-m3-FP16.gguf."""

from __future__ import annotations

import logging
import re
import threading
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from .config import BgeM3EmbeddingSettings, get_embedding_settings

logger = logging.getLogger(__name__)

_BLK_RE = re.compile(r"^blk\.(\d+)\.(.+)$")
_BLK_WEIGHT_MAP = {
    "attn_q.weight": "encoder.layer.{i}.attention.self.query.weight",
    "attn_q.bias": "encoder.layer.{i}.attention.self.query.bias",
    "attn_k.weight": "encoder.layer.{i}.attention.self.key.weight",
    "attn_k.bias": "encoder.layer.{i}.attention.self.key.bias",
    "attn_v.weight": "encoder.layer.{i}.attention.self.value.weight",
    "attn_v.bias": "encoder.layer.{i}.attention.self.value.bias",
    "attn_output.weight": "encoder.layer.{i}.attention.output.dense.weight",
    "attn_output.bias": "encoder.layer.{i}.attention.output.dense.bias",
    "attn_output_norm.weight": "encoder.layer.{i}.attention.output.LayerNorm.weight",
    "attn_output_norm.bias": "encoder.layer.{i}.attention.output.LayerNorm.bias",
    "ffn_up.weight": "encoder.layer.{i}.intermediate.dense.weight",
    "ffn_up.bias": "encoder.layer.{i}.intermediate.dense.bias",
    "ffn_down.weight": "encoder.layer.{i}.output.dense.weight",
    "ffn_down.bias": "encoder.layer.{i}.output.dense.bias",
    "layer_output_norm.weight": "encoder.layer.{i}.output.LayerNorm.weight",
    "layer_output_norm.bias": "encoder.layer.{i}.output.LayerNorm.bias",
}


class BaseEmbeddingEngine(Protocol):
    """Protocol for 1024-d dense embedding engines."""

    model_name: str
    device: str
    dtype_name: str
    embedding_dim: int
    is_loaded: bool

    def load(self) -> None: ...

    def encode(self, texts: list[str], normalize: bool = True) -> list[list[float]]: ...


def _load_gguf_state_dict(gguf_path: Path, max_position_embeddings: int, torch_dtype: Any) -> dict[str, Any]:
    """Read FP16/FP32 tensors from bge-m3-FP16.gguf into an XLMRobertaModel state_dict."""
    import torch
    from gguf import GGUFReader

    reader = GGUFReader(str(gguf_path))
    state_dict: dict[str, Any] = {}

    for tensor in reader.tensors:
        arr = np.array(tensor.data, copy=True)
        t = torch.from_numpy(arr)
        name = tensor.name

        if name == "token_embd.weight":
            state_dict["embeddings.word_embeddings.weight"] = t.to(torch_dtype)
        elif name == "position_embd.weight":
            # XLMRoberta uses padding_idx=1 so config.max_position_embeddings is 8194 (2 + 8192).
            if t.shape[0] < max_position_embeddings:
                pad = torch.zeros((max_position_embeddings - t.shape[0], t.shape[1]), dtype=torch_dtype)
                t = torch.cat([pad, t.to(torch_dtype)], dim=0)
            state_dict["embeddings.position_embeddings.weight"] = t[:max_position_embeddings].to(torch_dtype)
        elif name == "token_types.weight":
            if t.ndim == 1:
                t = t.unsqueeze(0)
            state_dict["embeddings.token_type_embeddings.weight"] = t.to(torch_dtype)
        elif name == "token_embd_norm.weight":
            state_dict["embeddings.LayerNorm.weight"] = t.to(torch_dtype)
        elif name == "token_embd_norm.bias":
            state_dict["embeddings.LayerNorm.bias"] = t.to(torch_dtype)
        else:
            match = _BLK_RE.match(name)
            if match:
                idx, suffix = match.group(1), match.group(2)
                if suffix in _BLK_WEIGHT_MAP:
                    state_dict[_BLK_WEIGHT_MAP[suffix].format(i=idx)] = t.to(torch_dtype)

    return state_dict


class BgeM3GgufEngine:
    """Loads local bge-m3-FP16.gguf onto CUDA fp16 for 1024-d CLS-pooled embeddings."""

    def __init__(self, settings: BgeM3EmbeddingSettings | None = None) -> None:
        self.settings = settings or get_embedding_settings()
        self.model_name = self.settings.model_name
        self._lock = threading.Lock()
        self._tokenizer: Any = None
        self._model: Any = None
        self._device: str = "cpu"
        self._dtype_name: str = "float32"
        self._embedding_dim: int = 1024

    @property
    def device(self) -> str:
        return self._device

    @property
    def dtype_name(self) -> str:
        return self._dtype_name

    @property
    def embedding_dim(self) -> int:
        return self._embedding_dim

    @property
    def is_loaded(self) -> bool:
        return self._model is not None and self._tokenizer is not None

    def load(self) -> None:
        """Load tokenizer, config, and GGUF weights into GPU/CPU memory once."""
        if self.is_loaded:
            return

        with self._lock:
            if self.is_loaded:
                return

            import torch
            from transformers import AutoConfig, AutoModel, AutoTokenizer

            gguf_path = Path(self.settings.gguf_path)
            model_dir = Path(self.settings.model_dir)
            if not gguf_path.exists():
                raise FileNotFoundError(f"GGUF model file not found: {gguf_path}")

            use_cuda = torch.cuda.is_available()
            target_device = "cuda" if use_cuda else "cpu"
            use_fp16 = bool(use_cuda and self.settings.use_fp16)
            torch_dtype = torch.float16 if use_fp16 else torch.float32

            config = AutoConfig.from_pretrained(str(model_dir), local_files_only=True)
            tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
            model = AutoModel.from_config(config)

            state_dict = _load_gguf_state_dict(
                gguf_path,
                max_position_embeddings=int(config.max_position_embeddings),
                torch_dtype=torch_dtype,
            )
            missing, unexpected = model.load_state_dict(state_dict, strict=False)
            non_pooler_missing = [k for k in missing if not k.startswith("pooler.")]
            if non_pooler_missing:
                raise RuntimeError(f"Missing encoder weights from GGUF: {non_pooler_missing}")
            if unexpected:
                logger.warning("Unexpected GGUF keys ignored: %s", unexpected)

            model.to(device=target_device, dtype=torch_dtype)
            model.eval()

            self._tokenizer = tokenizer
            self._model = model
            self._device = target_device
            self._dtype_name = "float16" if use_fp16 else "float32"
            self._embedding_dim = int(config.hidden_size)
            logger.info(
                "Loaded %s (%s) on device=%s dtype=%s dim=%d",
                self.model_name,
                gguf_path.name,
                self._device,
                self._dtype_name,
                self._embedding_dim,
            )

    def encode(self, texts: list[str], normalize: bool | None = None) -> list[list[float]]:
        """Encode texts into 1024-d CLS-pooled dense embeddings."""
        if not texts:
            return []

        if not self.is_loaded:
            self.load()

        import torch
        import torch.nn.functional as F

        do_norm = self.settings.normalize_embeddings if normalize is None else normalize
        batch_size = self.settings.batch_size
        max_len = self.settings.max_length
        vectors: list[list[float]] = []

        with self._lock, torch.inference_mode():
            for start in range(0, len(texts), batch_size):
                batch = texts[start : start + batch_size]
                inputs = self._tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=max_len,
                    return_tensors="pt",
                )
                inputs = {k: v.to(self._device) for k, v in inputs.items()}
                outputs = self._model(**inputs, return_dict=True)
                # BGE-M3 dense representation uses CLS pooling + L2 normalization.
                cls_emb = outputs.last_hidden_state[:, 0]
                if do_norm:
                    cls_emb = F.normalize(cls_emb, p=2, dim=-1)
                vectors.extend(cls_emb.float().cpu().tolist())

        return vectors
