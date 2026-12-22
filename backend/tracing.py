"""Arize Phoenix (Rag_eval) OpenInference tracing bridge for the unified RAG backend."""

from __future__ import annotations

import contextlib
import json
import sys
from pathlib import Path
from typing import Any, Iterator

BACKEND_ROOT = Path(__file__).resolve().parent
WORKSPACE_ROOT = BACKEND_ROOT.parent
YUKTA_ROOT = WORKSPACE_ROOT / "packages" / "yukta"

for _path in (WORKSPACE_ROOT, YUKTA_ROOT):
    if _path.exists() and str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from services.query_preprocessing.src.tracing import (  # noqa: E402
    get_phoenix_tracer,
    init_phoenix_tracing,
    is_tracing_active,
    phoenix_session_context,
    reset_phoenix_tracing,
    set_span_session_id,
    shutdown_phoenix_tracing,
    trace_chain,
)


@contextlib.contextmanager
def start_oi_span(
    name: str,
    span_kind: str,
    attributes: dict[str, Any] | None = None,
) -> Iterator[Any]:
    """Open an OpenInference span with the given kind when Phoenix tracing is active."""
    if not is_tracing_active():
        yield None
        return

    tracer = get_phoenix_tracer(name)
    attrs = {"openinference.span.kind": span_kind, **(attributes or {})}
    with tracer.start_as_current_span(name, attributes=attrs) as span:
        yield span


def safe_json_preview(obj: Any, max_chars: int = 4000) -> str:
    """Serialize obj to compact JSON bounded to max_chars for Phoenix span attributes."""
    try:
        text = json.dumps(obj, ensure_ascii=False, default=str)
    except Exception:
        text = str(obj)
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3] + "..."


def set_retrieval_documents_attributes(
    span: Any,
    docs: list[dict[str, Any]],
    max_docs: int = 10,
    max_chars: int = 500,
) -> None:
    """Populate standard OpenInference retrieval.documents.{i}.document.* attributes."""
    if span is None or not docs:
        return
    for idx, doc in enumerate(docs[:max_docs]):
        prefix = f"retrieval.documents.{idx}.document"
        if doc.get("id") is not None:
            span.set_attribute(f"{prefix}.id", str(doc["id"]))
        content = str(doc.get("content") or "")
        span.set_attribute(f"{prefix}.content", content[:max_chars])
        if doc.get("score") is not None:
            span.set_attribute(f"{prefix}.score", float(doc["score"]))
        if doc.get("metadata") is not None:
            span.set_attribute(
                f"{prefix}.metadata",
                safe_json_preview(doc["metadata"], max_chars=500),
            )


__all__ = [
    "get_phoenix_tracer",
    "init_phoenix_tracing",
    "is_tracing_active",
    "phoenix_session_context",
    "reset_phoenix_tracing",
    "safe_json_preview",
    "set_retrieval_documents_attributes",
    "set_span_session_id",
    "shutdown_phoenix_tracing",
    "start_oi_span",
    "trace_chain",
]
