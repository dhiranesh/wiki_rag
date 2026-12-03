"""Arize Phoenix (Rag_eval) OpenInference tracing bridge for the unified RAG backend."""

from __future__ import annotations

import contextlib
import sys
from pathlib import Path
from typing import Any, Iterator

BACKEND_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = BACKEND_ROOT.parent
YUKTA_ROOT = WORKSPACE_ROOT / "yukta"

for _path in (WORKSPACE_ROOT, YUKTA_ROOT):
    if _path.exists() and str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from Query_preprocessing.src.tracing import (  # noqa: E402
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


__all__ = [
    "get_phoenix_tracer",
    "init_phoenix_tracing",
    "is_tracing_active",
    "phoenix_session_context",
    "reset_phoenix_tracing",
    "set_span_session_id",
    "shutdown_phoenix_tracing",
    "start_oi_span",
    "trace_chain",
]
