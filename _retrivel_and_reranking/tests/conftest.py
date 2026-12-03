"""Pytest defaults for _retrivel_and_reranking offline tests."""

from __future__ import annotations

import os
import sys
from pathlib import Path

MODULE_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = MODULE_ROOT.parent
for _p in (MODULE_ROOT, WORKSPACE_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

os.environ.setdefault("PHOENIX_ENABLED", "false")

from src.config import get_rag_settings  # noqa: E402

get_rag_settings.cache_clear()
