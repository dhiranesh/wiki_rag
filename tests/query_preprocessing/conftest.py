"""Pytest defaults for Query_preprocessing offline tests."""

from __future__ import annotations

import os
import sys
from pathlib import Path

MODULE_ROOT = Path(__file__).resolve().parents[2] / "services/query_preprocessing"
if str(MODULE_ROOT) not in sys.path:
    sys.path.insert(0, str(MODULE_ROOT))

# Prevent offline unit tests from exporting spans to a live Phoenix collector by default.
os.environ.setdefault("PHOENIX_ENABLED", "false")

from services.query_preprocessing.src.config import get_settings  # noqa: E402

get_settings.cache_clear()
