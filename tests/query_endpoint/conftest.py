"""Pytest defaults for endpoint_expose offline tests."""

from __future__ import annotations

import os
import sys
from pathlib import Path

ENDPOINT_ROOT = Path(__file__).resolve().parents[2] / "services/query_preprocessing/endpoint"
WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
for p in (ENDPOINT_ROOT, WORKSPACE_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

# Prevent offline API tests from exporting spans to a live Phoenix collector by default.
os.environ.setdefault("PHOENIX_ENABLED", "false")

from services.query_preprocessing.src.config import get_settings  # noqa: E402
from services.query_preprocessing.endpoint.src.config import get_endpoint_settings  # noqa: E402

get_settings.cache_clear()
get_endpoint_settings.cache_clear()
