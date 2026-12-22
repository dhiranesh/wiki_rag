"""Offline-safe defaults set before any application imports during collection."""
import os

os.environ.setdefault("PHOENIX_ENABLED", "false")
