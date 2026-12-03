"""Deterministic spelling and technical terminology normalization pre-pass."""

from __future__ import annotations

import re
from pathlib import Path

from .config import load_terminology
from .tracing import trace_chain


class TerminologyNormalizer:
    """Applies dictionary-based typo fixes while protecting canonical technical identifiers."""

    def __init__(
        self,
        canonical_terms: list[str] | None = None,
        typo_aliases: dict[str, str] | None = None,
        terminology_path: Path | None = None,
    ) -> None:
        if canonical_terms is None or typo_aliases is None:
            loaded_terms, loaded_aliases = load_terminology(terminology_path)
            canonical_terms = loaded_terms if canonical_terms is None else canonical_terms
            typo_aliases = loaded_aliases if typo_aliases is None else typo_aliases

        self.canonical_terms: list[str] = list(dict.fromkeys(canonical_terms))
        self.typo_aliases: dict[str, str] = dict(typo_aliases)

        # Ensure every canonical term normalizes to its exact canonical casing.
        merged_rules: dict[str, str] = {term.lower(): term for term in self.canonical_terms}
        merged_rules.update(self.typo_aliases)

        # Longest match first prevents partial overrides (e.g. "gpu cagra" before "cagra").
        sorted_keys = sorted(merged_rules.keys(), key=len, reverse=True)
        self._patterns: list[tuple[re.Pattern[str], str]] = [
            (re.compile(rf"(?<!\w){re.escape(key)}(?!\w)", flags=re.IGNORECASE), merged_rules[key])
            for key in sorted_keys
        ]

    @trace_chain(name="TerminologyNormalizer.normalize")
    def normalize(self, query: str) -> str:
        """Normalize known technical typos and restore canonical casing."""
        cleaned = " ".join(query.strip().split())
        if not cleaned:
            return ""
        result = cleaned
        for pattern, replacement in self._patterns:
            result = pattern.sub(replacement, result)
        return result

    def detect_canonical_terms(self, text: str) -> list[str]:
        """Return canonical technical terms present in text (order-preserving)."""
        found: list[str] = []
        for term in self.canonical_terms:
            pattern = re.compile(rf"(?<!\w){re.escape(term)}(?!\w)", flags=re.IGNORECASE)
            if pattern.search(text) and term not in found:
                found.append(term)
        return found
