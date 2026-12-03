"""Steps 3 & 4: Conditional Milvus neighbor lookup, same-article guardrail, and contiguous merging."""

from __future__ import annotations

import logging
from collections import defaultdict
from typing import Any, Protocol

from ._tracing_bridge import start_oi_span
from .config import RagPipelineSettings, get_rag_settings
from .models import AnchorHit, DiskannCandidate, MergedBlock, RetrievedRow

logger = logging.getLogger(__name__)

_OUTPUT_FIELDS = ["id", "title", "url", "text", "text_part_1", "text_part_2", "text_part_3"]


class BaseScalarStore(Protocol):
    """Protocol for batch scalar lookup by integer IDs."""

    def fetch_by_ids(self, ids: list[int]) -> list[RetrievedRow]:
        """Fetch rows matching the given primary-key IDs."""


class MilvusScalarStore:
    """Milvus client.query wrapper fetching split text fields for anchor + neighbor IDs."""

    def __init__(
        self,
        uri: str,
        collection_name: str,
        token: str = "",
        client: Any = None,
    ) -> None:
        self.uri = uri
        self.collection_name = collection_name
        self.token = token
        self._client = client

    def _get_client(self) -> Any:
        if self._client is None:
            from pymilvus import MilvusClient

            kwargs: dict[str, Any] = {"uri": self.uri}
            if self.token.strip():
                kwargs["token"] = self.token.strip()
            self._client = MilvusClient(**kwargs)
        return self._client

    def fetch_by_ids(self, ids: list[int]) -> list[RetrievedRow]:
        if not ids:
            return []
        unique_ids = sorted(set(ids))
        client = self._get_client()
        raw_rows = client.query(
            collection_name=self.collection_name,
            filter=f"id in {unique_ids}",
            output_fields=_OUTPUT_FIELDS,
        )
        return [RetrievedRow.model_validate(r) for r in raw_rows]


def reconstruct_row_text(row: RetrievedRow) -> str:
    """Join split text fields in exact order without inventing whitespace."""
    parts = (row.text, row.text_part_1, row.text_part_2, row.text_part_3)
    return "".join(p for p in parts if p)


def same_article_match(anchor: AnchorHit, neighbor: RetrievedRow) -> bool:
    """Discard cross-article neighbors at shard boundaries."""
    anchor_url = anchor.url.strip()
    neighbor_url = neighbor.url.strip()
    if anchor_url and neighbor_url:
        return anchor_url == neighbor_url
    anchor_title = anchor.title.strip().lower()
    neighbor_title = neighbor.title.strip().lower()
    return bool(anchor_title and neighbor_title and anchor_title == neighbor_title)


def _article_key(url: str, title: str) -> tuple[str, str]:
    return (url.strip(), title.strip())


class NeighborExpander:
    """Expands 5-8 anchor hits via conditional id±1 lookup and merges contiguous spans."""

    def __init__(
        self,
        settings: RagPipelineSettings | None = None,
        scalar_store: BaseScalarStore | None = None,
    ) -> None:
        self.settings = settings or get_rag_settings()
        self._scalar_store = scalar_store

    def _get_store(self) -> BaseScalarStore | None:
        if self._scalar_store is not None:
            return self._scalar_store
        if not self.settings.milvus_enabled:
            return None
        return MilvusScalarStore(
            uri=self.settings.milvus_uri,
            collection_name=self.settings.milvus_collection_name,
            token=self.settings.milvus_token,
        )

    def _fetch_rows(
        self,
        fetch_ids: list[int],
        anchors: list[AnchorHit],
        raw_candidates: list[DiskannCandidate] | None,
    ) -> dict[int, RetrievedRow]:
        rows_by_id: dict[int, RetrievedRow] = {}

        # Pre-seed from incoming DiskANN candidates (covers offline/pre-hydrated mode).
        for cand in raw_candidates or []:
            if cand.id in fetch_ids:
                rows_by_id[cand.id] = RetrievedRow(
                    id=cand.id,
                    title=cand.title,
                    url=cand.url,
                    text=cand.text,
                    text_part_1=cand.text_part_1,
                    text_part_2=cand.text_part_2,
                    text_part_3=cand.text_part_3,
                )
        for anchor in anchors:
            rows_by_id.setdefault(
                anchor.id,
                RetrievedRow(id=anchor.id, title=anchor.title, url=anchor.url, text=anchor.text),
            )

        store = self._get_store()
        if store is None:
            return rows_by_id

        try:
            fetched = store.fetch_by_ids(fetch_ids)
            for row in fetched:
                rows_by_id[row.id] = row
        except Exception as exc:
            logger.warning("Milvus neighbor lookup failed (using incoming anchor text only): %s", exc)

        return rows_by_id

    def expand_and_merge(
        self,
        query_id: str,
        anchors: list[AnchorHit],
        raw_candidates: list[DiskannCandidate] | None = None,
    ) -> list[MergedBlock]:
        """Run Step 3 (neighbor lookup + guardrail) and Step 4 (contiguous merge + prefix)."""
        if not anchors:
            return []

        window = self.settings.neighbor_window
        anchor_map = {a.id: a for a in anchors}
        neighbor_to_anchors: dict[int, list[AnchorHit]] = defaultdict(list)

        for anchor in anchors:
            for offset in range(1, window + 1):
                for nid in (anchor.id - offset, anchor.id + offset):
                    if nid >= 0 and nid not in anchor_map:
                        neighbor_to_anchors[nid].append(anchor)

        fetch_ids = sorted(set(anchor_map.keys()) | set(neighbor_to_anchors.keys()))

        with start_oi_span(
            "milvus.neighbor_lookup",
            span_kind="RETRIEVER",
            attributes={
                "retriever.query_id": query_id,
                "retriever.anchor_ids": sorted(anchor_map.keys()),
                "retriever.neighbor_ids": sorted(neighbor_to_anchors.keys()),
            },
        ) as span:
            rows_by_id = self._fetch_rows(fetch_ids, anchors, raw_candidates)

            retained: dict[int, tuple[RetrievedRow, float]] = {}
            dropped_cross_article = 0

            # Always retain anchors with their rerank score.
            for aid, anchor in anchor_map.items():
                row = rows_by_id.get(aid)
                if row is not None:
                    retained[aid] = (row, anchor.rerank_score)

            # Enforce same-article guardrail on neighbors.
            for nid, linked_anchors in neighbor_to_anchors.items():
                row = rows_by_id.get(nid)
                if row is None:
                    continue
                matched = [a for a in linked_anchors if same_article_match(a, row)]
                if not matched:
                    dropped_cross_article += 1
                    continue
                best_score = max(a.rerank_score for a in matched)
                retained[nid] = (row, best_score)

            if span is not None:
                span.set_attribute("retriever.retained_count", len(retained))
                span.set_attribute("retriever.dropped_cross_article", dropped_cross_article)

        return self._merge_contiguous_blocks(query_id, retained)

    def _merge_contiguous_blocks(
        self,
        query_id: str,
        retained: dict[int, tuple[RetrievedRow, float]],
    ) -> list[MergedBlock]:
        grouped: dict[tuple[str, str], list[tuple[int, RetrievedRow, float]]] = defaultdict(list)
        for row_id, (row, score) in retained.items():
            grouped[_article_key(row.url, row.title)].append((row_id, row, score))

        merged_blocks: list[MergedBlock] = []
        for (url, title), items in grouped.items():
            items.sort(key=lambda x: x[0])

            runs: list[list[tuple[int, RetrievedRow, float]]] = []
            for item in items:
                if runs and item[0] == runs[-1][-1][0] + 1:
                    runs[-1].append(item)
                else:
                    runs.append([item])

            for run in runs:
                start_id = run[0][0]
                end_id = run[-1][0]
                best_score = max(x[2] for x in run)
                body = "\n\n".join(
                    text for text in (reconstruct_row_text(x[1]) for x in run) if text
                )
                header = f"[Article: {title} | IDs: {start_id}-{end_id}]"
                merged_blocks.append(
                    MergedBlock(
                        query_id=query_id,
                        title=title,
                        url=url,
                        start_id=start_id,
                        end_id=end_id,
                        rerank_score=best_score,
                        text=body,
                        formatted_text=f"{header}\n{body}",
                    )
                )

        return merged_blocks
