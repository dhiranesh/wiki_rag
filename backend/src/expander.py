"""Stage 5: Adjacent chunk expansion in ChromaDB (chunk_index ± neighbor_window per doc_id)."""

from __future__ import annotations

import logging
import time
from typing import Any

from .models import RerankedCandidate, SubqueryRetrievalResult
from .tracing import safe_json_preview, set_retrieval_documents_attributes, start_oi_span

logger = logging.getLogger(__name__)


class ChromaAdjacentChunkExpander:
    """Expands top reranked anchor chunks with adjacent chunks from the same doc_id."""

    def __init__(self, retriever: Any, neighbor_window: int = 1) -> None:
        self._retriever = retriever
        self.neighbor_window = max(0, int(neighbor_window))

    def _fetch_neighbors_by_doc(
        self,
        anchors: list[RerankedCandidate],
    ) -> dict[tuple[str, int], str]:
        """Fetch neighbor chunk texts keyed by (doc_id, chunk_index) from ChromaDB."""
        if self.neighbor_window <= 0 or not anchors:
            return {}
        if not hasattr(self._retriever, "get_collection"):
            return {}

        needed_by_doc: dict[str, set[int]] = {}
        for cand in anchors:
            if not cand.doc_id:
                continue
            bucket = needed_by_doc.setdefault(cand.doc_id, set())
            for offset in range(-self.neighbor_window, self.neighbor_window + 1):
                idx = cand.chunk_index + offset
                if idx >= 0:
                    bucket.add(idx)

        if not needed_by_doc:
            return {}

        try:
            col = self._retriever.get_collection()
        except Exception as exc:
            logger.warning("Adjacent chunk expander skipped (collection unavailable): %s", exc)
            return {}

        chunks_by_key: dict[tuple[str, int], str] = {}
        for doc_id, indices in needed_by_doc.items():
            try:
                raw = col.get(
                    where={
                        "$and": [
                            {"doc_id": doc_id},
                            {"chunk_index": {"$in": sorted(indices)}},
                        ]
                    },
                    include=["documents", "metadatas"],
                )
            except Exception as exc:
                logger.warning("Adjacent chunk lookup failed for doc_id=%s: %s", doc_id, exc)
                continue

            docs = raw.get("documents") or []
            metas = raw.get("metadatas") or []
            for doc_text, meta in zip(docs, metas):
                if not isinstance(meta, dict):
                    continue
                c_idx = int(meta.get("chunk_index", -1))
                if c_idx >= 0 and doc_text:
                    chunks_by_key[(doc_id, c_idx)] = str(doc_text)

        return chunks_by_key

    def expand(
        self,
        subquery_results: list[SubqueryRetrievalResult],
    ) -> tuple[list[SubqueryRetrievalResult], int]:
        """Expand each reranked anchor with ±neighbor_window chunks and trace in Phoenix."""
        t0 = time.perf_counter()
        all_anchors = [cand for sr in subquery_results for cand in sr.reranked]
        input_preview = [
            {
                "query_id": c.query_id,
                "id": c.id,
                "doc_id": c.doc_id,
                "chunk_index": c.chunk_index,
                "rerank_score": c.rerank_score,
            }
            for c in all_anchors
        ]

        with start_oi_span(
            "backend.adjacent_chunks",
            "RETRIEVER",
            attributes={
                "expander.neighbor_window": self.neighbor_window,
                "expander.anchors_count": len(all_anchors),
                "input.value": safe_json_preview(input_preview),
            },
        ) as span:
            chunks_by_key = self._fetch_neighbors_by_doc(all_anchors)
            neighbors_added_total = 0
            expanded_results: list[SubqueryRetrievalResult] = []
            output_preview: list[dict[str, Any]] = []
            span_docs: list[dict[str, Any]] = []

            for sr in subquery_results:
                new_reranked: list[RerankedCandidate] = []
                for cand in sr.reranked:
                    if self.neighbor_window <= 0 or not cand.doc_id:
                        new_reranked.append(cand)
                        continue

                    span_indices: list[int] = []
                    parts: list[str] = []
                    added = 0
                    for offset in range(-self.neighbor_window, self.neighbor_window + 1):
                        idx = cand.chunk_index + offset
                        if idx < 0:
                            continue
                        if idx == cand.chunk_index:
                            text = chunks_by_key.get((cand.doc_id, idx), cand.document)
                        else:
                            text = chunks_by_key.get((cand.doc_id, idx), "")
                            if text:
                                added += 1
                        if text:
                            span_indices.append(idx)
                            parts.append(text.strip())

                    merged_text = "\n".join(parts) if parts else cand.document
                    span_str = (
                        f"{min(span_indices)}..{max(span_indices)}"
                        if span_indices
                        else str(cand.chunk_index)
                    )
                    neighbors_added_total += added
                    updated = cand.model_copy(
                        update={
                            "document": merged_text,
                            "adjacent_chunks_added": added,
                            "chunk_span": span_str,
                        }
                    )
                    new_reranked.append(updated)
                    output_preview.append(
                        {
                            "query_id": updated.query_id,
                            "id": updated.id,
                            "doc_id": updated.doc_id,
                            "chunk_span": updated.chunk_span,
                            "adjacent_chunks_added": updated.adjacent_chunks_added,
                            "text_preview": updated.document[:200],
                        }
                    )
                    span_docs.append(
                        {
                            "id": updated.id,
                            "content": updated.document,
                            "score": updated.rerank_score,
                            "metadata": {
                                "doc_id": updated.doc_id,
                                "source_file": updated.source_file,
                                "chunk_span": updated.chunk_span,
                                "adjacent_chunks_added": updated.adjacent_chunks_added,
                            },
                        }
                    )

                expanded_results.append(
                    SubqueryRetrievalResult(
                        query_id=sr.query_id,
                        query_text=sr.query_text,
                        raw_hits_count=sr.raw_hits_count,
                        reranked=new_reranked,
                    )
                )

            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            if span is not None:
                span.set_attribute("expander.neighbors_fetched", neighbors_added_total)
                span.set_attribute("perf.duration_ms", elapsed_ms)
                span.set_attribute("output.value", safe_json_preview(output_preview))
                set_retrieval_documents_attributes(span, span_docs)

            return expanded_results, neighbors_added_total
