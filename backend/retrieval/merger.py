"""Cross-subquery deduplication, multi-hit scoring, and document-order grouping."""

from __future__ import annotations

from typing import Any

from backend.models import MergedChunk, RerankedCandidate, SubqueryRetrievalResult


class QueryResultMerger:
    """Deduplicates reranked candidates across sub-queries and aggregates relevance."""

    def __init__(self, multi_hit_bonus: float = 0.05) -> None:
        self.multi_hit_bonus = multi_hit_bonus

    def merge(
        self,
        subquery_results: list[SubqueryRetrievalResult],
        top_k: int = 15,
    ) -> list[MergedChunk]:
        by_id: dict[str, dict[str, Any]] = {}

        for sub_res in subquery_results:
            for item in sub_res.reranked:
                existing = by_id.get(item.id)
                if existing is None:
                    by_id[item.id] = {
                        "candidate": item,
                        "best_rerank_score": item.rerank_score,
                        "vector_score": item.vector_score,
                        "matched_query_ids": [sub_res.query_id],
                    }
                else:
                    if sub_res.query_id not in existing["matched_query_ids"]:
                        existing["matched_query_ids"].append(sub_res.query_id)
                    if item.rerank_score > existing["best_rerank_score"]:
                        existing["best_rerank_score"] = item.rerank_score
                    if item.vector_score > existing["vector_score"]:
                        existing["vector_score"] = item.vector_score

        merged: list[MergedChunk] = []
        for entry in by_id.values():
            cand: RerankedCandidate = entry["candidate"]
            hit_count = len(entry["matched_query_ids"])
            best_score = float(entry["best_rerank_score"])
            merge_score = best_score + self.multi_hit_bonus * (hit_count - 1)
            merged.append(
                MergedChunk(
                    id=cand.id,
                    document=cand.document,
                    metadata=cand.metadata,
                    doc_id=cand.doc_id,
                    source_file=cand.source_file,
                    chunk_index=cand.chunk_index,
                    start_char=cand.start_char,
                    end_char=cand.end_char,
                    best_rerank_score=round(best_score, 6),
                    merge_score=round(merge_score, 6),
                    vector_score=entry["vector_score"],
                    matched_query_ids=entry["matched_query_ids"],
                    hit_count=hit_count,
                    adjacent_chunks_added=cand.adjacent_chunks_added,
                    chunk_span=cand.chunk_span,
                )
            )

        merged.sort(key=lambda m: (m.merge_score, m.vector_score), reverse=True)
        selected = merged[:top_k]

        doc_rank: dict[str, float] = {}
        for chunk in selected:
            key = chunk.doc_id or chunk.id
            doc_rank[key] = max(doc_rank.get(key, float("-inf")), chunk.merge_score)

        selected.sort(
            key=lambda c: (-doc_rank[c.doc_id or c.id], c.chunk_index, -c.merge_score)
        )
        return selected
