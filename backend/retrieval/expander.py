"""Expand neighboring segments within the same hierarchical source chunk."""
from backend.models import SubqueryRetrievalResult
from backend.tracing import start_oi_span


class AdjacentSegmentExpander:
    def __init__(self, retriever, neighbor_window=1):
        self.retriever = retriever
        self.neighbor_window = max(0, neighbor_window)

    def expand(self, subquery_results):
        total, output = 0, []
        with start_oi_span("backend.adjacent_chunks", "RETRIEVER"):
            cache = {}
            for result in subquery_results:
                candidates = []
                for cand in result.reranked:
                    meta = cand.metadata
                    if not self.neighbor_window or "segment_index" not in meta or "chunk_id" not in meta:
                        candidates.append(cand)
                        continue
                    key = (cand.doc_id, meta["chunk_id"], meta["segment_index"])
                    if key not in cache:
                        cache[key] = self.retriever.adjacent_segments(*key, self.neighbor_window)
                    rows = cache[key]
                    if not rows:
                        candidates.append(cand)
                        continue
                    added = sum(r["segment_index"] != key[2] for r in rows)
                    total += added
                    candidates.append(cand.model_copy(update={
                        "document": "\n\n".join(r["segment_text"] for r in rows),
                        "adjacent_chunks_added": added,
                        "chunk_span": f"{key[1]}:segments {rows[0]['segment_index']}–{rows[-1]['segment_index']}",
                        "metadata": {**meta, "expanded_segment_indices": [r["segment_index"] for r in rows]},
                    }))
                output.append(result.model_copy(update={"reranked": candidates}))
        return output, total
