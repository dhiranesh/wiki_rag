"""Tests for Stage 2 two-phase per-subquery assembly, sandwich ordering, and global citation_map."""

from __future__ import annotations

from src.assembler import TokenCounter, TwoPhaseContextAssembler
from src.config import RagPipelineSettings
from src.models import DecomposedSubquery, MergedBlock


def _blk(qid: str, title: str, url: str, start: int, end: int, score: float, text: str) -> MergedBlock:
    return MergedBlock(
        query_id=qid,
        title=title,
        url=url,
        start_id=start,
        end_id=end,
        rerank_score=score,
        text=text,
        formatted_text=f"[Article: {title} | IDs: {start}-{end}]\n{text}",
    )


def test_per_subquery_ordering_multi_span_bonus_and_sandwich():
    assembler = TwoPhaseContextAssembler(
        settings=RagPipelineSettings(phoenix_enabled=False, multi_span_bonus=0.05)
    )
    blocks = [
        _blk("q1", "ArtA", "https://wiki/a", 20, 21, 0.80, "A2"),
        _blk("q1", "ArtA", "https://wiki/a", 5, 6, 0.88, "A1"),   # ArtA group = 0.88 + 0.05 = 0.93
        _blk("q1", "ArtB", "https://wiki/b", 1, 2, 0.90, "B1"),   # ArtB group = 0.90
        _blk("q1", "ArtC", "https://wiki/c", 1, 2, 0.70, "C1"),   # ArtC group = 0.70
    ]

    ranked = assembler.order_subquery_blocks(blocks)
    # ArtA (0.93) sorts spans by start_id (5, then 20), then ArtB (0.90), then ArtC (0.70)
    assert [(r, b.title, b.start_id) for r, b in ranked] == [
        (1, "ArtA", 5),
        (2, "ArtA", 20),
        (3, "ArtB", 1),
        (4, "ArtC", 1),
    ]

    packed, _ = assembler.pack_subquery_blocks("q1", ranked, budget_tokens=4000)
    sandwiched = assembler.apply_sandwich_order(packed)
    # Sandwich puts rank #1 first, #3 and #4 in middle, #2 last
    assert [r for r, _b, _t in sandwiched] == [1, 3, 4, 2]


def test_global_citation_ids_are_continuous_across_subqueries_and_trimmed_at_sentence():
    settings = RagPipelineSettings(
        phoenix_enabled=False,
        model_context_limit=1800,
        reserved_output_tokens=200,
        safety_margin_tokens=50,
        min_partial_block_tokens=120,
    )
    assembler = TwoPhaseContextAssembler(settings=settings, token_counter=TokenCounter())

    long_text = (
        "First complete sentence about PagedAttention memory blocks. "
        "Second complete sentence explaining virtual KV cache tables. "
        + ("Extra trailing detail that exceeds tight context budget. " * 40)
    )

    assembled = assembler.assemble(
        original_query="Explain PagedAttention and continuous batching.",
        decomposed_queries=[
            DecomposedSubquery(id="q1", query="How does PagedAttention work?"),
            DecomposedSubquery(id="q2", query="How does continuous batching work?"),
        ],
        blocks_by_query={
            "q1": [
                _blk("q1", "vLLM", "https://wiki/vllm", 10, 12, 0.95, "Short core fact."),
                _blk("q1", "PagedAttention", "https://wiki/pa", 1, 2, 0.85, long_text),
            ],
            "q2": [
                _blk("q2", "Batching", "https://wiki/cb", 40, 41, 0.91, "Iteration-level scheduling improves throughput."),
            ],
        },
        system_prompt_text="System rules.",
    )

    # Continuous 1..N global citation IDs across q1 and q2
    cite_ids = sorted(assembled.global_citation_map.keys())
    assert cite_ids == list(range(1, len(cite_ids) + 1))
    assert assembled.global_citation_map[cite_ids[0]].query_id == "q1"
    assert assembled.global_citation_map[cite_ids[-1]].query_id == "q2"
    assert '<subquery_context query_id="q1"' in assembled.evidence_bundle_xml
    assert '<subquery_context query_id="q2"' in assembled.evidence_bundle_xml
    assert assembled.token_budget.used_context_tokens <= assembled.token_budget.max_context_budget
