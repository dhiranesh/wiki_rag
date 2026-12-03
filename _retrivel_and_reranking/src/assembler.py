"""Stage 2: Two-phase per-subquery context assembly, sandwich ordering, and global citation mapping."""

from __future__ import annotations

import html
import logging
import re
from collections import defaultdict
from typing import Any

from ._tracing_bridge import trace_chain
from .config import RagPipelineSettings, get_rag_settings
from .models import (
    AssembledContext,
    CitationEntry,
    DecomposedSubquery,
    MergedBlock,
    TokenBudgetSummary,
)

logger = logging.getLogger(__name__)

_SENTENCE_END_RE = re.compile(r"[.!?](?:\s|$)")


class TokenCounter:
    """Measures exact token counts using the serving model tokenizer or tiktoken fallback."""

    def __init__(self, model_name: str = "") -> None:
        self._tokenizer: Any = None
        self._encoding: Any = None

        if model_name.strip():
            try:
                from transformers import AutoTokenizer

                self._tokenizer = AutoTokenizer.from_pretrained(model_name.strip(), local_files_only=True)
            except Exception as exc:
                logger.debug("HF tokenizer '%s' unavailable locally (%s); using tiktoken.", model_name, exc)

        if self._tokenizer is None:
            try:
                import tiktoken

                self._encoding = tiktoken.get_encoding("cl100k_base")
            except Exception as exc:
                logger.debug("tiktoken unavailable (%s); falling back to whitespace estimator.", exc)

    def count(self, text: str) -> int:
        if not text:
            return 0
        if self._tokenizer is not None:
            return len(self._tokenizer.encode(text, add_special_tokens=False))
        if self._encoding is not None:
            return len(self._encoding.encode(text))
        return max(1, len(text.split()))


def _format_source_xml(
    cite_id: int,
    query_id: str,
    rank: int,
    block: MergedBlock,
    body_text: str,
) -> str:
    """Serialize one <source> XML block with escaped attributes."""
    title_attr = html.escape(block.title, quote=True)
    url_attr = html.escape(block.url, quote=True)
    qid_attr = html.escape(query_id, quote=True)
    span_attr = f"{block.start_id}-{block.end_id}"
    return (
        f'    <source id="{cite_id}" query_id="{qid_attr}" title="{title_attr}" '
        f'url="{url_attr}" span_ids="{span_attr}" rank="{rank}">\n'
        f"      {body_text.replace(chr(10), chr(10) + '      ')}\n"
        f"    </source>"
    )


def _trim_to_sentence_boundary(
    block: MergedBlock,
    query_id: str,
    rank: int,
    max_tokens: int,
    counter: TokenCounter,
) -> str | None:
    """Trim block.formatted_text at the last complete sentence boundary fitting max_tokens."""
    text = block.formatted_text
    boundaries = [m.end() for m in _SENTENCE_END_RE.finditer(text)]
    if not boundaries:
        return None

    # Binary search the largest sentence prefix whose full <source> XML fits in max_tokens.
    lo, hi = 0, len(boundaries) - 1
    best_prefix: str | None = None
    while lo <= hi:
        mid = (lo + hi) // 2
        candidate = text[: boundaries[mid]].rstrip()
        xml = _format_source_xml(999, query_id, rank, block, candidate)
        if counter.count(xml) <= max_tokens:
            best_prefix = candidate
            lo = mid + 1
        else:
            hi = mid - 1
    return best_prefix


class TwoPhaseContextAssembler:
    """Executes Phase 1 (per-subquery order/pack/sandwich) and Phase 2 (global 1..N XML + citation_map)."""

    def __init__(
        self,
        settings: RagPipelineSettings | None = None,
        token_counter: TokenCounter | None = None,
    ) -> None:
        self.settings = settings or get_rag_settings()
        self.counter = token_counter or TokenCounter(self.settings.tokenizer_model_name)

    @trace_chain(name="assembler.per_subquery")
    def order_subquery_blocks(self, blocks: list[MergedBlock]) -> list[tuple[int, MergedBlock]]:
        """Step 5.1: Group by (url, title), sort spans ascending, and rank groups deterministically."""
        if not blocks:
            return []

        groups: dict[tuple[str, str], list[MergedBlock]] = defaultdict(list)
        for blk in blocks:
            groups[(blk.url.strip(), blk.title.strip())].append(blk)

        scored_groups: list[tuple[float, str, int, list[MergedBlock]]] = []
        bonus = self.settings.multi_span_bonus
        for (url, _title), spans in groups.items():
            spans.sort(key=lambda s: s.start_id)
            top_score = max(s.rerank_score for s in spans)
            group_score = top_score + bonus * max(0, len(spans) - 1)
            scored_groups.append((group_score, url, spans[0].start_id, spans))

        scored_groups.sort(key=lambda g: (-g[0], g[1], g[2]))

        ordered: list[MergedBlock] = []
        for _score, _url, _min_id, spans in scored_groups:
            ordered.extend(spans)

        return [(rank, blk) for rank, blk in enumerate(ordered, start=1)]

    def pack_subquery_blocks(
        self,
        query_id: str,
        ranked_blocks: list[tuple[int, MergedBlock]],
        budget_tokens: int,
    ) -> tuple[list[tuple[int, MergedBlock, str]], int]:
        """Step 5.2: Greedily pack ranked blocks with sentence-boundary trimming."""
        packed: list[tuple[int, MergedBlock, str]] = []
        used = 0

        for rank, blk in ranked_blocks:
            candidate_xml = _format_source_xml(999, query_id, rank, blk, blk.formatted_text)
            blk_tokens = self.counter.count(candidate_xml) + 1

            if used + blk_tokens <= budget_tokens:
                packed.append((rank, blk, blk.formatted_text))
                used += blk_tokens
                continue

            remaining = budget_tokens - used
            if remaining > self.settings.min_partial_block_tokens:
                trimmed = _trim_to_sentence_boundary(blk, query_id, rank, remaining, self.counter)
                if trimmed:
                    trimmed_xml = _format_source_xml(999, query_id, rank, blk, trimmed)
                    trimmed_tokens = self.counter.count(trimmed_xml) + 1
                    if used + trimmed_tokens <= budget_tokens:
                        packed.append((rank, blk, trimmed))
                        used += trimmed_tokens
            break

        return packed, used

    @staticmethod
    def apply_sandwich_order(
        packed: list[tuple[int, MergedBlock, str]],
    ) -> list[tuple[int, MergedBlock, str]]:
        """Step 5.3: Place rank #1 first, rank #3..#k in middle, and rank #2 last."""
        if len(packed) <= 2:
            return list(packed)
        return [packed[0], *packed[2:], packed[1]]

    @trace_chain(name="assembler.global_merge")
    def assemble(
        self,
        *,
        original_query: str,
        decomposed_queries: list[DecomposedSubquery],
        blocks_by_query: dict[str, list[MergedBlock]],
        system_prompt_text: str,
        instructions_overhead_text: str = "",
        chat_history_tokens: int = 0,
    ) -> AssembledContext:
        """Run Phase 1 per subquery and Phase 2 global 1..N citation mapping & XML serialization."""
        decomposed_lines = [
            f'    <subquery id="{html.escape(q.id, quote=True)}">{html.escape(q.query)}</subquery>'
            for q in decomposed_queries
        ]
        decomposed_queries_xml = "\n".join(decomposed_lines)

        fixed_overhead = (
            self.counter.count(system_prompt_text)
            + self.counter.count(original_query)
            + self.counter.count(decomposed_queries_xml)
            + self.counter.count(instructions_overhead_text)
            + chat_history_tokens
            + self.settings.reserved_output_tokens
            + self.settings.safety_margin_tokens
        )
        max_context_budget = max(512, self.settings.model_context_limit - fixed_overhead)

        # Reserve small wrapper overhead for <subquery_context ...></subquery_context> tags.
        wrapper_reserve = len(decomposed_queries) * 28
        pack_pool = max(256, max_context_budget - wrapper_reserve)

        # Phase 1: Order, pack (with unused-budget rollover), and sandwich-order per query_id.
        per_query_final: dict[str, list[tuple[int, MergedBlock, str]]] = {}
        remaining_pool = pack_pool
        num_queries = max(1, len(decomposed_queries))

        for idx, subq in enumerate(decomposed_queries):
            queries_left = num_queries - idx
            subquery_budget = remaining_pool // queries_left

            ranked = self.order_subquery_blocks(blocks_by_query.get(subq.id, []))
            packed, used_for_subq = self.pack_subquery_blocks(subq.id, ranked, subquery_budget)
            remaining_pool = max(0, remaining_pool - used_for_subq)
            per_query_final[subq.id] = self.apply_sandwich_order(packed)

        # Phase 2: Global sequential citation IDs (1..N) across all <subquery_context> blocks.
        global_citation_map: dict[int, CitationEntry] = {}
        subquery_xml_parts: list[str] = []
        subquery_source_counts: dict[str, int] = {}
        cite_id = 1

        for subq in decomposed_queries:
            items = per_query_final.get(subq.id, [])
            subquery_source_counts[subq.id] = len(items)
            source_blocks: list[str] = []

            for rank, blk, body_text in items:
                source_blocks.append(_format_source_xml(cite_id, subq.id, rank, blk, body_text))
                global_citation_map[cite_id] = CitationEntry(
                    citation_id=cite_id,
                    query_id=subq.id,
                    id=blk.start_id,
                    end_id=blk.end_id,
                    title=blk.title,
                    url=blk.url,
                )
                cite_id += 1

            qid_attr = html.escape(subq.id, quote=True)
            qtext_attr = html.escape(subq.query, quote=True)
            inner = "\n\n".join(source_blocks) if source_blocks else "    <!-- No matching evidence found -->"
            subquery_xml_parts.append(
                f'  <subquery_context query_id="{qid_attr}" query_text="{qtext_attr}">\n'
                f"{inner}\n"
                f"  </subquery_context>"
            )

        evidence_bundle_xml = "\n\n".join(subquery_xml_parts)
        used_context_tokens = self.counter.count(evidence_bundle_xml)

        return AssembledContext(
            decomposed_queries_xml=decomposed_queries_xml,
            evidence_bundle_xml=evidence_bundle_xml,
            last_query_id=decomposed_queries[-1].id,
            global_citation_map=global_citation_map,
            token_budget=TokenBudgetSummary(
                used_context_tokens=used_context_tokens,
                max_context_budget=max_context_budget,
                reserved_prompt_tokens=fixed_overhead,
                model_context_limit=self.settings.model_context_limit,
            ),
            subquery_source_counts=subquery_source_counts,
        )
