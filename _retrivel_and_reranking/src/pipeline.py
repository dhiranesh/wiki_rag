"""End-to-end orchestrator: parallel per-subquery rerank/expand → two-phase assembly → Yukta generation."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from opentelemetry import context as otel_context

from ._tracing_bridge import (
    init_phoenix_tracing,
    phoenix_session_context,
    set_span_session_id,
    trace_chain,
)
from .assembler import TwoPhaseContextAssembler
from .config import RagPipelineSettings, get_rag_settings
from .expander import NeighborExpander
from .generator import RagAnswerGenerator
from .models import DecomposedSubquery, DiskannCandidate, MergedBlock, RagPipelineRequest, RagPipelineResponse
from .reranker import CrossEncoderService


class RagRerankAndAnswerPipeline:
    """Orchestrates external DiskANN candidates through rerank, expansion, assembly, and synthesis."""

    def __init__(
        self,
        settings: RagPipelineSettings | None = None,
        reranker_service: CrossEncoderService | None = None,
        expander: NeighborExpander | None = None,
        assembler: TwoPhaseContextAssembler | None = None,
        generator: RagAnswerGenerator | None = None,
    ) -> None:
        self.settings = settings or get_rag_settings()
        self.reranker = reranker_service or CrossEncoderService(settings=self.settings)
        self.expander = expander or NeighborExpander(settings=self.settings)
        self.assembler = assembler or TwoPhaseContextAssembler(settings=self.settings)
        self.generator = generator or RagAnswerGenerator(settings=self.settings)

        if self.settings.phoenix_enabled:
            init_phoenix_tracing(
                project_name=self.settings.phoenix_project_name,
                endpoint=self.settings.phoenix_collector_endpoint,
                batch=self.settings.phoenix_batch,
                protocol=self.settings.phoenix_protocol,
                api_key=self.settings.phoenix_api_key or None,
                verbose=self.settings.phoenix_verbose,
                enabled=self.settings.phoenix_enabled,
            )

    def _process_single_subquery(
        self,
        subquery: DecomposedSubquery,
        candidates: list[DiskannCandidate],
        top_k: int | None,
        parent_otel_ctx: Any,
    ) -> tuple[str, list[MergedBlock], float, float]:
        token = otel_context.attach(parent_otel_ctx)
        try:
            t_rerank = time.perf_counter()
            anchors = self.reranker.rerank_candidates(
                query_id=subquery.id,
                query_text=subquery.query,
                candidates=candidates,
                top_k=top_k,
            )
            rerank_ms = (time.perf_counter() - t_rerank) * 1000.0

            t_expand = time.perf_counter()
            merged = self.expander.expand_and_merge(
                query_id=subquery.id,
                anchors=anchors,
                raw_candidates=candidates,
            )
            expand_ms = (time.perf_counter() - t_expand) * 1000.0
            return subquery.id, merged, rerank_ms, expand_ms
        finally:
            otel_context.detach(token)

    @trace_chain(name="rag.per_query_fanout")
    def _run_per_query_fanout(
        self,
        decomposed_queries: list[DecomposedSubquery],
        subquery_candidates: dict[str, list[DiskannCandidate]],
        top_k: int | None,
    ) -> tuple[dict[str, list[MergedBlock]], float, float]:
        parent_ctx = otel_context.get_current()
        blocks_by_query: dict[str, list[MergedBlock]] = {}
        rerank_times: list[float] = []
        expand_times: list[float] = []

        if len(decomposed_queries) <= 1:
            for subq in decomposed_queries:
                qid, merged, r_ms, e_ms = self._process_single_subquery(
                    subq, subquery_candidates.get(subq.id, []), top_k, parent_ctx
                )
                blocks_by_query[qid] = merged
                rerank_times.append(r_ms)
                expand_times.append(e_ms)
            return blocks_by_query, sum(rerank_times), sum(expand_times)

        max_workers = min(self.settings.max_subquery_workers, len(decomposed_queries))
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = [
                pool.submit(
                    self._process_single_subquery,
                    subq,
                    subquery_candidates.get(subq.id, []),
                    top_k,
                    parent_ctx,
                )
                for subq in decomposed_queries
            ]
            for fut in futures:
                qid, merged, r_ms, e_ms = fut.result()
                blocks_by_query[qid] = merged
                rerank_times.append(r_ms)
                expand_times.append(e_ms)

        # In parallel fan-out, wall-clock stage latency is max across workers.
        return (
            blocks_by_query,
            max(rerank_times, default=0.0),
            max(expand_times, default=0.0),
        )

    @trace_chain(name="rag.rerank_and_answer")
    def run(self, request: RagPipelineRequest) -> RagPipelineResponse:
        """Execute Stage 1 (parallel rerank+expand), Stage 2 (two-phase assembly), and Stage 3 (LLM)."""
        t_total = time.perf_counter()
        set_span_session_id(request.session_id)
        with phoenix_session_context(request.session_id):
            blocks_by_query, rerank_ms, neighbor_lookup_ms = self._run_per_query_fanout(
                decomposed_queries=request.decomposed_queries,
                subquery_candidates=request.subquery_candidates,
                top_k=request.top_k_anchors,
            )

            t_asm = time.perf_counter()
            assembled = self.assembler.assemble(
                original_query=request.original_query,
                decomposed_queries=request.decomposed_queries,
                blocks_by_query=blocks_by_query,
                system_prompt_text=self.generator.system_prompt_text,
                instructions_overhead_text=self.generator.instructions_overhead_text(),
                chat_history_tokens=request.chat_history_tokens,
            )
            assembly_ms = (time.perf_counter() - t_asm) * 1000.0

            if not request.generate_answer:
                human_prompt = self.generator.render_human_prompt(
                    request.original_query, assembled
                )
                total_ms = (time.perf_counter() - t_total) * 1000.0
                return RagPipelineResponse(
                    answer="",
                    citations=[],
                    global_citation_map=assembled.global_citation_map,
                    token_budget=assembled.token_budget,
                    structured_query=request.structured_query,
                    decomposed_queries=request.decomposed_queries,
                    assembled_prompt={
                        "system": self.generator.system_prompt_text,
                        "human": human_prompt,
                    },
                    timings_ms={
                        "rerank_ms": round(rerank_ms, 2),
                        "neighbor_lookup_ms": round(neighbor_lookup_ms, 2),
                        "assembly_ms": round(assembly_ms, 2),
                        "llm_generation_ms": 0.0,
                        "total_ms": round(total_ms, 2),
                    },
                )

            t_llm = time.perf_counter()
            answer, citations, _human_prompt = self.generator.generate(
                original_query=request.original_query,
                assembled=assembled,
            )
            llm_ms = (time.perf_counter() - t_llm) * 1000.0
            total_ms = (time.perf_counter() - t_total) * 1000.0

            return RagPipelineResponse(
                answer=answer,
                citations=citations,
                global_citation_map=assembled.global_citation_map,
                token_budget=assembled.token_budget,
                structured_query=request.structured_query,
                decomposed_queries=request.decomposed_queries,
                timings_ms={
                    "rerank_ms": round(rerank_ms, 2),
                    "neighbor_lookup_ms": round(neighbor_lookup_ms, 2),
                    "assembly_ms": round(assembly_ms, 2),
                    "llm_generation_ms": round(llm_ms, 2),
                    "total_ms": round(total_ms, 2),
                },
            )


# Keep Any imported for type annotation on parent_otel_ctx without runtime overhead
from typing import Any  # noqa: E402
