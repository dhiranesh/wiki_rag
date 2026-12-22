"""End-to-end 7-stage parallel RAG pipeline orchestrator with full Arize Phoenix tracing."""

from __future__ import annotations

import logging
import math
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from opentelemetry import context as otel_context

from backend.config import BackendConfig, get_backend_config
from .connectors import (
    QwenEmbedderAdapter,
    PgvectorRetriever,
    HybridRetrieverProtocol,
    EmbedderProtocol,
    QueryPreprocessorProtocol,
    RerankerProtocol,
    build_default_preprocessor,
    build_reranker_chain,
)
from .expander import AdjacentSegmentExpander
from .merger import QueryResultMerger
from backend.models import (
    RetrievalCandidate,
    MergedChunk,
    RagQueryRequest,
    RagQueryResponse,
    RerankedCandidate,
    SubqueryItem,
    SubqueryRetrievalResult,
)
from backend.tracing import (
    init_phoenix_tracing,
    phoenix_session_context,
    safe_json_preview,
    set_retrieval_documents_attributes,
    set_span_session_id,
    start_oi_span,
)

logger = logging.getLogger(__name__)


class BackendRagPipeline:
    """Connects Query_preprocessing -> Qwen3-VL -> PostgreSQL hybrid -> Rerank/CrossEncoder -> AdjacentChunks -> Merge/Assembly -> LLM."""

    def __init__(
        self,
        config: BackendConfig | None = None,
        preprocessor: QueryPreprocessorProtocol | None = None,
        embedder: EmbedderProtocol | None = None,
        retriever: HybridRetrieverProtocol | None = None,
        rerankers: list[RerankerProtocol] | None = None,
        expander: AdjacentSegmentExpander | None = None,
    ) -> None:
        self.config = config or get_backend_config()
        self._preprocessor = preprocessor
        self._preprocessing_lock = threading.RLock()
        self.embedder = embedder or QwenEmbedderAdapter(self.config)
        self.retriever = retriever or PgvectorRetriever(self.config)
        self.rerankers = (
            rerankers if rerankers is not None else build_reranker_chain(self.config)
        )
        self.expander = expander or AdjacentSegmentExpander(
            retriever=self.retriever,
            neighbor_window=self.config.neighbor_window,
        )
        self.merger = QueryResultMerger(multi_hit_bonus=self.config.multi_hit_bonus)

        if self.config.phoenix_enabled:
            init_phoenix_tracing(
                project_name=self.config.phoenix_project_name,
                endpoint=self.config.phoenix_collector_endpoint,
                batch=self.config.phoenix_batch,
                protocol=self.config.phoenix_protocol,
                api_key=self.config.phoenix_api_key or None,
                verbose=self.config.phoenix_verbose,
                enabled=self.config.phoenix_enabled,
            )

    @property
    def preprocessor(self) -> QueryPreprocessorProtocol:
        if self._preprocessor is None:
            self._preprocessor = build_default_preprocessor(
                disable_thinking=self.config.nim_disable_thinking,
                openrouter_api_key=self.config.openrouter_api_key,
                openrouter_base_url=self.config.openrouter_base_url,
                openrouter_model=self.config.openrouter_model,
                nim_timeout=self.config.nim_timeout,
                phoenix_enabled=self.config.phoenix_enabled,
            )
        return self._preprocessor

    def reset_session(self, session_id: str) -> None:
        state_mgr = getattr(self.preprocessor, "state_manager", None)
        if state_mgr is not None and hasattr(state_mgr, "reset_session"):
            state_mgr.reset_session(session_id)

    def _rerank_subquery(
        self,
        subq: SubqueryItem,
        candidates: list[RetrievalCandidate],
        top_n: int,
        parent_otel_ctx: Any = None,
    ) -> SubqueryRetrievalResult:
        token = otel_context.attach(parent_otel_ctx) if parent_otel_ctx is not None else None
        t0 = time.perf_counter()
        try:
            with start_oi_span(
                "backend.rerank.subquery",
                "RERANKER",
                attributes={
                    "rag.query_id": subq.id,
                    "input.value": subq.query,
                    "reranker.input_count": len(candidates),
                    "reranker.top_n": top_n,
                },
            ) as span:
                if not candidates:
                    return SubqueryRetrievalResult(
                        query_id=subq.id,
                        query_text=subq.query,
                        raw_hits_count=0,
                        reranked=[],
                        rerank_method="no_candidates",
                    )

                # Only extracted segment text, including textual table rows and
                # image descriptions; no raw image pixels or embedding vectors.
                max_chars = self.config.rerank_max_passage_chars
                passages = [c.document[:max_chars].strip() for c in candidates]
                scores: list[float] | None = None
                reranker_used = "rrf_score_fallback"

                # Stage 4b: Cross-Encoder Scoring child span
                t_ce = time.perf_counter()
                with start_oi_span(
                    "backend.cross_encoder.score",
                    "RERANKER",
                    attributes={
                        "rag.query_id": subq.id,
                        "reranker.query": subq.query,
                        "reranker.top_k": top_n,
                        "input.value": safe_json_preview(
                            {
                                "query": subq.query,
                                "passages_count": len(passages),
                                "candidate_ids": [c.id for c in candidates[:15]],
                            }
                        ),
                    },
                ) as ce_span:
                    for reranker in self.rerankers:
                        try:
                            candidate_scores = reranker.score(subq.query, passages)
                            if (candidate_scores and len(candidate_scores) == len(candidates)
                                    and all(math.isfinite(score) for score in candidate_scores)):
                                scores = candidate_scores
                                reranker_used = getattr(
                                    reranker, "model_name", type(reranker).__name__
                                )
                                break
                        except Exception as exc:
                            logger.warning(
                                "Reranker %s failed for subquery %s: %s",
                                type(reranker).__name__,
                                subq.id,
                                exc,
                            )

                    if scores is None:
                        if self.config.rerank_required:
                            raise RuntimeError("Required text cross-encoder failed or is unavailable")
                        # Rescale RRF into its theoretical 0..1 range for fallback.
                        scores = [c.hybrid_score * 30.5 for c in candidates]

                    ce_ms = round((time.perf_counter() - t_ce) * 1000.0, 2)
                    if ce_span is not None:
                        ce_span.set_attribute("reranker.model_name", reranker_used)
                        ce_span.set_attribute("perf.duration_ms", ce_ms)
                        ce_span.set_attribute(
                            "output.value",
                            safe_json_preview(
                                [
                                    {
                                        "id": c.id,
                                        "vector_score": c.vector_score,
                                        "cross_encoder_score": round(float(sc), 6),
                                    }
                                    for c, sc in zip(candidates[:15], scores[:15])
                                ]
                            ),
                        )

                reranked = [
                    RerankedCandidate(
                        **cand.model_dump(),
                        query_id=subq.id,
                        rerank_score=round(float(sc), 6),
                    )
                    for cand, sc in zip(candidates, scores)
                ]
                reranked.sort(key=lambda r: (r.rerank_score, r.vector_score), reverse=True)
                top_reranked = reranked[:top_n]
                if span is not None:
                    span.set_attribute("reranker.model_name", reranker_used)
                    span.set_attribute("reranker.output_count", len(top_reranked))
                    span.set_attribute(
                        "perf.duration_ms", round((time.perf_counter() - t0) * 1000.0, 2)
                    )
                    span.set_attribute(
                        "output.value",
                        safe_json_preview(
                            [
                                {
                                    "id": r.id,
                                    "doc_id": r.doc_id,
                                    "chunk_index": r.chunk_index,
                                    "rerank_score": r.rerank_score,
                                    "vector_score": r.vector_score,
                                    "text_preview": r.document[:160],
                                }
                                for r in top_reranked
                            ]
                        ),
                    )
                    set_retrieval_documents_attributes(
                        span,
                        [
                            {
                                "id": r.id,
                                "content": r.document,
                                "score": r.rerank_score,
                                "metadata": {
                                    **r.metadata,
                                    "vector_score": r.vector_score,
                                    "rerank_score": r.rerank_score,
                                },
                            }
                            for r in top_reranked
                        ],
                    )
                return SubqueryRetrievalResult(
                    query_id=subq.id,
                    query_text=subq.query,
                    raw_hits_count=len(candidates),
                    reranked=top_reranked,
                    rerank_method="rrf_fallback" if reranker_used == "rrf_score_fallback" else "cross_encoder",
                    reranker_model=None if reranker_used == "rrf_score_fallback" else reranker_used,
                )
        finally:
            if token is not None:
                otel_context.detach(token)

    def _assemble_context(
        self,
        original_query: str,
        chunks: list[MergedChunk],
    ) -> tuple[str, dict[int, dict[str, Any]]]:
        """Build citation-numbered context bundle and citation_map from merged chunks."""
        context_lines: list[str] = []
        citation_map: dict[int, dict[str, Any]] = {}
        for idx, ch in enumerate(chunks, start=1):
            span_label = ch.chunk_span or str(ch.chunk_index)
            context_lines.append(
                f"[{idx}] (source={ch.source_file}, doc_id={ch.doc_id}, chunks={span_label}, pages={ch.metadata.get('page_numbers')})\n"
                f"{ch.document}"
            )
            citation_map[idx] = {
                "id": ch.id,
                "doc_id": ch.doc_id,
                "source_file": ch.source_file,
                "chunk_index": ch.chunk_index,
                "chunk_span": span_label,
                "merge_score": ch.merge_score,
                "metadata": ch.metadata,
                "matched_query_ids": ch.matched_query_ids,
            }
        assembled_context = "\n\n".join(context_lines)
        return assembled_context, citation_map

    def _synthesize_answer(
        self,
        original_query: str,
        chunks: list[MergedChunk],
        assembled_context: str | None = None,
    ) -> str:
        api_key = self.config.effective_nim_key
        or_key = self.config.openrouter_api_key.strip()
        if (not api_key and not or_key) or not chunks:
            return ""

        from yukta import AgentConfig, SystemPrompt, create_agent
        from yukta.core.Clients import RemoteEndpointClient

        if assembled_context is None:
            assembled_context, _ = self._assemble_context(original_query, chunks)

        human_prompt = f"Question: {original_query}\n\nContext:\n{assembled_context}"
        system_text = (
            "Answer the user question using ONLY the provided context passages. "
            "Cite sources inline as [1], [2], etc. If the context does not contain "
            "enough information, say so clearly."
        )
        system_prompt = SystemPrompt("backend_rag_system", system_text)

        def _invoke_with_client(client: Any, timeout_s: int) -> str:
            agent = create_agent(
                name="BackendRagSynthesisAgent",
                system_prompt=system_prompt,
                llm_client=client,
                config=AgentConfig(
                    temperature=self.config.nim_temperature,
                    timeout=timeout_s,
                    enable_logging=False,
                    enable_memory_logging=False,
                    auto_save_chat=False,
                    auto_save_chat_history=False,
                    verbose=False,
                ),
            )
            result = agent.run(human_prompt)
            if isinstance(result, dict):
                if result.get("success") is False:
                    raise RuntimeError(result.get("error") or "Yukta agent synthesis failed.")
                text = str(result.get("response", "")).strip()
            else:
                text = str(getattr(result, "response", result)).strip()
            text = re.sub(
                r"<(?:thought|think)>.*?</(?:thought|think)>",
                "",
                text,
                flags=re.DOTALL | re.IGNORECASE,
            ).strip()
            if not text:
                raise RuntimeError("Yukta agent synthesis returned an empty response.")
            return text

        if api_key:
            extra: dict[str, Any] = {}
            if self.config.nim_disable_thinking:
                extra["chat_template_kwargs"] = {"enable_thinking": False}
            nim_client = RemoteEndpointClient(
                model_name=self.config.nim_model,
                base_url=self.config.nim_base_url,
                api_key=api_key,
                endpoint=self.config.nim_endpoint,
                temperature=self.config.nim_temperature,
                max_tokens=self.config.nim_max_tokens,
                stream=False,
                timeout=self.config.nim_timeout,
                **extra,
            )
            try:
                return _invoke_with_client(nim_client, self.config.nim_timeout)
            except Exception as exc:
                logger.warning("NIM synthesis failed (%s); trying OpenRouter fallback.", exc)
                if not or_key:
                    raise

        or_client = RemoteEndpointClient(
            model_name=self.config.openrouter_model.strip(),
            base_url=self.config.openrouter_base_url.rstrip("/"),
            api_key=or_key,
            endpoint="/chat/completions",
            temperature=self.config.nim_temperature,
            max_tokens=max(self.config.nim_max_tokens, 2048),
            stream=False,
            timeout=60,
        )
        return _invoke_with_client(or_client, 60)

    def run(self, request: RagQueryRequest) -> RagQueryResponse:
        t0 = time.perf_counter()
        set_span_session_id(request.session_id)

        with phoenix_session_context(request.session_id):
            with start_oi_span(
                "backend.rag_pipeline",
                "CHAIN",
                attributes={
                    "session.id": request.session_id,
                    "input.value": request.query,
                    "rag.generate_answer": request.generate_answer,
                },
            ) as root_span:
                # Stage 1: Query Preprocessing
                t_qp = time.perf_counter()
                with start_oi_span(
                    "backend.query_preprocessing",
                    "CHAIN",
                    attributes={"input.value": request.query, "session.id": request.session_id},
                ) as qp_span:
                    with self._preprocessing_lock:
                        preprocessed = self.preprocessor.preprocess(
                            query=request.query, session_id=request.session_id
                        )
                    qp_ms = (time.perf_counter() - t_qp) * 1000.0
                    decomposed = [
                        SubqueryItem(id=d.id, query=d.query)
                        for d in getattr(preprocessed, "decomposed_queries", [])
                        if getattr(d, "query", "").strip()
                    ]
                    if not decomposed:
                        decomposed = [SubqueryItem(id="q1", query=preprocessed.structured_query)]
                    if qp_span is not None:
                        qp_span.set_attribute("qp.subquery_count", len(decomposed))
                        qp_span.set_attribute(
                            "qp.provider",
                            getattr(self.preprocessor, "last_provider_used", "nim"),
                        )
                        qp_span.set_attribute("perf.duration_ms", round(qp_ms, 2))
                        qp_span.set_attribute(
                            "output.value",
                            safe_json_preview(
                                {
                                    "original_query": preprocessed.original_query,
                                    "structured_query": preprocessed.structured_query,
                                    "decomposed_queries": [d.model_dump() for d in decomposed],
                                }
                            ),
                        )

                # Stage 2: Parallel / Batched Embedding
                t_emb = time.perf_counter()
                query_texts = [s.query for s in decomposed]
                with start_oi_span(
                    "backend.embedding",
                    "EMBEDDING",
                    attributes={
                        "embedding.model_name": "Qwen3-VL-Embedding-2B",
                        "embedding.query_count": len(decomposed),
                        "embedding.device": self.config.embedding_device,
                        "input.value": safe_json_preview(query_texts),
                    },
                ) as emb_span:
                    embeddings = self.embedder.embed_queries(query_texts)
                    emb_ms = (time.perf_counter() - t_emb) * 1000.0
                    if emb_span is not None:
                        emb_span.set_attribute("perf.duration_ms", round(emb_ms, 2))
                        if embeddings:
                            emb_span.set_attribute("embedding.dim", len(embeddings[0]))
                        emb_span.set_attribute(
                            "output.value",
                            safe_json_preview(
                                [
                                    {
                                        "query_id": subq.id,
                                        "dim": len(vec),
                                        "l2_norm": round(math.sqrt(sum(x * x for x in vec)), 6),
                                        "preview_5d": [round(float(x), 6) for x in vec[:5]],
                                    }
                                    for subq, vec in zip(decomposed, embeddings)
                                ]
                            ),
                        )

                # Stage 3: Parallel PostgreSQL hybrid Vector Search
                t_db = time.perf_counter()
                top_k = request.top_k or self.config.retrieval_top_k
                with start_oi_span(
                    "backend.hybrid_search",
                    "RETRIEVER",
                    attributes={
                        "retriever.profile": self.config.embedding_profile,
                        "retriever.subquery_count": len(decomposed),
                        "retriever.top_k": top_k,
                        "input.value": safe_json_preview([d.model_dump() for d in decomposed]),
                    },
                ) as db_span:
                    candidates_by_qid = self.retriever.search_parallel(
                        subqueries=decomposed,
                        embeddings=embeddings,
                        top_k=top_k,
                    )
                    db_ms = (time.perf_counter() - t_db) * 1000.0
                    if db_span is not None:
                        total_hits = sum(len(v) for v in candidates_by_qid.values())
                        db_span.set_attribute("retriever.total_hits", total_hits)
                        db_span.set_attribute("perf.duration_ms", round(db_ms, 2))
                        db_span.set_attribute(
                            "output.value",
                            safe_json_preview(
                                {
                                    qid: {
                                        "hits_count": len(hits),
                                        "top_ids": [h.id for h in hits[:5]],
                                    }
                                    for qid, hits in candidates_by_qid.items()
                                }
                            ),
                        )

                # Stage 4: Parallel Per-Subquery Reranking + Cross-Encoder
                t_rr = time.perf_counter()
                top_n = request.rerank_top_n or self.config.rerank_top_n
                parent_ctx = otel_context.get_current()
                with start_oi_span(
                    "backend.rerank",
                    "RERANKER",
                    attributes={
                        "reranker.subquery_count": len(decomposed),
                        "reranker.top_n": top_n,
                        "input.value": safe_json_preview(
                            {qid: len(cands) for qid, cands in candidates_by_qid.items()}
                        ),
                    },
                ) as rr_span:
                    if len(decomposed) == 1:
                        subquery_results = [
                            self._rerank_subquery(
                                decomposed[0],
                                candidates_by_qid.get(decomposed[0].id, []),
                                top_n,
                                parent_ctx,
                            )
                        ]
                    else:
                        workers = min(self.config.max_workers, len(decomposed))
                        with ThreadPoolExecutor(max_workers=workers) as pool:
                            futures = [
                                pool.submit(
                                    self._rerank_subquery,
                                    subq,
                                    candidates_by_qid.get(subq.id, []),
                                    top_n,
                                    parent_ctx,
                                )
                                for subq in decomposed
                            ]
                            subquery_results = [fut.result() for fut in futures]
                    rr_ms = (time.perf_counter() - t_rr) * 1000.0
                    if rr_span is not None:
                        rr_span.set_attribute("perf.duration_ms", round(rr_ms, 2))
                        rr_span.set_attribute(
                            "output.value",
                            safe_json_preview(
                                [
                                    {
                                        "query_id": sr.query_id,
                                        "reranked_count": len(sr.reranked),
                                        "top_ids": [r.id for r in sr.reranked],
                                    }
                                    for sr in subquery_results
                                ]
                            ),
                        )

                # Stage 5: Adjacent Chunk Expansion
                t_exp = time.perf_counter()
                subquery_results, neighbors_fetched = self.expander.expand(subquery_results)
                exp_ms = (time.perf_counter() - t_exp) * 1000.0

                # Stage 6a: Query Merging & Deduplication
                t_merge = time.perf_counter()
                merged_top_k = request.merged_top_k or self.config.merged_top_k
                input_chunks_count = sum(len(sr.reranked) for sr in subquery_results)
                with start_oi_span(
                    "backend.query_merge",
                    "CHAIN",
                    attributes={
                        "merge.subquery_count": len(subquery_results),
                        "merge.input_chunks_count": input_chunks_count,
                        "merge.target_top_k": merged_top_k,
                        "input.value": safe_json_preview(
                            [
                                {
                                    "query_id": sr.query_id,
                                    "ids": [r.id for r in sr.reranked],
                                }
                                for sr in subquery_results
                            ]
                        ),
                    },
                ) as merge_span:
                    merged_chunks = self.merger.merge(
                        subquery_results=subquery_results,
                        top_k=merged_top_k,
                    )
                    merge_ms = (time.perf_counter() - t_merge) * 1000.0
                    if merge_span is not None:
                        merge_span.set_attribute("merge.output_chunks_count", len(merged_chunks))
                        merge_span.set_attribute(
                            "merge.dedup_removed_count",
                            max(0, input_chunks_count - len(merged_chunks)),
                        )
                        merge_span.set_attribute("perf.duration_ms", round(merge_ms, 2))
                        merge_span.set_attribute(
                            "output.value",
                            safe_json_preview(
                                [
                                    {
                                        "id": m.id,
                                        "doc_id": m.doc_id,
                                        "chunk_span": m.chunk_span or str(m.chunk_index),
                                        "merge_score": m.merge_score,
                                        "hit_count": m.hit_count,
                                        "matched_query_ids": m.matched_query_ids,
                                    }
                                    for m in merged_chunks
                                ]
                            ),
                        )

                # Stage 6b: Context Assembly
                t_asm = time.perf_counter()
                with start_oi_span(
                    "backend.context_assembly",
                    "CHAIN",
                    attributes={
                        "assembly.merged_chunks_count": len(merged_chunks),
                        "input.value": safe_json_preview([m.id for m in merged_chunks]),
                    },
                ) as asm_span:
                    assembled_context, citation_map = self._assemble_context(
                        preprocessed.original_query, merged_chunks
                    )
                    asm_ms = (time.perf_counter() - t_asm) * 1000.0
                    if asm_span is not None:
                        asm_span.set_attribute("assembly.citation_count", len(citation_map))
                        asm_span.set_attribute("assembly.char_count", len(assembled_context))
                        asm_span.set_attribute(
                            "assembly.approx_tokens", max(0, len(assembled_context) // 4)
                        )
                        asm_span.set_attribute("perf.duration_ms", round(asm_ms, 2))
                        asm_span.set_attribute("output.value", assembled_context[:4000])

                # Stage 7: Optional Grounded Answer Synthesis
                answer = ""
                llm_ms = 0.0
                if request.generate_answer:
                    t_llm = time.perf_counter()
                    with start_oi_span(
                        "backend.llm_synthesis",
                        "LLM",
                        attributes={
                            "llm.model_name": self.config.nim_model,
                            "llm.context_chunks": len(merged_chunks),
                            "input.value": (
                                f"Question: {preprocessed.original_query}\n\n"
                                f"Context:\n{assembled_context[:3500]}"
                            ),
                        },
                    ) as llm_span:
                        answer = self._synthesize_answer(
                            preprocessed.original_query,
                            merged_chunks,
                            assembled_context=assembled_context,
                        )
                        llm_ms = (time.perf_counter() - t_llm) * 1000.0
                        if llm_span is not None:
                            llm_span.set_attribute("output.value", answer[:4000])
                            llm_span.set_attribute("perf.duration_ms", round(llm_ms, 2))

                total_ms = (time.perf_counter() - t0) * 1000.0
                timings = {
                    "query_preprocessing_ms": round(qp_ms, 2),
                    "embedding_ms": round(emb_ms, 2),
                    "hybrid_search_ms": round(db_ms, 2),
                    "rerank_ms": round(rr_ms, 2),
                    "adjacent_chunks_ms": round(exp_ms, 2),
                    "merge_ms": round(merge_ms, 2),
                    "context_assembly_ms": round(asm_ms, 2),
                    "llm_synthesis_ms": round(llm_ms, 2),
                    "total_ms": round(total_ms, 2),
                }
                if root_span is not None:
                    root_span.set_attribute("rag.subquery_count", len(decomposed))
                    root_span.set_attribute("rag.neighbors_fetched", neighbors_fetched)
                    root_span.set_attribute("rag.merged_chunks_count", len(merged_chunks))
                    for k, v in timings.items():
                        root_span.set_attribute(f"perf.{k}", v)
                    root_span.set_attribute(
                        "output.value",
                        answer[:2000] if answer else assembled_context[:2000],
                    )

                return RagQueryResponse(
                    original_query=preprocessed.original_query,
                    structured_query=preprocessed.structured_query,
                    decomposed_queries=decomposed,
                    subquery_results=subquery_results,
                    merged_chunks=merged_chunks,
                    assembled_context=assembled_context,
                    citation_map=citation_map,
                    answer=answer,
                    timings_ms=timings,
                )
