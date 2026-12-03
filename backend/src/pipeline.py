"""End-to-end parallel RAG pipeline orchestrator for the backend."""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor

from .config import BackendConfig, get_backend_config
from .connectors import (
    BgeM3EmbedderAdapter,
    ChromaRetriever,
    ChromaRetrieverProtocol,
    EmbedderProtocol,
    QueryPreprocessorProtocol,
    RerankerProtocol,
    build_default_preprocessor,
    build_reranker_chain,
)
from .merger import QueryResultMerger
from .models import (
    ChromaCandidate,
    MergedChunk,
    RagQueryRequest,
    RagQueryResponse,
    RerankedCandidate,
    SubqueryItem,
    SubqueryRetrievalResult,
)

logger = logging.getLogger(__name__)


class BackendRagPipeline:
    """Connects Query_preprocessing -> bge-m3-embedding -> ChromaDB -> Rerank & Merge."""

    def __init__(
        self,
        config: BackendConfig | None = None,
        preprocessor: QueryPreprocessorProtocol | None = None,
        embedder: EmbedderProtocol | None = None,
        retriever: ChromaRetrieverProtocol | None = None,
        rerankers: list[RerankerProtocol] | None = None,
    ) -> None:
        self.config = config or get_backend_config()
        self._preprocessor = preprocessor
        self.embedder = embedder or BgeM3EmbedderAdapter(self.config)
        self.retriever = retriever or ChromaRetriever(self.config)
        self.rerankers = (
            rerankers if rerankers is not None else build_reranker_chain(self.config)
        )
        self.merger = QueryResultMerger(multi_hit_bonus=self.config.multi_hit_bonus)

    @property
    def preprocessor(self) -> QueryPreprocessorProtocol:
        if self._preprocessor is None:
            self._preprocessor = build_default_preprocessor()
        return self._preprocessor

    def reset_session(self, session_id: str) -> None:
        state_mgr = getattr(self.preprocessor, "state_manager", None)
        if state_mgr is not None and hasattr(state_mgr, "reset_session"):
            state_mgr.reset_session(session_id)

    def _rerank_subquery(
        self,
        subq: SubqueryItem,
        candidates: list[ChromaCandidate],
        top_n: int,
    ) -> SubqueryRetrievalResult:
        if not candidates:
            return SubqueryRetrievalResult(
                query_id=subq.id,
                query_text=subq.query,
                raw_hits_count=0,
                reranked=[],
            )

        max_chars = self.config.rerank_max_passage_chars
        passages = [c.document[:max_chars].strip() for c in candidates]
        scores: list[float] | None = None

        for reranker in self.rerankers:
            try:
                candidate_scores = reranker.score(subq.query, passages)
                if candidate_scores and len(candidate_scores) == len(candidates):
                    scores = candidate_scores
                    break
            except Exception as exc:
                logger.warning(
                    "Reranker %s failed for subquery %s: %s",
                    type(reranker).__name__,
                    subq.id,
                    exc,
                )

        if scores is None:
            scores = [c.vector_score for c in candidates]

        reranked = [
            RerankedCandidate(
                **cand.model_dump(),
                query_id=subq.id,
                rerank_score=round(float(sc), 6),
            )
            for cand, sc in zip(candidates, scores)
        ]
        reranked.sort(key=lambda r: (r.rerank_score, r.vector_score), reverse=True)
        return SubqueryRetrievalResult(
            query_id=subq.id,
            query_text=subq.query,
            raw_hits_count=len(candidates),
            reranked=reranked[:top_n],
        )

    def _synthesize_answer(self, original_query: str, chunks: list[MergedChunk]) -> str:
        api_key = self.config.effective_nim_key
        if not api_key or not chunks:
            return ""

        from yukta import AgentConfig, SystemPrompt, create_agent
        from yukta.core.Clients import RemoteEndpointClient

        context_lines = [
            f"[{idx}] (source={ch.source_file}, doc_id={ch.doc_id}, chunk={ch.chunk_index})\n{ch.document}"
            for idx, ch in enumerate(chunks, start=1)
        ]
        human_prompt = (
            f"Question: {original_query}\n\n"
            f"Context:\n" + "\n\n".join(context_lines)
        )

        client = RemoteEndpointClient(
            model_name=self.config.nim_model,
            base_url=self.config.nim_base_url,
            api_key=api_key,
            endpoint=self.config.nim_endpoint,
            temperature=self.config.nim_temperature,
            max_tokens=self.config.nim_max_tokens,
            stream=False,
            timeout=self.config.nim_timeout,
        )
        agent = create_agent(
            name="BackendRagSynthesisAgent",
            system_prompt=SystemPrompt(
                "backend_rag_system",
                "Answer the user question using ONLY the provided context passages. "
                "Cite sources inline as [1], [2], etc. If the context does not contain "
                "enough information, say so clearly.",
            ),
            llm_client=client,
            config=AgentConfig(
                temperature=self.config.nim_temperature,
                timeout=self.config.nim_timeout,
                enable_logging=False,
                enable_memory_logging=False,
                auto_save_chat=False,
                auto_save_chat_history=False,
                verbose=False,
            ),
        )
        result = agent.run(human_prompt)
        if isinstance(result, dict):
            return str(result.get("response", "")).strip()
        return str(getattr(result, "response", result)).strip()

    def run(self, request: RagQueryRequest) -> RagQueryResponse:
        t0 = time.perf_counter()

        # Stage 1: Query Preprocessing
        t_qp = time.perf_counter()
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

        # Stage 2: Parallel / Batched Embedding
        t_emb = time.perf_counter()
        embeddings = self.embedder.embed_queries([s.query for s in decomposed])
        emb_ms = (time.perf_counter() - t_emb) * 1000.0

        # Stage 3: Parallel ChromaDB Vector Search
        t_db = time.perf_counter()
        candidates_by_qid = self.retriever.search_parallel(
            subqueries=decomposed,
            embeddings=embeddings,
            top_k=request.top_k or self.config.chroma_top_k,
        )
        db_ms = (time.perf_counter() - t_db) * 1000.0

        # Stage 4: Parallel Per-Subquery Reranking
        t_rr = time.perf_counter()
        top_n = request.rerank_top_n or self.config.rerank_top_n
        if len(decomposed) == 1:
            subquery_results = [
                self._rerank_subquery(
                    decomposed[0],
                    candidates_by_qid.get(decomposed[0].id, []),
                    top_n,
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
                    )
                    for subq in decomposed
                ]
                subquery_results = [fut.result() for fut in futures]
        rr_ms = (time.perf_counter() - t_rr) * 1000.0

        # Stage 5: Query Merging & Deduplication
        t_merge = time.perf_counter()
        merged_chunks = self.merger.merge(
            subquery_results=subquery_results,
            top_k=request.merged_top_k or self.config.merged_top_k,
        )
        merge_ms = (time.perf_counter() - t_merge) * 1000.0

        # Stage 6: Optional Grounded Answer Synthesis
        answer = ""
        llm_ms = 0.0
        if request.generate_answer:
            t_llm = time.perf_counter()
            answer = self._synthesize_answer(preprocessed.original_query, merged_chunks)
            llm_ms = (time.perf_counter() - t_llm) * 1000.0

        total_ms = (time.perf_counter() - t0) * 1000.0
        return RagQueryResponse(
            original_query=preprocessed.original_query,
            structured_query=preprocessed.structured_query,
            decomposed_queries=decomposed,
            subquery_results=subquery_results,
            merged_chunks=merged_chunks,
            answer=answer,
            timings_ms={
                "query_preprocessing_ms": round(qp_ms, 2),
                "embedding_ms": round(emb_ms, 2),
                "chroma_search_ms": round(db_ms, 2),
                "rerank_ms": round(rr_ms, 2),
                "merge_ms": round(merge_ms, 2),
                "llm_synthesis_ms": round(llm_ms, 2),
                "total_ms": round(total_ms, 2),
            },
        )
