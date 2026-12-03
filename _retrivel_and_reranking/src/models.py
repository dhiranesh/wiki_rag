"""Strict Pydantic data contracts for external DiskANN input, expansion, assembly, and output."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class DecomposedSubquery(BaseModel):
    """Single decomposed subquery from Query_preprocessing."""

    model_config = ConfigDict(extra="ignore")

    id: str = Field(min_length=1)
    query: str = Field(min_length=1)


class DiskannCandidate(BaseModel):
    """External DiskANN Top-50 search hit projected with [id, title, url, text]."""

    model_config = ConfigDict(extra="ignore")

    id: int = Field(ge=0)
    title: str = Field(default="")
    url: str = Field(default="")
    text: str = Field(default="")
    score: float = 0.0

    # Optional pre-hydrated split fields for offline or pre-fetched callers
    text_part_1: str | None = None
    text_part_2: str | None = None
    text_part_3: str | None = None


class AnchorHit(BaseModel):
    """Cross-encoder scored anchor candidate (Top 5-8 per subquery)."""

    query_id: str
    id: int
    title: str
    url: str
    text: str
    vector_score: float = 0.0
    rerank_score: float = 0.0


class RetrievedRow(BaseModel):
    """Scalar record returned from Milvus client.query or pre-hydrated candidate."""

    model_config = ConfigDict(extra="ignore")

    id: int
    title: str = ""
    url: str = ""
    text: str = ""
    text_part_1: str | None = None
    text_part_2: str | None = None
    text_part_3: str | None = None


class MergedBlock(BaseModel):
    """Contiguous reconstructed article span produced by Step 4."""

    query_id: str
    title: str
    url: str
    start_id: int
    end_id: int
    rerank_score: float
    text: str
    formatted_text: str


class PackedSourceBlock(BaseModel):
    """Final ordered, packed, and globally indexed <source> block."""

    citation_id: int
    query_id: str
    rank: int
    title: str
    url: str
    start_id: int
    end_id: int
    rerank_score: float
    text: str
    xml_block: str
    token_count: int


class CitationEntry(BaseModel):
    """Global citation lookup record resolving [n] back to exact article & row span."""

    citation_id: int | None = None
    query_id: str
    id: int
    end_id: int
    title: str
    url: str


class TokenBudgetSummary(BaseModel):
    """Exact tokenizer accounting for the assembled <evidence_bundle>."""

    used_context_tokens: int
    max_context_budget: int
    reserved_prompt_tokens: int = 0
    model_context_limit: int = 0


class AssembledContext(BaseModel):
    """Output of Stage 2 two-phase per-subquery assembly & global citation mapping."""

    decomposed_queries_xml: str
    evidence_bundle_xml: str
    last_query_id: str
    global_citation_map: dict[int, CitationEntry]
    token_budget: TokenBudgetSummary
    subquery_source_counts: dict[str, int] = Field(default_factory=dict)


class RagPipelineRequest(BaseModel):
    """Exposed REST request payload accepting external DiskANN candidates per query_id."""

    model_config = ConfigDict(extra="ignore")

    session_id: str = Field(default="default", min_length=1, max_length=128)
    original_query: str = Field(min_length=1, max_length=10000)
    structured_query: str = Field(min_length=1, max_length=10000)
    decomposed_queries: list[DecomposedSubquery] = Field(min_length=1)
    subquery_candidates: dict[str, list[DiskannCandidate]] = Field(default_factory=dict)
    chat_history_tokens: int = Field(default=0, ge=0)
    top_k_anchors: int | None = Field(default=None, ge=1, le=20)
    generate_answer: bool = True


class RagPipelineResponse(BaseModel):
    """Final grounded RAG response with resolved citations and global_citation_map."""

    answer: str
    citations: list[CitationEntry] = Field(default_factory=list)
    global_citation_map: dict[int, CitationEntry] = Field(default_factory=dict)
    token_budget: TokenBudgetSummary
    structured_query: str
    decomposed_queries: list[DecomposedSubquery] = Field(default_factory=list)
    assembled_prompt: dict[str, Any] | None = None
    timings_ms: dict[str, float] = Field(default_factory=dict)
