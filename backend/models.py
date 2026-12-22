"""Pydantic request, response, and intermediate models for the RAG backend."""

from __future__ import annotations

from typing import Any
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator


class SubqueryItem(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str = Field(min_length=1)
    query: str = Field(min_length=1)


class RetrievalCandidate(BaseModel):
    """Single segment from PostgreSQL hybrid retrieval."""

    id: str
    document: str
    distance: float | None = None
    vector_score: float
    hybrid_score: float = 0.0
    bm25_score: float | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    doc_id: str = ""
    source_file: str = ""
    chunk_index: int = 0
    start_char: int = 0
    end_char: int = 0

class RerankedCandidate(RetrievalCandidate):
    query_id: str
    rerank_score: float
    adjacent_chunks_added: int = 0
    chunk_span: str = ""


class MergedChunk(BaseModel):
    """Deduplicated chunk merged across multiple decomposed sub-queries."""

    id: str
    document: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    doc_id: str
    source_file: str
    chunk_index: int
    start_char: int
    end_char: int
    best_rerank_score: float
    merge_score: float
    vector_score: float
    matched_query_ids: list[str]
    hit_count: int
    adjacent_chunks_added: int = 0
    chunk_span: str = ""


class SubqueryRetrievalResult(BaseModel):
    query_id: str
    query_text: str
    raw_hits_count: int
    reranked: list[RerankedCandidate]
    rerank_method: str = "unknown"
    reranker_model: str | None = None


class RagQueryRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    query: str = Field(default="", max_length=10000)
    image_base64: str | None = Field(default=None, max_length=14_000_000, repr=False)
    image_top_k: int = Field(default=5, ge=1, le=20)
    session_id: str = Field(default_factory=lambda: uuid4().hex, min_length=1, max_length=128)
    top_k: int | None = Field(default=None, ge=1, le=100)
    rerank_top_n: int | None = Field(default=None, ge=1, le=50)
    merged_top_k: int | None = Field(default=None, ge=1, le=100)
    generate_answer: bool = False

    @model_validator(mode="after")
    def require_input(self):
        if not self.query.strip() and not self.image_base64:
            raise ValueError("Provide text, an image, or both")
        return self


class ResetSessionRequest(BaseModel):
    session_id: str = Field(default="default", min_length=1, max_length=128)


class AnswerImage(BaseModel):
    citation_id: int
    image_id: str
    doc_id: str
    source_file: str
    page: int
    bbox: list[int]
    caption: str
    url: str
    linked_citation_ids: list[int]


class RagQueryResponse(BaseModel):
    input_modality: str = "text"
    image_hits: list[dict[str, Any]] = Field(default_factory=list)
    answer_images: list[AnswerImage] = Field(default_factory=list)
    original_query: str
    structured_query: str
    decomposed_queries: list[SubqueryItem]
    subquery_results: list[SubqueryRetrievalResult]
    merged_chunks: list[MergedChunk]
    assembled_context: str = ""
    citation_map: dict[int, dict[str, Any]] = Field(default_factory=dict)
    answer: str = ""
    answer_mode: str | None = None
    trace_id: str | None = None
    timings_ms: dict[str, float] = Field(default_factory=dict)
