"""Tests for CrossEncoderService and NeighborExpander (guardrail, split text, contiguous merge)."""

from __future__ import annotations

from src.config import RagPipelineSettings
from src.expander import NeighborExpander, reconstruct_row_text, same_article_match
from src.models import AnchorHit, DiskannCandidate, RetrievedRow
from src.reranker import BgeEndpointReranker, CrossEncoderService


class _FakeReranker:
    def __init__(self, model_name: str, scores: list[float] | None = None, fail: bool = False) -> None:
        self.model_name = model_name
        self._scores = scores or []
        self._fail = fail

    def score(self, query: str, passages: list[str]) -> list[float]:
        if self._fail:
            raise RuntimeError("reranker unavailable")
        return self._scores[: len(passages)]


class _FakeScalarStore:
    def __init__(self, rows: dict[int, RetrievedRow]) -> None:
        self.rows = rows
        self.requested_batches: list[list[int]] = []

    def fetch_by_ids(self, ids: list[int]) -> list[RetrievedRow]:
        self.requested_batches.append(sorted(ids))
        return [self.rows[i] for i in ids if i in self.rows]


def test_cross_encoder_selects_top_k_and_falls_back():
    candidates = [
        DiskannCandidate(id=i, title=f"Art {i}", url=f"https://wiki/{i}", text=f"Body {i}", score=0.5)
        for i in range(1, 11)
    ]
    failing_nim = _FakeReranker("nim-rerank", fail=True)
    local_fb = _FakeReranker("local-bge", scores=[0.1, 0.95, 0.2, 0.85, 0.3, 0.75, 0.4, 0.65, 0.5, 0.55])

    service = CrossEncoderService(
        settings=RagPipelineSettings(phoenix_enabled=False, top_k_anchors=5),
        primary_reranker=failing_nim,
        fallback_reranker=local_fb,
    )
    anchors = service.rerank_candidates("q1", "test query", candidates)
    assert [a.id for a in anchors] == [2, 4, 6, 8, 10]
    assert anchors[0].rerank_score == 0.95


def test_cross_encoder_prioritizes_bge_endpoint_in_auto_mode():
    settings = RagPipelineSettings(
        phoenix_enabled=False,
        rerank_backend="auto",
        bge_rerank_url="http://127.0.0.1:8002/rerank",
        nim_api_key="dummy-nim-key",
    )
    resolved = CrossEncoderService(settings=settings)._resolve_rerankers()
    assert isinstance(resolved[0], BgeEndpointReranker)
    assert resolved[0].endpoint_url == "http://127.0.0.1:8002/rerank"


def test_reconstruct_split_text_and_same_article_guardrail():
    row = RetrievedRow(
        id=10,
        title="vLLM",
        url="https://wiki/vllm",
        text="PagedAttention ",
        text_part_1="partitions ",
        text_part_2="the KV",
        text_part_3=" cache.",
    )
    assert reconstruct_row_text(row) == "PagedAttention partitions the KV cache."

    anchor = AnchorHit(query_id="q1", id=10, title="vLLM", url="https://wiki/vllm", text="x", rerank_score=0.9)
    same = RetrievedRow(id=11, title="vLLM", url="https://wiki/vllm", text="next")
    other = RetrievedRow(id=9, title="Other", url="https://wiki/other", text="noise")
    assert same_article_match(anchor, same) is True
    assert same_article_match(anchor, other) is False


def test_neighbor_expander_merges_contiguous_and_keeps_gaps_separate():
    anchors = [
        AnchorHit(query_id="q1", id=10, title="vLLM", url="https://wiki/vllm", text="p10", rerank_score=0.92),
        AnchorHit(query_id="q1", id=12, title="vLLM", url="https://wiki/vllm", text="p12", rerank_score=0.81),
        AnchorHit(query_id="q1", id=25, title="vLLM", url="https://wiki/vllm", text="p25", rerank_score=0.70),
    ]
    store = _FakeScalarStore(
        {
            9: RetrievedRow(id=9, title="OtherArticle", url="https://wiki/other", text="cross-article"),
            10: RetrievedRow(id=10, title="vLLM", url="https://wiki/vllm", text="Para 10", text_part_1=" cont."),
            11: RetrievedRow(id=11, title="vLLM", url="https://wiki/vllm", text="Para 11"),
            12: RetrievedRow(id=12, title="vLLM", url="https://wiki/vllm", text="Para 12"),
            13: RetrievedRow(id=13, title="vLLM", url="https://wiki/vllm", text="Para 13"),
            24: RetrievedRow(id=24, title="vLLM", url="https://wiki/vllm", text="Para 24"),
            25: RetrievedRow(id=25, title="vLLM", url="https://wiki/vllm", text="Para 25"),
            26: RetrievedRow(id=26, title="NextArticle", url="https://wiki/next", text="cross-article-2"),
        }
    )

    expander = NeighborExpander(
        settings=RagPipelineSettings(phoenix_enabled=False, neighbor_window=1),
        scalar_store=store,
    )
    blocks = expander.expand_and_merge("q1", anchors)

    # Single batched query for all unique anchor + neighbor IDs
    assert len(store.requested_batches) == 1
    assert store.requested_batches[0] == [9, 10, 11, 12, 13, 24, 25, 26]

    # IDs 10..13 merge into one block; IDs 24..25 merge into a separate block; 9 and 26 dropped
    assert len(blocks) == 2
    assert (blocks[0].start_id, blocks[0].end_id) == (10, 13)
    assert blocks[0].formatted_text.startswith("[Article: vLLM | IDs: 10-13]\nPara 10 cont.\n\nPara 11")
    assert (blocks[1].start_id, blocks[1].end_id) == (24, 25)
    assert "cross-article" not in blocks[0].text
    assert "cross-article" not in blocks[1].text
