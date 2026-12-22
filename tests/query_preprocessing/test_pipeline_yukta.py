"""Offline tests verifying single-call strict 3-field preprocessing through Yukta."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

MODULE_ROOT = Path(__file__).resolve().parents[2] / "services/query_preprocessing"
YUKTA_ROOT = Path(__file__).resolve().parents[2] / "packages" / "yukta"
for p in (MODULE_ROOT, YUKTA_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from yukta.core.Chat.llm_response import LLMResponse  # noqa: E402
from yukta.core.Clients.base_client import BaseLLMClient  # noqa: E402

from services.query_preprocessing.src.pipeline import QueryPreprocessor, preprocess_query  # noqa: E402
from services.query_preprocessing.src.state import ConversationStateManager  # noqa: E402
from services.query_preprocessing.src.yukta_client import YuktaQueryAgent  # noqa: E402


class MockYuktaLLMClient(BaseLLMClient):
    """In-memory BaseLLMClient proving real Yukta Agent + SystemPrompt execution in 1 API call."""

    def __init__(self, responses: list[str]) -> None:
        super().__init__(model_name="z-ai/glm-5.3-flash", base_url="https://integrate.api.nvidia.com")
        self._responses = list(responses)
        self.calls: list[list[dict[str, str]]] = []

    def generate(
        self,
        messages: list[dict[str, str]],
        tools: list[dict[str, Any]] | None = None,
        stream: bool = False,
        **kwargs: Any,
    ) -> LLMResponse:
        self.calls.append(messages)
        content = self._responses.pop(0) if self._responses else "{}"
        return LLMResponse(
            content=content,
            tool_calls=[],
            finish_reason="stop",
            usage={"prompt_tokens": 50, "completion_tokens": 50, "total_tokens": 100},
        )


def test_single_yukta_call_enforces_exact_three_key_schema():
    raw_query = "  How paged atention maneg it and how continuous batching improves throuput? "
    mock_json = {
        "original_query": "LLM altered copy should be ignored",
        "structured_query": (
            "How does PagedAttention manage the KV cache in vLLM, and how does "
            "continuous batching improve throughput?"
        ),
        "decomposed_queries": [
            {"id": "q1", "query": "How does PagedAttention manage the KV cache in vLLM?"},
            {"id": "q2", "query": "How does continuous batching improve vLLM throughput?"},
        ],
        "extra_unexpected_field": "must be stripped",
    }
    state_mgr = ConversationStateManager()
    state_mgr.update_state(
        session_id="sess-1",
        original_query="Explain vLLM KV cache.",
        resolved_query="Explain vLLM KV cache.",
        entities=["vLLM", "KV cache"],
    )

    mock_client = MockYuktaLLMClient([f"```json\n{json.dumps(mock_json)}\n```"])
    preprocessor = QueryPreprocessor(
        state_manager=state_mgr,
        yukta_agent=YuktaQueryAgent(llm_client=mock_client),
    )

    res = preprocess_query(raw_query, session_id="sess-1", preprocessor=preprocessor)

    assert len(mock_client.calls) == 1  # Strictly 1 Yukta API call
    dumped = res.model_dump()
    assert set(dumped.keys()) == {"original_query", "structured_query", "decomposed_queries"}
    assert res.original_query == raw_query  # Exact preservation of original input
    assert [set(item.keys()) for item in dumped["decomposed_queries"]] == [
        {"id", "query"},
        {"id", "query"},
    ]
    assert res.decomposed_queries[0].query == "How does PagedAttention manage the KV cache in vLLM?"
    assert "PagedAttention" in state_mgr.get_state("sess-1").recent_entities


def test_single_query_always_includes_at_least_q1_in_decomposed_queries():
    mock_json = {
        "original_query": "How paged atention maneg kv cach in vllm?",
        "structured_query": "How does PagedAttention manage the KV cache in vLLM?",
        "decomposed_queries": [],
    }
    mock_client = MockYuktaLLMClient([json.dumps(mock_json)])
    preprocessor = QueryPreprocessor(yukta_agent=YuktaQueryAgent(llm_client=mock_client))

    res = preprocessor.preprocess("How paged atention maneg kv cach in vllm?", session_id="simple")
    assert len(mock_client.calls) == 1
    assert len(res.decomposed_queries) == 1
    assert res.decomposed_queries[0].id == "q1"
    assert res.decomposed_queries[0].query == "How does PagedAttention manage the KV cache in vLLM?"
    assert res.get_retrieval_queries() == ["How does PagedAttention manage the KV cache in vLLM?"]


def test_dynamic_n_decomposed_queries_are_not_capped():
    mock_json = {
        "original_query": "Compare vLLM, SGLang, TensorRT-LLM, FlashAttention, PagedAttention, and CUDA Graphs.",
        "structured_query": "Compare vLLM, SGLang, TensorRT-LLM, FlashAttention, PagedAttention, and CUDA Graphs.",
        "decomposed_queries": [
            {"id": f"q{i}", "query": f"Subquery {i}"} for i in range(1, 7)
        ],
    }
    mock_client = MockYuktaLLMClient([json.dumps(mock_json)])
    preprocessor = QueryPreprocessor(yukta_agent=YuktaQueryAgent(llm_client=mock_client))

    res = preprocessor.preprocess(mock_json["original_query"], session_id="multi-n")
    assert len(res.decomposed_queries) == 6
    assert [d.id for d in res.decomposed_queries] == ["q1", "q2", "q3", "q4", "q5", "q6"]
