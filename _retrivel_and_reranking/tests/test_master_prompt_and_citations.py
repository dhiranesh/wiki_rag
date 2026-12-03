"""Tests for YAML master prompt rendering and [n] citation resolution."""

from __future__ import annotations

from src.assembler import TwoPhaseContextAssembler
from src.config import RagPipelineSettings
from src.generator import RagAnswerGenerator, extract_resolved_citations
from src.models import DecomposedSubquery, MergedBlock
from yukta.core.Chat.llm_response import LLMResponse
from yukta.core.Clients.base_client import BaseLLMClient


class _MockLLM(BaseLLMClient):
    def __init__(self, reply: str) -> None:
        super().__init__(model_name="mock-llm", base_url="https://integrate.api.nvidia.com")
        self.reply = reply
        self.seen_messages: list[list[dict[str, str]]] = []

    def generate(self, messages, tools=None, stream=False, **kwargs) -> LLMResponse:
        self.seen_messages.append(messages)
        return LLMResponse(
            content=self.reply,
            tool_calls=[],
            finish_reason="stop",
            usage={"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
        )


def test_yaml_master_prompt_renders_safely_and_resolves_citations():
    settings = RagPipelineSettings(phoenix_enabled=False)
    assembler = TwoPhaseContextAssembler(settings=settings)
    assembled = assembler.assemble(
        original_query="Explain vLLM {KV} & batching",
        decomposed_queries=[
            DecomposedSubquery(id="q1", query="Explain vLLM KV cache"),
            DecomposedSubquery(id="q2", query="Explain continuous batching"),
        ],
        blocks_by_query={
            "q1": [
                MergedBlock(
                    query_id="q1",
                    title="vLLM & CUDA",
                    url="https://wiki/vllm?a=1&b=2",
                    start_id=10,
                    end_id=11,
                    rerank_score=0.95,
                    text="Uses {PagedAttention} blocks.",
                    formatted_text="[Article: vLLM & CUDA | IDs: 10-11]\nUses {PagedAttention} blocks.",
                )
            ],
            "q2": [
                MergedBlock(
                    query_id="q2",
                    title="Batching",
                    url="https://wiki/batch",
                    start_id=3,
                    end_id=3,
                    rerank_score=0.90,
                    text="Iteration-level scheduling.",
                    formatted_text="[Article: Batching | IDs: 3-3]\nIteration-level scheduling.",
                )
            ],
        },
        system_prompt_text="System.",
    )

    mock_llm = _MockLLM("vLLM uses PagedAttention [1] and iteration-level scheduling [2][99].")
    generator = RagAnswerGenerator(settings=settings, llm_client=mock_llm)
    answer, citations, human_prompt = generator.generate("Explain vLLM {KV} & batching", assembled)

    assert "<query_plan>" in human_prompt
    assert "<evidence_bundle token_budget=" in human_prompt
    assert "<response_instructions>" in human_prompt
    assert "{PagedAttention}" in human_prompt
    assert answer.startswith("vLLM uses PagedAttention [1]")
    # [99] is not in global_citation_map and must be ignored
    assert [c.citation_id for c in citations] == [1, 2]
    assert citations[0].url == "https://wiki/vllm?a=1&b=2"
    assert extract_resolved_citations("No cites", assembled.global_citation_map) == []
