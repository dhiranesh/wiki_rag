"""Stage 3: Structured YAML master prompt rendering, Yukta LLM call, and [n] citation resolution."""

from __future__ import annotations

import html
import re
from typing import Any

from ._tracing_bridge import trace_chain
from .config import RagPipelineSettings, get_rag_settings, load_master_prompt_templates
from .models import AssembledContext, CitationEntry

from yukta import AgentConfig, SystemPrompt, create_agent  # noqa: E402
from yukta.core.Clients import RemoteEndpointClient  # noqa: E402
from yukta.core.Clients.base_client import BaseLLMClient  # noqa: E402

_CITATION_RE = re.compile(r"\[(\d+)\]")


def extract_resolved_citations(
    answer: str,
    global_citation_map: dict[int, CitationEntry],
) -> list[CitationEntry]:
    """Resolve inline [n] markers in order of appearance against global_citation_map."""
    seen: set[int] = set()
    resolved: list[CitationEntry] = []
    for match in _CITATION_RE.finditer(answer):
        cite_id = int(match.group(1))
        if cite_id in seen or cite_id not in global_citation_map:
            continue
        seen.add(cite_id)
        resolved.append(global_citation_map[cite_id])
    return resolved


class RagAnswerGenerator:
    """Renders the YAML master prompt and invokes Yukta Agent + RemoteEndpointClient."""

    def __init__(
        self,
        settings: RagPipelineSettings | None = None,
        llm_client: BaseLLMClient | None = None,
        prompt_templates: dict[str, str] | None = None,
    ) -> None:
        self.settings = settings or get_rag_settings()
        self.templates = prompt_templates or load_master_prompt_templates(
            self.settings.prompt_yaml_path
        )
        self._llm_client = llm_client
        self._agent: Any = None

    def _get_agent(self) -> Any:
        if self._agent is not None:
            return self._agent

        client = self._llm_client
        if client is None:
            api_key = self.settings.effective_llm_api_key
            if not api_key:
                raise RuntimeError(
                    "NIM_API_KEY is missing. Set it in _retrivel_and_reranking/.env or Query_preprocessing/.env."
                )
            extra: dict[str, Any] = {}
            if self.settings.nim_disable_thinking:
                extra["chat_template_kwargs"] = {"enable_thinking": False}
            client = RemoteEndpointClient(
                model_name=self.settings.nim_model,
                base_url=self.settings.nim_base_url,
                api_key=api_key,
                endpoint=self.settings.nim_endpoint,
                temperature=self.settings.nim_temperature,
                top_p=self.settings.nim_top_p,
                max_tokens=self.settings.nim_max_tokens,
                stream=False,
                timeout=self.settings.nim_timeout,
                **extra,
            )

        self._llm_client = client
        system_prompt = SystemPrompt("rag_master_prompt", self.templates["system"])
        agent_config = AgentConfig(
            temperature=self.settings.nim_temperature,
            timeout=self.settings.nim_timeout,
            enable_logging=False,
            enable_memory_logging=False,
            auto_save_chat=False,
            auto_save_chat_history=False,
            verbose=False,
        )
        self._agent = create_agent(
            name="RagSynthesisAgent",
            system_prompt=system_prompt,
            llm_client=client,
            config=agent_config,
        )
        return self._agent

    @property
    def system_prompt_text(self) -> str:
        return self.templates["system"]

    def instructions_overhead_text(self) -> str:
        """Return static wrapper tokens for exact budget accounting."""
        return (
            "<query_plan><original_query></original_query>"
            "<decomposed_queries></decomposed_queries></query_plan>"
            "<evidence_bundle token_budget='0000/0000'></evidence_bundle>"
            "<response_instructions>Answer thoroughly while covering subqueries.</response_instructions>"
        )

    def render_human_prompt(self, original_query: str, assembled: AssembledContext) -> str:
        """Populate the YAML human template with <query_plan> and <evidence_bundle>."""
        return self.templates["human"].format(
            original_query=html.escape(original_query),
            decomposed_queries_xml=assembled.decomposed_queries_xml,
            used_context_tokens=assembled.token_budget.used_context_tokens,
            max_context_budget=assembled.token_budget.max_context_budget,
            evidence_bundle_xml=assembled.evidence_bundle_xml,
            last_query_id=html.escape(assembled.last_query_id),
        )

    @trace_chain(name="rag.generate_answer")
    def generate(
        self,
        original_query: str,
        assembled: AssembledContext,
    ) -> tuple[str, list[CitationEntry], str]:
        """Call Yukta Agent with the rendered master prompt and resolve [n] citations."""
        human_prompt = self.render_human_prompt(original_query, assembled)
        agent = self._get_agent()
        result = agent.invoke(
            input=human_prompt,
            use_llm=True,
            reset_conversation=True,
            return_full_response=True,
        )
        if isinstance(result, dict):
            if not result.get("success", False):
                raise RuntimeError(
                    f"Yukta RAG synthesis failed: {result.get('error', 'unknown error')}"
                )
            answer = str(result.get("response", "")).strip()
        else:
            answer = str(result).strip()

        citations = extract_resolved_citations(answer, assembled.global_citation_map)
        return answer, citations, human_prompt
