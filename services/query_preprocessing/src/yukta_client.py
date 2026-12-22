"""Query preprocessing with a Yukta agent and an OpenAI-compatible model."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from .config import QueryPreprocessorSettings, get_settings, load_prompt_templates
from .tracing import trace_chain

YUKTA_ROOT = Path(__file__).resolve().parents[3] / "packages" / "yukta"
if YUKTA_ROOT.exists() and str(YUKTA_ROOT) not in sys.path:
    sys.path.insert(0, str(YUKTA_ROOT))

from yukta import AgentConfig, SystemPrompt, create_agent  # noqa: E402
from yukta.core.Clients import RemoteEndpointClient  # noqa: E402
from yukta.core.Clients.base_client import BaseLLMClient  # noqa: E402


class YuktaQueryAgent:
    """Runs single-call query preprocessing through Yukta's Agent and RemoteEndpointClient."""

    def __init__(
        self,
        settings: QueryPreprocessorSettings | None = None,
        llm_client: BaseLLMClient | None = None,
        prompt_templates: dict[str, str] | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.templates = prompt_templates or load_prompt_templates(self.settings.prompt_yaml_path)

        if llm_client is None and self.settings.local_llm_enabled:
            llm_client = self.settings.local_yukta_client(
                temperature=self.settings.nim_temperature, max_tokens=self.settings.nim_max_tokens
            )
        if llm_client is None:
            if not self.settings.api_key_configured:
                raise RuntimeError(
                    "NIM_API_KEY is missing. Set it in services/query_preprocessing/.env before calling live Yukta."
                )
            llm_client = RemoteEndpointClient(
                model_name=self.settings.nim_model,
                base_url=self.settings.nim_base_url,
                api_key=self.settings.nim_api_key,
                endpoint=self.settings.nim_endpoint,
                temperature=self.settings.nim_temperature,
                top_p=self.settings.nim_top_p,
                max_tokens=self.settings.nim_max_tokens,
                frequency_penalty=self.settings.nim_frequency_penalty,
                presence_penalty=self.settings.nim_presence_penalty,
                seed=self.settings.nim_seed,
                stream=self.settings.nim_stream,
                timeout=self.settings.nim_timeout,
            )

        self.llm_client = llm_client
        self.system_prompt = SystemPrompt("query_preprocessor", self.templates["system"])
        self.human_prompt = SystemPrompt("query_preprocessor_human", self.templates["human"])

        self.agent_config = AgentConfig(
            temperature=self.settings.nim_temperature,
            timeout=self.settings.local_llm_timeout if self.settings.local_llm_enabled else self.settings.nim_timeout,
            enable_logging=False,
            enable_memory_logging=False,
            auto_save_chat=False,
            auto_save_chat_history=False,
            verbose=False,
        )
        self.agent = create_agent(
            name="QueryPreprocessorAgent",
            system_prompt=self.system_prompt,
            llm_client=self.llm_client,
            config=self.agent_config,
        )

    def render_human_prompt(self, **variables: Any) -> str:
        """Format the YAML human instruction prompt via yukta.SystemPrompt."""
        return self.human_prompt.get_prompt(**variables)

    @trace_chain(name="YuktaQueryAgent.invoke_preprocessing")
    def invoke_preprocessing(self, **variables: Any) -> str:
        """Invoke the Yukta agent once and return the raw text/JSON response."""
        prompt_text = self.render_human_prompt(**variables)
        result = self.agent.invoke(
            input=prompt_text,
            use_llm=True,
            reset_conversation=True,
            return_full_response=True,
        )
        if isinstance(result, dict):
            if not result.get("success", False):
                raise RuntimeError(
                    f"Yukta agent preprocessing failed: {result.get('error', 'unknown error')}"
                )
            return str(result.get("response", ""))
        return str(result)
