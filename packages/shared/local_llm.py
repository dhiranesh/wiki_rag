"""Shared OpenAI-compatible settings for the local Yukta model."""

from pydantic import Field
from pydantic_settings import BaseSettings

LOCAL_LLM_BASE_URL = "http://127.0.0.1:1235/v1"
LOCAL_LLM_MODEL = "google/gemma-4-e4b"
LOCAL_LLM_CHAT_PATH = "/chat/completions"


class LocalLLMSettings(BaseSettings):
    local_llm_base_url: str = LOCAL_LLM_BASE_URL
    local_llm_model: str = LOCAL_LLM_MODEL
    local_llm_api_key: str = Field(default="", repr=False)
    local_llm_timeout: int = Field(default=900, ge=1, le=7200)

    @property
    def local_llm_enabled(self) -> bool:
        return bool(self.local_llm_base_url.strip())

    @property
    def local_llm_chat_url(self) -> str:
        return self.local_llm_base_url.strip().rstrip("/") + LOCAL_LLM_CHAT_PATH

    def local_yukta_client(self, *, temperature: float, max_tokens: int):
        from yukta.core.Clients import RemoteEndpointClient

        return RemoteEndpointClient(
            model_name=self.local_llm_model,
            base_url=self.local_llm_base_url.strip().rstrip("/"),
            endpoint=LOCAL_LLM_CHAT_PATH,
            api_key=self.local_llm_api_key or None,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=self.local_llm_timeout,
            stream=False,
        )
