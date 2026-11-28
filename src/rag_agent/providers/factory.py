"""Provider factory."""

from __future__ import annotations

from rag_agent.config import RagConfig
from rag_agent.providers.base import LLMProvider
from rag_agent.providers.ollama_provider import OllamaProvider
from rag_agent.providers.openai_compat import OpenAICompatibleProvider


def create_provider(config: RagConfig) -> LLMProvider:
    """Instantiate the configured LLM provider."""
    provider_name = config.provider.strip().lower()
    if provider_name == "ollama":
        return OllamaProvider(host=config.ollama_host)
    if provider_name == "openai_compatible":
        return OpenAICompatibleProvider(
            base_url=config.openai_base_url,
            api_key=config.openai_api_key,
        )
    raise ValueError(
        f"Unsupported provider {config.provider!r}. Expected 'ollama' or 'openai_compatible'."
    )
