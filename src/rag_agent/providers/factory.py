"""Provider factory."""

from __future__ import annotations

from rag_agent.config import RagConfig, resolve_hf_models_dir, resolve_hf_runtime_dir
from rag_agent.providers.base import LLMProvider
from rag_agent.providers.hf_local import HFLocalProvider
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
    if provider_name == "magnitude":
        return OpenAICompatibleProvider(
            base_url=config.magnitude_base_url,
            api_key=config.magnitude_api_key,
            provider_name="magnitude",
        )
    if provider_name == "huggingface":
        return HFLocalProvider(
            models_dir=resolve_hf_models_dir(config),
            active_model=config.llm_model,
            num_ctx=config.num_ctx,
            n_gpu_layers=config.hf_n_gpu_layers,
            runtime_dir=resolve_hf_runtime_dir(),
        )
    raise ValueError(
        f"Unsupported provider {config.provider!r}. Expected 'ollama', 'openai_compatible', 'huggingface', or 'magnitude'."
    )
