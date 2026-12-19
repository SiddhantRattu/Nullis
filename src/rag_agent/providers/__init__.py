"""Model-agnostic LLM provider abstraction."""

from rag_agent.providers.apex_onnx import ApexOnnxProvider
from rag_agent.providers.base import (
    ChatResponse,
    LLMProvider,
    ModelCapabilities,
    ModelInfo,
    StreamChunk,
    ToolCall,
    ToolCallParseError,
    ToolUnsupportedError,
)
from rag_agent.providers.factory import create_provider
from rag_agent.providers.hf_local import HFLocalProvider
from rag_agent.providers.ollama_provider import OllamaProvider
from rag_agent.providers.openai_compat import OpenAICompatibleProvider

__all__ = [
    "ApexOnnxProvider",
    "ChatResponse",
    "HFLocalProvider",
    "LLMProvider",
    "ModelCapabilities",
    "ModelInfo",
    "OllamaProvider",
    "OpenAICompatibleProvider",
    "StreamChunk",
    "ToolCall",
    "ToolCallParseError",
    "ToolUnsupportedError",
    "create_provider",
]
