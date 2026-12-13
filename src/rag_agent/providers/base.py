"""Abstract LLM provider interface and normalized response dataclasses."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any


class ToolUnsupportedError(RuntimeError):
    """Raised when a backend/model rejects tool calling at runtime."""


class ToolCallParseError(RuntimeError):
    """Raised when the backend fails to parse a malformed model tool call."""


def is_tool_parse_error(msg: str) -> bool:
    """Return True when Ollama/OpenAI/llama-server reports a malformed tool-call payload."""
    low = str(msg or "").lower()
    if (
        "xml syntax error" in low
        or "element <function" in low
        or "closed by </parameter>" in low
        or "<tool_call" in low
        or "error parsing tool" in low
        or "failed to parse tool" in low
        or "invalid tool call" in low
    ):
        return True
    return "tool" in low and any(
        tok in low for tok in ("syntax error", "unmarshal", "parse", "invalid json", "malformed")
    )


@dataclass
class ModelCapabilities:
    tools: bool = False
    thinking: bool = False
    vision: bool = False
    context_length: int | None = None


@dataclass
class ModelInfo:
    name: str
    provider: str
    size_bytes: int | None = None
    capabilities: ModelCapabilities | None = None


@dataclass
class ToolCall:
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    id: str = ""


@dataclass
class ChatResponse:
    content: str
    thinking: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: dict[str, Any] = field(default_factory=dict)
    logprobs: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class StreamChunk:
    kind: str  # "thinking" | "token" | "tool_call" | "done"
    text: str = ""
    tool_call: ToolCall | None = None
    logprob: dict[str, Any] | None = None
    usage: dict[str, Any] | None = None


class LLMProvider(ABC):
    """Backend-agnostic chat and model discovery interface."""

    name: str

    @abstractmethod
    def list_models(self, include_capabilities: bool = False) -> list[ModelInfo]:
        """Return installed or available models for this provider."""

    @abstractmethod
    def get_capabilities(self, model: str) -> ModelCapabilities:
        """Inspect model capabilities (tools, thinking, vision, context length)."""

    @abstractmethod
    def chat(
        self,
        model: str,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.15,
        num_ctx: int = 8192,
        think: bool = False,
    ) -> ChatResponse:
        """Execute a synchronous chat completion."""

    @abstractmethod
    def stream_chat(
        self,
        model: str,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.15,
        num_ctx: int = 8192,
        think: bool = False,
    ) -> Iterator[StreamChunk]:
        """Yield streaming thinking, token, tool_call, and done chunks."""

    def close(self) -> None:
        """Release any underlying HTTP/socket resources cleanly."""
        return None
