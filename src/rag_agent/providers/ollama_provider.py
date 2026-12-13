"""Ollama LLM provider wrapping ollama.Client with capability probing and streaming."""

from __future__ import annotations

import base64
import json
from collections.abc import Iterator
from typing import Any

import httpx
import ollama

from rag_agent.providers.base import (
    ChatResponse,
    LLMProvider,
    ModelCapabilities,
    ModelInfo,
    StreamChunk,
    ToolCall,
    ToolCallParseError,
    ToolUnsupportedError,
    is_tool_parse_error as _is_tool_parse_error,
)


def _field(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _parse_tool_calls(raw_calls: Any) -> list[ToolCall]:
    parsed: list[ToolCall] = []
    if not raw_calls:
        return parsed
    for idx, tc in enumerate(raw_calls):
        fn = _field(tc, "function", {}) or {}
        name = str(_field(fn, "name", "") or "")
        raw_args = _field(fn, "arguments", {}) or {}
        if isinstance(raw_args, str):
            try:
                loaded = json.loads(raw_args)
                args = loaded if isinstance(loaded, dict) else {}
            except json.JSONDecodeError:
                args = {}
        elif isinstance(raw_args, dict):
            args = dict(raw_args)
        else:
            args = {}
        tc_id = str(_field(tc, "id", "") or f"ollama_call_{idx}")
        if name:
            parsed.append(ToolCall(name=name, arguments=args, id=tc_id))
    return parsed


def _to_ollama_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    converted: list[dict[str, Any]] = []
    for msg in messages:
        role = msg.get("role", "user")
        out: dict[str, Any] = {"role": role, "content": msg.get("content", "")}
        if msg.get("thinking"):
            out["thinking"] = msg["thinking"]
        if msg.get("images"):
            encoded: list[str] = []
            for img in msg["images"]:
                if isinstance(img, (bytes, bytearray)):
                    encoded.append(base64.b64encode(img).decode("ascii"))
                else:
                    raw = str(img).strip()
                    if raw.startswith("data:") and ";base64," in raw:
                        raw = raw.split(";base64,", 1)[1]
                    encoded.append(raw)
            out["images"] = encoded
        if role == "assistant" and msg.get("tool_calls"):
            formatted_calls: list[dict[str, Any]] = []
            for tc in msg["tool_calls"]:
                if isinstance(tc, ToolCall):
                    formatted_calls.append(
                        {"function": {"name": tc.name, "arguments": tc.arguments}}
                    )
                else:
                    formatted_calls.append(tc)
            out["tool_calls"] = formatted_calls
        if role == "tool" and msg.get("tool_name"):
            out["tool_name"] = msg["tool_name"]
        converted.append(out)
    return converted


class OllamaProvider(LLMProvider):
    """Ollama backend supporting capability detection, tools, thinking, and streaming."""

    name = "ollama"

    def __init__(self, host: str = "http://127.0.0.1:11434") -> None:
        self.host = host
        self.client = ollama.Client(
            host=host,
            timeout=httpx.Timeout(connect=3.0, read=300.0, write=30.0, pool=5.0),
        )
        self._cap_cache: dict[str, ModelCapabilities] = {}

    def close(self) -> None:
        inner = getattr(self.client, "_client", None)
        if inner is not None and hasattr(inner, "close"):
            try:
                inner.close()
            except Exception:
                pass

    def get_capabilities(self, model: str) -> ModelCapabilities:
        if model in self._cap_cache:
            return self._cap_cache[model]

        caps = ModelCapabilities()
        try:
            info = self.client.show(model)
            raw_caps = {
                str(c).lower() for c in (_field(info, "capabilities", []) or [])
            }
            caps.tools = "tools" in raw_caps
            caps.thinking = "thinking" in raw_caps
            caps.vision = "vision" in raw_caps

            modelinfo = _field(info, "modelinfo", {}) or {}
            if isinstance(modelinfo, dict):
                for key, val in modelinfo.items():
                    if str(key).endswith(".context_length") and isinstance(val, (int, float)):
                        caps.context_length = int(val)
                        break
        except Exception:
            return caps

        self._cap_cache[model] = caps
        return caps

    def list_models(self, include_capabilities: bool = False) -> list[ModelInfo]:
        resp = self.client.list()
        raw_models = _field(resp, "models", []) or []
        models: list[ModelInfo] = []
        for entry in raw_models:
            name = str(_field(entry, "model", None) or _field(entry, "name", ""))
            size = _field(entry, "size", None)
            caps = self.get_capabilities(name) if include_capabilities else None
            models.append(
                ModelInfo(
                    name=name,
                    provider=self.name,
                    size_bytes=int(size) if isinstance(size, (int, float)) else None,
                    capabilities=caps,
                )
            )
        return models

    def _build_kwargs(
        self,
        model: str,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None,
        temperature: float,
        num_ctx: int,
        think: bool,
        stream: bool,
    ) -> dict[str, Any]:
        caps = self.get_capabilities(model)
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": _to_ollama_messages(messages),
            "options": {"num_ctx": num_ctx, "temperature": temperature},
            "stream": stream,
        }
        if caps.thinking:
            kwargs["think"] = think
        if tools:
            kwargs["tools"] = tools
        return kwargs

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
        kwargs = self._build_kwargs(
            model,
            messages,
            tools=tools,
            temperature=temperature,
            num_ctx=num_ctx,
            think=think,
            stream=False,
        )
        try:
            resp = self.client.chat(**kwargs)
        except ollama.ResponseError as exc:
            if tools and _is_tool_parse_error(str(exc)):
                raise ToolCallParseError(str(exc)) from exc
            if tools and "tool" in str(exc).lower():
                caps = self.get_capabilities(model)
                caps.tools = False
                raise ToolUnsupportedError(str(exc)) from exc
            raise

        msg = _field(resp, "message", {}) or {}
        return ChatResponse(
            content=(_field(msg, "content") or "").strip(),
            thinking=(_field(msg, "thinking") or "").strip(),
            tool_calls=_parse_tool_calls(_field(msg, "tool_calls")),
        )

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
        kwargs = self._build_kwargs(
            model,
            messages,
            tools=tools,
            temperature=temperature,
            num_ctx=num_ctx,
            think=think,
            stream=True,
        )
        try:
            stream = self.client.chat(**kwargs)
            for part in stream:
                msg = _field(part, "message", {}) or {}
                thinking_delta = _field(msg, "thinking") or ""
                if thinking_delta:
                    yield StreamChunk(kind="thinking", text=str(thinking_delta))
                content_delta = _field(msg, "content") or ""
                if content_delta:
                    yield StreamChunk(kind="token", text=str(content_delta))
                for tc in _parse_tool_calls(_field(msg, "tool_calls")):
                    yield StreamChunk(kind="tool_call", tool_call=tc)
            yield StreamChunk(kind="done")
        except ollama.ResponseError as exc:
            if tools and _is_tool_parse_error(str(exc)):
                raise ToolCallParseError(str(exc)) from exc
            if tools and "tool" in str(exc).lower():
                caps = self.get_capabilities(model)
                caps.tools = False
                raise ToolUnsupportedError(str(exc)) from exc
            raise
