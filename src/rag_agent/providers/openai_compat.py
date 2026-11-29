"""OpenAI-compatible provider for LM Studio, llama-server, vLLM, and cloud APIs."""

from __future__ import annotations

import base64
import json
from collections.abc import Iterator
from typing import Any
from urllib.parse import urlsplit

import httpx

from rag_agent.providers.base import (
    ChatResponse,
    LLMProvider,
    ModelCapabilities,
    ModelInfo,
    StreamChunk,
    ToolCall,
    ToolUnsupportedError,
)


def _normalize_base_url(base_url: str) -> str:
    cleaned = base_url.strip().rstrip("/")
    parsed = urlsplit(cleaned)
    if parsed.path in {"", "/"}:
        return f"{cleaned}/v1"
    return cleaned


def _to_openai_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    converted: list[dict[str, Any]] = []
    for msg in messages:
        role = msg.get("role", "user")
        raw_content = msg.get("content", "")
        if msg.get("images"):
            parts: list[dict[str, Any]] = [
                {"type": "text", "text": str(raw_content)}
            ]
            for img in msg["images"]:
                b64 = (
                    base64.b64encode(img).decode("ascii")
                    if isinstance(img, (bytes, bytearray))
                    else str(img)
                )
                parts.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{b64}"},
                    }
                )
            out: dict[str, Any] = {"role": role, "content": parts}
        else:
            out = {"role": role, "content": raw_content}
        if role == "assistant" and msg.get("tool_calls"):
            formatted_calls: list[dict[str, Any]] = []
            for idx, tc in enumerate(msg["tool_calls"]):
                if isinstance(tc, ToolCall):
                    tc_id = tc.id or f"call_{idx}"
                    fn_name = tc.name
                    fn_args = json.dumps(tc.arguments)
                else:
                    fn = tc.get("function", {})
                    tc_id = tc.get("id") or f"call_{idx}"
                    fn_name = fn.get("name", "")
                    raw_args = fn.get("arguments", {})
                    fn_args = (
                        raw_args if isinstance(raw_args, str) else json.dumps(raw_args)
                    )
                formatted_calls.append(
                    {
                        "id": tc_id,
                        "type": "function",
                        "function": {"name": fn_name, "arguments": fn_args},
                    }
                )
            out["tool_calls"] = formatted_calls
        if role == "tool":
            out["tool_call_id"] = str(msg.get("tool_call_id") or "call_0")
        converted.append(out)
    return converted


def _parse_openai_tool_calls(raw_calls: list[dict[str, Any]] | None) -> list[ToolCall]:
    parsed: list[ToolCall] = []
    if not raw_calls:
        return parsed
    for idx, tc in enumerate(raw_calls):
        fn = tc.get("function") or {}
        name = str(fn.get("name") or "")
        raw_args = fn.get("arguments") or {}
        if isinstance(raw_args, str):
            try:
                loaded = json.loads(raw_args) if raw_args.strip() else {}
                args = loaded if isinstance(loaded, dict) else {}
            except json.JSONDecodeError:
                args = {}
        elif isinstance(raw_args, dict):
            args = dict(raw_args)
        else:
            args = {}
        if name:
            parsed.append(
                ToolCall(
                    name=name,
                    arguments=args,
                    id=str(tc.get("id") or f"call_{idx}"),
                )
            )
    return parsed


class OpenAICompatibleProvider(LLMProvider):
    """Generic HTTP client for OpenAI-compatible Chat Completions servers."""

    name = "openai_compatible"

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:1234/v1",
        api_key: str = "",
        timeout: float = 120.0,
        transport: httpx.BaseTransport | None = None,
        supports_thinking_toggle: bool = False,
    ) -> None:
        self.base_url = _normalize_base_url(base_url)
        self.api_key = api_key
        self.supports_thinking_toggle = bool(supports_thinking_toggle)
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        self.client = httpx.Client(
            base_url=self.base_url,
            headers=headers,
            timeout=timeout,
            transport=transport,
        )
        self._cap_cache: dict[str, ModelCapabilities] = {}

    def get_capabilities(self, model: str) -> ModelCapabilities:
        if model not in self._cap_cache:
            # Optimistically assume tools are supported until proven otherwise
            self._cap_cache[model] = ModelCapabilities(
                tools=True,
                thinking=False,
                vision=False,
            )
        return self._cap_cache[model]

    def list_models(self, include_capabilities: bool = False) -> list[ModelInfo]:
        resp = self.client.get("/models")
        resp.raise_for_status()
        data = resp.json().get("data", [])
        models: list[ModelInfo] = []
        for entry in data:
            model_id = str(entry.get("id") or "")
            if not model_id:
                continue
            caps = self.get_capabilities(model_id) if include_capabilities else None
            models.append(
                ModelInfo(
                    name=model_id,
                    provider=self.name,
                    size_bytes=None,
                    capabilities=caps,
                )
            )
        return models

    def _build_payload(
        self,
        model: str,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None,
        temperature: float,
        stream: bool,
        think: bool = False,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model,
            "messages": _to_openai_messages(messages),
            "temperature": temperature,
            "stream": stream,
        }
        if tools:
            payload["tools"] = tools
        if self.supports_thinking_toggle:
            payload["chat_template_kwargs"] = {"enable_thinking": bool(think)}
        return payload

    def _maybe_raise_tool_error(
        self, model: str, resp: httpx.Response, tools: list[dict[str, Any]] | None
    ) -> None:
        low_text = resp.text.lower()
        if tools and (
            (resp.status_code in {400, 422} and "tool" in low_text)
            or (
                resp.status_code == 500
                and any(tok in low_text for tok in ("tool", "jinja", "template"))
            )
        ):
            caps = self.get_capabilities(model)
            caps.tools = False
            raise ToolUnsupportedError(resp.text)
        resp.raise_for_status()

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
        del num_ctx
        payload = self._build_payload(
            model, messages, tools=tools, temperature=temperature, stream=False, think=think
        )
        resp = self.client.post("/chat/completions", json=payload)
        self._maybe_raise_tool_error(model, resp, tools)

        body = resp.json()
        choices = body.get("choices") or []
        msg = (choices[0].get("message") if choices else {}) or {}
        content = (msg.get("content") or "").strip()
        thinking = (msg.get("reasoning_content") or "").strip()
        tool_calls = _parse_openai_tool_calls(msg.get("tool_calls"))
        return ChatResponse(content=content, thinking=thinking, tool_calls=tool_calls)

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
        del num_ctx
        payload = self._build_payload(
            model, messages, tools=tools, temperature=temperature, stream=True, think=think
        )
        accum_calls: dict[int, dict[str, str]] = {}

        with self.client.stream("POST", "/chat/completions", json=payload) as resp:
            if resp.status_code >= 400:
                resp.read()
                self._maybe_raise_tool_error(model, resp, tools)

            for raw_line in resp.iter_lines():
                line = raw_line.strip()
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    event = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                choices = event.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}

                reasoning = delta.get("reasoning_content") or ""
                if reasoning:
                    yield StreamChunk(kind="thinking", text=str(reasoning))

                content = delta.get("content") or ""
                if content:
                    yield StreamChunk(kind="token", text=str(content))

                for tc_delta in delta.get("tool_calls") or []:
                    idx = int(tc_delta.get("index", 0))
                    entry = accum_calls.setdefault(
                        idx, {"id": "", "name": "", "arguments": ""}
                    )
                    if tc_delta.get("id"):
                        entry["id"] = str(tc_delta["id"])
                    fn = tc_delta.get("function") or {}
                    if fn.get("name"):
                        entry["name"] += str(fn["name"])
                    if fn.get("arguments"):
                        entry["arguments"] += str(fn["arguments"])

        for idx in sorted(accum_calls):
            entry = accum_calls[idx]
            if not entry["name"]:
                continue
            try:
                loaded = json.loads(entry["arguments"]) if entry["arguments"].strip() else {}
                args = loaded if isinstance(loaded, dict) else {}
            except json.JSONDecodeError:
                args = {}
            yield StreamChunk(
                kind="tool_call",
                tool_call=ToolCall(
                    name=entry["name"],
                    arguments=args,
                    id=entry["id"] or f"call_{idx}",
                ),
            )
        yield StreamChunk(kind="done")
