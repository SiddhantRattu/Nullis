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
    ToolCallParseError,
    ToolUnsupportedError,
    is_tool_parse_error,
)


def _normalize_base_url(base_url: str) -> str:
    cleaned = base_url.strip().rstrip("/")
    parsed = urlsplit(cleaned)
    if parsed.path in {"", "/"}:
        return f"{cleaned}/v1"
    return cleaned


def _merge_content_values(a: Any, b: Any) -> Any:
    """Combine two message contents cleanly whether str or multimodal list[dict]."""
    if isinstance(a, list) or isinstance(b, list):
        parts: list[dict[str, Any]] = []
        for item in (a, b):
            if isinstance(item, list):
                parts.extend(dict(p) if isinstance(p, dict) else {"type": "text", "text": str(p)} for p in item)
            elif item is not None and str(item):
                parts.append({"type": "text", "text": str(item)})
        return parts
    s_a = str(a or "").strip()
    s_b = str(b or "").strip()
    if s_a and s_b:
        return f"{s_a}\n\n{s_b}"
    return s_a or s_b


def _prepend_system_to_content(sys_text: str, content: Any) -> Any:
    """Prepend system instructions onto a user message's str or multimodal list content."""
    if not sys_text:
        return content
    if isinstance(content, list):
        parts = [dict(p) if isinstance(p, dict) else {"type": "text", "text": str(p)} for p in content]
        for part in parts:
            if part.get("type") == "text":
                existing = str(part.get("text") or "").strip()
                part["text"] = f"{sys_text}\n\n{existing}" if existing else sys_text
                return parts
        return [{"type": "text", "text": sys_text}, *parts]
    existing = str(content or "").strip()
    return f"{sys_text}\n\n{existing}" if existing else sys_text


def _normalize_openai_messages(
    converted: list[dict[str, Any]],
    *,
    merge_system_into_user: bool = False,
    flatten_tool_roles: bool = False,
) -> list[dict[str, Any]]:
    """Normalize roles for strict chat templates (single system prompt, alternating user/assistant)."""
    sys_parts: list[str] = []
    non_sys: list[dict[str, Any]] = []
    for raw in converted:
        msg = dict(raw)
        role = str(msg.get("role") or "user")
        if role == "system":
            c = msg.get("content")
            txt = (
                "\n".join(str(p.get("text") or "") for p in c if isinstance(p, dict) and p.get("type") == "text").strip()
                if isinstance(c, list)
                else str(c or "").strip()
            )
            if txt:
                sys_parts.append(txt)
            continue

        if flatten_tool_roles:
            if role == "tool":
                tool_txt = str(msg.get("content") or "").strip()
                msg = {"role": "user", "content": f"[Tool result]\n{tool_txt}" if tool_txt else "[Tool result]"}
            elif role == "assistant" and msg.get("tool_calls"):
                msg.pop("tool_calls", None)
                if not str(msg.get("content") or "").strip() and not isinstance(msg.get("content"), list):
                    continue

        if not non_sys and msg.get("role") == "assistant" and (flatten_tool_roles or not msg.get("tool_calls")):
            continue

        if non_sys and msg.get("role") == "user" and non_sys[-1].get("role") == "user":
            non_sys[-1]["content"] = _merge_content_values(non_sys[-1].get("content"), msg.get("content"))
            continue

        if (
            non_sys
            and msg.get("role") == "assistant"
            and non_sys[-1].get("role") == "assistant"
            and not msg.get("tool_calls")
            and not non_sys[-1].get("tool_calls")
        ):
            non_sys[-1]["content"] = _merge_content_values(non_sys[-1].get("content"), msg.get("content"))
            continue

        non_sys.append(msg)

    sys_text = "\n\n".join(sys_parts).strip()
    if not sys_text:
        return non_sys
    if merge_system_into_user and non_sys and non_sys[0].get("role") == "user":
        non_sys[0]["content"] = _prepend_system_to_content(sys_text, non_sys[0].get("content"))
        return non_sys
    return [{"role": "system", "content": sys_text}, *non_sys]


def _to_openai_messages(
    messages: list[dict[str, Any]],
    *,
    merge_system_into_user: bool = False,
    flatten_tool_roles: bool = False,
) -> list[dict[str, Any]]:
    converted: list[dict[str, Any]] = []
    for msg in messages:
        role = msg.get("role", "user")
        raw_content = msg.get("content", "")
        if msg.get("images"):
            parts: list[dict[str, Any]] = [
                {"type": "text", "text": str(raw_content)}
            ]
            for img in msg["images"]:
                if isinstance(img, (bytes, bytearray)):
                    url_val = f"data:image/png;base64,{base64.b64encode(img).decode('ascii')}"
                else:
                    raw = str(img).strip()
                    url_val = raw if raw.startswith("data:") else f"data:image/png;base64,{raw}"
                parts.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": url_val},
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
    return _normalize_openai_messages(
        converted,
        merge_system_into_user=merge_system_into_user,
        flatten_tool_roles=flatten_tool_roles,
    )


def _parse_openai_tool_calls(raw_calls: list[dict[str, Any]] | None) -> list[ToolCall]:
    parsed: list[ToolCall] = []
    if not raw_calls:
        return parsed
    for idx, tc in enumerate(raw_calls):
        fn = tc.get("function") or {}
        name = str(fn.get("name") or "")
        raw_args = fn.get("arguments") or {}
        if isinstance(raw_args, str):
            if raw_args.strip():
                try:
                    loaded = json.loads(raw_args)
                except json.JSONDecodeError as exc:
                    raise ToolCallParseError(
                        f"Malformed JSON arguments for tool '{name}': {exc}"
                    ) from exc
                if not isinstance(loaded, dict):
                    raise ToolCallParseError(
                        f"Expected JSON object arguments for tool '{name}'."
                    )
                args = loaded
            else:
                args = {}
        elif isinstance(raw_args, dict):
            args = dict(raw_args)
        else:
            raise ToolCallParseError(
                f"Invalid tool argument type for '{name}': {type(raw_args).__name__}"
            )
        if name:
            parsed.append(
                ToolCall(
                    name=name,
                    arguments=args,
                    id=str(tc.get("id") or f"call_{idx}"),
                )
            )
    return parsed


def _extract_usage(body: dict[str, Any]) -> dict[str, Any]:
    """Merge OpenAI usage counters and llama.cpp timings into a normalized usage dict."""
    usage: dict[str, Any] = {}
    raw_usage = body.get("usage")
    if isinstance(raw_usage, dict):
        usage.update(raw_usage)
    timings = body.get("timings")
    if isinstance(timings, dict):
        for key in ("cache_n", "prompt_n", "predicted_n", "prompt_ms", "predicted_ms"):
            if key in timings and timings[key] is not None:
                usage[key] = timings[key]
    return usage


def _extract_logprobs(
    choice: dict[str, Any], body: dict[str, Any] | None = None
) -> list[dict[str, Any]]:
    """Extract token logprob entries from OpenAI or native llama-server responses."""
    raw_lp = choice.get("logprobs")
    if isinstance(raw_lp, dict) and isinstance(raw_lp.get("content"), list):
        return [dict(item) for item in raw_lp["content"] if isinstance(item, dict)]
    if isinstance(body, dict) and isinstance(body.get("completion_probabilities"), list):
        return [dict(item) for item in body["completion_probabilities"] if isinstance(item, dict)]
    return []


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
        provider_name: str = "openai_compatible",
    ) -> None:
        self.name = str(provider_name or "openai_compatible")
        self.base_url = _normalize_base_url(base_url)
        self.api_key = api_key
        self.supports_thinking_toggle = bool(supports_thinking_toggle)
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        from urllib.parse import urlparse

        host = (urlparse(self.base_url).hostname or "").strip().lower().strip("[]")
        is_loopback = host in {"127.0.0.1", "localhost", "::1"}
        self.client = httpx.Client(
            base_url=self.base_url,
            headers=headers,
            timeout=timeout,
            transport=transport,
            trust_env=not is_loopback,
        )
        self._cap_cache: dict[str, ModelCapabilities] = {}

    def close(self) -> None:
        try:
            self.client.close()
        except Exception:
            pass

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
        data = resp.json().get("data") or []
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
        cache_prompt: bool | None = None,
        response_format: dict[str, Any] | None = None,
        n_probs: int | None = None,
        merge_system_into_user: bool = False,
        flatten_tool_roles: bool = False,
        include_thinking_kwargs: bool = True,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model,
            "messages": _to_openai_messages(
                messages,
                merge_system_into_user=merge_system_into_user,
                flatten_tool_roles=flatten_tool_roles,
            ),
            "temperature": temperature,
            "stream": stream,
        }
        if tools:
            payload["tools"] = tools
        if self.supports_thinking_toggle and include_thinking_kwargs:
            payload["chat_template_kwargs"] = {"enable_thinking": bool(think)}
        if cache_prompt is not None:
            payload["cache_prompt"] = bool(cache_prompt)
        if response_format is not None:
            payload["response_format"] = response_format
        if n_probs is not None and int(n_probs) > 0:
            # Native llama-server n_probs avoids OpenAI logprobs+tools+stream 400 (#28478)
            payload["n_probs"] = int(n_probs)
        return payload

    @staticmethod
    def _extract_error_detail(resp: httpx.Response) -> str:
        try:
            data = resp.json()
        except Exception:
            data = None
        if isinstance(data, dict):
            err = data.get("error")
            if isinstance(err, dict) and err.get("message"):
                return str(err["message"]).strip()[:400]
            if err:
                return str(err).strip()[:400]
            for key in ("detail", "message"):
                if data.get(key):
                    return str(data[key]).strip()[:400]
        raw = str(getattr(resp, "text", "") or "").strip()
        if raw:
            return raw[:400]
        return str(getattr(resp, "reason_phrase", "") or f"HTTP {resp.status_code}")

    @staticmethod
    def _is_template_role_error(status_code: int, text: str) -> bool:
        if status_code not in {400, 422, 500}:
            return False
        low = str(text or "").lower()
        return any(
            tok in low
            for tok in (
                "alternate",
                "system role",
                "jinja",
                "chat template",
                "unable to generate parser for this template",
                "template",
            )
        )

    def _maybe_raise_tool_error(
        self, model: str, resp: httpx.Response, tools: list[dict[str, Any]] | None
    ) -> None:
        resp_text = str(getattr(resp, "text", "") or "")
        if tools and resp.status_code >= 400 and is_tool_parse_error(resp_text):
            raise ToolCallParseError(resp_text)
        low_text = resp_text.lower()
        if tools and resp.status_code in {400, 422, 500} and (
            any(tok in low_text for tok in ("tool", "jinja", "template", "alternate", "parser", "system role"))
            or self._is_template_role_error(resp.status_code, resp_text)
        ):
            caps = self.get_capabilities(model)
            caps.tools = False
            raise ToolUnsupportedError(self._extract_error_detail(resp))
        if resp.status_code >= 400:
            raise RuntimeError(
                f"Model server returned HTTP {resp.status_code}: {self._extract_error_detail(resp)}"
            )

    def chat(
        self,
        model: str,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.15,
        num_ctx: int = 8192,
        think: bool = False,
        cache_prompt: bool | None = None,
        response_format: dict[str, Any] | None = None,
        n_probs: int | None = None,
    ) -> ChatResponse:
        del num_ctx
        payload = self._build_payload(
            model,
            messages,
            tools=tools,
            temperature=temperature,
            stream=False,
            think=think,
            cache_prompt=cache_prompt,
            response_format=response_format,
            n_probs=n_probs,
        )
        resp = self.client.post("/chat/completions", json=payload)
        if not tools and self._is_template_role_error(resp.status_code, resp.text):
            retry_payload = self._build_payload(
                model,
                messages,
                tools=None,
                temperature=temperature,
                stream=False,
                think=think,
                cache_prompt=cache_prompt,
                response_format=response_format,
                n_probs=n_probs,
                merge_system_into_user=True,
                flatten_tool_roles=True,
                include_thinking_kwargs=False,
            )
            resp = self.client.post("/chat/completions", json=retry_payload)
        self._maybe_raise_tool_error(model, resp, tools)

        body = resp.json()
        choices = body.get("choices") or []
        choice0 = choices[0] if choices else {}
        msg = (choice0.get("message") if isinstance(choice0, dict) else {}) or {}
        content = (msg.get("content") or "").strip()
        thinking = (msg.get("reasoning_content") or "").strip()
        tool_calls = _parse_openai_tool_calls(msg.get("tool_calls"))
        usage = _extract_usage(body)
        logprobs = _extract_logprobs(choice0 if isinstance(choice0, dict) else {}, body)
        return ChatResponse(
            content=content,
            thinking=thinking,
            tool_calls=tool_calls,
            usage=usage,
            logprobs=logprobs,
        )

    def _consume_sse_response(
        self,
        resp: httpx.Response,
        accum_calls: dict[int, dict[str, str]],
    ) -> Iterator[StreamChunk]:
        final_usage: dict[str, Any] | None = None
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
            if isinstance(event, dict) and event.get("error"):
                err_obj = event["error"]
                err_msg = (
                    str(err_obj.get("message") or err_obj)
                    if isinstance(err_obj, dict)
                    else str(err_obj)
                )
                if is_tool_parse_error(err_msg):
                    raise ToolCallParseError(err_msg)
                raise RuntimeError(err_msg)
            event_usage = _extract_usage(event)
            if event_usage:
                final_usage = event_usage
            choices = event.get("choices") or []
            if not choices:
                continue
            choice0 = choices[0]
            delta = choice0.get("delta") or {}
            lps = _extract_logprobs(choice0, event)
            token_lp = lps[0] if lps else None

            reasoning = delta.get("reasoning_content") or ""
            if reasoning:
                yield StreamChunk(kind="thinking", text=str(reasoning))

            content = delta.get("content") or ""
            if content:
                yield StreamChunk(kind="token", text=str(content), logprob=token_lp)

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
            raw_stream_args = entry["arguments"]
            if raw_stream_args.strip():
                try:
                    loaded = json.loads(raw_stream_args)
                except json.JSONDecodeError as exc:
                    raise ToolCallParseError(
                        f"Malformed JSON arguments for tool '{entry['name']}': {exc}"
                    ) from exc
                if not isinstance(loaded, dict):
                    raise ToolCallParseError(
                        f"Expected JSON object arguments for tool '{entry['name']}'."
                    )
                args = loaded
            else:
                args = {}
            yield StreamChunk(
                kind="tool_call",
                tool_call=ToolCall(
                    name=entry["name"],
                    arguments=args,
                    id=entry["id"] or f"call_{idx}",
                ),
            )
        yield StreamChunk(kind="done", usage=final_usage)

    def stream_chat(
        self,
        model: str,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.15,
        num_ctx: int = 8192,
        think: bool = False,
        cache_prompt: bool | None = None,
        response_format: dict[str, Any] | None = None,
        n_probs: int | None = None,
    ) -> Iterator[StreamChunk]:
        del num_ctx
        payload = self._build_payload(
            model,
            messages,
            tools=tools,
            temperature=temperature,
            stream=True,
            think=think,
            cache_prompt=cache_prompt,
            response_format=response_format,
            n_probs=n_probs,
        )
        accum_calls: dict[int, dict[str, str]] = {}
        needs_strict_retry = False

        with self.client.stream("POST", "/chat/completions", json=payload) as resp:
            if resp.status_code >= 400:
                resp.read()
                if not tools and self._is_template_role_error(resp.status_code, resp.text):
                    needs_strict_retry = True
                else:
                    self._maybe_raise_tool_error(model, resp, tools)
            else:
                yield from self._consume_sse_response(resp, accum_calls)

        if needs_strict_retry:
            retry_payload = self._build_payload(
                model,
                messages,
                tools=None,
                temperature=temperature,
                stream=True,
                think=think,
                cache_prompt=cache_prompt,
                response_format=response_format,
                n_probs=n_probs,
                merge_system_into_user=True,
                flatten_tool_roles=True,
                include_thinking_kwargs=False,
            )
            with self.client.stream("POST", "/chat/completions", json=retry_payload) as retry_resp:
                if retry_resp.status_code >= 400:
                    retry_resp.read()
                    self._maybe_raise_tool_error(model, retry_resp, tools)
                yield from self._consume_sse_response(retry_resp, accum_calls)
