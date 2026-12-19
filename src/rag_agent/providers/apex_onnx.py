"""Native in-process ONNX Runtime engine and LLMProvider for Nullis-Apex-Geo models.

Runs custom ApexTransformer architectures (Canon-ABCD + XSA + G1 + partial RoPE + GQA)
directly inside Nullis using only already-bundled ``onnxruntime``, ``tokenizers``,
and ``numpy`` — zero PyTorch, zero external server process, MSIX-compatible.
"""

from __future__ import annotations

import json
import os
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np

from rag_agent.providers.base import (
    ChatResponse,
    LLMProvider,
    ModelCapabilities,
    ModelInfo,
    StreamChunk,
)

DEFAULT_APEX_STOP_SEQUENCES: tuple[str, ...] = ("\nUser:", "\nSystem:")


def format_apex_chat_prompt(messages: list[dict[str, Any]]) -> str:
    """Format OpenAI-style messages into Apex SFT chat prompt format (matches serve_apex.py)."""
    sys_parts: list[str] = []
    turns: list[str] = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or "user").strip().lower()
        raw_content = msg.get("content", "")
        if isinstance(raw_content, list):
            text_pieces = [
                str(part.get("text") or "")
                for part in raw_content
                if isinstance(part, dict) and part.get("text")
            ]
            content = "\n".join(text_pieces).strip()
        else:
            content = str(raw_content or "").strip()
        if not content:
            continue
        if role == "system":
            sys_parts.append(content)
        elif role == "user":
            turns.append(f"User:\n{content}")
        elif role == "assistant":
            turns.append(f"Assistant:\n{content}")
    parts: list[str] = []
    if sys_parts:
        parts.append("System:\n" + "\n\n".join(sys_parts))
    parts.extend(turns)
    parts.append("Assistant:")
    return "\n\n".join(parts)


def trim_at_stop(text: str, stop_sequences: tuple[str, ...] | list[str]) -> tuple[str, bool]:
    """Trim generated text at the earliest stop sequence; return ``(trimmed, hit_stop)``."""
    earliest = len(text)
    hit = False
    for stop in stop_sequences:
        if not stop:
            continue
        idx = text.find(stop)
        if idx != -1 and idx < earliest:
            earliest = idx
            hit = True
    return text[:earliest], hit


def resolve_apex_companion_paths(model_path: Path | str) -> tuple[Path | None, Path | None]:
    """Locate the companion ``.onnx.json`` config and tokenizer JSON for an ONNX model."""
    target = Path(model_path)
    parent = target.parent

    cfg_candidates = [
        Path(f"{target}.json"),
        target.with_suffix(".json"),
        parent / "apex_onnx_config.json",
    ]
    cfg_path = next((p for p in cfg_candidates if p.is_file()), None)

    tok_names: list[str] = []
    if cfg_path is not None:
        try:
            meta = json.loads(cfg_path.read_text(encoding="utf-8"))
            if isinstance(meta, dict) and meta.get("tokenizer_filename"):
                tok_names.append(Path(str(meta["tokenizer_filename"])).name)
        except Exception:
            pass
    tok_names.extend(["tokenizer_geo_32k.json", f"{target.stem}.tokenizer.json", "tokenizer.json"])

    tok_path: Path | None = None
    seen: set[str] = set()
    for name in tok_names:
        if not name or name in seen:
            continue
        seen.add(name)
        cand = parent / name
        if cand.is_file():
            tok_path = cand
            break
    return cfg_path, tok_path


def _sample_next_token(
    logits: np.ndarray,
    *,
    generated_ids: list[int],
    temperature: float,
    top_k: int,
    top_p: float,
    repetition_penalty: float,
    rng: np.random.Generator,
) -> int:
    """Sample next token id in pure NumPy with repetition penalty, top-k, and top-p."""
    vec = np.asarray(logits, dtype=np.float64).copy()

    if repetition_penalty > 1.0 and generated_ids:
        for tid in set(generated_ids):
            if 0 <= tid < vec.shape[0]:
                if vec[tid] > 0.0:
                    vec[tid] /= repetition_penalty
                else:
                    vec[tid] *= repetition_penalty

    if temperature <= 1e-5:
        return int(np.argmax(vec))

    vec = vec / float(temperature)
    vocab = vec.shape[0]
    if 0 < top_k < vocab:
        kth = np.partition(vec, vocab - top_k)[vocab - top_k]
        vec[vec < kth] = -np.inf

    max_v = float(np.max(vec))
    if not np.isfinite(max_v):
        return int(np.argmax(logits))
    exp_v = np.exp(vec - max_v)
    probs = exp_v / float(np.sum(exp_v))

    if 0.0 < top_p < 1.0:
        order = np.argsort(probs)[::-1]
        sorted_probs = probs[order]
        cum = np.cumsum(sorted_probs)
        keep_mask = cum <= top_p
        if keep_mask.size > 0:
            keep_mask[0] = True
        kept_idx = order[keep_mask]
        kept_probs = probs[kept_idx]
        total = float(np.sum(kept_probs))
        if total > 0.0 and np.isfinite(total):
            kept_probs = kept_probs / total
            return int(rng.choice(kept_idx, p=kept_probs))

    total = float(np.sum(probs))
    if total <= 0.0 or not np.isfinite(total):
        return int(np.argmax(logits))
    probs = probs / total
    return int(rng.choice(vocab, p=probs))


class ApexOnnxEngine:
    """Loaded ONNX Runtime session + tokenizer for autoregressive Apex inference."""

    def __init__(
        self,
        model_path: Path | str,
        *,
        config_path: Path | str | None = None,
        tokenizer_path: Path | str | None = None,
        session: Any | None = None,
        tokenizer: Any | None = None,
    ) -> None:
        self.model_path = Path(model_path)
        auto_cfg, auto_tok = resolve_apex_companion_paths(self.model_path)
        self.config_path = Path(config_path) if config_path is not None else auto_cfg
        self.tokenizer_path = Path(tokenizer_path) if tokenizer_path is not None else auto_tok
        self._lock = threading.Lock()

        meta: dict[str, Any] = {}
        if self.config_path is not None and self.config_path.is_file():
            meta = json.loads(self.config_path.read_text(encoding="utf-8"))
        self.config: dict[str, Any] = meta

        if tokenizer is not None:
            self.tokenizer = tokenizer
        else:
            if self.tokenizer_path is None or not self.tokenizer_path.is_file():
                raise RuntimeError(
                    f"Tokenizer file not found for ONNX model '{self.model_path.name}'. "
                    "Re-download Nullis Apex Geo 135M from AI Models to fetch tokenizer_geo_32k.json."
                )
            from tokenizers import Tokenizer

            self.tokenizer = Tokenizer.from_file(str(self.tokenizer_path))

        if session is not None:
            self.session = session
        else:
            if not self.model_path.is_file():
                raise RuntimeError(f"ONNX model file not found: {self.model_path}")
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            cpu_count = os.cpu_count() or 4
            opts.intra_op_num_threads = max(1, min(8, cpu_count // 2 or 1))
            opts.inter_op_num_threads = 1

            env_ep = os.getenv("NULLIS_APEX_ORT_PROVIDER", "").strip()
            providers = [env_ep, "CPUExecutionProvider"] if env_ep else ["CPUExecutionProvider"]
            available = set(ort.get_available_providers())
            filtered = [p for p in providers if p in available] or ["CPUExecutionProvider"]
            self.session = ort.InferenceSession(
                str(self.model_path),
                sess_options=opts,
                providers=filtered,
            )

        self.bos_id = int(self.config.get("bos_id", self._token_to_id("<|bos|>", 1)))
        self.eos_id = int(self.config.get("eos_id", self._token_to_id("<|eos|>", 2)))
        self.pad_id = int(self.config.get("pad_id", self._token_to_id("<|pad|>", 0)))
        self.max_seq_len = int(self.config.get("max_seq_len", 2048))
        self.n_layers = int(self.config.get("n_layers", 32))
        self.n_kv_heads = int(self.config.get("n_kv_heads", 3))
        self.head_dim = int(self.config.get("head_dim", 64))
        self.stop_sequences: tuple[str, ...] = tuple(
            str(s) for s in (self.config.get("stop_sequences") or DEFAULT_APEX_STOP_SEQUENCES)
        )

        # Resolve I/O names from config or live ORT session metadata.
        sess_inputs = list(self.session.get_inputs())
        sess_outputs = list(self.session.get_outputs())
        self.input_names: list[str] = list(
            self.config.get("input_names") or [inp.name for inp in sess_inputs]
        )
        self.output_names: list[str] = list(
            self.config.get("output_names") or [out.name for out in sess_outputs]
        )
        self.cache_shapes: dict[str, list[int]] = dict(self.config.get("cache_shapes") or {})
        self._input_meta: dict[str, list[Any]] = {
            inp.name: list(getattr(inp, "shape", []) or []) for inp in sess_inputs
        }

    def _token_to_id(self, token: str, default: int) -> int:
        try:
            tid = self.tokenizer.token_to_id(token)
            return int(tid) if tid is not None else default
        except Exception:
            return default

    def _initial_cache_feed(self) -> dict[str, np.ndarray]:
        feed: dict[str, np.ndarray] = {}
        for name in self.input_names[1:]:
            if name in {"past_k", "past_v"}:
                feed[name] = np.zeros(
                    (self.n_layers, 1, self.n_kv_heads, 0, self.head_dim),
                    dtype=np.float32,
                )
            elif name in self.cache_shapes:
                shape = [int(d) for d in self.cache_shapes[name]]
                feed[name] = np.zeros(shape, dtype=np.float32)
            else:
                raw_shape = self._input_meta.get(name) or []
                resolved = [int(d) if isinstance(d, int) and d > 0 else 1 for d in raw_shape]
                feed[name] = np.zeros(resolved, dtype=np.float32)
        return feed

    def _encode_prompt(self, prompt: str, max_new_tokens: int) -> list[int]:
        enc = self.tokenizer.encode(prompt)
        ids = list(enc.ids)
        if not ids or ids[0] != self.bos_id:
            ids = [self.bos_id] + ids
        max_prompt = max(16, self.max_seq_len - max(16, min(max_new_tokens, self.max_seq_len // 2)))
        if len(ids) > max_prompt:
            ids = [self.bos_id] + ids[-(max_prompt - 1) :]
        return ids

    def _decode_ids(self, ids: list[int]) -> str:
        if not ids:
            return ""
        return str(self.tokenizer.decode(ids, skip_special_tokens=True))

    def stream_generate(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float = 0.2,
        max_new_tokens: int = 256,
        top_k: int = 40,
        top_p: float = 0.9,
        repetition_penalty: float = 1.18,
        seed: int | None = None,
    ) -> Iterator[StreamChunk]:
        """Run unified cached prefill + autoregressive decode, streaming text chunks."""
        prompt = format_apex_chat_prompt(messages)
        req_tokens = max(1, min(int(max_new_tokens), max(1, self.max_seq_len - 16)))
        prompt_ids = self._encode_prompt(prompt, req_tokens)
        budget = max(1, min(req_tokens, self.max_seq_len - len(prompt_ids)))
        holdback = max((len(s) for s in self.stop_sequences), default=0)
        rng = np.random.default_rng(seed)

        t0 = time.perf_counter()
        generated_ids: list[int] = []
        emitted_len = 0

        with self._lock:
            feed = self._initial_cache_feed()
            feed[self.input_names[0]] = np.asarray([prompt_ids], dtype=np.int64)
            outputs = self.session.run(self.output_names, feed)
            next_logits = outputs[0][0, -1]

            for _ in range(budget):
                next_id = _sample_next_token(
                    next_logits,
                    generated_ids=generated_ids,
                    temperature=float(temperature),
                    top_k=int(top_k),
                    top_p=float(top_p),
                    repetition_penalty=float(repetition_penalty),
                    rng=rng,
                )
                if next_id == self.eos_id:
                    break
                generated_ids.append(next_id)

                decoded = self._decode_ids(generated_ids)
                trimmed, hit_stop = trim_at_stop(decoded, self.stop_sequences)
                if hit_stop:
                    if len(trimmed) > emitted_len:
                        delta = trimmed[emitted_len:]
                        emitted_len = len(trimmed)
                        if delta:
                            yield StreamChunk(kind="token", text=delta)
                    break

                # Real-time loop breaker: stop immediately if a substantial line/sentence repeats.
                if len(generated_ids) >= 40 and decoded.endswith(("\n", ".", "!", "?")):
                    norm_lines = [
                        " ".join(seg.strip().lower().split())
                        for seg in decoded.replace("\r", "\n").split("\n")
                        if len(seg.strip()) >= 28
                    ]
                    if len(norm_lines) >= 2 and len(norm_lines) != len(set(norm_lines)):
                        break

                safe_end = max(emitted_len, len(decoded) - holdback)
                if safe_end > emitted_len:
                    delta = decoded[emitted_len:safe_end]
                    emitted_len = safe_end
                    if delta:
                        yield StreamChunk(kind="token", text=delta)

                if len(generated_ids) >= budget:
                    break

                step_feed: dict[str, np.ndarray] = {
                    self.input_names[0]: np.asarray([[next_id]], dtype=np.int64)
                }
                for idx, inp_name in enumerate(self.input_names[1:], start=1):
                    step_feed[inp_name] = outputs[idx]
                outputs = self.session.run(self.output_names, step_feed)
                next_logits = outputs[0][0, -1]

            # Flush any remaining buffered tail cleanly.
            final_decoded, _ = trim_at_stop(self._decode_ids(generated_ids), self.stop_sequences)
            final_clean = final_decoded.rstrip()
            if len(final_clean) > emitted_len:
                tail = final_clean[emitted_len:]
                if tail:
                    yield StreamChunk(kind="token", text=tail)

        elapsed_s = max(1e-6, time.perf_counter() - t0)
        usage = {
            "prompt_tokens": len(prompt_ids),
            "completion_tokens": len(generated_ids),
            "total_tokens": len(prompt_ids) + len(generated_ids),
            "tokens_per_second": round(len(generated_ids) / elapsed_s, 2),
        }
        yield StreamChunk(kind="done", usage=usage)

    def close(self) -> None:
        with self._lock:
            self.session = None


class ApexOnnxManager:
    """Process-wide thread-safe cache of loaded ApexOnnxEngine instances."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._engines: dict[str, ApexOnnxEngine] = {}

    def get_engine(self, model_path: Path | str) -> ApexOnnxEngine:
        resolved = str(Path(model_path).resolve())
        with self._lock:
            eng = self._engines.get(resolved)
            if eng is None or eng.session is None:
                eng = ApexOnnxEngine(model_path)
                self._engines[resolved] = eng
            return eng

    def unload(self, model_path: Path | str | None = None) -> None:
        with self._lock:
            if model_path is None:
                for eng in self._engines.values():
                    eng.close()
                self._engines.clear()
                return
            resolved = str(Path(model_path).resolve())
            eng = self._engines.pop(resolved, None)
            if eng is not None:
                eng.close()

    def loaded_models(self) -> list[str]:
        with self._lock:
            return [Path(p).name for p, eng in self._engines.items() if eng.session is not None]


_APEX_ONNX_MANAGER = ApexOnnxManager()


def get_apex_onnx_manager() -> ApexOnnxManager:
    """Return the process-wide ApexOnnxManager singleton."""
    return _APEX_ONNX_MANAGER


class ApexOnnxProvider(LLMProvider):
    """LLMProvider backed by native in-process ApexOnnxEngine."""

    name = "apex_onnx"

    def __init__(
        self,
        model_path: Path | str,
        *,
        manager: ApexOnnxManager | None = None,
        engine: ApexOnnxEngine | None = None,
        max_new_tokens: int = 220,
    ) -> None:
        self.model_path = Path(model_path)
        self._manager = manager if manager is not None else get_apex_onnx_manager()
        self._injected_engine = engine
        self.max_new_tokens = max(32, int(max_new_tokens))

    def _get_engine(self) -> ApexOnnxEngine:
        if self._injected_engine is not None:
            return self._injected_engine
        return self._manager.get_engine(self.model_path)

    def list_models(self, include_capabilities: bool = False) -> list[ModelInfo]:
        if not self.model_path.is_file() and self._injected_engine is None:
            return []
        size_bytes = self.model_path.stat().st_size if self.model_path.is_file() else None
        return [
            ModelInfo(
                name=self.model_path.name,
                provider=self.name,
                size_bytes=size_bytes,
                capabilities=self.get_capabilities(self.model_path.name) if include_capabilities else None,
            )
        ]

    def get_capabilities(self, model: str) -> ModelCapabilities:
        ctx = 2048
        try:
            cfg_path, _ = resolve_apex_companion_paths(self.model_path)
            if cfg_path is not None and cfg_path.is_file():
                meta = json.loads(cfg_path.read_text(encoding="utf-8"))
                if isinstance(meta, dict) and meta.get("max_seq_len"):
                    ctx = int(meta["max_seq_len"])
        except Exception:
            pass
        return ModelCapabilities(
            tools=False,
            thinking=False,
            vision=False,
            context_length=ctx,
        )

    def chat(
        self,
        model: str,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.15,
        num_ctx: int = 2048,
        think: bool = False,
    ) -> ChatResponse:
        parts: list[str] = []
        usage: dict[str, Any] = {}
        for chunk in self.stream_chat(
            model,
            messages,
            tools=tools,
            temperature=temperature,
            num_ctx=num_ctx,
            think=think,
        ):
            if chunk.kind == "token" and chunk.text:
                parts.append(chunk.text)
            elif chunk.kind == "done" and chunk.usage:
                usage = dict(chunk.usage)
        return ChatResponse(content="".join(parts).strip(), usage=usage)

    def stream_chat(
        self,
        model: str,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.15,
        num_ctx: int = 2048,
        think: bool = False,
    ) -> Iterator[StreamChunk]:
        eng = self._get_engine()
        yield from eng.stream_generate(
            messages,
            temperature=temperature,
            max_new_tokens=self.max_new_tokens,
        )
