"""Managed llama-server runtime and Hugging Face GGUF local LLM provider."""

from __future__ import annotations

import atexit
import json
import os
import shutil
import socket
import subprocess
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx

from rag_agent.config import (
    bundled_hf_runtime_dir,
    is_packaged_windows_app,
    resolve_hf_runtime_dir,
)
from rag_agent.model_hub import list_installed_models, safe_model_path
from rag_agent.providers.base import (
    ChatResponse,
    LLMProvider,
    ModelCapabilities,
    ModelInfo,
    StreamChunk,
    ToolUnsupportedError,
)
from rag_agent.providers.openai_compat import OpenAICompatibleProvider


def find_llama_server_binary(runtime_dir: Path | None = None) -> Path | None:
    """Locate the managed or bundled llama-server executable if installed."""
    env_bin = os.getenv("NULLIS_LLAMA_SERVER_BIN", "").strip()
    if env_bin:
        p = Path(env_bin)
        if p.is_file():
            return p

    exe_name = "llama-server.exe" if os.name == "nt" else "llama-server"
    rt_dir = Path(runtime_dir) if runtime_dir is not None else resolve_hf_runtime_dir()
    bundled_dir = bundled_hf_runtime_dir()

    search_dirs: list[Path] = []
    if is_packaged_windows_app():
        if bundled_dir is not None:
            search_dirs.append(bundled_dir)
        search_dirs.append(rt_dir)
    else:
        search_dirs.append(rt_dir)
        if bundled_dir is not None:
            search_dirs.append(bundled_dir)

    for cand_dir in search_dirs:
        candidate = cand_dir / exe_name
        if candidate.is_file():
            return candidate

    found = shutil.which("llama-server")
    if found:
        p = Path(found)
        if p.is_file():
            return p
    return None


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class LlamaServerManager:
    """Lifecycle manager for the local llama.cpp OpenAI-compatible HTTP server."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[Any] | None = None
        self._port: int | None = None
        self._model_path: Path | None = None
        self._num_ctx: int = 8192
        self._n_gpu_layers: int = -1
        self._runtime_dir: Path | None = None
        self._ready: bool = False

    def _stop_locked(self) -> None:
        proc = self._proc
        self._proc = None
        self._port = None
        self._model_path = None
        self._ready = False
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=4.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

    def stop(self) -> None:
        """Stop the running llama-server process cleanly."""
        with self._lock:
            self._stop_locked()

    def status(self, runtime_dir: Path | None = None) -> dict[str, Any]:
        """Return installation and running status for llama-server."""
        with self._lock:
            eff_rt = runtime_dir if runtime_dir is not None else self._runtime_dir
            binary = find_llama_server_binary(eff_rt)
            running = bool(self._proc is not None and self._proc.poll() is None)
            if not running and self._proc is not None:
                self._proc = None
                self._port = None
                self._model_path = None
            backend = None
            release_tag = None
            bundled_dir = bundled_hf_runtime_dir()
            is_bundled = bool(
                binary is not None
                and bundled_dir is not None
                and binary.resolve().parent == bundled_dir.resolve()
            )
            meta_dirs: list[Path] = []
            if binary is not None:
                meta_dirs.append(binary.resolve().parent)
            if eff_rt is not None and Path(eff_rt) not in meta_dirs:
                meta_dirs.append(Path(eff_rt))
            for meta_dir in meta_dirs:
                meta_file = meta_dir / "runtime_meta.json"
                if meta_file.is_file():
                    try:
                        meta = json.loads(meta_file.read_text(encoding="utf-8"))
                        backend = meta.get("backend")
                        release_tag = meta.get("release_tag")
                        break
                    except Exception:
                        pass
            if backend is None and binary is not None:
                backend = "system"
            return {
                "binary_found": binary is not None,
                "binary_path": str(binary) if binary is not None else None,
                "backend": backend,
                "release_tag": release_tag,
                "bundled": is_bundled,
                "runtime_download_allowed": not is_packaged_windows_app(),
                "running": running,
                "port": self._port if running else None,
                "loaded_model": self._model_path.name if (running and self._model_path) else None,
                "loaded_model_path": str(self._model_path) if (running and self._model_path) else None,
            }

    def ensure_running(
        self,
        model_path: Path,
        *,
        num_ctx: int = 8192,
        n_gpu_layers: int = -1,
        runtime_dir: Path | None = None,
        wait_seconds: float = 30.0,
    ) -> str:
        """Ensure llama-server is running with model_path and return its /v1 base URL."""
        target = Path(model_path).resolve()
        if not target.is_file():
            raise RuntimeError(f"GGUF model file not found: {target}")

        binary = find_llama_server_binary(runtime_dir)
        if binary is None:
            raise RuntimeError(
                "Built-in Hugging Face engine (llama-server) is not installed yet. "
                "Open Models (HF) and click 'Install Local Engine'."
            )

        ctx = max(1024, int(num_ctx))
        ngl = int(n_gpu_layers)
        with self._lock:
            if (
                self._proc is not None
                and self._proc.poll() is None
                and self._ready
                and self._model_path == target
                and self._num_ctx == ctx
                and self._n_gpu_layers == ngl
                and self._port is not None
            ):
                return f"http://127.0.0.1:{self._port}/v1"

            self._stop_locked()
            port = _pick_free_port()
            cmd = [
                str(binary),
                "-m",
                str(target),
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "-c",
                str(ctx),
                "-ngl",
                str(ngl),
                "--jinja",
                "--flash-attn",
                "auto",
            ]
            popen_kwargs: dict[str, Any] = {
                "stdin": subprocess.DEVNULL,
                "stdout": subprocess.DEVNULL,
                "stderr": subprocess.DEVNULL,
                "cwd": str(binary.parent),
            }
            if os.name == "nt":
                popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000) | getattr(
                    subprocess, "CREATE_NEW_PROCESS_GROUP", 0
                )
            else:
                popen_kwargs["start_new_session"] = True

            proc = subprocess.Popen(cmd, **popen_kwargs)
            self._proc = proc
            self._port = port
            self._model_path = target
            self._num_ctx = ctx
            self._n_gpu_layers = ngl
            self._runtime_dir = Path(runtime_dir) if runtime_dir is not None else resolve_hf_runtime_dir()
            self._ready = False

            health_url = f"http://127.0.0.1:{port}/health"
            deadline = time.perf_counter() + max(1.0, float(wait_seconds))
            last_err: str = ""
            with httpx.Client(timeout=2.0) as client:
                while time.perf_counter() < deadline:
                    if proc.poll() is not None:
                        rc = proc.returncode
                        if self._proc is proc:
                            self._stop_locked()
                        raise RuntimeError(f"llama-server exited unexpectedly (code {rc}).")
                    try:
                        resp = client.get(health_url)
                        if resp.status_code == 200:
                            self._ready = True
                            return f"http://127.0.0.1:{port}/v1"
                        last_err = f"HTTP {resp.status_code}"
                    except Exception as exc:
                        last_err = str(exc)
                    time.sleep(0.2)

            if self._proc is proc:
                self._stop_locked()
            raise RuntimeError(
                f"Timed out waiting for llama-server to load '{target.name}' ({last_err or 'no response'})."
            )


_SERVER_MANAGER = LlamaServerManager()
atexit.register(_SERVER_MANAGER.stop)


def get_llama_server_manager() -> LlamaServerManager:
    """Return the process-wide LlamaServerManager singleton."""
    return _SERVER_MANAGER


class HFLocalProvider(LLMProvider):
    """Local Hugging Face GGUF provider backed by managed llama-server."""

    name = "huggingface"

    def __init__(
        self,
        models_dir: Path,
        *,
        active_model: str = "",
        num_ctx: int = 8192,
        n_gpu_layers: int = -1,
        runtime_dir: Path | None = None,
        server_manager: LlamaServerManager | None = None,
    ) -> None:
        self.models_dir = Path(models_dir)
        self.active_model = str(active_model or "")
        self.num_ctx = max(1024, int(num_ctx))
        self.n_gpu_layers = int(n_gpu_layers)
        self.runtime_dir = runtime_dir if runtime_dir is not None else resolve_hf_runtime_dir()
        self.server_manager = server_manager if server_manager is not None else get_llama_server_manager()
        self._delegate_url: str = ""
        self._delegate: OpenAICompatibleProvider | None = None
        self._tools_unsupported: set[str] = set()

    def get_capabilities(self, model: str) -> ModelCapabilities:
        low = str(model or "").lower()
        return ModelCapabilities(
            tools=(str(model or "") not in self._tools_unsupported),
            thinking=("qwen3" in low or "r1" in low or "thinking" in low),
            vision=False,
            context_length=self.num_ctx,
        )

    def list_models(self, include_capabilities: bool = False) -> list[ModelInfo]:
        if find_llama_server_binary(self.runtime_dir) is None:
            raise RuntimeError(
                "Built-in Hugging Face engine (llama-server) is not installed yet. Install it in Models (HF)."
            )
        installed = list_installed_models(self.models_dir)
        if not installed:
            raise RuntimeError(
                "No Hugging Face GGUF models downloaded yet. Download a model in Models (HF)."
            )
        return [
            ModelInfo(
                name=entry["filename"],
                provider=self.name,
                size_bytes=entry["size_bytes"],
                capabilities=self.get_capabilities(entry["filename"]) if include_capabilities else None,
            )
            for entry in installed
        ]

    def _resolve_model_path(self, model: str) -> Path:
        req_name = str(model or "").strip()
        if req_name and req_name.lower().endswith(".gguf"):
            p = safe_model_path(self.models_dir, req_name)
            if not p.is_file():
                raise RuntimeError(f"Requested GGUF model '{req_name}' not found in {self.models_dir}.")
            return p

        if self.active_model and self.active_model.lower().endswith(".gguf"):
            try:
                p = safe_model_path(self.models_dir, self.active_model)
                if p.is_file():
                    return p
            except ValueError:
                pass

        installed = list_installed_models(self.models_dir)
        if installed:
            return Path(installed[0]["path"])
        raise RuntimeError(
            "No local .gguf model found. Download a model in Models (HF) before chatting with Hugging Face."
        )

    def _get_delegate(
        self, model: str, *, num_ctx: int | None = None
    ) -> tuple[str, OpenAICompatibleProvider]:
        model_path = self._resolve_model_path(model)
        eff_ctx = max(1024, int(num_ctx if num_ctx is not None else self.num_ctx))
        base_url = self.server_manager.ensure_running(
            model_path,
            num_ctx=eff_ctx,
            n_gpu_layers=self.n_gpu_layers,
            runtime_dir=self.runtime_dir,
        )
        if self._delegate is None or self._delegate_url != base_url:
            self._delegate_url = base_url
            self._delegate = OpenAICompatibleProvider(
                base_url=base_url,
                api_key="nullis-local",
                supports_thinking_toggle=True,
            )
        return model_path.name, self._delegate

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
        model_name, client = self._get_delegate(model, num_ctx=num_ctx)
        try:
            return client.chat(
                model_name,
                messages,
                tools=tools,
                temperature=temperature,
                num_ctx=num_ctx,
                think=think,
            )
        except ToolUnsupportedError:
            self._tools_unsupported.add(model_name)
            raise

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
        model_name, client = self._get_delegate(model, num_ctx=num_ctx)
        try:
            yield from client.stream_chat(
                model_name,
                messages,
                tools=tools,
                temperature=temperature,
                num_ctx=num_ctx,
                think=think,
            )
        except ToolUnsupportedError:
            self._tools_unsupported.add(model_name)
            raise
