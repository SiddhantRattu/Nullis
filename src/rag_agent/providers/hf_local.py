"""Managed llama-server runtime and Hugging Face GGUF local LLM provider."""

from __future__ import annotations

import atexit
import json
import os
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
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
from rag_agent.model_hub import list_installed_models, load_models_catalog, safe_model_path
from rag_agent.providers.base import (
    ChatResponse,
    LLMProvider,
    ModelCapabilities,
    ModelInfo,
    StreamChunk,
    ToolUnsupportedError,
)
from rag_agent.providers.openai_compat import OpenAICompatibleProvider


_VALID_KV_CACHE_TYPES = {"f16", "q8_0", "q4_0"}
_LARGE_MODEL_TAGS = ("7b", "8b", "9b", "12b", "14b", "27b", "32b", "70b")
_LARGE_MODEL_BYTES = int(4.5 * 1024 * 1024 * 1024)


def select_kv_cache_type(model_path: Path | str, kv_cache_type: str = "auto") -> str:
    """Choose safe llama-server KV cache quantization ('f16', 'q8_0', or 'q4_0')."""
    req = str(kv_cache_type or "auto").strip().lower()
    if req in _VALID_KV_CACHE_TYPES:
        return req
    if req != "auto":
        raise ValueError(f"Unsupported kv_cache_type '{kv_cache_type}'. Expected auto, f16, q8_0, or q4_0.")

    p = Path(model_path)
    low_name = p.name.lower()
    if any(tag in low_name for tag in _LARGE_MODEL_TAGS):
        return "q4_0"
    try:
        if p.is_file() and p.stat().st_size >= _LARGE_MODEL_BYTES:
            return "q4_0"
    except OSError:
        pass
    return "q8_0"


def query_free_vram_mb() -> int | None:
    """Return free GPU VRAM in MiB on device 0 via NVML ctypes or nvidia-smi, or None."""
    try:
        from rag_agent.server.hardware import _query_nvidia_gpus_nvml

        nvml_gpus = _query_nvidia_gpus_nvml()
        if nvml_gpus:
            free_gb = nvml_gpus[0].get("vram_free_gb")
            if free_gb is not None:
                return max(0, int(round(float(free_gb) * 1024.0)))
        if nvml_gpus is not None:
            return None
    except Exception:
        pass

    smi = shutil.which("nvidia-smi")
    if not smi:
        return None
    try:
        from rag_agent.server.hardware import _hidden_windows_subprocess_kwargs

        proc = subprocess.run(
            [smi, "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=1.5,
            check=False,
            **_hidden_windows_subprocess_kwargs(),
        )
        if proc.returncode == 0 and proc.stdout.strip():
            first_line = proc.stdout.strip().splitlines()[0].strip()
            return int(float(first_line))
    except Exception:
        pass
    return None


def compute_safe_num_ctx(
    requested_ctx: int,
    free_vram_mb: int | None,
    *,
    model_loaded: bool = False,
    model_size_bytes: int | None = None,
) -> int:
    """Elastic FlexQuant step-down (32K -> 16K -> 8K -> 4K) based on available VRAM."""
    req = max(1024, int(requested_ctx))
    if free_vram_mb is None or req <= 4096:
        return req

    model_mb = int((model_size_bytes or 0) / (1024 * 1024))
    headroom_mb = int(free_vram_mb) if model_loaded else (int(free_vram_mb) - model_mb)
    if headroom_mb < 600:
        cap = 4096
    elif headroom_mb < 1200:
        cap = 8192
    elif headroom_mb < 2200:
        cap = 16384
    else:
        cap = req
    return max(1024, min(req, cap))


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


def resolve_mmproj_path(model_path: Path | str) -> Path | None:
    """Locate a companion multimodal projector (.gguf) file for a local GGUF checkpoint."""
    target = Path(model_path)
    parent = target.parent
    sidecar = Path(str(target) + ".mmproj")
    if sidecar.is_file():
        try:
            ref_name = sidecar.read_text(encoding="utf-8", errors="replace").strip()
            if ref_name:
                cand = safe_model_path(parent, ref_name)
                if cand.is_file():
                    return cand
        except Exception:
            pass
    try:
        for entry in load_models_catalog(parent):
            if str(entry.get("filename") or "") == target.name:
                mm_name = str(entry.get("mmproj_filename") or "").strip()
                if mm_name:
                    cand = safe_model_path(parent, mm_name)
                    if cand.is_file():
                        return cand
    except Exception:
        pass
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
        self._requested_ctx: int | None = None
        self._n_gpu_layers: int = -1
        self._kv_cache_type: str = "q8_0"
        self._spec_type: str | None = None
        self._mmproj_path: Path | None = None
        self._runtime_dir: Path | None = None
        self._ready: bool = False
        self._launch_gen: int = 0
        self._stderr_path: Path | None = None
        self._api_key: str = ""

    @property
    def api_key(self) -> str:
        return self._api_key

    def _cleanup_stderr_file(self) -> None:
        p = self._stderr_path
        self._stderr_path = None
        if p is not None:
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass

    def _read_stderr_tail(self, path: Path | None, limit: int = 400) -> str:
        if path is None or not path.is_file():
            return ""
        try:
            raw = path.read_text(encoding="utf-8", errors="replace").strip()
            if not raw:
                return ""
            return raw[-limit:].splitlines()[-1].strip()
        except OSError:
            return ""

    def _stop_locked(self) -> None:
        self._launch_gen += 1
        proc = self._proc
        self._proc = None
        self._port = None
        self._model_path = None
        self._requested_ctx = None
        self._mmproj_path = None
        self._ready = False
        self._api_key = ""
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=4.0)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=3.0)
                except Exception:
                    pass
        self._cleanup_stderr_file()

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
                "model_path": str(self._model_path) if (running and self._model_path) else None,
                "mmproj_path": str(self._mmproj_path) if (running and self._mmproj_path) else None,
                "effective_num_ctx": self._num_ctx if running else None,
                "kv_cache_type": self._kv_cache_type if running else None,
                "spec_type": self._spec_type if running else None,
                "mmproj_loaded": bool(running and self._mmproj_path is not None),
            }

    def ensure_running(
        self,
        model_path: Path,
        *,
        num_ctx: int = 8192,
        n_gpu_layers: int = -1,
        runtime_dir: Path | None = None,
        wait_seconds: float = 30.0,
        kv_cache_type: str = "auto",
        spec_type: str | None = None,
        check_vram: bool = True,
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

        req_ctx = max(1024, int(num_ctx))
        ngl = int(n_gpu_layers)
        eff_kv = select_kv_cache_type(target, kv_cache_type)
        eff_spec = str(spec_type).strip() if spec_type else None
        mmproj_path = resolve_mmproj_path(target)
        try:
            model_size = target.stat().st_size
        except OSError:
            model_size = None

        join_in_flight = False
        with self._lock:
            same_model = (
                self._proc is not None
                and self._proc.poll() is None
                and self._model_path == target
            )
            same_params = (
                same_model
                and self._requested_ctx == req_ctx
                and self._n_gpu_layers == ngl
                and self._kv_cache_type == eff_kv
                and self._spec_type == eff_spec
                and self._mmproj_path == mmproj_path
                and self._port is not None
            )
            if same_params and self._ready:
                return f"http://127.0.0.1:{self._port}/v1"
            if same_params and not self._ready:
                proc = self._proc
                port = self._port
                launch_gen = self._launch_gen
                stderr_path = self._stderr_path or Path()
                join_in_flight = True
            else:
                eff_ctx = (
                    compute_safe_num_ctx(
                        req_ctx,
                        query_free_vram_mb(),
                        model_loaded=same_model,
                        model_size_bytes=model_size,
                    )
                    if (check_vram and req_ctx > 4096)
                    else req_ctx
                )

                self._stop_locked()
                port = _pick_free_port()
                fa_mode = "on" if eff_kv in {"q8_0", "q4_0"} else "auto"
                cmd = [
                    str(binary),
                    "-m",
                    str(target),
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(port),
                    "-c",
                    str(eff_ctx),
                    "-ngl",
                    str(ngl),
                    "--jinja",
                    "--flash-attn",
                    fa_mode,
                ]
                if eff_kv != "f16":
                    cmd.extend(["-ctk", eff_kv, "-ctv", eff_kv])
                if eff_spec:
                    cmd.extend(["--spec-type", eff_spec])
                if mmproj_path is not None:
                    cmd.extend(["--mmproj", str(mmproj_path)])
                stderr_fh = tempfile.NamedTemporaryFile(
                    mode="w+",
                    prefix="nullis_llama_stderr_",
                    suffix=".log",
                    delete=False,
                    encoding="utf-8",
                    errors="replace",
                )
                stderr_path = Path(stderr_fh.name)
                launch_api_key = secrets.token_urlsafe(24)
                child_env = dict(os.environ)
                child_env["LLAMA_API_KEY"] = launch_api_key
                if sys.platform.startswith("linux"):
                    prev_ld = child_env.get("LD_LIBRARY_PATH", "")
                    child_env["LD_LIBRARY_PATH"] = (
                        f"{binary.parent}{os.pathsep}{prev_ld}" if prev_ld else str(binary.parent)
                    )
                elif sys.platform == "darwin":
                    prev_dyld = child_env.get("DYLD_LIBRARY_PATH", "")
                    child_env["DYLD_LIBRARY_PATH"] = (
                        f"{binary.parent}{os.pathsep}{prev_dyld}" if prev_dyld else str(binary.parent)
                    )
                popen_kwargs: dict[str, Any] = {
                    "stdin": subprocess.DEVNULL,
                    "stdout": subprocess.DEVNULL,
                    "stderr": stderr_fh,
                    "cwd": str(binary.parent),
                    "env": child_env,
                }
                if os.name == "nt":
                    popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000) | getattr(
                        subprocess, "CREATE_NEW_PROCESS_GROUP", 0
                    )
                else:
                    popen_kwargs["start_new_session"] = True

                try:
                    proc = subprocess.Popen(cmd, **popen_kwargs)
                except Exception:
                    stderr_fh.close()
                    stderr_path.unlink(missing_ok=True)
                    raise
                stderr_fh.close()

                self._launch_gen += 1
                launch_gen = self._launch_gen
                self._proc = proc
                self._port = port
                self._model_path = target
                self._num_ctx = eff_ctx
                self._requested_ctx = req_ctx
                self._n_gpu_layers = ngl
                self._kv_cache_type = eff_kv
                self._spec_type = eff_spec
                self._mmproj_path = mmproj_path
                self._runtime_dir = Path(runtime_dir) if runtime_dir is not None else resolve_hf_runtime_dir()
                self._ready = False
                self._stderr_path = stderr_path
                self._api_key = launch_api_key

        # Release self._lock during the 30s poll loop so /api/hf/catalog and stop() do not stall.
        assert proc is not None and port is not None
        health_url = f"http://127.0.0.1:{port}/health"
        deadline = time.perf_counter() + max(1.0, float(wait_seconds))
        last_err: str = ""
        with httpx.Client(timeout=2.0, trust_env=False) as client:
            while time.perf_counter() < deadline:
                with self._lock:
                    if self._launch_gen != launch_gen or self._proc is not proc:
                        raise RuntimeError("llama-server launch was stopped or superseded.")
                if proc.poll() is not None:
                    rc = proc.returncode
                    tail = self._read_stderr_tail(stderr_path)
                    with self._lock:
                        if self._proc is proc:
                            self._stop_locked()
                    msg = f"llama-server exited unexpectedly (code {rc})."
                    if tail:
                        msg += f" {tail}"
                    raise RuntimeError(msg)
                try:
                    resp = client.get(health_url)
                    if resp.status_code == 200:
                        with self._lock:
                            if self._launch_gen != launch_gen or self._proc is not proc:
                                raise RuntimeError("llama-server launch was stopped or superseded.")
                            self._ready = True
                        return f"http://127.0.0.1:{port}/v1"
                    last_err = f"HTTP {resp.status_code}"
                except Exception as exc:
                    last_err = str(exc)
                time.sleep(0.2)

        with self._lock:
            if not join_in_flight and self._proc is proc:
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
        if low.endswith(".onnx"):
            try:
                from rag_agent.providers.apex_onnx import ApexOnnxProvider

                p = safe_model_path(self.models_dir, model)
                return ApexOnnxProvider(p).get_capabilities(model)
            except Exception:
                return ModelCapabilities(tools=False, thinking=False, vision=False, context_length=2048)
        has_mmproj = False
        try:
            has_mmproj = resolve_mmproj_path(safe_model_path(self.models_dir, model)) is not None
        except Exception:
            has_mmproj = False
        return ModelCapabilities(
            tools=(str(model or "") not in self._tools_unsupported),
            thinking=("qwen3" in low or "r1" in low or "thinking" in low),
            vision=bool(has_mmproj),
            context_length=self.num_ctx,
        )

    def list_models(self, include_capabilities: bool = False) -> list[ModelInfo]:
        installed = list_installed_models(self.models_dir)
        has_llama = find_llama_server_binary(self.runtime_dir) is not None
        if not has_llama:
            onnx_only = [e for e in installed if str(e.get("filename", "")).lower().endswith(".onnx")]
            if not onnx_only:
                raise RuntimeError(
                    "Built-in Hugging Face engine (llama-server) is not installed yet. Install it in AI Models."
                )
            installed = onnx_only
        if not installed:
            return []
        return [
            ModelInfo(
                name=entry["filename"],
                provider=self.name,
                size_bytes=entry["size_bytes"],
                capabilities=self.get_capabilities(entry["filename"]) if include_capabilities else None,
            )
            for entry in installed
        ]

    def close(self) -> None:
        if self._delegate is not None:
            self._delegate.close()
            self._delegate = None
            self._delegate_url = None

    def _resolve_model_path(self, model: str) -> Path:
        req_name = str(model or "").strip()
        if req_name and (req_name.lower().endswith(".gguf") or req_name.lower().endswith(".onnx")):
            p = safe_model_path(self.models_dir, req_name)
            if not p.is_file():
                raise RuntimeError(f"Requested model '{req_name}' not found in {self.models_dir}.")
            return p

        if self.active_model and (
            self.active_model.lower().endswith(".gguf") or self.active_model.lower().endswith(".onnx")
        ):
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
            "No local .gguf or .onnx model found. Download a model in Models (HF) before chatting with Hugging Face."
        )

    def _get_delegate(
        self,
        model: str,
        *,
        num_ctx: int | None = None,
        kv_cache_type: str = "auto",
        spec_type: str | None = None,
    ) -> tuple[str, OpenAICompatibleProvider]:
        model_path = self._resolve_model_path(model)
        eff_ctx = max(1024, int(num_ctx if num_ctx is not None else self.num_ctx))
        ensure_kwargs: dict[str, Any] = {
            "num_ctx": eff_ctx,
            "n_gpu_layers": self.n_gpu_layers,
            "runtime_dir": self.runtime_dir,
        }
        if kv_cache_type != "auto":
            ensure_kwargs["kv_cache_type"] = kv_cache_type
        if spec_type:
            ensure_kwargs["spec_type"] = spec_type
        base_url = self.server_manager.ensure_running(model_path, **ensure_kwargs)
        eff_api_key = getattr(self.server_manager, "api_key", "") or "nullis-local"
        if (
            self._delegate is None
            or self._delegate_url != base_url
            or getattr(self._delegate, "api_key", "") != eff_api_key
        ):
            if self._delegate is not None:
                try:
                    self._delegate.client.close()
                except Exception:
                    pass
            self._delegate_url = base_url
            self._delegate = OpenAICompatibleProvider(
                base_url=base_url,
                api_key=eff_api_key,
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
        cache_prompt: bool | None = None,
        response_format: dict[str, Any] | None = None,
        n_probs: int | None = None,
        spec_type: str | None = None,
        kv_cache_type: str = "auto",
    ) -> ChatResponse:
        if n_probs is not None and int(n_probs) > 0 and spec_type:
            raise ValueError(
                "Speculative decoding (spec_type) and n_probs logprob scoring are "
                "mutually exclusive in llama-server (llama.cpp Issue #27972)."
            )
        resolved_path = self._resolve_model_path(model)
        if resolved_path.suffix.lower() == ".onnx":
            from rag_agent.providers.apex_onnx import ApexOnnxProvider

            return ApexOnnxProvider(resolved_path).chat(
                resolved_path.name,
                messages,
                tools=tools,
                temperature=temperature,
                num_ctx=num_ctx,
                think=think,
            )
        model_name, client = self._get_delegate(
            model,
            num_ctx=num_ctx,
            kv_cache_type=kv_cache_type,
            spec_type=spec_type,
        )
        call_kwargs: dict[str, Any] = {
            "tools": tools,
            "temperature": temperature,
            "num_ctx": num_ctx,
            "think": think,
        }
        if cache_prompt is not None:
            call_kwargs["cache_prompt"] = cache_prompt
        if response_format is not None:
            call_kwargs["response_format"] = response_format
        if n_probs is not None:
            call_kwargs["n_probs"] = n_probs
        try:
            return client.chat(model_name, messages, **call_kwargs)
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
        cache_prompt: bool | None = None,
        response_format: dict[str, Any] | None = None,
        n_probs: int | None = None,
        spec_type: str | None = None,
        kv_cache_type: str = "auto",
    ) -> Iterator[StreamChunk]:
        if n_probs is not None and int(n_probs) > 0 and spec_type:
            raise ValueError(
                "Speculative decoding (spec_type) and n_probs logprob scoring are "
                "mutually exclusive in llama-server (llama.cpp Issue #27972)."
            )
        resolved_path = self._resolve_model_path(model)
        if resolved_path.suffix.lower() == ".onnx":
            from rag_agent.providers.apex_onnx import ApexOnnxProvider

            yield from ApexOnnxProvider(resolved_path).stream_chat(
                resolved_path.name,
                messages,
                tools=tools,
                temperature=temperature,
                num_ctx=num_ctx,
                think=think,
            )
            return
        model_name, client = self._get_delegate(
            model,
            num_ctx=num_ctx,
            kv_cache_type=kv_cache_type,
            spec_type=spec_type,
        )
        call_kwargs: dict[str, Any] = {
            "tools": tools,
            "temperature": temperature,
            "num_ctx": num_ctx,
            "think": think,
        }
        if cache_prompt is not None:
            call_kwargs["cache_prompt"] = cache_prompt
        if response_format is not None:
            call_kwargs["response_format"] = response_format
        if n_probs is not None:
            call_kwargs["n_probs"] = n_probs
        try:
            yield from client.stream_chat(model_name, messages, **call_kwargs)
        except ToolUnsupportedError:
            self._tools_unsupported.add(model_name)
            raise
