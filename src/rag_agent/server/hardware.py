"""Local hardware inspection and VRAM/CPU/KV-cache tuning guidance."""

from __future__ import annotations

import os
import subprocess
from typing import Any

import psutil


def _read_system_env_var(name: str) -> str:
    """Read an env var from process environment, falling back to Windows Registry."""
    direct = os.environ.get(name)
    if direct is not None and direct.strip() != "":
        return direct.strip()

    if os.name != "nt":
        return ""

    try:
        import winreg

        locations = [
            (winreg.HKEY_CURRENT_USER, r"Environment"),
            (
                winreg.HKEY_LOCAL_MACHINE,
                r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment",
            ),
        ]
        for root, subkey in locations:
            try:
                with winreg.OpenKey(root, subkey) as key:
                    val, _ = winreg.QueryValueEx(key, name)
                    if isinstance(val, str) and val.strip():
                        return val.strip()
            except OSError:
                continue
    except Exception:
        pass
    return ""


def inspect_ollama_kv_cache(env: dict[str, str] | None = None) -> dict[str, Any]:
    """Detect whether Ollama Flash Attention + quantized KV cache are enabled."""
    if env is not None:
        flash_raw = str(env.get("OLLAMA_FLASH_ATTENTION", "")).strip()
        kv_raw = str(env.get("OLLAMA_KV_CACHE_TYPE", "")).strip()
    else:
        flash_raw = _read_system_env_var("OLLAMA_FLASH_ATTENTION")
        kv_raw = _read_system_env_var("OLLAMA_KV_CACHE_TYPE")

    flash_attention = flash_raw.lower() in {"1", "true", "yes", "on"}
    kv_cache_type = kv_raw.lower()
    kv_quantized = kv_cache_type in {"q8_0", "q4_0"}
    auto_tuned = flash_attention and kv_quantized

    if auto_tuned:
        status = "active"
    elif flash_attention or kv_quantized:
        status = "partial"
    else:
        status = "not_configured"

    return {
        "flash_attention": flash_attention,
        "flash_attention_raw": flash_raw,
        "kv_cache_type": kv_cache_type or "f16",
        "kv_quantized": kv_quantized,
        "auto_tuned": auto_tuned,
        "status": status,
    }


def _query_nvidia_gpus() -> list[dict[str, Any]]:
    """Query nvidia-smi for GPU name and VRAM metrics in MiB."""
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.used,memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
    except OSError:
        return []

    if proc.returncode != 0 or not proc.stdout.strip():
        return []

    gpus: list[dict[str, Any]] = []
    for line in proc.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        try:
            total_mib = float(parts[1])
            used_mib = float(parts[2])
            free_mib = float(parts[3])
        except ValueError:
            continue
        gpus.append(
            {
                "name": parts[0],
                "vram_total_gb": round(total_mib / 1024.0, 2),
                "vram_used_gb": round(used_mib / 1024.0, 2),
                "vram_free_gb": round(free_mib / 1024.0, 2),
            }
        )
    return gpus


def inspect_hardware(env: dict[str, str] | None = None) -> dict[str, Any]:
    """Inspect CPU, RAM, GPU, and Ollama KV-cache tuning, returning safe context guidance."""
    vm = psutil.virtual_memory()
    ram_total_gb = round(vm.total / (1024.0**3), 2)
    ram_available_gb = round(vm.available / (1024.0**3), 2)
    cpu_physical = psutil.cpu_count(logical=False) or os.cpu_count() or 1
    cpu_logical = psutil.cpu_count(logical=True) or os.cpu_count() or 1

    gpus = _query_nvidia_gpus()
    max_vram_gb = max((g["vram_total_gb"] for g in gpus), default=0.0)
    kv = inspect_ollama_kv_cache(env=env)

    tips: list[str] = []
    extended_context_unlocked = False

    if max_vram_gb <= 0.0:
        vram_tier = "cpu_only"
        rec_device = "cpu"
        rec_ctx = 4096
        safe_max_ctx = 8192
        rec_models = "1.5B–4B Q4_K_M"
        tips.append("No NVIDIA GPU detected via nvidia-smi; keep reranker on CPU and use small 1.5B–4B models.")
    elif max_vram_gb <= 6.5:
        vram_tier = "low_vram_6gb"
        rec_device = "cpu"
        rec_ctx = 8192 if kv["auto_tuned"] else 4096
        safe_max_ctx = 8192 if kv["auto_tuned"] else 4096
        extended_context_unlocked = bool(kv["auto_tuned"])
        rec_models = "3B–4B Q4_K_M"
        tips.append("Keep ONNX Runtime reranker and embedder on CPU so Ollama retains full VRAM.")
    elif max_vram_gb <= 10.5:
        vram_tier = "mid_vram_8gb"
        rec_device = "cpu"
        rec_models = "4B–9B Q4_K_M"
        tips.append(
            "Keep ONNX Runtime reranker and CPU ONNX embedder on CPU to prevent VRAM contention on 8 GB GPUs."
        )
        if kv["auto_tuned"]:
            rec_ctx = 24576 if kv["kv_cache_type"] == "q4_0" else 16384
            safe_max_ctx = 32768
            extended_context_unlocked = True
            tips.append(
                f"KV cache auto-tuning active (OLLAMA_FLASH_ATTENTION=1, OLLAMA_KV_CACHE_TYPE={kv['kv_cache_type']}): "
                "16K–32K context safely unlocked on 8 GB VRAM without CUDA crash 0xc0000409."
            )
        else:
            rec_ctx = 8192
            safe_max_ctx = 8192
            tips.append(
                "Set OLLAMA_FLASH_ATTENTION=1 and OLLAMA_KV_CACHE_TYPE=q8_0 (then restart Ollama) "
                "to safely unlock 16K–32K context on 8 GB GPUs without triggering CUDA crash 0xc0000409."
            )
    elif max_vram_gb <= 18.0:
        vram_tier = "high_vram_16gb"
        rec_device = "cuda"
        rec_ctx = 32768 if kv["auto_tuned"] else 16384
        safe_max_ctx = 32768
        extended_context_unlocked = True
        rec_models = "7B–14B Q4_K_M / Q5_K_M"
        tips.append("Sufficient VRAM to run 14B Q4_K_M or place the HF reranker on CUDA.")
    else:
        vram_tier = "enthusiast_24gb_plus"
        rec_device = "cuda"
        rec_ctx = 32768
        safe_max_ctx = 65536
        extended_context_unlocked = True
        rec_models = "14B–32B Q4_K_M / Q5_K_M"
        tips.append("Can comfortably run 24B–32B models alongside CUDA reranking.")

    if ram_available_gb < 4.0:
        tips.append("Low free system RAM (< 4 GB); consider cross-encoder/ms-marco-MiniLM-L-6-v2 for reranking.")

    return {
        "cpu": {
            "physical_cores": cpu_physical,
            "logical_cores": cpu_logical,
        },
        "ram": {
            "total_gb": ram_total_gb,
            "available_gb": ram_available_gb,
        },
        "gpus": gpus,
        "ollama_kv_cache": kv,
        "guidance": {
            "vram_tier": vram_tier,
            "recommended_reranker_device": rec_device,
            "recommended_num_ctx": rec_ctx,
            "safe_max_num_ctx": safe_max_ctx,
            "extended_context_unlocked": extended_context_unlocked,
            "kv_cache_unlocked": extended_context_unlocked,
            "recommended_model_sizes": rec_models,
            "tips": tips,
        },
    }


def resolve_safe_num_ctx(
    requested_ctx: int,
    hardware_info: dict[str, Any] | None = None,
) -> tuple[int, str | None]:
    """Step down requested_ctx smoothly when live free GPU VRAM is tight (FlexQuant rule)."""
    hw = hardware_info if hardware_info is not None else inspect_hardware()
    gpus = hw.get("gpus") or []
    ctx = max(1024, int(requested_ctx))
    if not gpus:
        return ctx, None

    free_gb = min(float(g.get("vram_free_gb", 99.0)) for g in gpus)
    kv_unlocked = bool((hw.get("guidance") or {}).get("extended_context_unlocked"))

    if free_gb < 0.6 and ctx > 4096:
        return 4096, (
            f"Stepped num_ctx down from {ctx} to 4096 because free GPU VRAM is {free_gb:.2f} GB."
        )
    if free_gb < 1.2 and ctx > 8192:
        return 8192, (
            f"Stepped num_ctx down from {ctx} to 8192 because free GPU VRAM is {free_gb:.2f} GB."
        )
    if not kv_unlocked and ctx > 8192:
        safe_max = int((hw.get("guidance") or {}).get("safe_max_num_ctx") or 8192)
        if ctx > safe_max:
            return safe_max, (
                f"Capped num_ctx at {safe_max} to avoid CUDA OOM 0xc0000409 (enable Q8 KV cache first)."
            )
    return ctx, None


def provision_ollama_kv_cache(kv_cache_type: str = "q8_0") -> dict[str, Any]:
    """Persist OLLAMA_FLASH_ATTENTION=1 and OLLAMA_KV_CACHE_TYPE=q8_0/q4_0 for Ollama."""
    norm_kv = kv_cache_type.strip().lower()
    if norm_kv not in {"q8_0", "q4_0"}:
        raise ValueError("kv_cache_type must be 'q8_0' or 'q4_0'.")

    os.environ["OLLAMA_FLASH_ATTENTION"] = "1"
    os.environ["OLLAMA_KV_CACHE_TYPE"] = norm_kv
    persisted_registry = False

    if os.name == "nt":
        try:
            import winreg

            with winreg.CreateKey(winreg.HKEY_CURRENT_USER, r"Environment") as key:
                winreg.SetValueEx(key, "OLLAMA_FLASH_ATTENTION", 0, winreg.REG_SZ, "1")
                winreg.SetValueEx(key, "OLLAMA_KV_CACHE_TYPE", 0, winreg.REG_SZ, norm_kv)
            persisted_registry = True
        except Exception:
            persisted_registry = False

    return {
        "ok": True,
        "kv_cache_type": norm_kv,
        "flash_attention": "1",
        "persisted_registry": persisted_registry,
        "restart_required": True,
        "hardware": inspect_hardware(),
    }
