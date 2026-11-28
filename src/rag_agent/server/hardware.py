"""Local hardware inspection and VRAM/CPU tuning guidance."""

from __future__ import annotations

import os
import subprocess
from typing import Any

import psutil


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


def inspect_hardware() -> dict[str, Any]:
    """Inspect CPU, RAM, and GPU hardware and return tuning recommendations."""
    vm = psutil.virtual_memory()
    ram_total_gb = round(vm.total / (1024.0**3), 2)
    ram_available_gb = round(vm.available / (1024.0**3), 2)
    cpu_physical = psutil.cpu_count(logical=False) or os.cpu_count() or 1
    cpu_logical = psutil.cpu_count(logical=True) or os.cpu_count() or 1

    gpus = _query_nvidia_gpus()
    max_vram_gb = max((g["vram_total_gb"] for g in gpus), default=0.0)

    tips: list[str] = []
    if max_vram_gb <= 0.0:
        vram_tier = "cpu_only"
        rec_device = "cpu"
        rec_ctx = 4096
        rec_models = "1.5B–4B Q4_K_M"
        tips.append("No NVIDIA GPU detected via nvidia-smi; keep reranker on CPU and use small 1.5B–4B models.")
    elif max_vram_gb <= 6.5:
        vram_tier = "low_vram_6gb"
        rec_device = "cpu"
        rec_ctx = 4096
        rec_models = "3B–4B Q4_K_M"
        tips.append("Keep HF reranker on CPU so Ollama retains full VRAM.")
    elif max_vram_gb <= 10.5:
        vram_tier = "mid_vram_8gb"
        rec_device = "cpu"
        rec_ctx = 8192
        rec_models = "4B–9B Q4_K_M"
        tips.append(
            "Keep the ONNX Runtime reranker on CPU to prevent VRAM contention with Ollama on 8 GB GPUs."
        )
        tips.append(
            "Enable OLLAMA_FLASH_ATTENTION=1 and OLLAMA_KV_CACHE_TYPE=q8_0 before raising num_ctx to 16384."
        )
    elif max_vram_gb <= 18.0:
        vram_tier = "high_vram_16gb"
        rec_device = "cuda"
        rec_ctx = 16384
        rec_models = "7B–14B Q4_K_M / Q5_K_M"
        tips.append("Sufficient VRAM to run 14B Q4_K_M or place the HF reranker on CUDA.")
    else:
        vram_tier = "enthusiast_24gb_plus"
        rec_device = "cuda"
        rec_ctx = 32768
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
        "guidance": {
            "vram_tier": vram_tier,
            "recommended_reranker_device": rec_device,
            "recommended_num_ctx": rec_ctx,
            "recommended_model_sizes": rec_models,
            "tips": tips,
        },
    }
