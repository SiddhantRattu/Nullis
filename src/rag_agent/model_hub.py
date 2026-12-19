"""Curated Hugging Face GGUF model catalog, hardware fit scoring, and resumable downloads."""

from __future__ import annotations

import copy
import json
import os
import re
import shutil
import sys
import tarfile
import threading
import time
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

CURATED_HF_MODELS: tuple[dict[str, Any], ...] = (
    {
        "id": "nullis-apex-geo-135m",
        "name": "Nullis Apex Geo 135M",
        "repo_id": "siddhantrattu/Nullis-Apex-Geo-135M",
        "filename": "nullis_apex_geo_135m_int8.onnx",
        "repo_path": "onnx/nullis_apex_geo_135m_int8.onnx",
        "companion_files": [
            "onnx/nullis_apex_geo_135m_int8.onnx.json",
            "tokenizer_geo_32k.json",
        ],
        "engine": "onnx",
        "size_gb": 0.20,
        "quant": "INT8 ONNX",
        "min_vram_gb": 0.0,
        "min_ram_gb": 2.0,
        "license": "Apache-2.0",
        "capabilities": ["chat", "geo", "fast", "onnx"],
        "geo_tier": "tier1_instant",
        "default_think": False,
        "status": "ready",
        "downloadable": True,
        "description": "Custom 135M Geo/Env co-processor running natively on CPU via built-in ONNX Runtime (no llama-server needed).",
    },
    {
        "id": "nullis-geo-4b",
        "name": "Nullis Geo 4B",
        "repo_id": "siddhantrattu/Nullis-Geo-4B-GGUF",
        "filename": "Nullis-Geo-4B-Q4_K_M.gguf",
        "size_gb": 2.33,
        "quant": "Q4_K_M",
        "min_vram_gb": 4.5,
        "min_ram_gb": 8.0,
        "license": "Apache-2.0",
        "capabilities": ["chat", "geo", "tools", "thinking"],
        "geo_tier": "tier2_pro",
        "default_think": False,
        "status": "ready",
        "downloadable": True,
        "description": "Qwen3-4B fine-tune for cited Geo RAG, DuckDB SQL, standards QA/QC, and /think.",
    },
    {
        "id": "qwen2.5-1.5b",
        "name": "Qwen 2.5 1.5B Instruct",
        "repo_id": "Qwen/Qwen2.5-1.5B-Instruct-GGUF",
        "filename": "qwen2.5-1.5b-instruct-q4_k_m.gguf",
        "size_gb": 1.1,
        "quant": "Q4_K_M",
        "min_vram_gb": 0.0,
        "min_ram_gb": 4.0,
        "license": "Apache-2.0",
        "capabilities": ["chat", "fast"],
        "description": "Ultra-light model for CPU-only laptops or tight memory environments.",
    },
    {
        "id": "qwen2.5-3b",
        "name": "Qwen 2.5 3B Instruct",
        "repo_id": "Qwen/Qwen2.5-3B-Instruct-GGUF",
        "filename": "qwen2.5-3b-instruct-q4_k_m.gguf",
        "size_gb": 2.0,
        "quant": "Q4_K_M",
        "min_vram_gb": 4.0,
        "min_ram_gb": 6.0,
        "license": "Apache-2.0",
        "capabilities": ["chat", "tools"],
        "description": "Fast everyday assistant with solid tool calling and grounded RAG answers.",
    },
    {
        "id": "qwen3-4b",
        "name": "Qwen 3 4B (Thinking)",
        "repo_id": "Qwen/Qwen3-4B-GGUF",
        "filename": "Qwen3-4B-Q4_K_M.gguf",
        "size_gb": 2.5,
        "quant": "Q4_K_M",
        "min_vram_gb": 4.5,
        "min_ram_gb": 8.0,
        "license": "Apache-2.0",
        "capabilities": ["chat", "tools", "thinking"],
        "description": "Balanced reasoning, tool use, and speed on 6–8 GB GPUs.",
    },
    {
        "id": "phi-4-mini",
        "name": "Phi-4 Mini Instruct",
        "repo_id": "tensorblock/Phi-4-mini-instruct-GGUF",
        "filename": "Phi-4-mini-instruct-Q4_K_M.gguf",
        "size_gb": 2.5,
        "quant": "Q4_K_M",
        "min_vram_gb": 4.5,
        "min_ram_gb": 8.0,
        "license": "MIT",
        "capabilities": ["chat", "tools"],
        "description": "Compact MIT-licensed reasoning and structured extraction model.",
    },
    {
        "id": "qwen3-8b",
        "name": "Qwen 3 8B (Deep Analysis)",
        "repo_id": "Qwen/Qwen3-8B-GGUF",
        "filename": "Qwen3-8B-Q4_K_M.gguf",
        "size_gb": 5.0,
        "quant": "Q4_K_M",
        "min_vram_gb": 7.5,
        "min_ram_gb": 12.0,
        "license": "Apache-2.0",
        "capabilities": ["chat", "tools", "thinking"],
        "description": "Higher-accuracy document synthesis for 8–16 GB+ VRAM systems.",
    },
)

_REPO_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
_WINDOWS_RESERVED_STEMS = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)
_RUNTIME_DOWNLOAD_CHUNK = 256 * 1024
_MODEL_DOWNLOAD_CHUNK = 512 * 1024
_DISK_MARGIN_BYTES = 256 * 1024 * 1024
_QUANT_RE = re.compile(r"(IQ[1-4]_[A-Z0-9]+|Q[2-8]_[0-9A-Z_]+|BF16|F16|F32)", re.IGNORECASE)
_SPLIT_SHARD_RE = re.compile(r"-\d{5}-of-\d{5}\.gguf$", re.IGNORECASE)
_VALID_BACKENDS = frozenset({"auto", "cuda", "vulkan", "cpu", "metal"})


def extract_quant_label(filename: str) -> str:
    """Extract a normalized GGUF or ONNX quantization label from a model filename."""
    name = str(filename or "")
    low = name.lower()
    if low.endswith(".onnx"):
        if "int8" in low or "q8" in low:
            return "INT8 ONNX"
        if "fp16" in low or "f16" in low:
            return "FP16 ONNX"
        return "ONNX"
    stem = Path(name).stem
    m = _QUANT_RE.search(stem)
    return m.group(1).upper() if m else "GGUF"


def recommended_llama_backend(hw: dict[str, Any]) -> str:
    """Return the recommended llama-server acceleration backend for current hardware."""
    gpus = hw.get("gpus") or []
    has_nvidia = any(str(g.get("vendor") or "nvidia").lower() == "nvidia" for g in gpus)
    has_vulkan_gpu = any(str(g.get("vendor") or "").lower() in {"amd", "intel"} for g in gpus)
    if sys.platform == "darwin":
        return "metal"
    if has_nvidia:
        return "cuda"
    if has_vulkan_gpu:
        return "vulkan"
    return "cpu"


def _gated_access_error(repo_id: str, status_code: int) -> RuntimeError:
    return RuntimeError(
        f"Access denied (HTTP {status_code}) for '{repo_id}'. "
        "If this is a gated model, save a valid Hugging Face token in Models (HF) "
        f"and accept the license at https://huggingface.co/{repo_id}."
    )


def validate_repo_id(repo_id: str) -> str:
    """Validate an owner/repo Hugging Face repository identifier."""
    cleaned = str(repo_id or "").strip()
    if not _REPO_RE.fullmatch(cleaned) or ".." in cleaned:
        raise ValueError("Invalid Hugging Face repo_id. Expected format 'owner/model-name'.")
    return cleaned


def validate_gguf_filename(filename: str) -> str:
    """Validate a single-segment .gguf filename free of traversal and OS-reserved names."""
    cleaned = str(filename or "").strip()
    if (
        not cleaned
        or "\x00" in cleaned
        or "/" in cleaned
        or "\\" in cleaned
        or ".." in cleaned
        or Path(cleaned).name != cleaned
    ):
        raise ValueError("Invalid GGUF filename.")
    if Path(cleaned).stem.upper() in _WINDOWS_RESERVED_STEMS:
        raise ValueError("Invalid GGUF filename (reserved system name).")
    if not cleaned.lower().endswith(".gguf"):
        raise ValueError("Only .gguf model files are supported.")
    return cleaned


def validate_model_filename(filename: str) -> str:
    """Validate a single-segment .gguf or .onnx model filename."""
    cleaned = str(filename or "").strip()
    if (
        not cleaned
        or "\x00" in cleaned
        or "/" in cleaned
        or "\\" in cleaned
        or ".." in cleaned
        or Path(cleaned).name != cleaned
    ):
        raise ValueError("Invalid model filename.")
    if Path(cleaned).stem.upper() in _WINDOWS_RESERVED_STEMS:
        raise ValueError("Invalid model filename (reserved system name).")
    low = cleaned.lower()
    if not (low.endswith(".gguf") or low.endswith(".onnx")):
        raise ValueError("Only .gguf and .onnx model files are supported.")
    return cleaned


def validate_repo_subpath(subpath: str) -> str:
    """Validate a safe relative Hugging Face repository path (.gguf, .onnx, .json)."""
    cleaned = str(subpath or "").strip()
    if not cleaned or "\x00" in cleaned or "\\" in cleaned or cleaned.startswith("/"):
        raise ValueError("Invalid Hugging Face repository file path.")
    parts = cleaned.split("/")
    for seg in parts:
        if not seg or seg in {".", ".."} or ".." in seg:
            raise ValueError("Invalid Hugging Face repository file path.")
        if Path(seg).stem.upper() in _WINDOWS_RESERVED_STEMS:
            raise ValueError("Invalid Hugging Face repository file path (reserved name).")
    low = parts[-1].lower()
    if not (low.endswith(".gguf") or low.endswith(".onnx") or low.endswith(".json")):
        raise ValueError("Unsupported Hugging Face repository file extension.")
    return "/".join(parts)


def safe_companion_path(models_dir: Path, filename: str) -> Path:
    """Resolve a validated single-segment .json companion file safely inside models_dir."""
    cleaned = str(filename or "").strip()
    if (
        not cleaned
        or "\x00" in cleaned
        or "/" in cleaned
        or "\\" in cleaned
        or ".." in cleaned
        or Path(cleaned).name != cleaned
        or Path(cleaned).stem.upper() in _WINDOWS_RESERVED_STEMS
        or not cleaned.lower().endswith(".json")
    ):
        raise ValueError("Invalid companion metadata filename.")
    base_dir = Path(models_dir).resolve()
    target = (base_dir / cleaned).resolve()
    if target.parent != base_dir:
        raise ValueError("Invalid companion path.")
    return target


def safe_model_path(models_dir: Path, filename: str) -> Path:
    """Resolve a validated GGUF or ONNX model path safely inside models_dir."""
    clean_name = validate_model_filename(filename)
    base_dir = Path(models_dir).resolve()
    target = (base_dir / clean_name).resolve()
    if target.parent != base_dir:
        raise ValueError("Invalid model path.")
    return target


def list_installed_models(models_dir: Path) -> list[dict[str, Any]]:
    """List locally downloaded .gguf and .onnx model files inside models_dir."""
    root = Path(models_dir)
    if not root.exists():
        return []
    items: list[dict[str, Any]] = []
    for path in sorted(root.iterdir()):
        suffix = path.suffix.lower()
        if not path.is_file() or suffix not in {".gguf", ".onnx"}:
            continue
        if "mmproj" in path.name.lower():
            continue
        stat = path.stat()
        items.append(
            {
                "filename": path.name,
                "engine": "onnx" if suffix == ".onnx" else "llama-server",
                "size_bytes": int(stat.st_size),
                "size_gb": round(stat.st_size / (1024.0**3), 2),
                "path": str(path),
                "modified_at": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(),
            }
        )
    return items


def compute_hardware_fit(entry: dict[str, Any], hw: dict[str, Any]) -> tuple[str, str]:
    """Score how well a GGUF model fits the user's GPU VRAM and system RAM."""
    gpus = hw.get("gpus") or []
    total_vram_gb = sum(float(g.get("vram_total_gb") or 0.0) for g in gpus)
    gpu_count = len(gpus)
    total_ram_gb = float(((hw.get("ram") or {}).get("total_gb")) or 0.0)
    min_vram = float(entry.get("min_vram_gb") or 0.0)
    min_ram = float(entry.get("min_ram_gb") or 0.0)
    size_gb = float(entry.get("size_gb") or 0.0)
    is_moe = bool(entry.get("is_moe"))
    active_b = float(entry.get("active_params_b") or 0.0)

    vram_fits_cleanly = total_vram_gb >= max(min_vram, size_gb + 0.8)
    moe_ram_budget = total_vram_gb + (total_ram_gb * 0.65 if total_ram_gb >= 24.0 else 0.0)
    moe_active_fits = (total_vram_gb >= max(4.0, active_b * 0.85)) or (total_ram_gb >= max(min_ram, size_gb + 2.0))
    moe_fits_hybrid = is_moe and moe_active_fits and moe_ram_budget >= (size_gb + 1.5)

    if not vram_fits_cleanly and not moe_fits_hybrid:
        if total_ram_gb > 0 and total_ram_gb < max(min_ram - 0.5, size_gb + 1.5):
            return "too_large", f"Needs ~{min_ram:.0f} GB GPU/RAM"

    vram_tag = f"{gpu_count}× GPU · {total_vram_gb:.0f} GB" if gpu_count > 1 else f"{total_vram_gb:.1f} GB GPU"
    if vram_fits_cleanly:
        if min_vram <= 4.5 and total_vram_gb >= 6.0:
            return "recommended", f"Recommended · fits {vram_tag}"
        if min_vram > 4.5 and total_vram_gb >= min_vram:
            return "recommended", f"Recommended · fits {vram_tag}"
        return "fits", f"Fits {vram_tag}"

    if moe_fits_hybrid:
        return "fits", f"Fits MoE hybrid ({total_vram_gb:.0f} GB GPU + {total_ram_gb:.0f} GB RAM)"

    if total_vram_gb > 0.0 and min_vram == 0.0:
        return "fits", "Fits GPU / CPU easily"
    if total_vram_gb > 0.0:
        return "cpu_slow", f"Partial GPU offload ({vram_tag})"
    if min_vram == 0.0:
        return "recommended", "Recommended for CPU mode"
    if total_ram_gb >= max(min_ram, size_gb + 3.0):
        return "cpu_slow", f"Runs on system RAM ({total_ram_gb:.0f} GB)"
    return "too_large", f"Needs ~{min_ram:.0f} GB RAM"


_DEFAULT_CATALOG_FILENAME = "models_catalog.json"
_OVERRIDE_CATALOG_FILENAME = "models_catalog_override.json"


def load_models_catalog_payload(models_dir: Path | None = None) -> dict[str, Any]:
    """Load catalog metadata + entries from user override or bundled models_catalog.json."""
    bundled_path = Path(__file__).with_name(_DEFAULT_CATALOG_FILENAME)
    candidates: list[Path] = []
    if models_dir is not None:
        candidates.append(Path(models_dir) / _OVERRIDE_CATALOG_FILENAME)
    candidates.append(bundled_path)

    fallback_apex: list[Any] = []
    if bundled_path.is_file():
        try:
            bundled_data = json.loads(bundled_path.read_text(encoding="utf-8"))
            if isinstance(bundled_data, dict):
                fallback_apex = list(bundled_data.get("apex_presets") or [])
        except Exception:
            fallback_apex = []

    for path in candidates:
        if path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(data, dict) and isinstance(data.get("models"), list) and data["models"]:
                    return {
                        "schema_version": int(data.get("schema_version") or 1),
                        "updated_at": str(data.get("updated_at") or ""),
                        "source": str(data.get("source") or path.name),
                        "models": list(data["models"]),
                        "apex_presets": list(data.get("apex_presets") or fallback_apex),
                    }
            except Exception:
                continue

    return {
        "schema_version": 1,
        "updated_at": "builtin",
        "source": "builtin-fallback",
        "models": [copy.deepcopy(m) for m in CURATED_HF_MODELS],
        "apex_presets": fallback_apex,
    }


def load_models_catalog(models_dir: Path | None = None) -> list[dict[str, Any]]:
    """Return list of curated/custom catalog model entries."""
    return load_models_catalog_payload(models_dir)["models"]


def build_catalog(
    models_dir: Path,
    hw: dict[str, Any],
    *,
    active_provider: str = "ollama",
    active_model: str = "",
) -> list[dict[str, Any]]:
    """Build curated catalog entries annotated with install state and hardware fit."""
    installed_map = {m["filename"]: m for m in list_installed_models(models_dir)}
    out: list[dict[str, Any]] = []
    for entry in load_models_catalog(models_dir):
        item = copy.deepcopy(entry)
        local_meta = installed_map.get(item["filename"])
        fit, fit_label = compute_hardware_fit(item, hw)
        item["installed"] = local_meta is not None
        item["local_size_gb"] = local_meta["size_gb"] if local_meta else None
        item["active"] = (
            active_provider == "huggingface" and active_model == item["filename"]
        )
        item["fit"] = fit
        item["fit_label"] = fit_label
        out.append(item)
    return out


_TIER_PICK_IDS: dict[str, tuple[str, str, str]] = {
    "tier_8gb_cpu": ("qwen2.5-1.5b", "qwen2.5-3b", "qwen3-4b"),
    "tier_16gb_ram_or_6gb_gpu": ("qwen2.5-3b", "qwen3-4b", "gemma-3-4b-vision"),
    "tier_8gb_gpu": ("qwen2.5-3b", "qwen3-4b", "qwen3-8b"),
    "tier_12_16gb_gpu": ("qwen3-4b", "qwen3-8b", "qwen3-14b"),
    "tier_24gb_gpu": ("qwen3-8b", "qwen3-30b-a3b", "qwen3-32b"),
    "tier_32_48gb_gpu": ("qwen3-14b", "qwen3-32b", "llama-3.3-70b"),
    "tier_64_128gb_workstation": ("qwen3-30b-a3b", "llama-3.3-70b", "qwen3-235b-a22b"),
    "tier_160_1000gb_cluster": ("qwen3-30b-a3b", "qwen3-235b-a22b", "deepseek-r1-671b"),
}


def select_brain_picks(
    catalog: list[dict[str, Any]],
    hw: dict[str, Any],
) -> dict[str, Any]:
    """Choose 3 tailored picks (Fast & Light, Balanced, Deep Thinker) for 8 GB to 1,000 GB hardware."""
    from rag_agent.server.hardware import compute_hardware_profile

    gpus = hw.get("gpus") or []
    total_ram = float(((hw.get("ram") or {}).get("total_gb")) or 0.0)
    profile = compute_hardware_profile(total_ram, gpus)
    tier_id = profile["tier_id"]

    by_id = {str(m.get("id")): m for m in catalog if m.get("id")}
    fast_id, bal_id, deep_id = _TIER_PICK_IDS.get(tier_id, _TIER_PICK_IDS["tier_8gb_gpu"])
    usable = [m for m in catalog if m.get("fit") != "too_large"] or list(catalog)
    usable_sorted = sorted(usable, key=lambda m: float(m.get("size_gb") or 0.0))

    fast_item = by_id.get(fast_id) or (usable_sorted[0] if usable_sorted else None)
    bal_item = by_id.get(bal_id) or next((m for m in usable_sorted if m.get("fit") == "recommended"), usable_sorted[min(len(usable_sorted) - 1, 1)] if usable_sorted else None)
    deep_item = by_id.get(deep_id) or (usable_sorted[-1] if usable_sorted else None)

    if tier_id == "tier_160_1000gb_cluster":
        budget = max(float(profile["total_vram_gb"]), float(profile["moe_budget_gb"]))
        if budget < 420.0 and "qwen3-235b-a22b" in by_id:
            deep_item = by_id["qwen3-235b-a22b"]
            bal_item = by_id.get("llama-3.3-70b", bal_item)

    return {
        "tier_id": tier_id,
        "tier_label": profile["tier_label"],
        "hardware_summary": profile["hardware_summary"],
        "gpu_count": profile["gpu_count"],
        "total_vram_gb": profile["total_vram_gb"],
        "ram_total_gb": profile["ram_total_gb"],
        "effective_budget_gb": profile["effective_budget_gb"],
        "moe_budget_gb": profile["moe_budget_gb"],
        "supports_multi_gpu": profile["supports_multi_gpu"],
        "fast": fast_item,
        "balanced": bal_item,
        "deep": deep_item,
    }


def _is_loopback_url(url: str) -> bool:
    from urllib.parse import urlparse

    parsed = urlparse((url or "").strip())
    host = (parsed.hostname or "").strip().lower().rstrip(".").strip("[]")
    return host in {"127.0.0.1", "localhost", "::1"}


def _is_valid_catalog_url(url: str, *, allow_loopback: bool = True) -> bool:
    from urllib.parse import urlparse
    from rag_agent.tools_extra import _is_safe_public_url

    parsed = urlparse((url or "").strip())
    if parsed.username or parsed.password or not parsed.hostname:
        return False
    scheme = parsed.scheme.lower()
    host = parsed.hostname.strip().lower().rstrip(".").strip("[]")
    if host in {"127.0.0.1", "localhost", "::1"}:
        return allow_loopback and scheme in {"http", "https"}
    if scheme == "https":
        return _is_safe_public_url(url)
    return False


def refresh_catalog_from_url(
    models_dir: Path,
    url: str,
    *,
    timeout_s: float = 12.0,
) -> dict[str, Any]:
    """Explicit user-triggered catalog refresh (validates schema before writing override)."""
    from urllib.parse import urljoin

    clean_url = str(url or "").strip()
    if not _is_valid_catalog_url(clean_url, allow_loopback=True):
        raise ValueError("Catalog URL must use a public https:// host (or local loopback http://127.0.0.1).")
    started_loopback = _is_loopback_url(clean_url)

    raw_bytes = bytearray()
    max_bytes = 2 * 1024 * 1024
    current_url = clean_url
    with httpx.Client(follow_redirects=False, timeout=timeout_s, trust_env=not started_loopback) as client:
        for _ in range(4):
            with client.stream("GET", current_url, headers={"User-Agent": "Nullis"}) as resp:
                if resp.status_code in {301, 302, 303, 307, 308}:
                    loc = resp.headers.get("location") or ""
                    next_url = urljoin(current_url, loc)
                    # Never allow a public HTTPS URL to redirect to local loopback services
                    if not loc or not _is_valid_catalog_url(next_url, allow_loopback=started_loopback):
                        raise ValueError("Blocked redirect to unsafe catalog URL.")
                    current_url = next_url
                    continue
                resp.raise_for_status()
                for chunk in resp.iter_bytes(chunk_size=16384):
                    if len(raw_bytes) + len(chunk) > max_bytes:
                        raise ValueError("Remote catalog exceeds maximum allowed size (2 MB).")
                    raw_bytes.extend(chunk)
                break
        else:
            raise ValueError("Too many redirects fetching catalog.")

    data = json.loads(bytes(raw_bytes).decode("utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("models"), list) or not data["models"]:
        raise ValueError("Remote catalog JSON must contain a non-empty 'models' list.")
    valid_models: list[dict[str, Any]] = []
    for item in data["models"]:
        if not isinstance(item, dict):
            continue
        validate_repo_id(str(item.get("repo_id") or ""))
        validate_model_filename(str(item.get("filename") or ""))
        if item.get("repo_path"):
            validate_repo_subpath(str(item.get("repo_path") or ""))
        for cf in item.get("companion_files") or []:
            validate_repo_subpath(str(cf or ""))
        if item.get("mmproj_filename"):
            validate_gguf_filename(str(item.get("mmproj_filename") or ""))
        valid_models.append(item)
    if not valid_models:
        raise ValueError("No valid GGUF entries in remote catalog.")
    base_dir = Path(models_dir)
    base_dir.mkdir(parents=True, exist_ok=True)
    apex_presets = data.get("apex_presets")
    if not isinstance(apex_presets, list):
        bundled_path = Path(__file__).with_name(_DEFAULT_CATALOG_FILENAME)
        apex_presets = []
        if bundled_path.is_file():
            try:
                bdata = json.loads(bundled_path.read_text(encoding="utf-8"))
                if isinstance(bdata, dict) and isinstance(bdata.get("apex_presets"), list):
                    apex_presets = list(bdata["apex_presets"])
            except Exception:
                apex_presets = []
    out_payload = {
        "schema_version": int(data.get("schema_version") or 1),
        "updated_at": str(data.get("updated_at") or datetime.now(timezone.utc).date().isoformat()),
        "source": clean_url,
        "models": valid_models,
        "apex_presets": list(apex_presets),
    }
    (base_dir / _OVERRIDE_CATALOG_FILENAME).write_text(
        json.dumps(out_payload, indent=2),
        encoding="utf-8",
    )
    return {"ok": True, "count": len(valid_models), "updated_at": out_payload["updated_at"]}


def search_hf_gguf_models(
    query: str,
    *,
    limit: int = 12,
    token: str = "",
) -> list[dict[str, Any]]:
    """Search Hugging Face Hub for GGUF repositories ordered by downloads."""
    q = str(query or "").strip()
    if not q:
        raise ValueError("Search query cannot be empty.")
    clamped_limit = max(1, min(30, int(limit)))

    from huggingface_hub import HfApi

    api = HfApi(token=token or None)
    raw_items = api.list_models(
        search=q,
        filter="gguf",
        sort="downloads",
        limit=clamped_limit,
    )
    results: list[dict[str, Any]] = []
    for entry in raw_items:
        repo_id = str(getattr(entry, "id", "") or "")
        if not repo_id:
            continue
        author = str(getattr(entry, "author", "") or (repo_id.split("/")[0] if "/" in repo_id else ""))
        raw_gated = getattr(entry, "gated", False)
        last_mod = getattr(entry, "last_modified", None)
        last_mod_str = last_mod.isoformat() if hasattr(last_mod, "isoformat") else (str(last_mod) if last_mod else None)
        raw_tags = [str(t) for t in (getattr(entry, "tags", None) or []) if not str(t).startswith("license:")][:6]
        results.append(
            {
                "repo_id": repo_id,
                "author": author,
                "downloads": int(getattr(entry, "downloads", 0) or 0),
                "likes": int(getattr(entry, "likes", 0) or 0),
                "gated": bool(raw_gated),
                "gated_mode": str(raw_gated) if raw_gated else None,
                "last_modified": last_mod_str,
                "tags": raw_tags,
            }
        )
    return results


def list_repo_gguf_files(
    repo_id: str,
    *,
    models_dir: Path,
    hw: dict[str, Any],
    active_provider: str = "ollama",
    active_model: str = "",
    token: str = "",
) -> dict[str, Any]:
    """List top-level .gguf quant files in a Hugging Face repo with sizes and hardware fit."""
    clean_repo = validate_repo_id(repo_id)
    from huggingface_hub import HfApi

    api = HfApi(token=token or None)
    info = api.model_info(clean_repo, files_metadata=True)
    installed_map = {m["filename"]: m for m in list_installed_models(models_dir)}
    files: list[dict[str, Any]] = []

    for sib in getattr(info, "siblings", None) or []:
        rfilename = str(
            sib.get("rfilename", "") if isinstance(sib, dict) else getattr(sib, "rfilename", "")
        ).strip()
        if not rfilename or "/" in rfilename or "\\" in rfilename or not rfilename.lower().endswith(".gguf"):
            continue
        try:
            clean_name = validate_gguf_filename(rfilename)
        except ValueError:
            continue

        raw_size = sib.get("size") if isinstance(sib, dict) else getattr(sib, "size", None)
        size_bytes = int(raw_size) if isinstance(raw_size, (int, float)) and raw_size >= 0 else 0
        size_gb = round(size_bytes / (1024.0**3), 2) if size_bytes > 0 else 0.0
        fit, fit_label = compute_hardware_fit(
            {
                "size_gb": size_gb,
                "min_vram_gb": (size_gb + 1.0) if size_gb > 0 else 0.0,
                "min_ram_gb": max(4.0, size_gb + 2.0) if size_gb > 0 else 4.0,
            },
            hw,
        )
        files.append(
            {
                "filename": clean_name,
                "quant": extract_quant_label(clean_name),
                "size_bytes": size_bytes,
                "size_gb": size_gb,
                "installed": clean_name in installed_map,
                "active": active_provider == "huggingface" and active_model == clean_name,
                "is_split": bool(_SPLIT_SHARD_RE.search(clean_name)),
                "fit": fit,
                "fit_label": fit_label,
            }
        )

    files.sort(key=lambda f: (f["is_split"], f["size_bytes"] if f["size_bytes"] > 0 else 10**15, f["filename"].lower()))
    raw_gated = getattr(info, "gated", False)
    return {
        "repo_id": clean_repo,
        "gated": bool(raw_gated),
        "gated_mode": str(raw_gated) if raw_gated else None,
        "downloads": int(getattr(info, "downloads", 0) or 0),
        "likes": int(getattr(info, "likes", 0) or 0),
        "files": files,
    }


def verify_hf_token(token: str) -> dict[str, Any]:
    """Verify a Hugging Face User Access Token via HfApi.whoami."""
    cleaned = str(token or "").strip()
    if not cleaned:
        return {"ok": False, "username": "", "fullname": "", "error": "Token is empty."}
    from huggingface_hub import HfApi

    try:
        info = HfApi().whoami(token=cleaned)
        return {
            "ok": True,
            "username": str((info or {}).get("name") or ""),
            "fullname": str((info or {}).get("fullname") or ""),
            "error": None,
        }
    except Exception as exc:
        return {
            "ok": False,
            "username": "",
            "fullname": "",
            "error": str(exc),
        }


def resolve_repo_gguf_filename(
    repo_id: str,
    preferred_filename: str | None = None,
    token: str = "",
) -> str:
    """Resolve and validate a target .gguf filename inside a Hugging Face repository."""
    if preferred_filename and str(preferred_filename).strip():
        return validate_gguf_filename(str(preferred_filename))

    clean_repo = validate_repo_id(repo_id)
    from huggingface_hub import HfApi

    api = HfApi(token=token or None)
    files = list(api.list_repo_files(clean_repo))
    ggufs = [f for f in files if "/" not in f and "\\" not in f and f.lower().endswith(".gguf")]
    if not ggufs:
        raise ValueError(
            f"No top-level .gguf files found in '{clean_repo}'. Specify a filename explicitly if nested."
        )

    for hint in ("q4_k_m", "q4_k_s", "q5_k_m"):
        for candidate in ggufs:
            if hint in candidate.lower():
                return validate_gguf_filename(candidate)
    return validate_gguf_filename(ggufs[0])


def _cuda_version_key(name: str) -> tuple[int, ...]:
    m = re.search(r"bin-win-cuda-([0-9.]+)-x64\.zip$", name.lower())
    if not m:
        return (0,)
    parts: list[int] = []
    for piece in m.group(1).split("."):
        try:
            parts.append(int(piece))
        except ValueError:
            parts.append(0)
    return tuple(parts)


def _select_llama_release_assets(
    assets: list[dict[str, Any]],
    *,
    backend: str = "auto",
    has_nvidia_gpu: bool = False,
) -> tuple[str, list[dict[str, Any]]]:
    """Select llama.cpp release archive(s) for the chosen backend, including Windows cudart DLLs."""
    norm_backend = str(backend or "auto").strip().lower()
    if norm_backend not in _VALID_BACKENDS:
        raise ValueError("backend must be 'auto', 'cuda', 'vulkan', 'metal', or 'cpu'.")

    valid_assets = [a for a in assets if a.get("browser_download_url") and a.get("name")]

    if os.name == "nt":
        target_backend = ("cuda" if has_nvidia_gpu else "cpu") if norm_backend == "auto" else norm_backend

        def _find_cuda() -> list[dict[str, Any]]:
            main_candidates = [
                a
                for a in valid_assets
                if re.search(r"bin-win-cuda-[0-9.]+-x64\.zip$", str(a["name"]).lower())
                and not str(a["name"]).lower().startswith("cudart-")
            ]
            if not main_candidates:
                return []
            main_candidates.sort(key=lambda a: _cuda_version_key(str(a["name"])), reverse=True)
            main_asset = main_candidates[0]
            ver_match = re.search(r"bin-win-cuda-([0-9.]+)-x64\.zip$", str(main_asset["name"]).lower())
            ver = ver_match.group(1) if ver_match else ""
            cudart_exact = [
                a
                for a in valid_assets
                if str(a["name"]).lower().startswith("cudart-")
                and ver
                and f"win-cuda-{ver}-x64.zip" in str(a["name"]).lower()
            ]
            if not cudart_exact:
                cudart_exact = [
                    a
                    for a in valid_assets
                    if str(a["name"]).lower().startswith("cudart-llama-bin-win-cuda-")
                    and str(a["name"]).lower().endswith("-x64.zip")
                ]
            return [main_asset] + ([cudart_exact[0]] if cudart_exact else [])

        def _find_suffix(suffix: str) -> list[dict[str, Any]]:
            for a in valid_assets:
                if str(a["name"]).lower().endswith(suffix):
                    return [a]
            return []

        if target_backend == "cuda":
            picked = _find_cuda()
            if picked:
                return "cuda", picked
            picked = _find_suffix("bin-win-vulkan-x64.zip")
            if picked:
                return "vulkan", picked
            picked = _find_suffix("bin-win-cpu-x64.zip")
            if picked:
                return "cpu", picked
        elif target_backend == "vulkan":
            picked = _find_suffix("bin-win-vulkan-x64.zip")
            if picked:
                return "vulkan", picked
            picked = _find_suffix("bin-win-cpu-x64.zip")
            if picked:
                return "cpu", picked
        else:
            picked = _find_suffix("bin-win-cpu-x64.zip")
            if picked:
                return "cpu", picked
            picked = _find_suffix("bin-win-vulkan-x64.zip")
            if picked:
                return "vulkan", picked

    elif sys.platform == "darwin":
        import platform as _platform

        arch = (_platform.machine() or "").lower()
        is_arm = arch in {"arm64", "aarch64"}
        darwin_prefs = (
            ("bin-macos-arm64.tar.gz", "bin-macos-arm64.zip", "bin-macos-x64.tar.gz", "bin-macos-x64.zip")
            if is_arm
            else ("bin-macos-x64.tar.gz", "bin-macos-x64.zip", "bin-macos-arm64.tar.gz", "bin-macos-arm64.zip")
        )
        for suffix in darwin_prefs:
            for a in valid_assets:
                if str(a["name"]).lower().endswith(suffix):
                    return "metal", [a]
    else:
        import platform as _platform

        arch = (_platform.machine() or "").lower()
        is_arm = arch in {"arm64", "aarch64"}
        arch_tag = "arm64" if is_arm else "x64"
        linux_backend = norm_backend
        if linux_backend == "auto":
            linux_backend = "vulkan" if has_nvidia_gpu else "cpu"
        pref = (
            (
                f"bin-ubuntu-vulkan-{arch_tag}.tar.gz",
                f"bin-ubuntu-vulkan-{arch_tag}.zip",
                f"bin-ubuntu-{arch_tag}.tar.gz",
                f"bin-ubuntu-{arch_tag}.zip",
            )
            if linux_backend in {"vulkan", "cuda"}
            else (
                f"bin-ubuntu-{arch_tag}.tar.gz",
                f"bin-ubuntu-{arch_tag}.zip",
                f"bin-ubuntu-vulkan-{arch_tag}.tar.gz",
                f"bin-ubuntu-vulkan-{arch_tag}.zip",
            )
        )
        for suffix in pref:
            for a in valid_assets:
                if str(a["name"]).lower().endswith(suffix):
                    return ("vulkan" if "vulkan" in suffix else "cpu"), [a]

    raise RuntimeError("No matching llama.cpp release archive found for this platform.")


_MAX_RUNTIME_ARCHIVE_FILES = 250
_MAX_RUNTIME_ARCHIVE_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB
_WIN_RESERVED_NAMES = {
    "con", "prn", "aux", "nul",
    *(f"com{i}" for i in range(1, 10)),
    *(f"lpt{i}" for i in range(1, 10)),
}


def _validate_archive_flat_name(raw_entry_name: str) -> str:
    raw_name = raw_entry_name.replace("\\", "/")
    if raw_name.startswith("/") or re.match(r"^[A-Za-z]:", raw_name):
        raise ValueError(f"Unsafe archive entry path: {raw_entry_name}")
    parts = [p for p in raw_name.split("/") if p and p != "."]
    if not parts or any(p == ".." for p in parts):
        raise ValueError(f"Unsafe archive traversal entry: {raw_entry_name}")
    flat_name = parts[-1]
    stem = flat_name.split(".", 1)[0].strip().lower()
    if not flat_name or stem in _WIN_RESERVED_NAMES:
        raise ValueError(f"Unsafe archive filename: {raw_entry_name}")
    return flat_name


def _copy_bounded_stream(src: Any, dst: Any, total_written: int) -> int:
    while True:
        chunk = src.read(65536)
        if not chunk:
            break
        total_written += len(chunk)
        if total_written > _MAX_RUNTIME_ARCHIVE_BYTES:
            raise ValueError("Runtime archive exceeds maximum allowed decompressed size (2 GiB).")
        dst.write(chunk)
    return total_written


def _is_trusted_runtime_download_url(url: str) -> bool:
    from urllib.parse import urlparse

    parsed = urlparse((url or "").strip())
    if parsed.scheme.lower() != "https" or not parsed.hostname or parsed.username or parsed.password:
        return False
    host = parsed.hostname.strip().lower().rstrip(".")
    return host == "github.com" or host.endswith(".githubusercontent.com") or host == "objects.githubusercontent.com"


def _select_llama_release_asset(
    assets: list[dict[str, Any]],
    *,
    has_gpu: bool,
) -> dict[str, Any]:
    """Select the primary llama.cpp archive for the current OS and GPU."""
    _, selected = _select_llama_release_assets(
        assets,
        backend="auto",
        has_nvidia_gpu=has_gpu,
    )
    return selected[0]


def _safe_extract_runtime_zip(
    zip_path: Path,
    runtime_dir: Path,
    *,
    require_binary: bool = True,
) -> Path | None:
    """Extract llama-server and companion libraries into runtime_dir without ZipSlip or zip-bombs."""
    dest_dir = runtime_dir.resolve()
    dest_dir.mkdir(parents=True, exist_ok=True)
    exe_name = "llama-server.exe" if os.name == "nt" else "llama-server"
    extracted_count = 0
    total_written = 0

    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            extracted_count += 1
            if extracted_count > _MAX_RUNTIME_ARCHIVE_FILES:
                raise ValueError(f"Runtime archive exceeds maximum file count ({_MAX_RUNTIME_ARCHIVE_FILES}).")
            flat_name = _validate_archive_flat_name(info.filename)
            target = (dest_dir / flat_name).resolve()
            if target.parent != dest_dir:
                raise ValueError(f"Unsafe archive target path: {info.filename}")
            with zf.open(info, "r") as src, open(target, "wb") as dst:
                total_written = _copy_bounded_stream(src, dst, total_written)
            if os.name != "nt" and (flat_name == exe_name or ".so" in flat_name or flat_name.endswith(".dylib")):
                target.chmod(0o755)

    bin_path = dest_dir / exe_name
    if require_binary and not bin_path.is_file():
        raise RuntimeError(f"{exe_name} was not found in downloaded llama.cpp archive.")
    return bin_path if bin_path.is_file() else None


def _fetch_llama_release_assets(
    client: httpx.Client,
    *,
    backend: str = "auto",
    has_nvidia_gpu: bool = False,
) -> tuple[str, str, list[dict[str, Any]]]:
    """Fetch the newest llama.cpp release (including bNNNN pre-releases) with matching binaries."""
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "Nullis"}
    gh_token = (os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN") or "").strip()
    if gh_token:
        headers["Authorization"] = f"Bearer {gh_token}"

    rel_resp = client.get(
        "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=15",
        headers=headers,
    )
    
    if rel_resp.status_code == 403 and rel_resp.headers.get("x-ratelimit-remaining") == "0":
        raise RuntimeError(
            "GitHub API rate limit exceeded while checking llama.cpp releases. "
            "Wait and retry, or set GITHUB_TOKEN."
        )
    rel_resp.raise_for_status()

    payload = rel_resp.json()
    releases = payload if isinstance(payload, list) else ([payload] if isinstance(payload, dict) else [])

    for rel in releases:
        if not isinstance(rel, dict) or rel.get("draft"):
            continue
        assets = rel.get("assets") or []
        if not assets:
            continue
        try:
            resolved_backend, selected_assets = _select_llama_release_assets(
                assets,
                backend=backend,
                has_nvidia_gpu=has_nvidia_gpu,
            )
            return str(rel.get("tag_name") or ""), resolved_backend, selected_assets
        except RuntimeError:
            continue

    raise RuntimeError("No matching llama.cpp release archive found for this platform.")


def _safe_extract_runtime_archive(
    archive_path: Path,
    runtime_dir: Path,
    *,
    require_binary: bool = True,
) -> Path | None:
    """Extract llama-server and companion libraries from .zip or .tar.gz safely (preserving .so symlinks)."""
    if archive_path.name.lower().endswith(".zip"):
        return _safe_extract_runtime_zip(archive_path, runtime_dir, require_binary=require_binary)

    dest_dir = runtime_dir.resolve()
    dest_dir.mkdir(parents=True, exist_ok=True)
    exe_name = "llama-server.exe" if os.name == "nt" else "llama-server"
    extracted_count = 0
    total_written = 0
    pending_links: list[tuple[str, str]] = []

    with tarfile.open(archive_path, "r:*") as tf:
        for member in tf.getmembers():
            if member.isdir():
                continue
            if not (member.isfile() or member.issym() or member.islnk()):
                continue
            extracted_count += 1
            if extracted_count > _MAX_RUNTIME_ARCHIVE_FILES:
                raise ValueError(f"Runtime archive exceeds maximum file count ({_MAX_RUNTIME_ARCHIVE_FILES}).")
            flat_name = _validate_archive_flat_name(member.name)
            target = dest_dir / flat_name
            if target.parent.resolve() != dest_dir:
                raise ValueError(f"Unsafe archive target path: {member.name}")

            if member.issym() or member.islnk():
                link_flat = _validate_archive_flat_name(member.linkname)
                if link_flat != flat_name:
                    pending_links.append((flat_name, link_flat))
                continue

            src = tf.extractfile(member)
            if src is None:
                continue
            if target.is_symlink():
                target.unlink(missing_ok=True)
            with src, open(target, "wb") as dst:
                total_written = _copy_bounded_stream(src, dst, total_written)
            if os.name != "nt" and (flat_name == exe_name or ".so" in flat_name or flat_name.endswith(".dylib")):
                target.chmod(0o755)

    for link_name, link_target_name in pending_links:
        link_path = dest_dir / link_name
        ref_path = dest_dir / link_target_name
        if not ref_path.exists() and not ref_path.is_symlink():
            continue
        if link_path.exists() or link_path.is_symlink():
            link_path.unlink(missing_ok=True)
        if os.name != "nt":
            os.symlink(link_target_name, link_path)
        elif ref_path.is_file():
            shutil.copy2(ref_path, link_path)

    bin_path = dest_dir / exe_name
    if require_binary and not bin_path.is_file():
        raise RuntimeError(f"{exe_name} was not found in downloaded llama.cpp archive.")
    return bin_path if bin_path.is_file() else None


class HFDownloadManager:
    """Thread-safe background downloader for HF GGUF weights and llama-server binaries."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, dict[str, Any]] = {}
        self._cancel_events: dict[str, threading.Event] = {}

    def _prune_jobs_locked(self, max_keep: int = 50) -> None:
        if len(self._jobs) <= max_keep:
            return
        finished = [
            (str(j.get("updated_at") or j.get("created_at") or ""), jid)
            for jid, j in self._jobs.items()
            if j.get("status") not in {"queued", "downloading", "extracting"}
        ]
        finished.sort()
        to_remove = len(self._jobs) - max_keep
        for _, jid in finished[:to_remove]:
            self._jobs.pop(jid, None)
            self._cancel_events.pop(jid, None)

    def _snapshot(self, job: dict[str, Any]) -> dict[str, Any]:
        return copy.deepcopy(job)

    def _update_job(self, job_id: str, **fields: Any) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is not None:
                job.update(fields)
                job["updated_at"] = datetime.now(timezone.utc).isoformat()

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            jobs = [self._snapshot(j) for j in self._jobs.values()]
        jobs.sort(key=lambda j: j.get("created_at", ""), reverse=True)
        return jobs

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return self._snapshot(job) if job is not None else None

    def cancel_job(self, job_id: str) -> bool:
        with self._lock:
            ev = self._cancel_events.get(job_id)
            if ev is None:
                return False
            ev.set()
            return True

    def start_model_download(
        self,
        models_dir: Path,
        *,
        repo_id: str,
        filename: str | None = None,
        model_id: str | None = None,
        mmproj_filename: str | None = None,
        repo_path: str | None = None,
        companion_files: list[str] | None = None,
        token: str = "",
    ) -> dict[str, Any]:
        clean_repo = validate_repo_id(repo_id)
        clean_filename = validate_model_filename(filename) if filename and str(filename).strip() else ""
        clean_mmproj = validate_gguf_filename(mmproj_filename) if mmproj_filename and str(mmproj_filename).strip() else ""
        clean_repo_path = validate_repo_subpath(repo_path) if repo_path and str(repo_path).strip() else ""
        clean_companions = [
            validate_repo_subpath(str(cf))
            for cf in (companion_files or [])
            if str(cf or "").strip()
        ]
        base_dir = models_dir if isinstance(models_dir, Path) else Path(models_dir)
        base_dir.mkdir(parents=True, exist_ok=True)

        job_id = f"hf_{uuid.uuid4().hex[:10]}"
        cancel_ev = threading.Event()
        now = datetime.now(timezone.utc).isoformat()
        job = {
            "job_id": job_id,
            "kind": "model",
            "status": "queued",
            "model_id": model_id or "",
            "repo_id": clean_repo,
            "filename": clean_filename,
            "downloaded_bytes": 0,
            "total_bytes": 0,
            "progress_pct": 0.0,
            "speed_mb_s": 0.0,
            "error": None,
            "created_at": now,
            "updated_at": now,
        }
        with self._lock:
            for existing_job in self._jobs.values():
                if existing_job.get("kind") != "model":
                    continue
                if existing_job.get("status") not in {"queued", "downloading"}:
                    continue
                same_repo = existing_job.get("repo_id") == clean_repo
                same_file = bool(clean_filename) and existing_job.get("filename") == clean_filename
                same_id = bool(model_id) and existing_job.get("model_id") == model_id
                if same_file or (same_repo and (same_id or not clean_filename)):
                    return self._snapshot(existing_job)
            self._jobs[job_id] = job
            self._cancel_events[job_id] = cancel_ev
            self._prune_jobs_locked()
            snap = self._snapshot(job)

        thread = threading.Thread(
            target=self._run_model_download,
            args=(
                job_id,
                base_dir,
                clean_repo,
                clean_filename,
                token,
                cancel_ev,
                clean_mmproj,
                clean_repo_path,
                clean_companions,
            ),
            name=f"nullis-hf-dl-{job_id}",
            daemon=True,
        )
        thread.start()
        return snap

    def _run_model_download(
        self,
        job_id: str,
        models_dir: Path,
        repo_id: str,
        filename: str,
        token: str,
        cancel_ev: threading.Event,
        mmproj_filename: str = "",
        repo_path: str = "",
        companion_files: list[str] | None = None,
    ) -> None:
        part_path: Path | None = None
        companions = list(companion_files or [])
        try:
            if filename and filename.lower().endswith(".onnx"):
                resolved_name = validate_model_filename(filename)
            else:
                resolved_name = resolve_repo_gguf_filename(repo_id, filename or None, token=token)
            remote_rel_path = repo_path or resolved_name
            target_path = safe_model_path(models_dir, resolved_name)
            part_path = Path(str(target_path) + ".part")
            self._update_job(job_id, filename=resolved_name, status="downloading")

            url = f"https://huggingface.co/{repo_id}/resolve/main/{remote_rel_path}"
            timeout = httpx.Timeout(connect=15.0, read=60.0, write=30.0, pool=10.0)
            with httpx.Client(follow_redirects=True, timeout=timeout) as client:
                completed_via_416 = False
                for attempt in range(2):
                    existing = part_path.stat().st_size if part_path.exists() else 0
                    headers: dict[str, str] = {}
                    if token:
                        headers["Authorization"] = f"Bearer {token}"
                    if existing > 0 and attempt == 0:
                        headers["Range"] = f"bytes={existing}-"

                    with client.stream("GET", url, headers=headers) as resp:
                        if resp.status_code in {401, 403}:
                            raise _gated_access_error(repo_id, resp.status_code)
                        if resp.status_code == 416 and existing > 0:
                            cr = str(resp.headers.get("content-range") or "")
                            cr_match = re.search(r"/(\d+)$", cr.strip())
                            remote_total = int(cr_match.group(1)) if cr_match else 0
                            if (remote_total > 0 and existing == remote_total) or target_path.exists():
                                if not target_path.exists():
                                    os.replace(part_path, target_path)
                                else:
                                    part_path.unlink(missing_ok=True)
                                final_size = target_path.stat().st_size
                                if not mmproj_filename and not companions:
                                    self._update_job(
                                        job_id,
                                        status="completed",
                                        downloaded_bytes=final_size,
                                        total_bytes=final_size,
                                        progress_pct=100.0,
                                    )
                                completed_via_416 = True
                                break
                            part_path.unlink(missing_ok=True)
                            continue
                        resp.raise_for_status()

                        is_partial = resp.status_code == 206 and existing > 0
                        content_len = int(resp.headers.get("content-length") or 0)
                        downloaded = existing if is_partial else 0
                        total_bytes = (existing + content_len) if (is_partial and content_len) else content_len

                        remaining = max(0, total_bytes - downloaded)
                        free_bytes = shutil.disk_usage(models_dir).free
                        if remaining > 0 and free_bytes < remaining + _DISK_MARGIN_BYTES:
                            raise RuntimeError(
                                f"Insufficient disk space ({free_bytes / (1024**3):.1f} GB free, "
                                f"need {(remaining + _DISK_MARGIN_BYTES) / (1024**3):.1f} GB)."
                            )

                        mode = "ab" if is_partial else "wb"
                        t_start = time.monotonic()
                        bytes_this_run = 0
                        last_tick = t_start
                        with open(part_path, mode) as fh:
                            for chunk in resp.iter_bytes(chunk_size=_MODEL_DOWNLOAD_CHUNK):
                                if cancel_ev.is_set():
                                    fh.close()
                                    part_path.unlink(missing_ok=True)
                                    self._update_job(job_id, status="cancelled", error="Cancelled by user.")
                                    return
                                if not chunk:
                                    continue
                                fh.write(chunk)
                                downloaded += len(chunk)
                                bytes_this_run += len(chunk)
                                now_t = time.monotonic()
                                if now_t - last_tick >= 0.2 or (total_bytes and downloaded >= total_bytes):
                                    elapsed = max(0.05, now_t - t_start)
                                    speed = round((bytes_this_run / (1024.0 * 1024.0)) / elapsed, 2)
                                    pct = round((downloaded * 100.0) / total_bytes, 1) if total_bytes > 0 else 0.0
                                    self._update_job(
                                        job_id,
                                        downloaded_bytes=downloaded,
                                        total_bytes=total_bytes,
                                        progress_pct=min(99.9 if (total_bytes > downloaded or companions) else 100.0, pct),
                                        speed_mb_s=speed,
                                    )
                                    last_tick = now_t
                        break

                if completed_via_416 and not mmproj_filename and not companions:
                    return

            def _replace_model_file(src_part: Path, dst_file: Path) -> None:
                if dst_file.suffix.lower() == ".onnx":
                    try:
                        from rag_agent.providers.apex_onnx import get_apex_onnx_manager

                        get_apex_onnx_manager().unload(dst_file)
                    except Exception:
                        pass
                else:
                    try:
                        from rag_agent.providers.hf_local import get_llama_server_manager

                        mgr = get_llama_server_manager()
                        st = mgr.status()
                        active_paths = {
                            str(st.get("model_path") or ""),
                            str(st.get("mmproj_path") or ""),
                        }
                        if st.get("running") and str(dst_file.resolve()) in active_paths:
                            mgr.stop()
                    except Exception:
                        pass
                for attempt in range(5):
                    try:
                        os.replace(src_part, dst_file)
                        return
                    except PermissionError:
                        if attempt >= 4:
                            raise
                        time.sleep(0.25)

            if not completed_via_416:
                _replace_model_file(part_path, target_path)

            if companions:
                cf_headers = {"Authorization": f"Bearer {token}"} if token else {}
                timeout_cf = httpx.Timeout(connect=15.0, read=60.0, write=30.0, pool=10.0)
                with httpx.Client(follow_redirects=True, timeout=timeout_cf) as cf_client:
                    for cf_repo_rel in companions:
                        local_cf_name = Path(cf_repo_rel).name
                        cf_target = safe_companion_path(models_dir, local_cf_name)
                        cf_part = Path(str(cf_target) + ".part")
                        try:
                            cf_url = f"https://huggingface.co/{repo_id}/resolve/main/{cf_repo_rel}"
                            with cf_client.stream("GET", cf_url, headers=cf_headers) as cf_resp:
                                if cf_resp.status_code in {401, 403}:
                                    raise _gated_access_error(repo_id, cf_resp.status_code)
                                cf_resp.raise_for_status()
                                with open(cf_part, "wb") as cf_fh:
                                    for cf_chunk in cf_resp.iter_bytes(chunk_size=_MODEL_DOWNLOAD_CHUNK):
                                        if cancel_ev.is_set():
                                            cf_fh.close()
                                            cf_part.unlink(missing_ok=True)
                                            self._update_job(
                                                job_id,
                                                status="cancelled",
                                                error="Cancelled by user.",
                                            )
                                            return
                                        if cf_chunk:
                                            cf_fh.write(cf_chunk)
                            _replace_model_file(cf_part, cf_target)
                        except Exception as cf_exc:
                            cf_part.unlink(missing_ok=True)
                            raise RuntimeError(
                                f"Companion file '{local_cf_name}' download failed: {cf_exc}"
                            ) from cf_exc

            if mmproj_filename:
                mm_target = safe_model_path(models_dir, mmproj_filename)
                mm_part = Path(str(mm_target) + ".part")
                try:
                    if not mm_target.is_file():
                        mm_url = f"https://huggingface.co/{repo_id}/resolve/main/{mmproj_filename}"
                        mm_headers = {"Authorization": f"Bearer {token}"} if token else {}
                        timeout_mm = httpx.Timeout(connect=15.0, read=60.0, write=30.0, pool=10.0)
                        with httpx.Client(follow_redirects=True, timeout=timeout_mm) as mm_client:
                            with mm_client.stream("GET", mm_url, headers=mm_headers) as mm_resp:
                                mm_resp.raise_for_status()
                                with open(mm_part, "wb") as mm_fh:
                                    for mm_chunk in mm_resp.iter_bytes(chunk_size=_MODEL_DOWNLOAD_CHUNK):
                                        if cancel_ev.is_set():
                                            mm_fh.close()
                                            mm_part.unlink(missing_ok=True)
                                            self._update_job(job_id, status="cancelled", error="Cancelled by user.")
                                            return
                                        if mm_chunk:
                                            mm_fh.write(mm_chunk)
                                _replace_model_file(mm_part, mm_target)
                    if mm_target.is_file():
                        Path(str(target_path) + ".mmproj").write_text(mm_target.name, encoding="utf-8")
                except Exception as mm_exc:
                    mm_part.unlink(missing_ok=True)
                    raise RuntimeError(f"Vision projector download failed: {mm_exc}") from mm_exc
            final_size = target_path.stat().st_size
            self._update_job(
                job_id,
                status="completed",
                downloaded_bytes=final_size,
                total_bytes=final_size,
                progress_pct=100.0,
            )
        except Exception as exc:
            if cancel_ev.is_set():
                if part_path is not None:
                    part_path.unlink(missing_ok=True)
                self._update_job(job_id, status="cancelled", error="Cancelled by user.")
            else:
                self._update_job(job_id, status="failed", error=str(exc))

    def start_runtime_install(
        self,
        runtime_dir: Path,
        *,
        has_gpu: bool = False,
        backend: str = "auto",
        force: bool = False,
    ) -> dict[str, Any]:
        norm_backend = str(backend or "auto").strip().lower()
        if norm_backend not in _VALID_BACKENDS:
            raise ValueError("backend must be 'auto', 'cuda', 'vulkan', 'metal', or 'cpu'.")
        dest_dir = runtime_dir if isinstance(runtime_dir, Path) else Path(runtime_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)

        job_id = f"rt_{uuid.uuid4().hex[:10]}"
        cancel_ev = threading.Event()
        now = datetime.now(timezone.utc).isoformat()
        job = {
            "job_id": job_id,
            "kind": "runtime",
            "status": "queued",
            "model_id": "llama-server",
            "repo_id": "ggml-org/llama.cpp",
            "filename": "llama-server",
            "backend": norm_backend,
            "downloaded_bytes": 0,
            "total_bytes": 0,
            "progress_pct": 0.0,
            "speed_mb_s": 0.0,
            "error": None,
            "created_at": now,
            "updated_at": now,
        }
        with self._lock:
            for existing_job in self._jobs.values():
                if (
                    existing_job.get("kind") == "runtime"
                    and existing_job.get("status") in {"queued", "downloading", "extracting"}
                ):
                    return self._snapshot(existing_job)
            self._jobs[job_id] = job
            self._cancel_events[job_id] = cancel_ev
            self._prune_jobs_locked()
            snap = self._snapshot(job)

        thread = threading.Thread(
            target=self._run_runtime_install,
            args=(job_id, dest_dir, has_gpu, norm_backend, bool(force), cancel_ev),
            name=f"nullis-rt-dl-{job_id}",
            daemon=True,
        )
        thread.start()
        return snap

    def _run_runtime_install(
        self,
        job_id: str,
        runtime_dir: Path,
        has_gpu: bool,
        backend: str,
        force: bool,
        cancel_ev: threading.Event,
    ) -> None:
        zip_paths: list[Path] = []
        try:
            self._update_job(job_id, status="downloading")
            timeout = httpx.Timeout(connect=15.0, read=60.0, write=30.0, pool=10.0)
            with httpx.Client(follow_redirects=True, timeout=timeout) as client:
                release_tag, resolved_backend, selected_assets = _fetch_llama_release_assets(
                    client,
                    backend=backend,
                    has_nvidia_gpu=has_gpu,
                )
                total_known = sum(int(a.get("size") or 0) for a in selected_assets)
                self._update_job(
                    job_id,
                    filename=", ".join(str(a["name"]) for a in selected_assets),
                    backend=resolved_backend,
                    total_bytes=total_known,
                )

                t_start = time.monotonic()
                last_tick = t_start
                downloaded = 0
                for idx, asset in enumerate(selected_assets):
                    asset_name = str(asset.get("name") or f"llama-server-{idx}.zip")
                    dl_url = str(asset["browser_download_url"])
                    if not _is_trusted_runtime_download_url(dl_url):
                        raise ValueError(f"Blocked untrusted runtime download URL: {dl_url}")
                    ext = ".tar.gz" if asset_name.lower().endswith(".tar.gz") else ".zip"
                    zip_path = runtime_dir / f"llama-server-{job_id}-{idx}{ext}"
                    zip_paths.append(zip_path)
                    with client.stream("GET", dl_url, headers={"User-Agent": "Nullis"}) as resp:
                        final_url = str(getattr(resp, "url", "") or "")
                        if final_url and not _is_trusted_runtime_download_url(final_url):
                            raise ValueError(f"Blocked untrusted runtime redirect host: {final_url}")
                        resp.raise_for_status()
                        if total_known <= 0:
                            total_known = int(resp.headers.get("content-length") or 0)
                        with open(zip_path, "wb") as fh:
                            for chunk in resp.iter_bytes(chunk_size=_RUNTIME_DOWNLOAD_CHUNK):
                                if cancel_ev.is_set():
                                    fh.close()
                                    self._update_job(job_id, status="cancelled", error="Cancelled by user.")
                                    return
                                if not chunk:
                                    continue
                                fh.write(chunk)
                                downloaded += len(chunk)
                                now_t = time.monotonic()
                                if now_t - last_tick >= 0.2 or (total_known and downloaded >= total_known):
                                    elapsed = max(0.05, now_t - t_start)
                                    speed = round((downloaded / (1024.0 * 1024.0)) / elapsed, 2)
                                    pct = round((downloaded * 100.0) / total_known, 1) if total_known > 0 else 0.0
                                    self._update_job(
                                        job_id,
                                        downloaded_bytes=downloaded,
                                        total_bytes=total_known,
                                        progress_pct=min(99.0, pct),
                                        speed_mb_s=speed,
                                    )
                                    last_tick = now_t

            self._update_job(job_id, status="extracting")
            try:
                from rag_agent.providers.hf_local import get_llama_server_manager

                get_llama_server_manager().stop()
            except Exception:
                pass
            if force:
                for old_item in runtime_dir.iterdir():
                    if (old_item.is_file() or old_item.is_symlink()) and old_item not in zip_paths:
                        try:
                            old_item.unlink(missing_ok=True)
                        except OSError:
                            pass

            for zp in zip_paths:
                _safe_extract_runtime_archive(zp, runtime_dir, require_binary=False)

            exe_name = "llama-server.exe" if os.name == "nt" else "llama-server"
            if not (runtime_dir / exe_name).is_file():
                raise RuntimeError(f"{exe_name} was not found in downloaded llama.cpp archives.")

            meta = {
                "backend": resolved_backend,
                "release_tag": release_tag,
                "assets": [str(a.get("name") or "") for a in selected_assets],
                "installed_at": datetime.now(timezone.utc).isoformat(),
            }
            (runtime_dir / "runtime_meta.json").write_text(
                json.dumps(meta, indent=2),
                encoding="utf-8",
            )
            self._update_job(job_id, status="completed", progress_pct=100.0, backend=resolved_backend)
        except Exception as exc:
            if cancel_ev.is_set():
                self._update_job(job_id, status="cancelled", error="Cancelled by user.")
            else:
                self._update_job(job_id, status="failed", error=str(exc))
        finally:
            for zp in zip_paths:
                zp.unlink(missing_ok=True)


_DOWNLOAD_MANAGER = HFDownloadManager()


def get_hf_download_manager() -> HFDownloadManager:
    """Return the process-wide HFDownloadManager singleton."""
    return _DOWNLOAD_MANAGER