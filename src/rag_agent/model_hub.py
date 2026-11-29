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
    """Extract a normalized GGUF quantization label from a model filename."""
    stem = Path(str(filename or "")).stem
    m = _QUANT_RE.search(stem)
    return m.group(1).upper() if m else "GGUF"


def recommended_llama_backend(hw: dict[str, Any]) -> str:
    """Return the recommended llama-server acceleration backend for current hardware."""
    has_nvidia = bool(hw.get("gpus"))
    if os.name == "nt":
        return "cuda" if has_nvidia else "cpu"
    if sys.platform == "darwin":
        return "metal"
    return "cuda" if has_nvidia else "cpu"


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


def safe_model_path(models_dir: Path, filename: str) -> Path:
    """Resolve a validated GGUF model path safely inside models_dir."""
    clean_name = validate_gguf_filename(filename)
    base_dir = Path(models_dir).resolve()
    target = (base_dir / clean_name).resolve()
    if target.parent != base_dir:
        raise ValueError("Invalid model path.")
    return target


def list_installed_models(models_dir: Path) -> list[dict[str, Any]]:
    """List locally downloaded .gguf files inside models_dir."""
    root = Path(models_dir)
    if not root.exists():
        return []
    items: list[dict[str, Any]] = []
    for path in sorted(root.iterdir()):
        if not path.is_file() or path.suffix.lower() != ".gguf":
            continue
        stat = path.stat()
        items.append(
            {
                "filename": path.name,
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
    max_vram_gb = max((float(g.get("vram_total_gb") or 0.0) for g in gpus), default=0.0)
    total_ram_gb = float(((hw.get("ram") or {}).get("total_gb")) or 0.0)
    min_vram = float(entry.get("min_vram_gb") or 0.0)
    min_ram = float(entry.get("min_ram_gb") or 0.0)
    size_gb = float(entry.get("size_gb") or 0.0)

    if total_ram_gb > 0 and total_ram_gb < max(min_ram - 0.5, size_gb + 1.5):
        return "too_large", f"Needs ~{min_ram:.0f} GB RAM"

    if max_vram_gb >= max(min_vram, size_gb + 0.8):
        if min_vram <= 4.5 and max_vram_gb >= 6.0:
            return "recommended", f"Recommended · fits {max_vram_gb:.1f} GB GPU"
        if min_vram > 4.5 and max_vram_gb >= min_vram:
            return "recommended", f"Recommended · fits {max_vram_gb:.1f} GB GPU"
        return "fits", f"Fits {max_vram_gb:.1f} GB GPU"

    if max_vram_gb > 0.0 and min_vram == 0.0:
        return "fits", "Fits GPU / CPU easily"
    if max_vram_gb > 0.0:
        return "cpu_slow", f"Partial GPU offload ({max_vram_gb:.1f} GB VRAM)"
    if min_vram == 0.0:
        return "recommended", "Recommended for CPU mode"
    return "cpu_slow", f"Runs on CPU RAM ({total_ram_gb:.0f} GB)"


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
    for entry in CURATED_HF_MODELS:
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
        for suffix in (
            "bin-macos-arm64.tar.gz",
            "bin-macos-arm64.zip",
            "bin-macos-x64.tar.gz",
            "bin-macos-x64.zip",
        ):
            for a in valid_assets:
                if str(a["name"]).lower().endswith(suffix):
                    return "metal", [a]
    else:
        pref = (
            (
                "bin-ubuntu-vulkan-x64.tar.gz",
                "bin-ubuntu-vulkan-x64.zip",
                "bin-ubuntu-x64.tar.gz",
                "bin-ubuntu-x64.zip",
            )
            if norm_backend in {"vulkan", "cuda"}
            else (
                "bin-ubuntu-x64.tar.gz",
                "bin-ubuntu-x64.zip",
                "bin-ubuntu-vulkan-x64.tar.gz",
                "bin-ubuntu-vulkan-x64.zip",
            )
        )
        for suffix in pref:
            for a in valid_assets:
                if str(a["name"]).lower().endswith(suffix):
                    return ("vulkan" if "vulkan" in suffix else "cpu"), [a]

    raise RuntimeError("No matching llama.cpp release archive found for this platform.")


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
    """Extract llama-server and companion libraries into runtime_dir without ZipSlip."""
    dest_dir = runtime_dir.resolve()
    dest_dir.mkdir(parents=True, exist_ok=True)
    exe_name = "llama-server.exe" if os.name == "nt" else "llama-server"

    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            raw_name = info.filename.replace("\\", "/")
            if raw_name.startswith("/") or re.match(r"^[A-Za-z]:", raw_name):
                raise ValueError(f"Unsafe archive entry path: {info.filename}")
            parts = [p for p in raw_name.split("/") if p and p != "."]
            if not parts or any(p == ".." for p in parts):
                raise ValueError(f"Unsafe archive traversal entry: {info.filename}")
            flat_name = parts[-1]
            target = (dest_dir / flat_name).resolve()
            if target.parent != dest_dir:
                raise ValueError(f"Unsafe archive target path: {info.filename}")
            with zf.open(info, "r") as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)
            if os.name != "nt" and flat_name == exe_name:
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
    """Extract llama-server and companion libraries from .zip or .tar.gz without path traversal."""
    if archive_path.name.lower().endswith(".zip"):
        return _safe_extract_runtime_zip(archive_path, runtime_dir, require_binary=require_binary)

    dest_dir = runtime_dir.resolve()
    dest_dir.mkdir(parents=True, exist_ok=True)
    exe_name = "llama-server.exe" if os.name == "nt" else "llama-server"

    with tarfile.open(archive_path, "r:*") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            raw_name = member.name.replace("\\", "/")
            if raw_name.startswith("/") or re.match(r"^[A-Za-z]:", raw_name):
                raise ValueError(f"Unsafe archive entry path: {member.name}")
            parts = [p for p in raw_name.split("/") if p and p != "."]
            if not parts or any(p == ".." for p in parts):
                raise ValueError(f"Unsafe archive traversal entry: {member.name}")
            flat_name = parts[-1]
            target = (dest_dir / flat_name).resolve()
            if target.parent != dest_dir:
                raise ValueError(f"Unsafe archive target path: {member.name}")
            src = tf.extractfile(member)
            if src is None:
                continue
            with src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)
            if os.name != "nt" and flat_name == exe_name:
                target.chmod(0o755)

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
        token: str = "",
    ) -> dict[str, Any]:
        clean_repo = validate_repo_id(repo_id)
        clean_filename = validate_gguf_filename(filename) if filename and str(filename).strip() else ""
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
            snap = self._snapshot(job)

        thread = threading.Thread(
            target=self._run_model_download,
            args=(job_id, base_dir, clean_repo, clean_filename, token, cancel_ev),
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
    ) -> None:
        part_path: Path | None = None
        try:
            resolved_name = resolve_repo_gguf_filename(repo_id, filename or None, token=token)
            target_path = safe_model_path(models_dir, resolved_name)
            part_path = Path(str(target_path) + ".part")
            self._update_job(job_id, filename=resolved_name, status="downloading")

            url = f"https://huggingface.co/{repo_id}/resolve/main/{resolved_name}"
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
                                        progress_pct=min(99.9 if total_bytes > downloaded else 100.0, pct),
                                        speed_mb_s=speed,
                                    )
                                    last_tick = now_t
                        break

                if completed_via_416:
                    return

            os.replace(part_path, target_path)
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
                    and existing_job.get("status") in {"queued", "downloading"}
                ):
                    return self._snapshot(existing_job)
            self._jobs[job_id] = job
            self._cancel_events[job_id] = cancel_ev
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
                    ext = ".tar.gz" if asset_name.lower().endswith(".tar.gz") else ".zip"
                    zip_path = runtime_dir / f"llama-server-{job_id}-{idx}{ext}"
                    zip_paths.append(zip_path)
                    with client.stream("GET", dl_url, headers={"User-Agent": "Nullis"}) as resp:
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
                    if old_item.is_file() and old_item not in zip_paths:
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