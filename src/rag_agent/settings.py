"""Persistent user settings stored in %APPDATA%\\Nullis\\config.json (or XDG)."""

from __future__ import annotations

import json
import os
import threading
import uuid
from pathlib import Path
from typing import Any, Callable

_SETTINGS_LOCK = threading.RLock()


def default_config_path() -> Path:
    """Return the user settings file path, honoring RAG_CONFIG_FILE and legacy LocalRAG fallback."""
    override = os.getenv("RAG_CONFIG_FILE")
    if override:
        return Path(override)
    if os.name == "nt":
        appdata = Path(os.getenv("APPDATA", str(Path.home() / "AppData" / "Roaming")))
        preferred = appdata / "Nullis" / "config.json"
        legacy = appdata / "LocalRAG" / "config.json"
    else:
        preferred = Path.home() / ".config" / "nullis" / "config.json"
        legacy = Path.home() / ".config" / "localrag" / "config.json"
    if not preferred.exists() and legacy.exists():
        return legacy
    return preferred


def _coerce_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        norm = value.strip().lower()
        if norm in {"1", "true", "yes", "on"}:
            return True
        if norm in {"0", "false", "no", "off"}:
            return False
    raise ValueError(f"Expected boolean value, got {value!r}")


def _coerce_str(value: Any) -> str:
    return str(value).strip()


def _coerce_provider(value: Any) -> str:
    norm = str(value).strip().lower()
    if norm not in {"ollama", "openai_compatible", "huggingface"}:
        raise ValueError("provider must be 'ollama', 'openai_compatible', or 'huggingface'")
    return norm


def _coerce_rag_mode(value: Any) -> str:
    norm = str(value).strip().lower()
    if norm not in {"auto", "agent", "direct"}:
        raise ValueError("rag_mode must be 'auto', 'agent', or 'direct'")
    return norm


def _coerce_embed_provider(value: Any) -> str:
    norm = str(value).strip().lower()
    if norm not in {"ollama", "onnx"}:
        raise ValueError("embed_provider must be 'ollama' or 'onnx'")
    return norm


def _coerce_ocr_engine(value: Any) -> str:
    norm = str(value).strip().lower()
    if norm not in {"rapidocr", "ollama"}:
        raise ValueError("ocr_engine must be 'rapidocr' or 'ollama'")
    return norm


def _coerce_ui_mode(value: Any) -> str:
    norm = str(value).strip().lower()
    if norm in {"general", "standard"}:
        return "general"
    if norm in {"developer", "dev"}:
        return "developer"
    raise ValueError("ui_mode must be 'general' or 'developer'")


def _coerce_workspace(value: Any) -> str:
    from rag_agent.workspaces import normalize_workspace_name

    return normalize_workspace_name(str(value or ""))


def _bounded_int(min_val: int, max_val: int) -> Callable[[Any], int]:
    def _coerce(value: Any) -> int:
        v = int(value)
        if v < min_val or v > max_val:
            raise ValueError(f"Expected integer between {min_val} and {max_val}, got {v}")
        return v

    return _coerce


def _bounded_float(min_val: float, max_val: float) -> Callable[[Any], float]:
    def _coerce(value: Any) -> float:
        v = float(value)
        if v < min_val or v > max_val:
            raise ValueError(f"Expected number between {min_val} and {max_val}, got {v}")
        return v

    return _coerce


def _coerce_watched_folders(value: Any) -> dict[str, list[str]]:
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, dict):
        raise ValueError("watched_folders must be a JSON object mapping workspace -> [folders]")
    cleaned: dict[str, list[str]] = {}
    for ws, folders in value.items():
        if not isinstance(folders, list):
            raise ValueError(f"watched_folders[{ws!r}] must be a list of paths")
        cleaned[str(ws)] = [str(Path(f)) for f in folders]
    return cleaned


SETTINGS_COERCERS: dict[str, Callable[[Any], Any]] = {
    "provider": _coerce_provider,
    "ollama_host": _coerce_str,
    "openai_base_url": _coerce_str,
    "openai_api_key": _coerce_str,
    "hf_token": _coerce_str,
    "hf_models_dir": _coerce_str,
    "hf_n_gpu_layers": int,
    "llm_model": _coerce_str,
    "embed_provider": _coerce_embed_provider,
    "embed_model": _coerce_str,
    "embed_device": _coerce_str,
    "reranker_model": _coerce_str,
    "reranker_device": _coerce_str,
    "num_ctx": _bounded_int(1024, 262144),
    "temperature": _bounded_float(0.0, 2.0),
    "think": _coerce_bool,
    "rag_mode": _coerce_rag_mode,
    "enable_ocr": _coerce_bool,
    "ocr_engine": _coerce_ocr_engine,
    "ocr_model": _coerce_str,
    "enable_vision_parsing": _coerce_bool,
    "enable_contextual_summaries": _coerce_bool,
    "enable_late_chunking": _coerce_bool,
    "enable_python_tool": _coerce_bool,
    "enable_web_search": _coerce_bool,
    "enable_nullis_geo": _coerce_bool,
    "github_repo": _coerce_str,
    "active_template": _coerce_str,
    "license_key": _coerce_str,
    "ui_mode": _coerce_ui_mode,
    "active_workspace": _coerce_workspace,
    "watched_folders": _coerce_watched_folders,
    "chunk_size_chars": _bounded_int(200, 32000),
    "chunk_overlap_chars": _bounded_int(0, 16000),
    "final_top_k": _bounded_int(1, 50),
    "min_rerank_score": _bounded_float(-10.0, 10.0),
    "max_agent_steps": _bounded_int(1, 20),
}

SETTINGS_KEYS: tuple[str, ...] = tuple(SETTINGS_COERCERS.keys())


def load_user_settings(path: Path | None = None) -> dict[str, Any]:
    """Load persisted settings JSON; return {} if missing or invalid."""
    cfg_path = path or default_config_path()
    with _SETTINGS_LOCK:
        if not cfg_path.exists():
            return {}
        try:
            raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
    if not isinstance(raw, dict):
        return {}
    result: dict[str, Any] = {}
    for key, val in raw.items():
        coercer = SETTINGS_COERCERS.get(key)
        if coercer is None:
            continue
        try:
            result[key] = coercer(val)
        except (TypeError, ValueError, json.JSONDecodeError):
            continue
    return result


def save_user_settings(data: dict[str, Any], path: Path | None = None) -> Path:
    """Persist validated settings dictionary atomically to JSON."""
    cfg_path = path or default_config_path()
    sanitized: dict[str, Any] = {}
    for key, val in data.items():
        if key in SETTINGS_COERCERS:
            sanitized[key] = SETTINGS_COERCERS[key](val)
    payload = json.dumps(sanitized, indent=2) + "\n"
    with _SETTINGS_LOCK:
        cfg_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = cfg_path.with_name(f".{cfg_path.name}.{uuid.uuid4().hex[:8]}.tmp")
        try:
            tmp_path.write_text(payload, encoding="utf-8")
            os.replace(tmp_path, cfg_path)
        finally:
            tmp_path.unlink(missing_ok=True)
    return cfg_path


def update_user_settings(
    updates: dict[str, Any], path: Path | None = None
) -> tuple[Path, dict[str, Any]]:
    """Validate and atomically merge multiple setting updates in one write."""
    coerced_updates: dict[str, Any] = {}
    for key, raw_value in updates.items():
        if key not in SETTINGS_COERCERS:
            valid = ", ".join(SETTINGS_KEYS)
            raise KeyError(f"Unknown setting {key!r}. Valid keys: {valid}")
        coerced_updates[key] = SETTINGS_COERCERS[key](raw_value)
    with _SETTINGS_LOCK:
        current = load_user_settings(path)
        merged = dict(current)
        merged.update(coerced_updates)
        if (
            "chunk_size_chars" in merged
            and "chunk_overlap_chars" in merged
            and int(merged["chunk_overlap_chars"]) >= int(merged["chunk_size_chars"])
        ):
            raise ValueError("chunk_overlap_chars must be smaller than chunk_size_chars.")
        saved_path = save_user_settings(merged, path)
    return saved_path, coerced_updates


def set_user_setting(
    key: str, raw_value: Any, path: Path | None = None
) -> tuple[Path, Any]:
    """Validate, coerce, and persist a single setting key atomically."""
    saved_path, coerced = update_user_settings({key: raw_value}, path=path)
    return saved_path, coerced[key]


def reset_user_settings(path: Path | None = None) -> Path:
    """Remove persisted settings file if present."""
    cfg_path = path or default_config_path()
    with _SETTINGS_LOCK:
        if cfg_path.exists():
            cfg_path.unlink()
    return cfg_path
