"""Persistent user settings stored in %APPDATA%\\Nullis\\config.json (or XDG)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Callable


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
    if norm not in {"ollama", "openai_compatible"}:
        raise ValueError("provider must be 'ollama' or 'openai_compatible'")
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
    "llm_model": _coerce_str,
    "embed_provider": _coerce_embed_provider,
    "embed_model": _coerce_str,
    "embed_device": _coerce_str,
    "reranker_model": _coerce_str,
    "reranker_device": _coerce_str,
    "num_ctx": int,
    "temperature": float,
    "think": _coerce_bool,
    "rag_mode": _coerce_rag_mode,
    "enable_ocr": _coerce_bool,
    "ocr_engine": _coerce_ocr_engine,
    "ocr_model": _coerce_str,
    "enable_vision_parsing": _coerce_bool,
    "enable_contextual_summaries": _coerce_bool,
    "enable_python_tool": _coerce_bool,
    "enable_web_search": _coerce_bool,
    "github_repo": _coerce_str,
    "active_template": _coerce_str,
    "license_key": _coerce_str,
    "active_workspace": _coerce_str,
    "watched_folders": _coerce_watched_folders,
    "chunk_size_chars": int,
    "chunk_overlap_chars": int,
    "final_top_k": int,
    "min_rerank_score": float,
    "max_agent_steps": int,
}

SETTINGS_KEYS: tuple[str, ...] = tuple(SETTINGS_COERCERS.keys())


def load_user_settings(path: Path | None = None) -> dict[str, Any]:
    """Load persisted settings JSON; return {} if missing or invalid."""
    cfg_path = path or default_config_path()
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
    """Persist validated settings dictionary to JSON."""
    cfg_path = path or default_config_path()
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    sanitized: dict[str, Any] = {}
    for key, val in data.items():
        if key in SETTINGS_COERCERS:
            sanitized[key] = SETTINGS_COERCERS[key](val)
    cfg_path.write_text(json.dumps(sanitized, indent=2) + "\n", encoding="utf-8")
    return cfg_path


def set_user_setting(
    key: str, raw_value: Any, path: Path | None = None
) -> tuple[Path, Any]:
    """Validate, coerce, and persist a single setting key."""
    if key not in SETTINGS_COERCERS:
        valid = ", ".join(SETTINGS_KEYS)
        raise KeyError(f"Unknown setting {key!r}. Valid keys: {valid}")
    coerced = SETTINGS_COERCERS[key](raw_value)
    current = load_user_settings(path)
    current[key] = coerced
    saved_path = save_user_settings(current, path)
    return saved_path, coerced


def reset_user_settings(path: Path | None = None) -> Path:
    """Remove persisted settings file if present."""
    cfg_path = path or default_config_path()
    if cfg_path.exists():
        cfg_path.unlink()
    return cfg_path
