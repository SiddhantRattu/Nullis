"""Configuration for the local Hybrid RAG agent."""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rag_agent.settings import SETTINGS_COERCERS, default_config_path, load_user_settings


def is_packaged_app() -> bool:
    """Return True when running from a packaged/frozen desktop build on Windows, Linux, or macOS."""
    if os.getenv("NULLIS_PACKAGED", "").strip().lower() in {"1", "true", "yes"}:
        return True
    if bool(getattr(sys, "frozen", False)):
        return True
    if os.name == "nt":
        exe_low = str(sys.executable or "").lower()
        return "windowsapps" in exe_low
    return False


def is_packaged_windows_app() -> bool:
    """Backwards-compatible alias for is_packaged_app()."""
    return is_packaged_app()


def default_data_root() -> Path:
    """Return writable data root (OS app-data dir when packaged, `.` otherwise)."""
    if is_packaged_app():
        if os.name == "nt":
            base = os.getenv("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
            return Path(base) / "Nullis"
        if sys.platform == "darwin":
            return Path.home() / "Library" / "Application Support" / "Nullis"
        xdg_data = os.getenv("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
        return Path(xdg_data) / "nullis"
    return Path(".")


def _default_index_dir() -> Path:
    env_val = os.getenv("RAG_INDEX_DIR")
    if env_val:
        return Path(env_val)
    return default_data_root() / "index"


def _default_logs_dir() -> Path:
    env_val = os.getenv("RAG_LOGS_DIR")
    if env_val:
        return Path(env_val)
    return default_data_root() / "logs"


def _env_bool(name: str, default: bool) -> bool:
    val = os.getenv(name)
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


_ENV_MAP: dict[str, str] = {
    "provider": "RAG_PROVIDER",
    "ollama_host": "RAG_OLLAMA_HOST",
    "openai_base_url": "RAG_OPENAI_BASE_URL",
    "openai_api_key": "RAG_OPENAI_API_KEY",
    "magnitude_base_url": "RAG_MAGNITUDE_BASE_URL",
    "magnitude_api_key": "RAG_MAGNITUDE_API_KEY",
    "hf_token": "RAG_HF_TOKEN",
    "hf_models_dir": "RAG_HF_MODELS_DIR",
    "hf_n_gpu_layers": "RAG_HF_N_GPU_LAYERS",
    "llm_model": "RAG_LLM_MODEL",
    "embed_provider": "RAG_EMBED_PROVIDER",
    "embed_model": "RAG_EMBED_MODEL",
    "embed_device": "RAG_EMBED_DEVICE",
    "reranker_model": "RAG_RERANKER_MODEL",
    "reranker_device": "RAG_RERANKER_DEVICE",
    "num_ctx": "RAG_NUM_CTX",
    "temperature": "RAG_TEMPERATURE",
    "think": "RAG_THINK",
    "rag_mode": "RAG_RAG_MODE",
    "enable_ocr": "RAG_ENABLE_OCR",
    "ocr_engine": "RAG_OCR_ENGINE",
    "ocr_model": "RAG_OCR_MODEL",
    "enable_vision_parsing": "RAG_ENABLE_VISION_PARSING",
    "enable_contextual_summaries": "RAG_ENABLE_CONTEXTUAL_SUMMARIES",
    "enable_late_chunking": "RAG_ENABLE_LATE_CHUNKING",
    "enable_python_tool": "RAG_ENABLE_PYTHON_TOOL",
    "enable_web_search": "RAG_ENABLE_WEB_SEARCH",
    "enable_nullis_geo": "RAG_ENABLE_NULLIS_GEO",
    "geo_engine_mode": "RAG_GEO_ENGINE_MODE",
    "geo_reference_db_path": "RAG_GEO_REFERENCE_DB_PATH",
    "apex_sidecar_url": "RAG_APEX_SIDECAR_URL",
    "geo_enable_apex_background": "RAG_GEO_APEX_BACKGROUND",
    "github_repo": "RAG_GITHUB_REPO",
    "active_template": "RAG_ACTIVE_TEMPLATE",
    "license_key": "RAG_LICENSE_KEY",
    "ui_mode": "RAG_UI_MODE",
    "active_workspace": "RAG_ACTIVE_WORKSPACE",
    "watched_folders": "RAG_WATCHED_FOLDERS",
    "chunk_size_chars": "RAG_CHUNK_SIZE_CHARS",
    "chunk_overlap_chars": "RAG_CHUNK_OVERLAP_CHARS",
    "dense_top_k": "RAG_DENSE_TOP_K",
    "bm25_top_k": "RAG_BM25_TOP_K",
    "rerank_candidates": "RAG_RERANK_CANDIDATES",
    "final_top_k": "RAG_FINAL_TOP_K",
    "min_rerank_score": "RAG_MIN_RERANK_SCORE",
    "max_agent_steps": "RAG_MAX_AGENT_STEPS",
    "index_dir": "RAG_INDEX_DIR",
    "logs_dir": "RAG_LOGS_DIR",
}


@dataclass
class RagConfig:
    """Central runtime configuration with persisted JSON + env var + CLI overrides."""

    provider: str = field(
        default_factory=lambda: os.getenv("RAG_PROVIDER", "ollama")
    )
    ollama_host: str = field(
        default_factory=lambda: os.getenv("RAG_OLLAMA_HOST", "http://127.0.0.1:11434")
    )
    openai_base_url: str = field(
        default_factory=lambda: os.getenv("RAG_OPENAI_BASE_URL", "http://127.0.0.1:1234/v1")
    )
    openai_api_key: str = field(
        default_factory=lambda: os.getenv("RAG_OPENAI_API_KEY", "")
    )
    magnitude_base_url: str = field(
        default_factory=lambda: os.getenv("RAG_MAGNITUDE_BASE_URL", "http://127.0.0.1:10100/inference/v1")
    )
    magnitude_api_key: str = field(
        default_factory=lambda: os.getenv("RAG_MAGNITUDE_API_KEY", "")
    )
    hf_token: str = field(
        default_factory=lambda: os.getenv("RAG_HF_TOKEN") or os.getenv("HF_TOKEN") or ""
    )
    hf_models_dir: str = field(
        default_factory=lambda: os.getenv("RAG_HF_MODELS_DIR", "")
    )
    hf_n_gpu_layers: int = field(
        default_factory=lambda: int(os.getenv("RAG_HF_N_GPU_LAYERS", "-1"))
    )
    llm_model: str = field(
        default_factory=lambda: os.getenv("RAG_LLM_MODEL", "qwen3.5:4b")
    )
    embed_provider: str = field(
        default_factory=lambda: os.getenv("RAG_EMBED_PROVIDER", "ollama")
    )
    embed_model: str = field(
        default_factory=lambda: os.getenv("RAG_EMBED_MODEL", "nomic-embed-text:latest")
    )
    embed_device: str = field(
        default_factory=lambda: os.getenv("RAG_EMBED_DEVICE", "cpu")
    )
    reranker_model: str = field(
        default_factory=lambda: os.getenv("RAG_RERANKER_MODEL", "cross-encoder/ettin-reranker-32m-v1")
    )
    reranker_device: str = field(
        default_factory=lambda: os.getenv("RAG_RERANKER_DEVICE", "cpu")
    )
    num_ctx: int = field(
        default_factory=lambda: int(os.getenv("RAG_NUM_CTX", "8192"))
    )
    temperature: float = field(
        default_factory=lambda: float(os.getenv("RAG_TEMPERATURE", "0.15"))
    )
    think: bool = field(
        default_factory=lambda: _env_bool("RAG_THINK", True)
    )
    rag_mode: str = field(
        default_factory=lambda: os.getenv("RAG_RAG_MODE", "auto")
    )
    enable_ocr: bool = field(
        default_factory=lambda: _env_bool("RAG_ENABLE_OCR", False)
    )
    ocr_engine: str = field(
        default_factory=lambda: os.getenv("RAG_OCR_ENGINE", "rapidocr")
    )
    ocr_model: str = field(
        default_factory=lambda: os.getenv("RAG_OCR_MODEL", "ibm/granite-docling:258m")
    )
    enable_vision_parsing: bool = field(
        default_factory=lambda: _env_bool("RAG_ENABLE_VISION_PARSING", False)
    )
    enable_contextual_summaries: bool = field(
        default_factory=lambda: _env_bool("RAG_ENABLE_CONTEXTUAL_SUMMARIES", False)
    )
    enable_late_chunking: bool = field(
        default_factory=lambda: _env_bool("RAG_ENABLE_LATE_CHUNKING", False)
    )
    enable_python_tool: bool = field(
        default_factory=lambda: _env_bool("RAG_ENABLE_PYTHON_TOOL", True)
    )
    enable_web_search: bool = field(
        default_factory=lambda: _env_bool("RAG_ENABLE_WEB_SEARCH", False)
    )
    enable_nullis_geo: bool = field(
        default_factory=lambda: _env_bool("RAG_ENABLE_NULLIS_GEO", False)
    )
    geo_engine_mode: str = field(
        default_factory=lambda: os.getenv("RAG_GEO_ENGINE_MODE", "auto")
    )
    geo_reference_db_path: str = field(
        default_factory=lambda: os.getenv("RAG_GEO_REFERENCE_DB_PATH", "")
    )
    apex_sidecar_url: str = field(
        default_factory=lambda: os.getenv("RAG_APEX_SIDECAR_URL", "http://127.0.0.1:8088/v1")
    )
    geo_enable_apex_background: bool = field(
        default_factory=lambda: _env_bool("RAG_GEO_APEX_BACKGROUND", True)
    )
    github_repo: str = field(
        default_factory=lambda: os.getenv("RAG_GITHUB_REPO", "")
    )
    active_template: str = field(
        default_factory=lambda: os.getenv("RAG_ACTIVE_TEMPLATE", "general")
    )
    license_key: str = field(
        default_factory=lambda: os.getenv("RAG_LICENSE_KEY", "")
    )
    ui_mode: str = field(
        default_factory=lambda: os.getenv("RAG_UI_MODE", "general")
    )
    active_workspace: str = field(
        default_factory=lambda: os.getenv("RAG_ACTIVE_WORKSPACE", "default")
    )
    watched_folders: dict[str, list[str]] = field(default_factory=dict)
    chunk_size_chars: int = field(
        default_factory=lambda: int(os.getenv("RAG_CHUNK_SIZE_CHARS", "1600"))
    )
    chunk_overlap_chars: int = field(
        default_factory=lambda: int(os.getenv("RAG_CHUNK_OVERLAP_CHARS", "240"))
    )
    dense_top_k: int = field(
        default_factory=lambda: int(os.getenv("RAG_DENSE_TOP_K", "25"))
    )
    bm25_top_k: int = field(
        default_factory=lambda: int(os.getenv("RAG_BM25_TOP_K", "25"))
    )
    rerank_candidates: int = field(
        default_factory=lambda: int(os.getenv("RAG_RERANK_CANDIDATES", "25"))
    )
    final_top_k: int = field(
        default_factory=lambda: int(os.getenv("RAG_FINAL_TOP_K", "5"))
    )
    min_rerank_score: float = field(
        default_factory=lambda: float(os.getenv("RAG_MIN_RERANK_SCORE", "0.25"))
    )
    max_agent_steps: int = field(
        default_factory=lambda: int(os.getenv("RAG_MAX_AGENT_STEPS", "4"))
    )
    index_dir: Path = field(default_factory=_default_index_dir)
    logs_dir: Path = field(default_factory=_default_logs_dir)
    config_file: Path = field(default_factory=default_config_path)

    @classmethod
    def load(cls, config_path: Path | None = None, **overrides: Any) -> RagConfig:
        """Load config with precedence: overrides > RAG_* env vars > config.json > defaults."""
        cfg_path = config_path or default_config_path()
        user_data = load_user_settings(cfg_path)

        kwargs: dict[str, Any] = {"config_file": cfg_path}
        # Layer 1: persisted user settings
        for key, val in user_data.items():
            kwargs[key] = val

        # Layer 2: explicit RAG_* environment variables
        for field_name, env_name in _ENV_MAP.items():
            raw_env = os.getenv(env_name)
            if raw_env is None:
                continue
            if field_name in {"index_dir", "logs_dir"}:
                kwargs[field_name] = Path(raw_env)
            elif field_name in SETTINGS_COERCERS:
                kwargs[field_name] = SETTINGS_COERCERS[field_name](raw_env)
            elif field_name in {"dense_top_k", "bm25_top_k", "rerank_candidates"}:
                kwargs[field_name] = int(raw_env)

        # Layer 3: non-None CLI / runtime overrides
        for key, val in overrides.items():
            if val is not None:
                kwargs[key] = val

        # Parse watched_folders if somehow passed as JSON string
        if isinstance(kwargs.get("watched_folders"), str):
            kwargs["watched_folders"] = json.loads(kwargs["watched_folders"])

        if "active_workspace" in kwargs:
            from rag_agent.workspaces import normalize_workspace_name

            try:
                kwargs["active_workspace"] = normalize_workspace_name(str(kwargs["active_workspace"]))
            except ValueError:
                kwargs["active_workspace"] = "default"

        # In packaged MSIX builds, anchor any relative index/logs paths to writable default_data_root()
        # so persisted relative paths from dev installs never target read-only WindowsApps.
        if is_packaged_windows_app():
            data_root = default_data_root()
            for dir_key in ("index_dir", "logs_dir"):
                if dir_key in kwargs and kwargs[dir_key] is not None:
                    p = Path(kwargs[dir_key])
                    if not p.is_absolute():
                        kwargs[dir_key] = data_root / p

        return cls(**kwargs)

    def ensure_dirs(self) -> None:
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)


def resolve_hf_models_dir(cfg: RagConfig) -> Path:
    """Return the writable directory for downloaded Hugging Face GGUF models."""
    raw = str(getattr(cfg, "hf_models_dir", "") or "").strip()
    if raw:
        return Path(raw)
    return default_data_root() / "models"


# Optimal zero-config local settings automatically applied in General Mode.
# Intentionally excludes AI model / provider selection so end users only choose
# their AI model while retrieval, OCR, embeddings, reasoning, and privacy work
# out of the box.
GENERAL_MODE_DEFAULTS: dict[str, Any] = {
    "embed_provider": "onnx",
    "embed_device": "cpu",
    "embed_model": "nomic-ai/nomic-embed-text-v1.5",
    "reranker_model": "cross-encoder/ettin-reranker-32m-v1",
    "reranker_device": "cpu",
    "rag_mode": "auto",
    "temperature": 0.15,
    "chunk_size_chars": 1200,
    "chunk_overlap_chars": 200,
    "num_ctx": 8192,
    "think": True,
    "enable_ocr": True,
    "ocr_engine": "rapidocr",
    "enable_vision_parsing": False,
    "enable_late_chunking": False,
    "enable_contextual_summaries": False,
    "enable_python_tool": True,
    "enable_web_search": False,
    "active_template": "general",
}


def build_general_mode_defaults(recommended_num_ctx: int | None = None) -> dict[str, Any]:
    """Return pre-configured General Mode settings (excluding AI model/provider)."""
    defaults = dict(GENERAL_MODE_DEFAULTS)
    if recommended_num_ctx is not None:
        try:
            ctx = int(recommended_num_ctx)
            defaults["num_ctx"] = max(4096, min(ctx, 16384))
        except (TypeError, ValueError):
            pass
    return defaults


def resolve_hf_runtime_dir() -> Path:
    """Return the writable directory for the managed llama-server runtime binary."""
    return default_data_root() / "runtime" / "llama-server"


def bundled_hf_runtime_dir() -> Path | None:
    """Return the read-only bundled llama-server directory inside packaged/frozen builds."""
    if not (is_packaged_windows_app() or bool(getattr(sys, "frozen", False))):
        return None
    candidates: list[Path] = [Path(sys.executable).resolve().parent / "runtime" / "llama-server"]
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.append(Path(str(meipass)) / "runtime" / "llama-server")
    for cand in candidates:
        if cand.is_dir():
            return cand
    return None


def resolve_bundled_eval_dir() -> Path:
    """Locate the bundled or local `eval/` directory (frozen `_MEIPASS`, `_internal`, or repo)."""
    candidates: list[Path] = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.append(Path(str(meipass)) / "eval")
    exe_dir = Path(sys.executable).resolve().parent if sys.executable else None
    if exe_dir is not None:
        candidates.append(exe_dir / "_internal" / "eval")
        candidates.append(exe_dir / "eval")
    candidates.append(Path("eval"))
    candidates.append(Path(__file__).resolve().parents[2] / "eval")
    for cand in candidates:
        if cand.is_dir():
            return cand
    return Path("eval")
