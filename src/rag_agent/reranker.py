"""Pure ONNX Runtime + Hugging Face Tokenizers cross-encoder reranker (zero PyTorch)."""

from __future__ import annotations

import json
import math
import platform
import struct
import threading
from pathlib import Path
from typing import Any

import numpy as np
from huggingface_hub import HfApi, hf_hub_download

from rag_agent.config import RagConfig


def _select_ettin_onnx_file() -> str:
    """Select architecture-appropriate quantized ONNX file for official Ettin rerankers."""
    mach = platform.machine().strip().lower()
    if mach in {"arm64", "aarch64"}:
        return "onnx/model_qint8_arm64.onnx"
    return "onnx/model_quint8_avx2.onnx"


ONNX_PRESETS: dict[str, tuple[str, str]] = {
    "BAAI/bge-reranker-v2-m3": (
        "onnx-community/bge-reranker-v2-m3-ONNX",
        "onnx/model_int8.onnx",
    ),
    "onnx-community/bge-reranker-v2-m3-ONNX": (
        "onnx-community/bge-reranker-v2-m3-ONNX",
        "onnx/model_int8.onnx",
    ),
    "cross-encoder/ettin-reranker-32m-v1": (
        "cross-encoder/ettin-reranker-32m-v1",
        _select_ettin_onnx_file(),
    ),
    "cross-encoder/ettin-reranker-17m-v1": (
        "bpmatt/ettin-reranker-17m-onnx",
        "onnx/model.onnx",
    ),
    "bpmatt/ettin-reranker-17m-onnx": (
        "bpmatt/ettin-reranker-17m-onnx",
        "onnx/model.onnx",
    ),
    "jinaai/jina-reranker-v1-turbo-en": (
        "jinaai/jina-reranker-v1-turbo-en",
        "onnx/model_int8.onnx",
    ),
    "mixedbread-ai/mxbai-rerank-xsmall-v1": (
        "mixedbread-ai/mxbai-rerank-xsmall-v1",
        "onnx/model_quantized.onnx",
    ),
    "cross-encoder/ms-marco-MiniLM-L-6-v2": (
        "cross-encoder/ms-marco-MiniLM-L-6-v2",
        "onnx/model_quint8_avx2.onnx",
    ),
    "Xenova/bge-reranker-base": (
        "Xenova/bge-reranker-base",
        "onnx/model_int8.onnx",
    ),
}

_PREFERRED_ONNX_FILES = (
    "onnx/model_int8.onnx",
    "onnx/model_quantized.onnx",
    "onnx/model_quint8_avx2.onnx",
    "onnx/model_mx3_q8.onnx",
    "onnx/model.onnx",
    "model_int8.onnx",
    "model.onnx",
)


def _resolve_reranker_max_length(model_id: str) -> int:
    low = model_id.strip().lower()
    if "ettin" in low or "modernbert" in low:
        return 2048
    if "jina-reranker" in low:
        return 1024
    return 512


def _sigmoid(x: np.ndarray) -> np.ndarray:
    clipped = np.clip(x, -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def _gelu(x: np.ndarray) -> np.ndarray:
    """Exact Gaussian Error Linear Unit (PyTorch nn.GELU default) in pure NumPy."""
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    erf_fn = math.erf
    erf_arr = np.fromiter(
        (erf_fn(float(v)) for v in (x * inv_sqrt2).ravel()),
        dtype=np.float64,
        count=x.size,
    ).reshape(x.shape)
    return 0.5 * x * (1.0 + erf_arr)


def _load_safetensors_numpy(path: Path) -> dict[str, np.ndarray]:
    """Load tensors from a .safetensors file using pure Python + NumPy (zero PyTorch)."""
    raw = Path(path).read_bytes()
    if len(raw) < 8:
        raise ValueError(f"Invalid safetensors file: {path}")
    header_len = struct.unpack("<Q", raw[:8])[0]
    header_end = 8 + header_len
    if header_end > len(raw):
        raise ValueError(f"Corrupt safetensors header in {path}")
    header = json.loads(raw[8:header_end].decode("utf-8"))
    dtype_map = {
        "F32": np.float32,
        "F16": np.float16,
        "F64": np.float64,
    }
    tensors: dict[str, np.ndarray] = {}
    for name, meta in header.items():
        if name == "__metadata__" or not isinstance(meta, dict):
            continue
        dt_name = str(meta.get("dtype") or "")
        shape = tuple(int(d) for d in (meta.get("shape") or ()))
        offsets = meta.get("data_offsets") or [0, 0]
        start, end = header_end + int(offsets[0]), header_end + int(offsets[1])
        buf = raw[start:end]
        if dt_name == "BF16":
            u16 = np.frombuffer(buf, dtype=np.uint16)
            arr = (u16.astype(np.uint32) << 16).view(np.float32)
        elif dt_name in dtype_map:
            arr = np.frombuffer(buf, dtype=dtype_map[dt_name])
        else:
            raise ValueError(f"Unsupported safetensors dtype '{dt_name}' in {path}")
        tensors[name] = np.array(arr.reshape(shape), dtype=np.float64, copy=True)
    return tensors


def _hf_download_offline_safe(repo_id: str, filename: str) -> str:
    """Download from HF Hub, falling back seamlessly to local cache when offline."""
    try:
        return hf_hub_download(repo_id=repo_id, filename=filename)
    except Exception:
        return hf_hub_download(repo_id=repo_id, filename=filename, local_files_only=True)


def _list_local_snapshot_files(cached_file_path: Path, filename: str) -> list[str]:
    """Derive relative repo file paths from a cached HF snapshot directory when offline."""
    rel_parts = len([p for p in filename.replace("\\", "/").split("/") if p])
    snap_root = cached_file_path
    for _ in range(rel_parts):
        snap_root = snap_root.parent
    if not snap_root.is_dir():
        return []
    out: list[str] = []
    for p in snap_root.rglob("*"):
        if p.is_file():
            try:
                out.append(p.relative_to(snap_root).as_posix())
            except ValueError:
                pass
    return out


def _load_st_cross_encoder_head(
    repo_id: str,
    repo_files: list[str],
) -> list[dict[str, Any]] | None:
    """Load SentenceTransformers modular CrossEncoder head (Pooling/Dense/LayerNorm)."""
    if "modules.json" not in repo_files:
        return None
    modules_path = Path(_hf_download_offline_safe(repo_id, "modules.json"))
    modules = json.loads(modules_path.read_text(encoding="utf-8"))
    if not isinstance(modules, list):
        return None

    head_layers: list[dict[str, Any]] = []
    has_final_dense = False
    for mod in sorted(modules, key=lambda m: int(m.get("idx", 0))):
        if int(mod.get("idx", 0)) == 0:
            continue
        mod_type = str(mod.get("type") or "").lower()
        mod_path = str(mod.get("path") or "").strip("/")

        def _rel(fname: str) -> str:
            return f"{mod_path}/{fname}" if mod_path else fname

        if "pooling" in mod_type:
            cfg_name = _rel("config.json")
            mode = "cls"
            if cfg_name in repo_files:
                cfg_p = Path(_hf_download_offline_safe(repo_id, cfg_name))
                cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
                mode = str(cfg.get("pooling_mode") or "cls").strip().lower()
            head_layers.append({"kind": "pooling", "mode": mode})
        elif "dense" in mod_type:
            cfg_name = _rel("config.json")
            wt_name = _rel("model.safetensors")
            if wt_name not in repo_files:
                return None
            act = "identity"
            if cfg_name in repo_files:
                cfg_p = Path(_hf_download_offline_safe(repo_id, cfg_name))
                cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
                act_raw = str(cfg.get("activation_function") or "").lower()
                if "gelu" in act_raw:
                    act = "gelu"
                elif "tanh" in act_raw:
                    act = "tanh"
                elif "relu" in act_raw:
                    act = "relu"
            wt_p = Path(_hf_download_offline_safe(repo_id, wt_name))
            tensors = _load_safetensors_numpy(wt_p)
            weight = tensors.get("linear.weight")
            if weight is None or weight.ndim != 2:
                return None
            bias = tensors.get("linear.bias")
            head_layers.append(
                {
                    "kind": "dense",
                    "weight": weight,
                    "bias": bias,
                    "activation": act,
                }
            )
            has_final_dense = int(weight.shape[0]) in {1, 2}
        elif "layernorm" in mod_type:
            wt_name = _rel("model.safetensors")
            if wt_name not in repo_files:
                return None
            wt_p = Path(_hf_download_offline_safe(repo_id, wt_name))
            tensors = _load_safetensors_numpy(wt_p)
            head_layers.append(
                {
                    "kind": "layernorm",
                    "weight": tensors.get("norm.weight"),
                    "bias": tensors.get("norm.bias"),
                    "eps": 1e-5,
                }
            )
    return head_layers if (head_layers and has_final_dense) else None


def _apply_st_head(
    hidden_states: np.ndarray,
    attention_mask: np.ndarray | None,
    head_layers: list[dict[str, Any]],
) -> np.ndarray:
    """Apply SentenceTransformers Pooling -> Dense/LayerNorm layers in NumPy."""
    x = np.asarray(hidden_states, dtype=np.float64)
    for layer in head_layers:
        kind = layer["kind"]
        if kind == "pooling":
            if x.ndim == 3:
                if layer.get("mode") == "mean" and attention_mask is not None:
                    mask = np.asarray(attention_mask, dtype=np.float64)[..., None]
                    denom = np.clip(mask.sum(axis=1), 1e-9, None)
                    x = (x * mask).sum(axis=1) / denom
                else:
                    x = x[:, 0, :]
        elif kind == "dense":
            x = x @ layer["weight"].T
            if layer.get("bias") is not None:
                x = x + layer["bias"]
            act = layer.get("activation", "identity")
            if act == "gelu":
                x = _gelu(x)
            elif act == "tanh":
                x = np.tanh(x)
            elif act == "relu":
                x = np.maximum(x, 0.0)
        elif kind == "layernorm":
            mean = x.mean(axis=-1, keepdims=True)
            var = x.var(axis=-1, keepdims=True)
            x = (x - mean) / np.sqrt(var + float(layer.get("eps", 1e-5)))
            if layer.get("weight") is not None:
                x = x * layer["weight"]
            if layer.get("bias") is not None:
                x = x + layer["bias"]
    return x


def resolve_onnx_model(model_id: str) -> tuple[str, str]:
    """Resolve a Hugging Face model ID to (onnx_repo_id, onnx_filename)."""
    cleaned = model_id.strip()
    if cleaned in ONNX_PRESETS:
        return ONNX_PRESETS[cleaned]

    try:
        repo_files = HfApi().list_repo_files(cleaned)
    except Exception:
        return cleaned, "onnx/model_int8.onnx"

    for candidate in _PREFERRED_ONNX_FILES:
        if candidate in repo_files:
            return cleaned, candidate

    onnx_files = [f for f in repo_files if f.endswith(".onnx")]
    if onnx_files:
        return cleaned, onnx_files[0]
    return cleaned, "onnx/model_int8.onnx"


def resolved_repo_id(model_id: str) -> str:
    """Return the Hugging Face repo ID used for ONNX caching checks."""
    cleaned = model_id.strip()
    if cleaned in ONNX_PRESETS:
        return ONNX_PRESETS[cleaned][0]
    return cleaned


class HfReranker:
    """Lazy-loading ONNX Runtime cross-encoder reranker."""

    def __init__(self, config: RagConfig) -> None:
        self.config = config
        self._lock = threading.Lock()
        self._session: Any | None = None
        self._tokenizer: Any | None = None
        self._input_names: set[str] = set()
        self._repo_id: str | None = None
        self._onnx_file: str | None = None
        self._st_head: list[dict[str, Any]] | None = None

    def _ensure_session(self) -> tuple[Any, Any]:
        if self._session is not None and self._tokenizer is not None:
            return self._session, self._tokenizer

        with self._lock:
            if self._session is not None and self._tokenizer is not None:
                return self._session, self._tokenizer

            import onnxruntime as ort
            from tokenizers import Tokenizer

            repo_id, onnx_file = resolve_onnx_model(self.config.reranker_model)
            self._repo_id = repo_id
            self._onnx_file = onnx_file

            tok_path = _hf_download_offline_safe(repo_id, "tokenizer.json")
            model_path = _hf_download_offline_safe(repo_id, onnx_file)

            repo_files: list[str] = []
            try:
                repo_files = HfApi().list_repo_files(repo_id)
                data_candidate = f"{onnx_file}_data"
                if data_candidate in repo_files:
                    _hf_download_offline_safe(repo_id, data_candidate)
            except Exception:
                repo_files = _list_local_snapshot_files(Path(model_path), onnx_file)
                data_candidate = f"{onnx_file}_data"
                if data_candidate in repo_files:
                    try:
                        _hf_download_offline_safe(repo_id, data_candidate)
                    except Exception:
                        pass

            tokenizer = Tokenizer.from_file(str(Path(tok_path)))
            max_len = _resolve_reranker_max_length(self.config.reranker_model)
            tokenizer.enable_truncation(max_length=max_len)
            pad_id = 0
            pad_tok = "<pad>"
            for cand in ("<pad>", "[PAD]"):
                tid = tokenizer.token_to_id(cand)
                if tid is not None:
                    pad_id = int(tid)
                    pad_tok = cand
                    break
            tokenizer.enable_padding(pad_id=pad_id, pad_token=pad_tok)

            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

            available = ort.get_available_providers()
            if (
                self.config.reranker_device.strip().lower() == "cuda"
                and "CUDAExecutionProvider" in available
            ):
                providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            else:
                providers = ["CPUExecutionProvider"]

            session = ort.InferenceSession(
                str(Path(model_path)),
                sess_options=opts,
                providers=providers,
            )
            st_head: list[dict[str, Any]] | None = None
            try:
                out_meta = session.get_outputs()
                if out_meta and len(out_meta[0].shape) == 3 and repo_files:
                    st_head = _load_st_cross_encoder_head(repo_id, repo_files)
            except Exception:
                st_head = None

            self._input_names = {inp.name for inp in session.get_inputs()}
            self._st_head = st_head
            self._tokenizer = tokenizer
            self._session = session
            return session, tokenizer

    def _score_pairs(self, pairs: list[tuple[str, str]], batch_size: int = 16) -> np.ndarray:
        session, tokenizer = self._ensure_session()
        raw_logits: list[float] = []

        for start in range(0, len(pairs), batch_size):
            batch = pairs[start : start + batch_size]
            encodings = tokenizer.encode_batch(batch)
            feed: dict[str, np.ndarray] = {}
            if "input_ids" in self._input_names:
                feed["input_ids"] = np.asarray(
                    [enc.ids for enc in encodings], dtype=np.int64
                )
            if "attention_mask" in self._input_names:
                feed["attention_mask"] = np.asarray(
                    [enc.attention_mask for enc in encodings], dtype=np.int64
                )
            if "token_type_ids" in self._input_names:
                feed["token_type_ids"] = np.asarray(
                    [enc.type_ids for enc in encodings], dtype=np.int64
                )

            outputs = session.run(None, feed)
            logits = np.asarray(outputs[0], dtype=np.float64)
            if logits.ndim == 3 and self._st_head:
                logits = _apply_st_head(logits, feed.get("attention_mask"), self._st_head)
            if logits.ndim > 2 or logits.shape[0] != len(batch):
                raise RuntimeError(
                    f"ONNX reranker '{self.config.reranker_model}' returned tensor shape "
                    f"{tuple(logits.shape)} instead of sequence-classification logits (batch, 1)."
                )
            if logits.ndim == 2:
                logits = logits[:, 1] - logits[:, 0] if logits.shape[1] == 2 else logits[:, 0]
            else:
                logits = logits.reshape(-1)
            raw_logits.extend(logits.tolist())

        return np.asarray(raw_logits, dtype=np.float64)

    def rerank(
        self,
        query: str,
        candidates: list[dict[str, Any]],
        top_k: int | None = None,
    ) -> list[dict[str, Any]]:
        """Score (query, contextual_text) pairs via ONNX Runtime and return top_k."""
        if not candidates:
            return []

        limit = top_k if top_k is not None else self.config.final_top_k
        pairs = [
            (query, str(c.get("contextual_text") or c.get("text") or ""))
            for c in candidates
        ]
        raw_scores = self._score_pairs(pairs)
        probs = np.clip(_sigmoid(raw_scores), 0.0, 1.0)

        scored: list[dict[str, Any]] = []
        for cand, raw, prob in zip(candidates, raw_scores, probs):
            item = dict(cand)
            item["raw_rerank_score"] = float(raw)
            item["rerank_score"] = float(prob)
            scored.append(item)

        scored.sort(key=lambda x: x["rerank_score"], reverse=True)
        return scored[:limit]
