"""Embedding providers: Ollama API client and pure-ONNX Runtime CPU/GPU embedder."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import ollama
from huggingface_hub import HfApi, hf_hub_download

from rag_agent.config import RagConfig

DEFAULT_ONNX_EMBED_MODEL = "nomic-ai/nomic-embed-text-v1.5"

ONNX_EMBED_PRESETS: dict[str, dict[str, Any]] = {
    "nomic-ai/nomic-embed-text-v1.5": {
        "repo": "nomic-ai/nomic-embed-text-v1.5",
        "onnx_file": "onnx/model_int8.onnx",
        "pooling": "mean",
        "doc_prefix": "search_document: ",
        "query_prefix": "search_query: ",
        "max_length": 512,
        "dim": 768,
    },
    "onnx-community/embeddinggemma-300m-ONNX": {
        "repo": "onnx-community/embeddinggemma-300m-ONNX",
        "onnx_file": "onnx/model_quantized.onnx",
        "pooling": "sentence_embedding",
        "doc_prefix": "title: none | text: ",
        "query_prefix": "task: search result | query: ",
        "max_length": 512,
        "dim": 768,
    },
    "onnx-community/Qwen3-Embedding-0.6B-ONNX": {
        "repo": "onnx-community/Qwen3-Embedding-0.6B-ONNX",
        "onnx_file": "onnx/model_int8.onnx",
        "pooling": "last_token",
        "doc_prefix": "",
        "query_prefix": "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:",
        "max_length": 512,
        "dim": 1024,
    },
    "Xenova/bge-base-en-v1.5": {
        "repo": "Xenova/bge-base-en-v1.5",
        "onnx_file": "onnx/model_int8.onnx",
        "pooling": "cls",
        "doc_prefix": "",
        "query_prefix": "Represent this sentence for searching relevant passages: ",
        "max_length": 512,
        "dim": 768,
    },
}

_PREFERRED_ONNX_EMBED_FILES = (
    "onnx/model_int8.onnx",
    "onnx/model_quantized.onnx",
    "onnx/model_quint8_avx2.onnx",
    "onnx/model.onnx",
    "model_int8.onnx",
    "model.onnx",
)


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return (vectors / norms).astype(np.float32)


def resolve_onnx_embed_spec(model_id: str) -> dict[str, Any]:
    """Resolve an embedding model ID to an ONNX repo/file/pooling specification."""
    cleaned = model_id.strip()
    if cleaned in ONNX_EMBED_PRESETS:
        return dict(ONNX_EMBED_PRESETS[cleaned])

    # Fall back to default ONNX preset when caller still has an Ollama tag like nomic-embed-text:latest
    if not cleaned or ":" in cleaned or "/" not in cleaned:
        return dict(ONNX_EMBED_PRESETS[DEFAULT_ONNX_EMBED_MODEL])

    onnx_file = "onnx/model_int8.onnx"
    try:
        repo_files = HfApi().list_repo_files(cleaned)
        for cand in _PREFERRED_ONNX_EMBED_FILES:
            if cand in repo_files:
                onnx_file = cand
                break
        else:
            onnx_files = [f for f in repo_files if f.endswith(".onnx")]
            if onnx_files:
                onnx_file = onnx_files[0]
    except Exception:
        pass

    return {
        "repo": cleaned,
        "onnx_file": onnx_file,
        "pooling": "mean",
        "doc_prefix": "",
        "query_prefix": "",
        "max_length": 512,
        "dim": 768,
    }


def pool_hidden_states(
    outputs: dict[str, np.ndarray],
    attention_mask: np.ndarray,
    pooling: str,
) -> np.ndarray:
    """Pool ONNX transformer outputs into (batch, hidden_dim) embeddings."""
    mode = pooling.strip().lower()
    if mode == "sentence_embedding" and "sentence_embedding" in outputs:
        return np.asarray(outputs["sentence_embedding"], dtype=np.float32)

    hidden: np.ndarray | None = None
    for preferred_name in ("last_hidden_state", "token_embeddings", "logits"):
        if preferred_name in outputs:
            hidden = np.asarray(outputs[preferred_name], dtype=np.float32)
            break
    if hidden is None:
        for arr in outputs.values():
            cand = np.asarray(arr, dtype=np.float32)
            if cand.ndim == 3:
                hidden = cand
                break
            if cand.ndim == 2:
                return cand
    if hidden is None or hidden.ndim != 3:
        raise ValueError(f"Unsupported ONNX embedding output shapes: {list(outputs.keys())}")

    mask = np.asarray(attention_mask, dtype=np.float32)
    if mode == "cls":
        return hidden[:, 0, :]
    if mode == "last_token":
        seq_lengths = np.maximum(np.sum(mask > 0, axis=1) - 1, 0).astype(np.int64)
        batch_indices = np.arange(hidden.shape[0], dtype=np.int64)
        return hidden[batch_indices, seq_lengths]

    # Default masked mean pooling
    mask_3d = mask[..., None]
    summed = np.sum(hidden * mask_3d, axis=1)
    counts = np.clip(np.sum(mask_3d, axis=1), 1e-9, None)
    return (summed / counts).astype(np.float32)


class OllamaEmbedder:
    """Wrapper over Ollama's embed endpoint."""

    def __init__(self, config: RagConfig) -> None:
        self.config = config
        self.client = ollama.Client(
            host=config.ollama_host,
            timeout=httpx.Timeout(connect=3.0, read=120.0, write=30.0, pool=5.0),
        )
        self._use_nomic_prefix = "nomic" in config.embed_model.lower()

    def embed_documents(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        """Embed document chunks in batches with search_document prefix for nomic."""
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)

        prefixed = [
            f"search_document: {t}" if self._use_nomic_prefix else t for t in texts
        ]
        all_vecs: list[list[float]] = []
        for start in range(0, len(prefixed), batch_size):
            batch = prefixed[start : start + batch_size]
            resp = self.client.embed(model=self.config.embed_model, input=batch)
            embeddings = resp["embeddings"] if isinstance(resp, dict) else resp.embeddings
            all_vecs.extend(embeddings)

        arr = np.asarray(all_vecs, dtype=np.float32)
        return _l2_normalize(arr)

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a search query with search_query prefix for nomic."""
        text = f"search_query: {query}" if self._use_nomic_prefix else query
        resp = self.client.embed(model=self.config.embed_model, input=text)
        embeddings = resp["embeddings"] if isinstance(resp, dict) else resp.embeddings
        if not embeddings:
            raise RuntimeError(f"Ollama returned empty embeddings for model '{self.config.embed_model}'.")
        vec = np.asarray(embeddings[0], dtype=np.float32)
        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec = vec / norm
        return vec


class OnnxEmbedder:
    """Pure ONNX Runtime + Tokenizers embedding provider (runs on CPU by default to protect VRAM)."""

    def __init__(self, config: RagConfig) -> None:
        self.config = config
        self.spec = resolve_onnx_embed_spec(config.embed_model)
        self._lock = threading.Lock()
        self._session: Any | None = None
        self._tokenizer: Any | None = None
        self._input_names: set[str] = set()
        self._output_names: list[str] = []

    def _ensure_session(self) -> tuple[Any, Any]:
        if self._session is not None and self._tokenizer is not None:
            return self._session, self._tokenizer

        with self._lock:
            if self._session is not None and self._tokenizer is not None:
                return self._session, self._tokenizer

            import onnxruntime as ort
            from tokenizers import Tokenizer

            repo_id = str(self.spec["repo"])
            onnx_file = str(self.spec["onnx_file"])
            max_len = int(self.spec.get("max_length") or 512)

            def _download_or_cached(filename: str) -> str:
                try:
                    return hf_hub_download(repo_id=repo_id, filename=filename)
                except Exception as net_exc:
                    try:
                        return hf_hub_download(
                            repo_id=repo_id,
                            filename=filename,
                            local_files_only=True,
                        )
                    except Exception:
                        raise RuntimeError(
                            f"Failed to load ONNX embedding file '{filename}' from '{repo_id}'. "
                            "Connect to the internet once to cache the embedding model or switch to Ollama embeddings in Settings."
                        ) from net_exc

            tok_path = _download_or_cached("tokenizer.json")
            model_path = _download_or_cached(onnx_file)

            data_candidate = f"{onnx_file}_data"
            try:
                repo_files = HfApi().list_repo_files(repo_id)
                if data_candidate in repo_files:
                    _download_or_cached(data_candidate)
            except Exception:
                try:
                    hf_hub_download(
                        repo_id=repo_id,
                        filename=data_candidate,
                        local_files_only=True,
                    )
                except Exception:
                    pass

            tokenizer = Tokenizer.from_file(str(Path(tok_path)))
            tokenizer.enable_truncation(max_length=max_len)
            pad_id = tokenizer.token_to_id("<pad>")
            if pad_id is None:
                pad_id = tokenizer.token_to_id("[PAD]")
            pad_tok = "<pad>" if tokenizer.token_to_id("<pad>") is not None else "[PAD]"
            tokenizer.enable_padding(pad_id=pad_id if pad_id is not None else 0, pad_token=pad_tok)

            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

            available = ort.get_available_providers()
            if (
                self.config.embed_device.strip().lower() == "cuda"
                and "CUDAExecutionProvider" in available
            ):
                providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            else:
                providers = ["CPUExecutionProvider"]

            session = ort.InferenceSession(str(Path(model_path)), opts, providers=providers)
            self._input_names = {inp.name for inp in session.get_inputs()}
            self._output_names = [out.name for out in session.get_outputs()]
            self._tokenizer = tokenizer
            self._session = session
            return session, tokenizer

    def _build_feeds_and_run(
        self, texts: list[str]
    ) -> tuple[dict[str, np.ndarray], np.ndarray, list[Any]]:
        session, tokenizer = self._ensure_session()
        encoded = tokenizer.encode_batch(texts)

        input_ids = np.array([e.ids for e in encoded], dtype=np.int64)
        attention_mask = np.array([e.attention_mask for e in encoded], dtype=np.int64)
        feeds: dict[str, np.ndarray] = {"input_ids": input_ids}
        if "attention_mask" in self._input_names:
            feeds["attention_mask"] = attention_mask
        if "token_type_ids" in self._input_names:
            feeds["token_type_ids"] = np.array([e.type_ids for e in encoded], dtype=np.int64)
        if "position_ids" in self._input_names:
            pos = np.maximum(np.cumsum(attention_mask, axis=1) - 1, 0).astype(np.int64)
            feeds["position_ids"] = pos

        raw_outputs = session.run(None, feeds)
        outputs_map = {
            self._output_names[i]: raw_outputs[i]
            for i in range(min(len(self._output_names), len(raw_outputs)))
        }
        return outputs_map, attention_mask, encoded

    def _run_model(self, texts: list[str]) -> np.ndarray:
        """Tokenize and run ONNX inference, returning L2-normalized vectors."""
        outputs_map, attention_mask, _ = self._build_feeds_and_run(texts)
        pooled = pool_hidden_states(
            outputs_map,
            attention_mask,
            str(self.spec.get("pooling") or "mean"),
        )
        return _l2_normalize(pooled)

    def embed_document_late_chunking(
        self,
        full_text: str,
        chunk_spans: list[tuple[int, int]],
    ) -> np.ndarray:
        """Encode full document once and mean-pool 3D token hidden states per chunk span."""
        if not chunk_spans:
            return np.zeros((0, 0), dtype=np.float32)

        prefix = str(self.spec.get("doc_prefix") or "")
        prefixed_full = f"{prefix}{full_text}" if prefix else full_text
        outputs_map, attention_mask, encoded = self._build_feeds_and_run([prefixed_full])

        hidden: np.ndarray | None = None
        for preferred_name in ("last_hidden_state", "token_embeddings", "logits"):
            if preferred_name in outputs_map:
                cand = np.asarray(outputs_map[preferred_name], dtype=np.float32)
                if cand.ndim == 3:
                    hidden = cand
                    break
        if hidden is None:
            for arr in outputs_map.values():
                cand = np.asarray(arr, dtype=np.float32)
                if cand.ndim == 3:
                    hidden = cand
                    break

        if hidden is None:
            return self.embed_documents([full_text[s:e] for s, e in chunk_spans])

        tokens_hidden = hidden[0]
        attn = attention_mask[0]
        offsets = getattr(encoded[0], "offsets", None) or []
        shift = len(prefix)
        dim = int(tokens_hidden.shape[1])

        vectors: list[np.ndarray | None] = [None] * len(chunk_spans)
        fallback_indices: list[int] = []
        fallback_texts: list[str] = []

        for idx, (s, e) in enumerate(chunk_spans):
            s_adj = s + shift
            e_adj = e + shift
            tok_idxs = [
                t_i
                for t_i, (tok_s, tok_e) in enumerate(offsets)
                if t_i < len(attn)
                and attn[t_i] > 0
                and tok_e > tok_s
                and tok_s < e_adj
                and tok_e > s_adj
            ]
            if tok_idxs:
                vectors[idx] = np.mean(tokens_hidden[tok_idxs], axis=0).astype(np.float32)
            else:
                fallback_indices.append(idx)
                fallback_texts.append(full_text[s:e])

        if fallback_texts:
            fb_vecs = self.embed_documents(fallback_texts)
            for out_pos, span_idx in enumerate(fallback_indices):
                vectors[span_idx] = fb_vecs[out_pos]

        stacked = np.vstack(
            [v if v is not None else np.zeros((dim,), dtype=np.float32) for v in vectors]
        ).astype(np.float32)
        return _l2_normalize(stacked)

    def embed_documents(self, texts: list[str], batch_size: int = 16) -> np.ndarray:
        """Embed document chunks in batches on CPU ONNX without touching Ollama GPU VRAM."""
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)

        prefix = str(self.spec.get("doc_prefix") or "")
        prefixed = [f"{prefix}{t}" if prefix else t for t in texts]
        batches: list[np.ndarray] = []
        for start in range(0, len(prefixed), max(1, batch_size)):
            batches.append(self._run_model(prefixed[start : start + max(1, batch_size)]))
        return np.vstack(batches).astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a single search query and return a 1D L2-normalized float32 vector."""
        prefix = str(self.spec.get("query_prefix") or "")
        text = f"{prefix}{query}" if prefix else query
        vecs = self._run_model([text])
        return vecs[0].astype(np.float32)


def create_embedder(config: RagConfig) -> OllamaEmbedder | OnnxEmbedder:
    """Instantiate the configured embedding backend (Ollama GPU/daemon or pure-ONNX CPU)."""
    provider = config.embed_provider.strip().lower()
    if provider == "onnx" or config.embed_model.strip() in ONNX_EMBED_PRESETS:
        return OnnxEmbedder(config)
    return OllamaEmbedder(config)
