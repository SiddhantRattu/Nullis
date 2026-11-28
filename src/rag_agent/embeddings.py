"""Ollama embedding client with nomic-embed-text task prefixes and L2 normalization."""

from __future__ import annotations

import numpy as np
import ollama

from rag_agent.config import RagConfig


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return (vectors / norms).astype(np.float32)


class OllamaEmbedder:
    """Wrapper over Ollama's embed endpoint."""

    def __init__(self, config: RagConfig) -> None:
        self.config = config
        self.client = ollama.Client(host=config.ollama_host)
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
        vec = np.asarray(embeddings[0], dtype=np.float32)
        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec = vec / norm
        return vec
