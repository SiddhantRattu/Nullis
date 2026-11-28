# Architecture Overview — Nullis

**Nullis** separates document indexing, two-stage retrieval, provider abstraction, HTTP streaming, and the desktop shell into clean layers so models, embeddings, or frontends can be swapped independently.

## Data & Request Flow

```mermaid
flowchart LR
    Docs["PDFs / Markdown / TXT"] --> Parser["PyMuPDF4LLM + Contextual Chunker"]
    Parser --> Embed["Ollama Embeddings (nomic-embed-text)"]
    Embed --> Store["Workspace Store (SQLite + NumPy + BM25 RRF)"]
    Query["User Query"] --> Store
    Store -->|"Top 25 RRF"| Rerank["HF Cross-Encoder (BAAI/bge-reranker-v2-m3)"]
    Rerank -->|"Top 5 Sharp Chunks"| Agent["RagAgent (Auto: 4-Tool Loop or Direct RAG)"]
    Agent --> Providers["Provider Layer (Ollama / OpenAI-Compatible)"]
    Providers --> API["FastAPI SSE Server (127.0.0.1:8420)"]
    API --> Shell["PyWebView Desktop Window + pystray Tray"]
```

## Key Design Decisions

1. **Contextual Chunk Headers (`[Document | Page | Section]`):**
   Chunks retain their document name, 1-based page number, and Markdown heading stack before embedding and BM25 indexing, eliminating orphaned paragraphs and enabling exact `[filename, p.X]` citations.
2. **Stage 1 RRF + Stage 2 Cross-Encoder Reranking:**
   Dense vectors capture semantic meaning while `BM25Okapi` (with compound identifier tokenization for codes like `ERR-ING-429`) preserves exact matches. `BAAI/bge-reranker-v2-m3` scores `(query, chunk)` pairs jointly so small 4B–8B local LLMs only receive top-5 high-precision excerpts.
3. **CPU Reranking for 8 GB VRAM Laptops:**
   Running `BAAI/bge-reranker-v2-m3` on multi-core CPU by default keeps all GPU VRAM available for the LLM and KV cache, avoiding CUDA OOM/init crashes.
4. **Model-Agnostic Provider Abstraction + Automatic Fallback:**
   `OllamaProvider` probes `ollama.show()` capabilities (`tools`, `thinking`, `vision`, `context_length`), while `OpenAICompatibleProvider` connects to LM Studio, `llama-server`, or vLLM. When `rag_mode = "auto"`, models without tool calling seamlessly fall back to Direct Hybrid+Rerank RAG.
5. **Lazy `CrossEncoder` Import:**
   `sentence_transformers` and `torch` are imported lazily on first rerank call, keeping CLI utilities, FastAPI startup, and offline unit tests fast (< 1s).

## Commercialization & Distribution Architecture (Phase 9)

* **Pure ONNX Runtime Stack:** `HfReranker` and RapidOCR run on `onnxruntime` + `tokenizers` (no PyTorch dependency), keeping installer sizes small and CPU inference fast.
* **Native Windows Installers & Sidecar Shell:**
  * [`packaging/windows/nullis.spec`](../packaging/windows/nullis.spec) and [`packaging/windows/nullis.iss`](../packaging/windows/nullis.iss) build standalone Windows installers with optional Explorer context menu and login autostart.
  * [`packaging/tauri/`](../packaging/tauri/README.md) wraps `http://127.0.0.1:8420` as a Tauri v2 sidecar desktop binary ready for SignPath.io (open-source) or Azure Trusted Signing (commercial) in [`.github/workflows/release.yml`](../.github/workflows/release.yml).
* **Open-Core Enterprise Controls:** Tamper-evident SHA-256 hash-chained SQLite audit logging (`audit.db`), vertical domain prompt/extraction templates (`legal`, `engineering`, `financial`, `medical`), and asymmetric **Ed25519** (`NULLIS2.*`) offline license key verification (`enterprise.py`, embedding only the public key in client distributions). See [Signing & Release Guide](SIGNING_AND_RELEASE.md).
