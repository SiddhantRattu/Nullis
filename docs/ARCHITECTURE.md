# Architecture Overview — Nullis

**Nullis** separates document indexing, two-stage hybrid retrieval, structured spreadsheet SQL analytics, provider abstraction, HTTP streaming, and the desktop shell into clean layers so models, embeddings, vector storage, or frontends can swap independently.

## Data & Request Flow

```mermaid
flowchart LR
    Docs["PDF / DOCX / PPTX / XLSX / CSV / MD / TXT"] --> Parser["PyMuPDF4LLM + Schema-Aware Tables + RapidOCR / Granite-Docling / GLM-OCR"]
    Parser --> Embed["Embeddings: Ollama OR CPU Pure-ONNX (nomic-v1.5 / EmbeddingGemma / Qwen3 / BGE)"]
    Embed --> Store["Single-File Store: store.db (sqlite-vec vec0 + Chunks + BM25 RRF)"]
    Docs -.->|"Auto-registered CSV/XLSX"| Duck["Embedded Read-Only DuckDB (query_table)"]
    Query["User Query"] --> Store
    Store -->|"Top 25 RRF"| Rerank["Pure-ONNX Cross-Encoder (BAAI/bge-reranker-v2-m3 INT8)"]
    Rerank -->|"Top 5 Sharp Chunks"| Agent["RagAgent (Auto: 7-Tool Loop or Direct RAG)"]
    Agent -->|"query_table (SELECT/WITH/DESCRIBE)"| Duck
    Agent --> Providers["Provider Layer (Ollama / OpenAI-Compatible)"]
    Providers --> API["FastAPI SSE Server (127.0.0.1:8420)"]
    API --> Shell["PyWebView Desktop Window + pystray Tray"]
```

## Key Design Decisions

1. **Contextual Chunk Headers & Deterministic Spreadsheet Framing (`ingestion.py`):**
   Document chunks retain filename, 1-based page/sheet index, and Markdown heading paths before embedding and BM25 indexing so exact `[filename, p.X]` citations stay intact. CSV and Excel workbooks also emit a deterministic `Dataset Summary` header with exact total rows, total column counts, and non-null counts followed by row-aligned record chunks.
2. **Next-Gen Local OCR Presets (`ingestion.py`):**
   Defaults to CPU `rapidocr-onnxruntime` (zero VRAM) and supports Ollama multimodal OCR presets: `ibm/granite-docling:258m` (with `doctags_to_markdown()` converting `<otsl>`/`<doctag>` markup into Markdown tables) and `glm-ocr` (tuned for invoices, forms, and tabular key-value extraction).
3. **Single-File Embedded `sqlite-vec` Hybrid Store (`store.py`):**
   Dense normalized `<f4` embeddings live in `vec_chunks` (`vec0`, `distance_metric=cosine`) inside each workspace's single `index/<workspace>/store.db` alongside `documents`, `chunks`, and `collection_meta`. Deleting documents removes rows in O(k) without full `.npy` compaction, legacy `embeddings.npy` indexes backfill automatically, and builds without SQLite extension loading fall back to NumPy cosine scan. Stage 1 RRF fuses cosine search with compound-token `BM25Okapi` (preserving error codes such as `ERR-ING-429`).
4. **Pure-ONNX Embeddings & Cross-Encoder Reranking (`embeddings.py`, `reranker.py`):**
   Both retrieval reranking (`BAAI/bge-reranker-v2-m3` INT8, `ms-marco-MiniLM-L-6-v2` QUINT8, `Xenova/bge-reranker-base` INT8) and optional CPU pure-ONNX embeddings (`nomic-ai/nomic-embed-text-v1.5`, `onnx-community/embeddinggemma-300m-ONNX`, `onnx-community/Qwen3-Embedding-0.6B-ONNX`, `Xenova/bge-base-en-v1.5`) run directly on `onnxruntime` + Hugging Face `tokenizers` with zero PyTorch dependency. Running embeddings and reranking on CPU keeps 8 GB GPU VRAM permanently dedicated to the Ollama chat LLM and KV cache.
5. **Read-Only Embedded DuckDB Tool (`duckdb_tool.py`) & 7-Tool Agent Loop (`agent.py`):**
   When `.csv`, `.xlsx`, or `.xlsm` files are indexed on disk in the active workspace, `query_table` exposes an in-memory DuckDB connection (`read_csv_auto` + `openpyxl` typed table loading) locked down with `validate_readonly_sql()`, `SET enable_external_access = false`, `SET lock_configuration = true`, a `5.0`s `conn.interrupt()` timer, and strict row caps (`default=100`, `max=500`). Alongside `search_documents`, `read_surrounding_context`, `exact_text_search`, `list_documents`, `run_python_calc`, and opt-in `web_search`, models lacking tool support fall back automatically to Direct Hybrid+Rerank RAG in `rag_mode = "auto"`.
6. **Lazy Runtime Loading (`reranker.py`, `embeddings.py`):**
   `onnxruntime` and Hugging Face downloads run lazily on first inference call, keeping CLI utilities, FastAPI startup, and offline unit tests fast (`< 1s` startup).

## Commercialization & Distribution Architecture (True Open-Core)

* **Public Apache-2.0 Core (`Nullis`) + Private Plugin (`Nullis-Pro`):** Core Phases 1–7 RAG engine, DuckDB tool, `sqlite-vec` store, CPU ONNX stack, Community templates (`general`, `engineering`), SHA-256 hash-chained `audit.db`, and Ed25519 verification live in public `Nullis`. Commercial `Nullis-Pro` adds vertical templates (`legal`, `financial`, `medical`), compliance audit exporters, and hardened `NULLIS2.*` licensing without `RAG_LICENSE_PUBLIC_KEY` test overrides.
* **Native Windows Installers & Sidecar Shell:**
  * [`packaging/windows/nullis.spec`](../packaging/windows/nullis.spec) (including `duckdb`, `sqlite_vec`, `onnxruntime`, `tokenizers`, `rapidocr_onnxruntime` hidden imports) and [`packaging/windows/nullis.iss`](../packaging/windows/nullis.iss) build standalone Windows installers with optional Explorer `"Add to Nullis"` context menu and login autostart.
  * [`packaging/tauri/`](../packaging/tauri/README.md) wraps `http://127.0.0.1:8420` as a Tauri v2 sidecar binary ready for code signing in [`.github/workflows/release.yml`](../.github/workflows/release.yml). See [Signing & Release Guide](SIGNING_AND_RELEASE.md).
