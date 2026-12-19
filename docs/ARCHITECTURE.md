# Architecture Overview — Nullis (`v0.2.6`)

**Nullis (`v0.2.6`)** separates document ingestion, quantized two-stage hybrid retrieval, structured spreadsheet SQL analytics, direct multimodal chat attachments, cryptographic provenance, local MCP interoperability, provider abstraction (Built-in Hugging Face GGUF `llama-server`, Ollama, Magnitude, OpenAI-Compat), HTTP streaming, and the Windows/Linux desktop shell into clean layers so models, embeddings, vector storage, or frontends can swap independently.

## Data & Request Flow

```mermaid
flowchart LR
    Docs["PDF / DOCX / PPTX / XLSX / CSV / TSV / GeoJSON / XML / CDL"] --> Parser["PyMuPDF4LLM + Schema Tables + RapidOCR / Granite-Docling / GLM-OCR + Versioning"]
    Parser --> Embed["Embeddings: CPU Pure-ONNX (nomic-v1.5 / EmbeddingGemma / Qwen3 / BGE) OR Ollama"]
    Embed --> Store["Single-File Store: store.db (sqlite-vec vec0 + vec_int8/vec_bit + chunks_fts FTS5)"]
    Docs -.->|"Auto-registered CSV/TSV/XLSX (-9999 safe)"| Duck["Embedded Read-Only DuckDB (query_table)"]
    Attach["Direct Chat Attachments (Files / Clipboard Images / Drag-Drop)"] -->|"Vision or CPU RapidOCR"| Agent
    Query["User Query (4-Mode Chat + Toggleable Nullis Geo)"] --> Store
    Store -->|"Quantized Cascade + FTS5 RRF"| Rerank["Pure-ONNX Cross-Encoder (ettin-reranker-32m-v1 / bge-reranker-v2-m3)"]
    Rerank --> Agent["RagAgent (8-Tool Loop or Direct RAG)"]
    Agent -->|"query_table (SELECT/WITH/DESCRIBE)"| Duck
    Agent --> Providers["Local Engines: Built-in HF llama-server + Ollama + Magnitude + OpenAI-Compat"]
    Providers --> Verify["CiteFix + Conformal Trust Score + PDF BBox Inspector + Art. 50 Ed25519 Provenance"]
    Verify --> API["FastAPI SSE Server (127.0.0.1:8420 · Origin Guard + Optional RAG_API_TOKEN)"]
    API --> Shell["Windows PyWebView + Tray / Ubuntu Browser or GTK3-WebKit2 + Read-Only MCP"]
```

## Key Design Decisions

1. **Contextual Chunk Headers & Deterministic Spreadsheet Framing (`ingestion.py`):**
   Document chunks retain filename, 1-based page/sheet index, and Markdown heading paths before embedding and lexical indexing so exact `[filename, p.X]` citations stay intact. CSV and Excel workbooks also emit a deterministic `Dataset Summary` header with exact total rows, total column counts, and non-null counts followed by row-aligned record chunks. Temporal revisions mark prior versions `archived = 1` so outdated drafts stay inspectable in history without polluting active retrieval.
2. **Next-Gen Local OCR Presets (`ingestion.py`):**
   Defaults to CPU `rapidocr-onnxruntime` (zero VRAM) and supports Ollama multimodal OCR presets: `ibm/granite-docling:258m` (with `doctags_to_markdown()` converting `<otsl>`/`<doctag>` markup into Markdown tables) and `glm-ocr` (tuned for invoices, forms, and tabular key-value extraction).
3. **Single-File Embedded `sqlite-vec` + `FTS5` + Quantized Shortlist Cascade (`store.py`):**
   Dense L2-normalized `<f4` embeddings live in `vec_chunks` (`vec0`, `distance_metric=cosine`) alongside quantized binary/int8 representations (`vec_bit` / `vec_int8`) and disk-backed `chunks_fts` (SQLite FTS5 BM25) inside each workspace's single `index/<workspace>/store.db` alongside `documents`, `document_pages`, `chunks`, and `collection_meta`. Deleting documents removes rows in O(k) without full `.npy` compaction, quantized shortlist cascade achieves **1.497 ms** median (**1.73x** faster than **2.592 ms** exact scan at 2K×768d), and builds without SQLite extension loading fall back to NumPy cosine scan. Stage 1 RRF fuses dense/cascade cosine search with compound-token lexical BM25 (preserving error codes such as `ERR-ING-429`).
4. **Pure-ONNX Embeddings & Cross-Encoder Reranking (`embeddings.py`, `reranker.py`):**
   Both retrieval reranking (default `cross-encoder/ettin-reranker-32m-v1` with 8,192-token window, plus `BAAI/bge-reranker-v2-m3` INT8, `ms-marco-MiniLM-L-6-v2` QUINT8, and `Xenova/bge-reranker-base` INT8) and optional CPU pure-ONNX embeddings (`nomic-ai/nomic-embed-text-v1.5`, `onnx-community/embeddinggemma-300m-ONNX`, `onnx-community/Qwen3-Embedding-0.6B-ONNX`, `Xenova/bge-base-en-v1.5`) run directly on `onnxruntime` + Hugging Face `tokenizers` with zero PyTorch dependency. Running embeddings and reranking on CPU keeps 8 GB GPU VRAM permanently dedicated to the local chat LLM and KV cache.
5. **Direct Chat Attachments & Multimodal/OCR Routing (`server/app.py`, `agent.py`, `providers/`):**
   `POST /api/chat/attachments/parse` parses attached documents, code, spreadsheets, and images (`Ctrl+V` clipboard paste, drag-and-drop, or file picker) directly into per-turn prompt context. Vision-capable models (`llama-server` with `--mmproj`, Ollama vision models, or OpenAI-Compat) receive image payloads natively, while text-only models automatically receive local CPU **RapidOCR** extracted text so images still work cleanly without errors.
6. **Read-Only Embedded DuckDB Tool (`duckdb_tool.py`) & 8-Tool Agent Loop (`agent.py`):**
   When `.csv`, `.xlsx`, or `.xlsm` files are indexed on disk in the active workspace, `query_table` exposes an in-memory DuckDB connection (`read_csv_auto` + `openpyxl` typed table loading) locked down with `validate_readonly_sql()`, `SET enable_external_access = false`, `SET lock_configuration = true`, a `5.0`s `conn.interrupt()` timer, and strict row caps (`default=100`, `max=500`). Alongside `search_documents`, `read_surrounding_context`, `exact_text_search`, `list_documents`, `run_python_calc`, opt-in `web_search`, and `save_user_memory`, models lacking tool support fall back automatically to Direct Hybrid+Rerank RAG in `rag_mode = "auto"`.
7. **Deterministic CiteFix, Conformal Trust Score, Provenance & Hardened MCP (`citefix.py`, `provenance.py`, `mcp_server.py`, `finetune.py`):**
   `verify_citations()` and `calibrate_trust_score()` verify `[filename, p.X]` claims deterministically against cited pages and output **Verified / Verify / Abstain** Trust Scores alongside PDF bounding-box highlighting (`pdf_inspector.py`). `provenance.py` signs Markdown, DOCX (`customXml/nullis_provenance.json`), and PDF exports with Ed25519 keys for EU AI Act Art. 50 compliance (`verify-export`), `mcp_server.py` (`nullis mcp`) exposes pinned read-only tools over `stdio` or Bearer-authenticated `127.0.0.1` HTTP with OWASP MCP08 audit logs, and `finetune.py` exports restraint-safe GRPO/SEAL study bundles.
8. **Lazy Runtime Loading (`reranker.py`, `embeddings.py`):**
   `onnxruntime` and Hugging Face downloads run lazily on first inference call, keeping CLI utilities, FastAPI startup, and offline unit tests fast (`< 1s` startup).

## Open-Source Distribution & Packaging Architecture (Apache-2.0)

* **100% Open-Source (`Apache-2.0`):** The complete Hybrid RAG engine, built-in Hugging Face GGUF hub, managed `llama-server`, DuckDB SQL tool, `sqlite-vec` + `FTS5` store, CPU ONNX stack, direct chat attachments, unlimited Extract to Table, toggleable **Nullis Geo** section, EU AI Act Art. 50 provenance, hardened local MCP server, templates (`general`, `engineering`), and SHA-256 hash-chained `audit.db` ship freely under Apache-2.0 with zero paid runtime APIs.
* **Windows & Linux (Ubuntu) Distribution & Packaging:**
  * **Windows:** [`packaging/windows/nullis.spec`](../packaging/windows/nullis.spec) (bundling `duckdb`, `sqlite_vec`, `onnxruntime`, `tokenizers`, `rapidocr_onnxruntime`, `pydantic_monty`, and `eval/results_performance.json`, while explicitly excluding `torch` and `nullis_pro`) and [`packaging/windows/nullis.iss`](../packaging/windows/nullis.iss) build standalone Windows installers with optional Explorer `"Add to Nullis"` context menu and login autostart. [`packaging/msix/AppxManifest.xml`](../packaging/msix/AppxManifest.xml) and [`scripts/build_msix.ps1`](../scripts/build_msix.ps1) produce Microsoft Store Policy 10.2.3–compliant MSIX packages with optional bundled Vulkan `llama-server`, while [`packaging/tauri/`](../packaging/tauri/README.md) wraps `http://127.0.0.1:8420` as a Tauri v2 sidecar binary ready for Azure Artifact Signing in [`.github/workflows/release.yml`](../.github/workflows/release.yml).
  * **Linux (Ubuntu / Debian):** [`scripts/install_linux.sh`](../scripts/install_linux.sh) and [`launch_linux.sh`](../launch_linux.sh) provide one-command Ubuntu setup (OpenCV/RapidOCR libs, optional GTK3/WebKit2GTK native window, XDG `.desktop` launcher) and single-instance launching, while [`.github/workflows/release.yml`](../.github/workflows/release.yml) publishes `nullis-<ver>-linux-ubuntu.tar.gz`, Python wheel (`.whl`), and `SHA256SUMS-linux.txt` alongside Windows installers. See [Signing & Release Guide](SIGNING_AND_RELEASE.md).
