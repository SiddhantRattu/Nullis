# Changelog

All notable changes to **Nullis** are documented in this file.

## [Unreleased]

### Added & Improved
* **General Assistant Mode, Data Analyst Mode, Persistent User Memory & Inline Charts (`agent.py`, `memory.py`, `charts.js`, `chat.js`):** Added a 3-mode Chat switch (`Workspace RAG` / `General` / `Data Analyst`) supporting empty-workspace brainstorming, writing, coding, and BI SQL analysis; added editable SQLite user memory (`index/memory.db`, `/api/memory` CRUD routes, Chat **Memory** drawer, and `save_user_memory` agent tool); and added zero-dependency monochrome inline SVG chart rendering (`bar`, `horizontal_bar`, `line`, `area`, `pie`, `donut`) for fenced ```` ```chart ```` blocks with **Copy CSV** and **Download SVG**.
* **Per-File & Per-Page SHA-256 Delta Indexing (`store.py`, `ingestion.py`, `watcher.py`):** Added `document_pages` tracking (`get_document_page_hashes`, `get_document_chunks_and_vectors_by_page`) to skip unchanged PDF pages on edit and Watchdog SHA-256 pre-filtering (`skipped_events`) to avoid redundant syncs.
* **Ollama KV Cache Auto-Tuning Check (`server/hardware.py`, `settings.js`):** `GET /api/hardware` checks process environment and Windows Registry for `OLLAMA_FLASH_ATTENTION=1` and `OLLAMA_KV_CACHE_TYPE=q8_0`/`q4_0` to safely unlock `16K–32K` context (`safe_max_num_ctx`) on 8 GB GPUs without CUDA crash `0xc0000409`.
* **Read-Only Embedded DuckDB SQL Tool (`duckdb_tool.py`, `query_table`):** Automatically registers workspace `.csv`, `.xlsx`, and `.xlsm` files into in-memory DuckDB and attaches `duckdb_tables` hints in `list_documents`. Enforces single-statement read-only SQL validation (`SELECT`, `WITH`, `DESCRIBE`, `SHOW`, `SUMMARIZE`, `EXPLAIN`), blocks mutating DDL/DML and file-scan functions, locks sessions (`SET enable_external_access = false`, `SET lock_configuration = true`), enforces `5.0`s interrupt timeouts, and caps output rows (`default=100`, `max=500`).
* **Single-File Embedded `sqlite-vec` Vector Storage (`store.py`):** Stores L2-normalized `<f4` chunk embeddings inside `vec_chunks` (`vec0`, cosine distance) inside each workspace's `store.db` with O(k) document deletion, automatic migration from legacy `embeddings.npy`, empty-table cleanup on full delete, `/api/health` + `status` reporting of `vector_backend`, and automatic NumPy fallback when extension loading is unavailable.
* **Zero-VRAM-Swap CPU Pure-ONNX Embeddings (`embeddings.py`):** Added `OnnxEmbedder` (`embed_provider="onnx"`) with INT8/quantized presets (`nomic-ai/nomic-embed-text-v1.5`, `onnx-community/embeddinggemma-300m-ONNX`, `onnx-community/Qwen3-Embedding-0.6B-ONNX`, `Xenova/bge-base-en-v1.5`) running on CPU `onnxruntime` + `tokenizers` so chat LLMs stay pinned in GPU VRAM.
* **Next-Gen Local Ollama OCR Presets (`ingestion.py`):** Added native Ollama OCR presets alongside CPU `rapidocr`: `ibm/granite-docling:258m` (with `doctags_to_markdown()` for OTSL tables and multi-column layouts) and `glm-ocr` (for invoices, receipts, and structured forms).
* **Deterministic CSV/XLSX Schema Summaries & Row-Aligned Chunking (`ingestion.py`):** Prepends exact `Dataset Summary` row/column counts and non-null counts before emitting row-aligned record chunks for `.csv` and `.xlsx` files.
* **True Open-Core Separation & Headless Linux CI Fixes:** Separated public Community templates (`general`, `engineering`) from commercial `Nullis-Pro` (`legal`, `financial`, `medical`, audit exporters, hardened `NULLIS2`), installed headless OpenCV deps (`libgl1`, `libglib2.0-0`) in CI, and updated PyInstaller specs (`duckdb`, `sqlite_vec`).

## [0.1.0] - 2026-11-28

### Added
* **Phase 9 — Nullis Rebrand, Packaging, Native Windows Integration & Commercial Readiness:**
  * User-scope Windows Explorer right-click integration (`"Add to Nullis"`) and login autostart via `HKCU` Registry (`win_integration.py` / `win-setup` / `quick-add`).
  * Built-in GitHub Releases auto-updater (`updater.py` / `check-updates`) with `SHA256SUMS.txt` verification (`build_release.ps1` + `.github/workflows/release.yml`).
  * Open-core licensing (`NULLIS2.*` asymmetric **Ed25519** offline signed keys—public key only in client code), tamper-evident SHA-256 hash-chained SQLite audit log (`audit.db`), and 5 vertical domain templates (`general`, `engineering`, `legal`, `financial`, `medical`) in **Templates & Admin**.
  * Monochrome Black & Light UI (Ollama / OpenCode style), custom `nullis.ico`, Inno Setup 6 (`packaging/windows/nullis.iss`), PyInstaller (`packaging/windows/nullis.spec`), Tauri v2 sidecar wrapper (`packaging/tauri/`), and GitHub Actions signed installer pipeline (Azure Trusted Signing + SignPath.io).
* **Phase 7 — Deeper Agent Intelligence, Saved Chats & Self-Improvement:**
  * Persistent SQLite chat threads (`chats.db`) with full-text search, answer bookmarking, and Markdown / Word (`.docx`) / PDF export with Cited Sources appendix.
  * Sandboxed Python math/table runner (`run_python_calc`), optional DuckDuckGo web search fallback (`web_search`), and batch structured extraction across documents into CSV (`extract` / **Batch Extract** tab).
  * Feedback-to-Fine-Tuning loop: 👍 / 👎 + inline answer corrections in Chat exported directly as SFT/DPO/GRPO JSONL + ready-to-run Unsloth Colab/Kaggle notebook (`finetune-export` / **Self-Improve (HF)** tab).
* **Phase 6 — ONNX Reranker & Multi-Format Ingestion:**
  * Structure-aware PDF/Markdown/TXT parser (`pymupdf4llm`) with page numbers, hierarchical section paths, and contextual chunk headers.
  * Two-stage retrieval: Stage 1 Dense (`nomic-embed-text`) + `BM25Okapi` RRF -> Stage 2 Hugging Face Cross-Encoder (`BAAI/bge-reranker-v2-m3`).
  * Bounded 4-tool agentic loop (`search_documents`, `read_surrounding_context`, `exact_text_search`, `list_documents`) with inline `[filename, p.X]` citations and low-confidence retry hints.
  * Step 5 retrieval ablation & end-to-end QA benchmark harness (`eval`).
* **Phase 1 — Model-Agnostic Engine & Workspaces:**
  * `OllamaProvider` (capability probing for `tools`, `thinking`, `vision`, `context_length`) and `OpenAICompatibleProvider` (LM Studio, `llama-server`, vLLM).
  * Automatic fallback from agentic tool calling to Direct Hybrid+Rerank RAG when a model lacks tool support.
  * Isolated workspaces (`index/<name>/`) with embedding compatibility checks, legacy index migration, and file deletion compaction.
  * Persistent user settings in `%APPDATA%\LocalRAG\config.json`.
* **Phase 2 — FastAPI Server & SSE Streaming (`localhost:8420`):**
  * Streaming chat (`POST /api/chat/stream`), drag-and-drop multipart uploads, Watchdog live folder sync, hardware/VRAM guidance (`GET /api/hardware`), retrieval debugger, and eval endpoints.
* **Phase 3 — Windows Desktop App & System Tray:**
  * Dark-mode desktop web UI (`Chat`, `Knowledge Base`, `Settings & Hardware`, `Benchmarks`) with clickable citation drawer.
  * `PyWebView` window + `pystray` system tray (`launch_app.ps1` / `rag-agent desktop`).
* **Phase 4 & 5 — Onboarding, Windows Packaging & GitHub CI/CD:**
  * First-run onboarding status check, one-click Ollama model pulling, and sample PDF loader in UI & `/api/onboarding/*`.
  * Windows installer (`scripts/install_windows.ps1`), release archiver (`scripts/build_release.ps1`), docs, and GitHub Actions CI/Release workflows.
