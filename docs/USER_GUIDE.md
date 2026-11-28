<p align="left">
  <img src="assets/nullis-icon.svg" alt="Nullis" width="56" height="56">
</p>

# Nullis User Guide

Welcome to **Nullis** — a local-first agentic Hybrid RAG desktop application and CLI suite built by **Siddhant Rattu**. Every query runs on your own hardware using local Ollama or CPU ONNX models, single-file `sqlite-vec` + `BM25Okapi` hybrid search, embedded read-only DuckDB SQL analytics over spreadsheets, and pure-ONNX cross-encoder reranking, producing verbatim-grounded answers with clickable page-level citations (`[filename, p.X]`).

> **Windows command convention:** Throughout this guide, invoke the Python CLI from the repository root with a leading `.\` (e.g., `.\.venv\Scripts\python.exe -m rag_agent ...`). This avoids PowerShell module resolution issues and avoids Windows Smart App Control `os error 4551` on unsigned `.venv\Scripts\*.exe` shims.

---

## Table of Contents

1. [Prerequisites, Installation & First Launch](#1-prerequisites-installation--first-launch)
2. [Desktop Interface & Keyboard Shortcuts](#2-desktop-interface--keyboard-shortcuts)
3. [Workspaces, sqlite-vec Storage, Ingestion & Next-Gen OCR](#3-workspaces-sqlite-vec-storage-ingestion--next-gen-ocr)
4. [Chatting, Citations, Bookmarks & Exports](#4-chatting-citations-bookmarks--exports)
5. [Agent Tools, Read-Only DuckDB SQL, Templates & Batch Extraction](#5-agent-tools-read-only-duckdb-sql-templates--batch-extraction)
6. [Self-Improving Loop & Unsloth Fine-Tuning Export](#6-self-improving-loop--unsloth-fine-tuning-export)
7. [Providers, CPU ONNX Embeddings & 8 GB VRAM Tuning](#7-providers-cpu-onnx-embeddings--8-gb-vram-tuning)
8. [Benchmarks, Audit Logs, Auto-Updater & Ed25519 Licensing](#8-benchmarks-audit-logs-auto-updater--ed25519-licensing)
9. [Complete CLI Reference & Troubleshooting](#9-complete-cli-reference--troubleshooting)

---

## 1. Prerequisites, Installation & First Launch

### System Prerequisites
- **Operating System:** Windows 11 (recommended for Desktop + Explorer integration) or Linux (install `libgl1` and `libglib2.0-0` on headless Ubuntu/Debian if RapidOCR OpenCV is used).
- **Python:** System **Python 3.12+** (tested on Python 3.12 and 3.14).
- **Package Manager:** [`uv`](https://docs.astral.sh/uv/) (`powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`).
- **Core Python Dependencies (installed automatically via `uv sync`):** `duckdb>=1.2.0`, `sqlite-vec>=0.1.6`, `onnxruntime`, `tokenizers`, `huggingface-hub`, `rapidocr-onnxruntime`, `pymupdf4llm`, `openpyxl`, `python-docx`, `python-pptx`, `rank-bm25`, `fastapi`, `pywebview`, `pystray`, `cryptography>=43.0.0`.
- **Hardware:** 8 GB+ RAM (16 GB recommended). An 8 GB VRAM GPU runs `qwen3.5:4b` smoothly; CPU pure-ONNX embeddings + CPU ONNX reranking eliminate VRAM swapping on 8 GB laptops.

### Step 1: Install Ollama & Pull Models
Install [Ollama](https://ollama.com) (`http://127.0.0.1:11434`) and pull your chat model (plus optional embedding, OCR, or vision models):

```powershell
# Required local chat / tool-calling LLM
ollama pull qwen3.5:4b

# Default Ollama embedder (skip if switching embed_provider to "onnx" for CPU embeddings)
ollama pull nomic-embed-text:latest

# Optional: Next-Gen Local OCR models
ollama pull ibm/granite-docling:258m   # Complex tables & multi-column layouts
ollama pull glm-ocr                    # Scanned invoices, forms, and key-value fields

# Optional: Multimodal page/figure captioning (--vision)
ollama pull qwen2.5vl
```

### Step 2: Clone & Set Up Nullis on Windows
Clone the repository and run the automated bootstrap script, or sync manually with `uv`:

```powershell
git clone https://github.com/SiddhantRattu/Nullis.git
cd Nullis
powershell -ExecutionPolicy Bypass -File .\scripts\install_windows.ps1
```

Manual `uv` setup:
```powershell
uv sync --python-preference only-system
.\.venv\Scripts\python.exe -m rag_agent status
.\.venv\Scripts\python.exe -m rag_agent init-samples
.\.venv\Scripts\python.exe -m rag_agent ingest --workspace default
```

Confirm `Vector Backend` reports `sqlite-vec` in `status`.

### Step 3: Launch Desktop App or Browser Mode
```powershell
# Native pywebview desktop window + system tray icon
.\.venv\Scripts\python.exe -m rag_agent desktop

# Or open in your default browser at http://127.0.0.1:8420
.\.venv\Scripts\python.exe -m rag_agent desktop --browser
```

Optional Windows conveniences:
- **Start Menu & Desktop Shortcuts:** `powershell -ExecutionPolicy Bypass -File .\scripts\create_shortcuts.ps1`
- **Quick Tray Launch Script:** `powershell -ExecutionPolicy Bypass -File .\launch_app.ps1`
- **Windows Explorer `"Add to Nullis"` Context Menu:** `.\.venv\Scripts\python.exe -m rag_agent win-setup`

---

## 2. Desktop Interface & Keyboard Shortcuts

Nullis uses a minimalist monochrome **Auto / Light / Dark** interface served on `http://127.0.0.1:8420` and organized into **7 views** in the left sidebar:

| View | Purpose |
| --- | --- |
| **Chat** | Cited streaming Q&A, **Workspace RAG / General / Data Analyst** mode switch, editable **User Memory** drawer, inline SVG charts, drag-and-drop upload, tool-call trace, Source Inspector, saved sessions & exports |
| **Knowledge Base** | Workspace selector/creator, file upload, ingestion flags (OCR engine/model, Vision, Contextual), Watchdog delta sync status, indexed file list |
| **Batch Extract** | Extract structured fields across every document in a workspace and export CSV tables |
| **Self-Improve (HF)** | Inspect user ratings/corrections, filter by star threshold, and export JSONL datasets for Unsloth |
| **Settings & Hardware** | Switch Ollama vs. OpenAI-compatible endpoints, toggle Ollama vs CPU ONNX embeddings, pick OCR presets, inspect **Ollama KV Cache** tuning (`q8_0`/`q4_0` + Flash Attention) & safe `num_ctx`, change theme & license |
| **Benchmarks** | Run grounded accuracy and latency evaluations directly against workspace test sets |
| **Templates & Admin** | Switch system prompt domain templates, verify/export SHA-256 audit logs, check updates |

### Global Keyboard Shortcuts
- **`Ctrl + K`**: Open the **Command Palette** (jump to any view, switch workspace, run re-ingest, toggle theme)
- **`Ctrl + B`**: Collapse or expand the sidebar
- **`Ctrl + Shift + L`**: Cycle theme (`Auto` -> `Light` -> `Dark`)

---

## 3. Workspaces, sqlite-vec Storage, Ingestion & Next-Gen OCR

Nullis isolates indices into named **workspaces** (such as `default`, `legal`, or `research`) so unrelated corpora never bleed into each other.

### Single-File `sqlite-vec` Vector Storage (`store.db`)
- Each workspace stores documents, chunks, metadata, and L2-normalized float32 embeddings inside a **single file**: `index/<workspace>/store.db` using the `sqlite-vec` virtual table `vec_chunks` (`vec0`, cosine distance metric).
- Deleting or re-indexing a document removes only its rows in **O(k)** without rewriting a giant `.npy` matrix. When all documents are deleted, `vec_chunks` is cleanly dropped so a different embedding dimension can be indexed immediately.
- **Automatic Legacy Migration:** Opening an older workspace containing `embeddings.npy` automatically backfills `vec_chunks` into `store.db` and removes `embeddings.npy`.
- If SQLite extension loading is disabled in a custom Python build, `HybridStore` automatically falls back to NumPy cosine search (`Vector Backend: numpy`).

### Supported File Formats & Spreadsheet Schema Summaries
- **Documents:** `.pdf`, `.docx`, `.pptx`
- **Spreadsheets & Structured Data:** `.csv`, `.xlsx` (plus `.xlsm` supported by the DuckDB analytics tool)
- **Plain Text & Notes:** `.md`, `.txt`
- **Deterministic CSV/XLSX Chunking:** Every `.csv` and `.xlsx` file starts with a deterministic `Dataset Summary` header recording exact total rows, total column count, indexed columns, and non-null counts before emitting row-aligned record chunks so vector search and `query_table` agree on dataset schemas.

### OCR Presets & Advanced Ingestion Flags
1. **Local OCR Engine (`--ocr` + `ocr_engine` / `ocr_model`)**:
   - `rapidocr` (Default): Fast CPU inference via `rapidocr-onnxruntime` (zero GPU VRAM) when a PDF page has little selectable text.
   - `ibm/granite-docling:258m` (`ocr_engine = "ollama"`): Compact multimodal DocTags parser that converts multi-column layouts and complex tables (`<otsl>`) into clean GitHub-flavored Markdown tables.
   - `glm-ocr` (`ocr_engine = "ollama"`): High-precision structured field and table OCR tuned for scanned invoices, receipts, and forms.
   Configure via CLI and ingest:
   ```powershell
   .\.venv\Scripts\python.exe -m rag_agent config set ocr_engine ollama
   .\.venv\Scripts\python.exe -m rag_agent config set ocr_model ibm/granite-docling:258m
   .\.venv\Scripts\python.exe -m rag_agent ingest --workspace default --ocr --force
   ```
2. **Vision Descriptions (`--vision`)**: Sends pages/images to a configured multimodal vision model (such as `qwen2.5vl`) to index embedded charts and figures.
3. **Contextual Chunking (`--contextual`)**: Prepends a short document-level summary header to each chunk before embedding, improving recall on ambiguous pronoun/section references.
4. **Per-File & Per-Page Delta Indexing (`--prune`, Watchdog):**
   - Watchdog tracks per-file SHA-256 digests (`skipped_events` in `/api/watcher/status`) so no-op saves or unchanged files never schedule redundant sync jobs.
   - When a multi-page PDF changes, `document_pages` compares per-page SHA-256 hashes (incorporating text and incoming heading hierarchy) so only edited pages are re-chunked and re-embedded while untouched pages reuse stored `sqlite-vec` vectors (`pages_skipped` vs `pages_indexed`).
   - Pass `--prune` to remove deleted source files from the index, or `--force` to rebuild everything.

### Drag-and-Drop, Explorer Menu & Folder Watchers
- **In Chat or Knowledge Base:** Drag files straight onto the Chat pane or drop zone to ingest into the active workspace immediately.
- **Right-click in Windows Explorer:** After running `win-setup`, right-click any supported file or folder -> **Add to Nullis** (`quick-add` CLI).
- **Real-time Folder Watchers:** Attach a folder to automatically re-index changes while Nullis Desktop runs:
  ```powershell
  .\.venv\Scripts\python.exe -m rag_agent workspace watch C:\Users\You\Documents\Papers --workspace research
  ```

---

## 4. Chat Modes, User Memory, Inline Charts & Citations

### 3-Mode Chat Switch (`Workspace RAG` / `General` / `Data Analyst`)
Select your mode directly in the Chat composer toolbar (`assistant_mode`):
1. **Workspace RAG (Default):** Strict document/table grounding with inline `[filename, p.X]` citations; requires at least one indexed chunk in the workspace.
2. **General:** Works immediately even on an **empty workspace (`0` chunks)** for brainstorming, drafting emails/reports, translating, summarizing pasted text, coding/debugging, Python calculations, and saving preferences—never refusing general prompts due to missing files.
3. **Data Analyst:** Dedicated local BI mode prioritizing DuckDB SQL (`query_table`), `list_documents`, Python statistics, and automatic inline visualizations.

### Persistent User Memory (`memory.db`)
- Open the **Memory** drawer from the Chat top bar (or use `/api/memory` CRUD endpoints) to add, toggle on/off, or delete persistent entries across `profile`, `preferences`, `stack`, `project`, and `general` categories.
- Enabled memories are injected into the system prompt across sessions. In `General` and `Data Analyst` modes, the agent can also save facts on request using the `save_user_memory` tool.

### Inline Monochrome SVG Charts (`chart`)
- Replies containing fenced ```` ```chart ```` (or ```` ```nullis-chart ````) JSON blocks render interactive zero-dependency monochrome SVG charts (`bar`, `horizontal_bar`, `line`, `area`, `pie`, `donut`, single or multi-series `datasets`).
- Every chart includes **Copy CSV** (copies tabular data to clipboard) and **Download SVG** actions.

### Asking Grounded Questions & Inspecting Sources
- Ask natural-language questions in **Chat**. Nullis displays live agent tool steps (`search_documents`, `read_surrounding_context`, `exact_text_search`, `list_documents`, `query_table`, `run_python_calc`, `save_user_memory`) as it verifies evidence.
- Every factual claim from indexed documents includes clickable inline citations such as `[nebula_architecture_spec.pdf, p.1]`. Clicking a citation opens the **Source Inspector** drawer with the exact retrieved text, page number, and ONNX rerank confidence bar.
- In `Workspace RAG` mode, if the corpus does not support an answer, Nullis explicitly states that the documents do not contain the information instead of guessing.

### Saved Sessions, Bookmarks & Export
- Conversations are saved locally in SQLite (`index/chats.db`) with full-text search so you can revisit or resume threads.
- Bookmark high-value answers for fast retrieval later.
- Export any conversation as **Markdown (`.md`)**, **Word (`.docx`)**, or **PDF (`.pdf`)** with a Cited Sources appendix.

---

### Saved Sessions, Bookmarks & Export
- Conversations are saved locally in SQLite (`index/chats.db`) with full-text search so you can revisit or resume threads.
- Bookmark high-value answers for fast retrieval later.
- Export any conversation as **Markdown (`.md`)**, **Word (`.docx`)**, or **PDF (`.pdf`)** with a Cited Sources appendix.

---

## 5. Agent Tools, Read-Only DuckDB SQL, Templates & Batch Extraction

### Built-In 8-Tool Agent Loop
1. `search_documents(query, top_k)` — Hybrid `sqlite-vec` + `BM25Okapi` + RRF + pure-ONNX Cross-Encoder retrieval (emits a low-confidence retry hint below `min_rerank_score`).
2. `read_surrounding_context(doc_id, chunk_index, window)` — Expands adjacent chunks before/after when tables or procedures span chunk boundaries.
3. `exact_text_search(pattern)` — Exact case-insensitive substring or regex match across chunks for error codes, constants, and SKUs.
4. `list_documents()` — Lists every indexed document, page/chunk count, and `duckdb_tables` table name mappings for `.csv`/`.xlsx`/`.xlsm` files.
5. `query_table(sql, max_rows)` — **(Active automatically when CSV/XLSX/XLSM files exist in the workspace)** Executes read-only DuckDB SQL for exact column counts, `SUM`/`AVG`/`MIN`/`MAX`, `WHERE` filters, and `GROUP BY` aggregations.
6. `run_python_calc(code)` — Dual-sandboxed Python evaluator (`python -I` + AST allowlist) for general numerical calculations.
7. `web_search(query, max_results)` — Opt-in DuckDuckGo fallback (disabled by default via `enable_web_search`).
8. `save_user_memory(content, category, key)` — Persists user preferences, role, coding stack, or project facts into `index/memory.db` (`General` and `Data Analyst` modes).

### Exact Spreadsheet Analytics (`query_table` via Embedded DuckDB)
Text-chunking wide CSVs or Excel workbooks breaks exact aggregations and column counts. Whenever your workspace contains `.csv`, `.xlsx`, or `.xlsm` files on disk, Nullis automatically registers them into an in-memory DuckDB session:
- CSV files register under their sanitized stem (for example `Final_Dataset_Complete.csv` -> `final_dataset_complete`).
- Multi-sheet Excel workbooks register each non-empty sheet as `<stem>__<sheet>`, or `<stem>` for single-sheet workbooks, via `openpyxl`.
- **Security & Resource Limits:** `validate_readonly_sql` permits only a single read-only statement starting with `SELECT`, `WITH`, `DESCRIBE`, `SHOW`, `SUMMARIZE`, or `EXPLAIN` and rejects DML/DDL/file-scan functions (`INSERT`, `DELETE`, `DROP`, `ATTACH`, `COPY`, `PRAGMA`, `SET`, `read_csv_auto`, etc.). Before running SQL, Nullis executes `SET enable_external_access = false` and `SET lock_configuration = true`, enforces a `5.0`s interrupt timer, and caps returned rows at `max_rows` (default `100`, maximum `500`).

### Domain Templates (**Templates & Admin** Tab)
- **Community Edition (`Nullis`, Apache-2.0):**
  - `general` — Balanced technical/research citation prompt (default)
  - `engineering` — Precise limits, protocols, tolerances, and system specs
- **Commercial Plugin (`Nullis-Pro`):** Adds `legal`, `financial`, and `medical` vertical templates plus hardened compliance exports when installed alongside `Nullis`.

### Structured Batch Extraction (**Batch Extract** Tab & CLI)
Pull consistent attributes across all files in a workspace into a table or CSV:

```powershell
.\.venv\Scripts\python.exe -m rag_agent extract "max_payload, rate_limit, retention_hot, retention_cold" `
  --workspace default --instructions "Include units (MB, days, ms)" --out extracted_specs.csv
```

In the UI, select your **Workspace**, enter comma-separated **Fields to Extract**, optionally add formatting **Extra Instructions**, click **Extract Across Documents**, and download the resulting CSV.

---

## 6. Self-Improving Loop & Unsloth Fine-Tuning Export

1. Under any assistant reply in **Chat**, submit a **1–5 star rating** and optional **expected correction**.
2. Open the **Self-Improve (HF)** tab (or run `finetune-export`) to filter curated examples (`min_rating`, e.g., `4` stars and above).
3. Export datasets in **ShareGPT**, **Alpaca**, **OpenAI**, **SFT**, **DPO**, or **GRPO** format:
   ```powershell
   .\.venv\Scripts\python.exe -m rag_agent finetune-export --min-rating 4 --format sharegpt --out logs/train_sharegpt.jsonl
   ```
4. Train a custom LoRA/QLoRA adapter with Unsloth, export to GGUF, register it in Ollama, and select your fine-tuned model inside **Settings & Hardware**.

---

## 7. Providers, CPU ONNX Embeddings & 8 GB VRAM Tuning

Nullis exposes persistent JSON settings via `config show`, `config set`, and the **Settings & Hardware** UI tab.

### Local Ollama vs. OpenAI-Compatible Endpoints
- **Local Ollama (Default):** `provider = "ollama"`, `ollama_host = "http://127.0.0.1:11434"`.
- **OpenAI-Compatible (`openai_compatible`):** Point `openai_base_url` and optional `openai_api_key` to LM Studio, `llama-server`, vLLM, or an enterprise gateway when external endpoints are permitted.

### Zero-VRAM-Swap CPU Pure-ONNX Embeddings
When Ollama handles both embeddings and generation on an 8 GB VRAM GPU, switching between the chat LLM and embedding model triggers expensive VRAM swaps. Set `embed_provider = "onnx"` to run embeddings purely on CPU via `onnxruntime` so your chat LLM stays pinned in VRAM:

| Preset ID (`embed_model`) | Quantization / Pooling | Dimension | Best For |
| --- | --- | :---: | --- |
| `nomic-ai/nomic-embed-text-v1.5` *(default ONNX)* | INT8 / Mean + `search_*` prefix | 768 | Fast drop-in local English/tech RAG |
| `onnx-community/embeddinggemma-300m-ONNX` | Quantized / `sentence_embedding` | 768 | Compact multilingual/general semantic retrieval |
| `onnx-community/Qwen3-Embedding-0.6B-ONNX` | INT8 / Last-token pooling | 1024 | Higher retrieval accuracy across technical & code docs |
| `Xenova/bge-base-en-v1.5` | INT8 / CLS pooling | 768 | Classic BGE English retrieval baseline |

CLI switch commands (note that switching embedding model/dimensions requires `--force` re-indexing once):
```powershell
.\.venv\Scripts\python.exe -m rag_agent config set embed_provider onnx
.\.venv\Scripts\python.exe -m rag_agent config set embed_model nomic-ai/nomic-embed-text-v1.5
.\.venv\Scripts\python.exe -m rag_agent config set embed_device cpu
.\.venv\Scripts\python.exe -m rag_agent ingest --workspace default --force
```

### Recommended Settings for 8 GB VRAM GPUs & KV Cache Auto-Tuning (e.g., RTX 5060 Laptop)
- **`reranker_model = "BAAI/bge-reranker-v2-m3"`** (`onnx_model` INT8) and **`reranker_device = "cpu"`**: Offloads the ~570 MB ONNX cross-encoder to system RAM so your entire 8 GB GPU stays dedicated to Ollama KV cache and weights.
- **`embed_provider = "onnx"`** and **`embed_device = "cpu"`**: Eliminates GPU model-swap latency during indexing and retrieval.
- **`num_ctx = 8192` default, up to `16384–32768` when KV cache tuned**: `GET /api/hardware` (and the **Ollama KV Cache** card in **Settings & Hardware**) checks both process environment variables and Windows User/System Registry (`HKCU\Environment` / `HKLM`) for `OLLAMA_FLASH_ATTENTION=1` and `OLLAMA_KV_CACHE_TYPE=q8_0` (or `q4_0`).
  - When **not configured**: `guidance.safe_max_num_ctx` stays capped at `8192` with a warning to prevent CUDA crash `0xc0000409`.
  - When **active**: automatically unlocks `recommended_num_ctx = 16384` (`q8_0`) or `24576` (`q4_0`) and `safe_max_num_ctx = 32768`.
  ```powershell
  $env:OLLAMA_FLASH_ATTENTION = "1"
  $env:OLLAMA_KV_CACHE_TYPE = "q8_0"   # or q4_0; restart Ollama after setting persistently
  ```

---

## 8. Benchmarks, Audit Logs, Auto-Updater & Ed25519 Licensing

### Grounded Evaluation (`eval`)
Run retrieval (`Recall@5`, `MRR@5`) and grounded answer accuracy against [`../eval/sample_questions.json`](../eval/sample_questions.json):
```powershell
.\.venv\Scripts\python.exe -m rag_agent eval --file .\eval\sample_questions.json --workspace default
```

### Tamper-Evident Audit Log (`audit`)
Every workspace mutation, license change, extraction, and query event is appended to a SHA-256 hash-chained log (`index/audit.db`):
```powershell
.\.venv\Scripts\python.exe -m rag_agent audit list --limit 25
.\.venv\Scripts\python.exe -m rag_agent audit verify
.\.venv\Scripts\python.exe -m rag_agent audit export --out audit_report.json
```

### Release Update Checker (`check-updates`)
Checks GitHub Releases (or **Templates & Admin -> Check for Updates**) and verifies installers against `SHA256SUMS.txt`:
```powershell
.\.venv\Scripts\python.exe -m rag_agent check-updates
```

### Asymmetric Ed25519 Offline Licensing (`NULLIS2`)
Nullis uses **Ed25519** asymmetric signatures (`NULLIS2.<payload>.<sig>`). Only the public key is bundled inside the application (`license status`, `license activate`), while vendor key generation (`license keygen`) and issuance (`license issue`) stay strictly offline. Legacy `LRAG1` symmetric keys are rejected.

```powershell
.\.venv\Scripts\python.exe -m rag_agent license status
.\.venv\Scripts\python.exe -m rag_agent license activate "NULLIS2.<payload>.<sig>"
```

See [SIGNING_AND_RELEASE.md](SIGNING_AND_RELEASE.md) for vendor key management and release signing procedures.

---

## 9. Complete CLI Reference & Troubleshooting

### Quick CLI Summary
- `status`, `models`, `init-samples`, `ingest`, `sync`, `search`, `query`, `chat`
- `desktop`, `serve`, `extract`, `eval`, `finetune-export`, `quick-add`, `win-setup`, `check-updates`
- `workspace {list,create,use,delete,watch,unwatch}`
- `config {path,show,set,reset}`
- `audit {list,verify,export}`
- `license {status,activate,keygen,issue}`

Run `--help` on any command for exact options:
```powershell
.\.venv\Scripts\python.exe -m rag_agent --help
```

### Troubleshooting

| Issue | Resolution |
| --- | --- |
| **Smart App Control blocks `.venv\Scripts\*.exe` (`os error 4551`)** | Always run Python via `.\.venv\Scripts\python.exe -m rag_agent ...` with leading `.\`, or sign release binaries per [SIGNING_AND_RELEASE.md](SIGNING_AND_RELEASE.md). |
| **PowerShell says `.ps1` is not digitally signed** | Run scripts with `powershell -ExecutionPolicy Bypass -File .\scripts\install_windows.ps1` (or `launch_app.ps1`). |
| **`EmbeddingMismatchError` after switching embed model** | Rebuild the workspace index so stored vector dimensions match the new embedder: `.\.venv\Scripts\python.exe -m rag_agent ingest --workspace default --force`. |
| **Ollama `exit status 0xc0000409` or slow generation on 8 GB VRAM** | Set `embed_provider = "onnx"` and `reranker_device = "cpu"`, lower `num_ctx` to `8192` in **Settings & Hardware**, or enable `OLLAMA_FLASH_ATTENTION=1` + `OLLAMA_KV_CACHE_TYPE=q8_0`. |
| **Scanned PDF or table-heavy PDF misses values** | Enable OCR (`--ocr --force`), or switch `ocr_engine = "ollama"` with `ocr_model = "ibm/granite-docling:258m"` (or `glm-ocr` for forms/invoices) after pulling the model in Ollama. |
| **CSV/XLSX query fails in `query_table`** | Run `list_documents` to check exact `duckdb_tables` names; only single read-only queries (`SELECT`/`WITH`/`DESCRIBE`/`SHOW`/`SUMMARIZE`) are allowed and external file functions are blocked. |
| **First ONNX model run takes a few seconds** | The quantized ONNX model downloads once from Hugging Face Hub and caches locally for subsequent instant startups. |
| **Port `8420` conflict** | Pass a custom port: `.\.venv\Scripts\python.exe -m rag_agent serve --port 8010`. |

---

## Further Reading

- [Project README](../README.md)
- [Architecture Specification](ARCHITECTURE.md)
- [Full Technical Report PDF](Nullis_Full_Report.pdf)
- [Signing & Release Guide](SIGNING_AND_RELEASE.md)
- [License (Apache-2.0)](../LICENSE) & [Notice](../NOTICE)
