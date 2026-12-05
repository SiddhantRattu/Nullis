<p align="left">
  <img src="assets/nullis-icon.svg" alt="Nullis" width="56" height="56">
</p>

# Nullis User Guide (`v0.2.2`)

Welcome to **Nullis (`v0.2.2`)** — a local-first agentic Hybrid RAG desktop application and CLI suite built by **Siddhant Rattu**, with optional commercial enterprise capabilities provided by **Nullis Pro**. Run completely offline using either the **built-in Hugging Face GGUF Model Hub (`llama-server`)** or **Ollama**, backed by single-file `sqlite-vec` + `FTS5` / quantized shortlist cascade retrieval, read-only embedded DuckDB SQL analytics, pure-ONNX cross-encoder reranking (`cross-encoder/ettin-reranker-32m-v1`), deterministic **CiteFix** + conformal **Trust Score** verification, EU AI Act Art. 50 Ed25519 export provenance, a hardened read-only local MCP server, and clickable PDF page previews (`[filename, p.X]`).

> **In-App User Guide:** Every installation also includes an interactive **User Guide** view inside the desktop/web sidebar (available in both **General** and **Developer** modes) with instant topic search, category filters, one-click navigation buttons, and copyable CLI snippets.

> **Windows command convention:** Invoke the Python CLI from the repository root with a leading `.\` (e.g., `.\.venv\Scripts\python.exe -m rag_agent ...`). This prevents PowerShell module lookup confusion and avoids Windows Smart App Control `os error 4551` on unsigned `.venv\Scripts\*.exe` shims.

---

## Table of Contents

1. [Prerequisites, Installation & First Launch](#1-prerequisites-installation--first-launch)
2. [Desktop Interface: General vs. Developer Mode & Shortcuts](#2-desktop-interface-general-vs-developer-mode--shortcuts)
3. [Built-In Hugging Face Models (`Models (HF)`)](#3-built-in-hugging-face-models-models-hf)
4. [Workspaces, `sqlite-vec` Storage, Ingestion, Versioning & OCR](#4-workspaces-sqlite-vec-storage-ingestion-versioning--ocr)
5. [Chat Modes, CiteFix, Visual PDF Inspector, Memory & Charts](#5-chat-modes-citefix-visual-pdf-inspector-memory--charts)
6. [Agent Tools, Read-Only DuckDB SQL, Templates & Batch Extraction](#6-agent-tools-read-only-duckdb-sql-templates--batch-extraction)
7. [Self-Improving Loop, 4-Pillar Benchmarks & 8 GB VRAM Tuning](#7-self-improving-loop-4-pillar-benchmarks--8-gb-vram-tuning)
8. [Nullis Pro Commercial Suite Guide](#8-nullis-pro-commercial-suite-guide)
9. [Complete CLI Reference & Troubleshooting](#9-complete-cli-reference--troubleshooting)

---

## 1. Prerequisites, Installation & First Launch

### System Prerequisites
- **Operating System:** Windows 11 (recommended for Desktop, Explorer right-click integration & DPAPI Vault) or Linux (`ubuntu-latest` verified; install `libgl1` and `libglib2.0-0` on headless Ubuntu/Debian if RapidOCR OpenCV is used).
- **Python:** System **Python 3.12+** (tested on Python 3.12 and 3.14).
- **Package Manager:** [`uv`](https://docs.astral.sh/uv/) (`powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`).
- **Core Runtime Stack (installed automatically via `uv sync`):** `duckdb>=1.2.0`, `sqlite-vec>=0.1.6`, `onnxruntime`, `tokenizers`, `huggingface-hub`, `rapidocr-onnxruntime`, `pymupdf4llm`, `openpyxl`, `python-docx`, `python-pptx`, `rank-bm25`, `fastapi`, `pywebview`, `pystray`, `cryptography>=43.0.0`.
- **Hardware:** 8 GB+ RAM (16 GB recommended). An 8 GB VRAM GPU runs 4B–7B chat models comfortably at `num_ctx=8192`; CPU pure-ONNX embeddings + CPU ONNX reranking eliminate VRAM swapping on 8 GB cards.

### Step 1: Clone & Bootstrap Nullis on Windows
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

### Step 2: Launch Desktop App (Single-Instance)
```powershell
# Native PyWebView desktop window + tray icon (closing X exits cleanly)
.\.venv\Scripts\python.exe -m rag_agent desktop

# Hide to system tray instead of exiting when clicking X
.\.venv\Scripts\python.exe -m rag_agent desktop --minimize-to-tray

# Browser UI only (http://127.0.0.1:8420)
.\.venv\Scripts\python.exe -m rag_agent desktop --browser
```

Nullis enforces a single-instance lock per port (`8420`): launching the app while it is already running brings the open window to the foreground instead of spawning a second tray icon or server.

Optional Windows shortcuts & Explorer menu:
- **Start Menu & Desktop Shortcuts:** `powershell -ExecutionPolicy Bypass -File .\scripts\create_shortcuts.ps1`
- **Quick Launch Script:** `powershell -ExecutionPolicy Bypass -File .\launch_app.ps1`
- **Explorer Right-Click `"Add to Nullis"`:** `.\.venv\Scripts\python.exe -m rag_agent win-setup`

---

## 2. Desktop Interface: General vs. Developer Mode & Shortcuts

Nullis serves a minimalist **Auto / Light / Dark** interface on `http://127.0.0.1:8420`.

### General Mode (Default) vs. Developer Mode
- **General Mode (Default):** Hides technical parameters and tuning views, presenting clean hardware-safe presets (**Balanced**, **Fast & Lightweight**, **Deep Research**), simple toggles, model/template pickers, **Models (HF)**, and Pro tools without clutter.
- **Developer Mode:** Switch anytime in **Settings** (`ui_mode = "developer"`) or via `Ctrl+K` Command Palette to unlock full context/chunk/OCR parameters, Retrieval Debugger, **Benchmarks**, **Self-Improve (HF)**, and **Templates & Admin**.

### Views Overview

| View | Availability | Purpose |
| --- | :---: | --- |
| **Chat** | All Modes | Cited streaming Q&A, **Workspace RAG / General / Data Analyst** switch, **Trust Score** + **CiteFix** badges, **User Memory** drawer, inline SVG charts, visual PDF Source Inspector, saved sessions & Art. 50 signed exports |
| **Knowledge Base** | All Modes | Workspace management (create/activate/delete), drag-and-drop upload, OCR/Vision/Contextual/Late Chunking toggles, Watchdog sync status, indexed files, and (Dev Mode) Retrieval Debugger |
| **Models (HF)** | All Modes | Built-in Hugging Face GGUF Model Hub, live HF repo search, custom quant selector + hardware fit badges, `llama-server` backend installer (`CUDA`/`Vulkan`/`Metal`/`CPU`), and `Switch Back to Ollama` |
| **Batch Extract** | All Modes | Structured schema extraction across all active documents in a workspace into CSV |
| **Review Matrix** *(Pro)* | Pro (Active) | Accelerated multi-document extraction playbooks (ONNX pre-filtering & prefix cache reuse), custom column/rule editor, live SSE cell grid, quote/page inspector, styled `.xlsx`/`.docx`/`.csv` exports |
| **Reconcile & Diff** *(Pro)* | Pro (Active) | Cross-modal prose-vs.-DuckDB ledger audit (including FinBalance accounting identity checks) and temporal `v1 -> v2` or two-document clause diffing |
| **Pro Suite** *(Pro / Upgrade)* | All Modes | Ed25519 license activation + **Pause/Restore Community Preview**, **AES-256-GCM Encrypted Vault** controls, Vertical Templates overview, and PII Redaction / Pseudonymization previewer |
| **Settings** | All Modes | General presets vs. Developer parameter form, Ollama/HF/OpenAI-Compat switching, CPU ONNX & OCR presets, **Ollama KV Cache** tuning, **Reconnect**, and Theme |
| **Self-Improve (HF)** | Developer Mode | Inspect 👍/👎 & corrected answers and export restraint-safe GRPO / SEAL / ShareGPT / Alpaca / OpenAI / SFT / DPO ZIP bundles for Unsloth |
| **Benchmarks** | Developer Mode | Displays the verified `v0.2.2` performance baseline (`eval/results_performance.json`) and runs live single-file ablations or the **4-Pillar Public Suite** (`FRAMES`, `Legal`, `FinanceBench`, `KramaBench`) |
| **Templates & Admin** | Developer Mode | Domain templates, Windows Explorer integration, SHA-256 audit log viewer/verifier/exporter, license management & update checker |
| **User Guide** | All Modes | Searchable, filterable in-app documentation hub with quick-jump buttons and copyable CLI recipes |

### Global Keyboard Shortcuts
- **`Ctrl + K`**: Open the **Command Palette** (jump to views, switch workspaces, switch General/Developer mode, reconnect AI provider, toggle theme)
- **`Ctrl + B`**: Collapse or expand the sidebar
- **`Ctrl + Shift + L`**: Cycle theme (`Auto` -> `Light` -> `Dark`)

---

## 3. Built-In Hugging Face Models (`Models (HF)`)

If Ollama is not installed or is offline, Nullis can download and run GGUF models completely inside the app via its managed `llama-server` integration.

1. Open **Models (HF)** in the sidebar.
2. **Engine Setup (`llama-server`):** Choose `Auto Backend` (or explicitly `CUDA`, `Vulkan`, `Metal`, or `CPU`) and click **Install Engine**.
   - In **Microsoft Store (MSIX)** builds, the Vulkan `llama-server` runtime is pre-bundled inside the package and in-app runtime downloads are disabled automatically to comply with Microsoft Store Policy 10.2.3.
3. **Download a Model:**
   - Pick a curated GGUF model (or type a query in **Search Hugging Face Hub** / enter any `owner/repo` in **Custom Repo** and click **Inspect Quants**).
   - Nullis inspects all `.gguf` files in the repo and calculates hardware fit (`Recommended`, `Fits GPU`, `Tight`, `Too Large`) against your detected GPU VRAM and System RAM.
   - If a repo is gated (e.g., Llama / Gemma terms), paste your read-only `HF_TOKEN` in the token card before downloading.
4. **Activate & Automatic Embedding Fallback:**
   - Click **Use Model** on any downloaded `.gguf`.
   - If your workspace uses `embed_provider = "ollama"` on an empty workspace while Ollama is offline, Nullis automatically switches embeddings to CPU pure-ONNX (`nomic-ai/nomic-embed-text-v1.5`) so you can index documents immediately with zero external dependencies.
5. **Switching Back to Ollama:**
   - Click **Switch Back to Ollama** at the top of **Models (HF)**. Nullis stops `llama-server`, switches `provider` to `ollama`, and automatically replaces any `.gguf` filename in `llm_model` with a valid installed Ollama chat model.

---

## 4. Workspaces, `sqlite-vec` Storage, Ingestion, Versioning & OCR

Nullis isolates data into named **workspaces** (such as `default`, `legal`, or `research`).

### Single-File `sqlite-vec` Vector Storage (`store.db`)
- Each workspace stores documents, chunks, page hashes, and L2-normalized float32 embeddings inside `index/<workspace>/store.db` using `sqlite-vec` (`vec_chunks`).
- Deletion and updates run in **O(k)** per document without rewriting a full matrix; older `embeddings.npy` workspaces migrate transparently on open. When SQLite extension loading is disabled in custom builds, Nullis falls back safely to atomic `embeddings.npy` cosine search.

### Supported Formats & Deterministic Spreadsheet Chunking
- **Documents:** `.pdf`, `.docx`, `.pptx`
- **Spreadsheets & Structured Data:** `.csv`, `.xlsx` (plus `.xlsm` supported by `query_table`)
- **Text & Markdown:** `.md`, `.txt`
- **Spreadsheet Schema Summary:** Every `.csv` and `.xlsx` starts with a `Dataset Summary` chunk recording exact row counts, column counts, and non-null counts before row-aligned record chunks.

### Temporal Document Superseding & Late Chunking
- **Temporal Revision Tracking:** Re-uploading or ingesting an updated version of a document archives superseded chunks (`archived = 1`, increments `version`) so outdated clauses never pollute vector search, CiteFix, Batch Extract, or Pro Review Matrix while preserving prior versions in `/api/workspaces/{name}/documents/{doc_id}/versions`.
- **Late Chunking:** Enable `enable_late_chunking` in **Knowledge Base** / **Settings** to compute contextualized token pooling across longer document spans prior to final chunk splitting.

### OCR Presets, Delta Sync & Watchers
1. **OCR Engines:** CPU `rapidocr` (default, zero VRAM), Ollama `ibm/granite-docling:258m` (DocTags/OTSL tables to Markdown), or Ollama `glm-ocr` (invoices & structured forms). Even when your chat provider is `huggingface` or `openai_compatible`, Ollama OCR routes cleanly to your configured `ollama_host`.
2. **Vision (`--vision`) & Contextual (`--contextual`):** Generate multimodal captions for embedded figures (`qwen2.5vl`) or short contextual summaries per chunk during ingestion.
3. **Per-File & Per-Page Delta Indexing (`--prune`, Watchdog):** Watchdog skips unchanged files (`skipped_events`) and preserves dirty hashes if the encrypted vault is locked; `document_pages` skips unchanged PDF pages (`pages_skipped` vs. `pages_indexed`).

---

## 5. Chat Modes, CiteFix, Visual PDF Inspector, Memory & Charts

### 3-Mode Chat Switch (`Workspace RAG` / `General` / `Data Analyst`)
1. **Workspace RAG (Default):** Strict document/table grounding with clickable `[filename, p.X]` citations.
2. **General:** Works on empty workspaces (`0` files) for drafting, coding, debugging, summarizing, and saving preferences (`memory.db`).
3. **Data Analyst:** Prioritizes read-only DuckDB SQL (`query_table`), schema discovery, Python calculations, and monochrome SVG charts.

### CiteFix Verification, Trust Score & Visual PDF Page Preview
- **CiteFix & Conformal Trust Score:** Completed grounded responses show deterministic claim verification (`Verified X/Y citations` or `unverified citation(s)`), fuse retrieval margin, CiteFix support, logprobs, and optional neural span checks into a calibrated **Verified / Verify / Abstain** Trust Score (`POST /api/chat/verify-spans`).
- **Source Inspector & PDF Preview:** Click any inline `[filename, p.X]` pill (works seamlessly even when filenames contain `&`, such as `R&D_Report.pdf`) to inspect the chunk text, rerank score bar, DocTags bounding-box highlights, and rendered PDF page image (`GET /api/workspaces/{name}/documents/{doc_id}/page/{page}/preview`). *(Note: PDF page preview is cleanly unavailable while the encrypted vault is locked.)*

### EU AI Act Art. 50 Export Provenance & Read-Only Local MCP Server
- **Cryptographic Export Verification:** Sign exported `.md`, `.docx` (`customXml/nullis_provenance.json`), and `.pdf` threads with Ed25519 keys, inspect assessor output paths via `GET /api/compliance/output-path-map`, and verify offline via `nullis verify-export <file>`.
- **Hardened Read-Only Local MCP Server:** Launch `nullis mcp --transport stdio` (or `--transport http --port <port> --token <bearer>` bound strictly to `127.0.0.1`) to expose read-only tools (`search_documents`, `exact_text_search`, `query_table`, `list_documents`) protected by SHA-256 tool schema pins and OWASP MCP08 audit logging.

### Persistent User Memory, Inline SVG Charts & Session Exports
- Open the **Memory** drawer in Chat (or ask the assistant in General/Analyst modes via `save_user_memory`) to manage entries in `index/memory.db`.
- Replies with fenced ```` ```chart ```` JSON render interactive monochrome SVG charts (`bar`, `horizontal_bar`, `line`, `area`, `pie`, `donut` — including single-slice 100% charts) with **Copy CSV** and **Download SVG**.
- Threads persist in `index/chats.db` with search, bookmarks, **Copy** / **Regenerate** (available even on ephemeral responses when the vault is locked), and exports to `.md`, `.docx`, or `.pdf`.

---

## 6. Agent Tools, Read-Only DuckDB SQL, Templates & Batch Extraction

### Built-In 8-Tool Research Loop
1. `search_documents(query, top_k)` — Hybrid `sqlite-vec` + `BM25Okapi` + RRF + ONNX reranking
2. `read_surrounding_context(doc_id, chunk_index, window)` — Expands adjacent chunks across page/table breaks
3. `exact_text_search(pattern)` — Exact case-insensitive substring or regex lookup for error codes and IDs
4. `list_documents()` — Lists active indexed files and registered `duckdb_tables`
5. `query_table(sql, max_rows)` — Single-statement read-only DuckDB SQL over `.csv`/`.xlsx`/`.xlsm` (`enable_external_access = false`, 5s timeout, `max=500` rows)
6. `run_python_calc(code)` — AST-filtered isolated `python -I` math evaluator
7. `web_search(query, max_results)` — Opt-in DuckDuckGo search (`enable_web_search = false` by default)
8. `save_user_memory(content, category, key)` — Persists cross-session user memory (`General` / `Data Analyst`)

### Templates & Batch Extraction
- **Community Templates (`Nullis`):** `general`, `engineering`.
- **Batch Extract:** Extract consistent comma-separated fields across every active document in a workspace into CSV (`extract` CLI or **Batch Extract** tab).

---

## 7. Self-Improving Loop, `v0.2.2` Benchmarks & 8 GB VRAM Tuning

- **Restraint-Safe GRPO/SEAL Self-Improvement (`Self-Improve (HF)` / `finetune-export`):** Rate messages (`1–5` stars), record expected corrections, and export bundles defaulting to verifiable-reward **GRPO** with **SEAL** atomic study edits (`seal_study_edits.jsonl`), automatic PII scrubbing, benchmark prompt hash decontamination (`eval/` + `eval/pillars/`), and restraint balance warnings.
- **Evaluations, 4-Pillar Suite & `v0.2.2` Verified Performance:** Run custom benchmark JSON sets, the built-in **4-Pillar Suite** (`FRAMES`, `Legal`, `FinanceBench`, `KramaBench`), or the full reproducible suite via `.\.venv\Scripts\python.exe scripts\run_benchmarks.py` -> [eval/results_performance.json](../eval/results_performance.json) (surfaced inside the **Benchmarks** tab). Measured `v0.2.2` results (`qwen3.5:4b`, `think=False`, `rag_mode=direct`, `cross-encoder/ettin-reranker-32m-v1`): **100.0%** Retrieval Recall@5 (`MRR@5 = 1.000`), **100.0%** Sample QA Answerable Keyword Accuracy (vs. **31.9%** raw baseline), **100.0%** Unanswerable Refusal Accuracy (`0` hallucinations), **75.0%** 4-Pillar Avg Pass Rate (**100.0%** on KramaBench), and sub-millisecond (`0.041 ms`) CiteFix + Trust Score calibration.
- **Zero-VRAM CPU Embeddings & KV Cache Auto-Tuning:** Keep Ollama/GGUF chat weights pinned in 8 GB GPU VRAM by setting `embed_provider = "onnx"` and `reranker_device = "cpu"`. On Ollama, setting `OLLAMA_FLASH_ATTENTION=1` and `OLLAMA_KV_CACHE_TYPE=q8_0` (or `q4_0`) lets **Settings** safely unlock `16K–32K` context (`recommended_num_ctx`) while preventing CUDA crash `0xc0000409`.

---

## 8. Nullis Pro Commercial Suite Guide

When the **`Nullis-Pro`** plugin is installed alongside Nullis:

### Activating or Previewing Pro
1. Open **Pro Suite** (labeled **Upgrade / Pro** until activated).
2. Paste your `NULLIS2.<payload>.<sig>` license key and click **Activate**.
3. Use **Pause Pro (Preview Community)** anytime to test Community mode safely, and **Restore Pro License** to resume Pro (`Forget Saved Key` removes the local backup after confirmation).

### Multi-Document Review Matrix
1. Open **Review Matrix** and pick a built-in playbook (**Legal MSA**, **Finance Invoice**, etc.) or create your own columns and risk rules (`+ Add Column` / **Save Playbook**).
2. Select target documents from the active workspace and click **Run Review Matrix**.
3. Watch cells stream live into the comparison grid (`OK`, `Risk`, `Missing`), click any cell to inspect its verbatim quote, page number, and rationale, and export styled **`.xlsx`**, **`.docx`**, or **`.csv`** reports.

### Cross-Modal Ledger Reconciliation & Temporal Clause Diff (`Reconcile & Diff`)
1. Open **Reconcile & Diff** (unlocked automatically when your `Nullis Pro` license is active).
2. Under **Prose vs. Tables (Ledger Audit)**, click **Run Ledger Audit** to check narrative numbers from indexed PDFs/DOCX against DuckDB CSV/XLSX totals across 5 deterministic states (`verified`, `numeric_discrepancy`, `contradicted`, `period_unit_mismatch`, `unverified`) and verify FinBalance debit/credit balance identities.
3. Under **Temporal Clause Diff**, choose either **Document Version History** (`archived = 1 -> active`) or **Compare Two Separate Documents** to inspect clause-by-clause similarity and material risk shifts.

### AES-256-GCM Encrypted Workspace Vault
1. In **Pro Suite -> Encrypted Vault**, choose:
   - **Windows DPAPI (Automatic):** Bound seamlessly to your Windows user profile, or
   - **Custom Passphrase (Scrypt):** Encrypted with a user passphrase (minimum 6 characters).
2. Set an **Auto-Lock Timer** (default 15 minutes of inactivity) and click **Lock Vault Now** whenever needed.
3. While locked (`HTTP 423`), all workspace DBs are sealed on disk as `.db.nlsv` and unencrypted workspace/matrix/audit writes are blocked. Even if your Pro license later expires or is paused, **Community Unlock** lets you decrypt your own `.db.nlsv` files anytime.

### Automatic PII Redaction, Pseudonymization, IT Policies & Compliance Audit Exports
- **PII Redaction & Reversible Pseudonymization:** Automatically redacts emails, phones, SSNs, credit cards, and identifiers before LLM inference (`before_llm_request`) and before exports (`before_export`), with optional reversible fail-closed session pseudonymization (`PseudonymizationVault`), confidential banners on exported Matrix spreadsheets/docs, and an interactive previewer in **Pro Suite**.
- **IT Governance Policies:** Administrators can deploy `policy.json` or Windows Registry policies to enforce `allowed_models`, restrict web/Python tools, block external endpoints, or require vault/redaction compliance.
- **Compliance Audit Exports:** Export SHA-256 hash-chained `audit.db` logs to CSV or signed verification JSON (`Templates & Admin` -> Export CSV/JSON or `audit export`).

---

## 9. Complete CLI Reference & Troubleshooting

### CLI Summary
- `desktop [--browser] [--no-watch] [--minimize-to-tray]`, `serve [--host] [--port] [--no-watch]`
- `status`, `models`, `init-samples`, `ingest`, `sync`, `search`, `query`, `chat`
- `extract`, `verify-export`, `mcp [--transport stdio|http]`
- `eval`, `benchmark-pillars`, `finetune-export`, `quick-add`, `win-setup`, `check-updates`
- `workspace {list,create,use,delete,watch,unwatch}`
- `config {path,show,set,reset}`
- `audit {list,verify,export}`
- `license {status,activate,keygen,issue}`

### Troubleshooting

| Issue | Resolution |
| --- | --- |
| **Clicking `X` hides to tray vs. exits** | Starting in `v0.2.1`, clicking `X` exits cleanly by default. Use `--minimize-to-tray` if you want background tray minimization. Relaunching focuses the open instance. |
| **Smart App Control blocks `.venv\Scripts\*.exe` (`os error 4551`)** | Always run `.\.venv\Scripts\python.exe -m rag_agent ...` with leading `.\`, or sign release binaries per [SIGNING_AND_RELEASE.md](SIGNING_AND_RELEASE.md). |
| **Ollama offline or switching back from HF `.gguf`** | Click **Reconnect** in the sidebar/Settings or **Switch Back to Ollama** in **Models (HF)** (automatically clears `.gguf` from `llm_model`), or stay offline with **Models (HF)** + CPU ONNX embeddings. |
| **HTTP `423 Vault Locked` errors** | Unlock the vault in **Pro Suite** (**Unlock Vault** / **Unlock My Data Now**) before uploading, indexing, creating matrices, or saving chats/feedback. |
| **`EmbeddingMismatchError` after switching embedder** | Rebuild the workspace index once: `.\.venv\Scripts\python.exe -m rag_agent ingest --workspace default --force`. |
| **Ollama `exit status 0xc0000409` on 8 GB VRAM** | Use `embed_provider = "onnx"`, `reranker_device = "cpu"`, keep `num_ctx = 8192`, or enable `OLLAMA_FLASH_ATTENTION=1` + `OLLAMA_KV_CACHE_TYPE=q8_0`. |
| **Scanned PDFs miss tables or values** | Enable OCR (`--ocr --force`), or switch `ocr_engine = "ollama"` with `ibm/granite-docling:258m` or `glm-ocr`. |
