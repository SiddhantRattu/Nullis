<p align="left">
  <img src="assets/nullis-icon.svg" alt="Nullis" width="56" height="56">
</p>

# Nullis User Guide (`v0.2.5`)

Welcome to **Nullis (`v0.2.5`)** — a 100% free, open-source (`Apache-2.0`), local-first agentic Hybrid RAG desktop workbench and CLI suite built by **Siddhant Rattu**. Run completely offline using either the **built-in Hugging Face GGUF Model Hub (`llama-server`)** or **Ollama** (or connect **Nullis Apex Geo** in the toggleable **Nullis Geo** section), backed by single-file `sqlite-vec` + `FTS5` / quantized shortlist cascade retrieval, read-only embedded DuckDB SQL analytics, pure-ONNX cross-encoder reranking (`cross-encoder/ettin-reranker-32m-v1`), **CiteFix** + conformal **Trust Score** verification, **4 specialized Chat Modes** (**General Chat** with Quick Replies, **Ask My Files**, **Spreadsheets & Charts**, and **Deep Research** with an editable human-in-the-loop plan checkpoint), deterministic anti-hallucination URL/citation guards, EU AI Act Art. 50 Ed25519 export provenance, a hardened read-only local MCP server, and clickable PDF page previews (`[filename, p.X]`).

> **In-App User Guide:** Every installation also includes an interactive **User Guide** view inside the desktop/web sidebar (available in both **General** and **Developer** modes) with instant topic search, category filters, one-click navigation buttons, and copyable CLI snippets.

> **Windows command convention:** Invoke the Python CLI from the repository root with a leading `.\` (e.g., `.\.venv\Scripts\python.exe -m rag_agent ...`). This prevents PowerShell module lookup confusion and avoids Windows Smart App Control `os error 4551` on unsigned `.venv\Scripts\*.exe` shims.

---

## Table of Contents

1. [Prerequisites, Installation & First Launch](#1-prerequisites-installation--first-launch)
2. [Desktop Interface: Warm Editorial Studio, General vs. Developer Mode & Shortcuts](#2-desktop-interface-warm-editorial-studio-general-vs-developer-mode--shortcuts)
3. [Built-In Hugging Face Models (`Models (HF)`) & Brain Picker](#3-built-in-hugging-face-models-models-hf--brain-picker)
4. [Workspaces, `sqlite-vec` Storage, Ingestion, Versioning & OCR](#4-workspaces-sqlite-vec-storage-ingestion-versioning--ocr)
5. [4 Chat Modes, Quick Replies, Anti-Hallucination Grounding, CiteFix & Deep Research](#5-4-chat-modes-quick-replies-anti-hallucination-grounding-citefix--deep-research)
6. [Agent Tools, Read-Only DuckDB SQL, Templates & Extract Info to a Spreadsheet](#6-agent-tools-read-only-duckdb-sql-templates--extract-info-to-a-spreadsheet)
7. [Self-Improving Loop, Benchmarks & 8 GB–1,000 GB Hardware Tuning](#7-self-improving-loop-benchmarks--8-gb1000-gb-hardware-tuning)
8. [Nullis Geo Section (Optional Scientific & Geospatial Mode)](#8-nullis-geo-section-optional-scientific--geospatial-mode)
9. [Complete CLI Reference & Troubleshooting](#9-complete-cli-reference--troubleshooting)

---

## 1. Prerequisites, Installation & First Launch

### System Prerequisites
- **Operating System:** Windows 11 (recommended for Desktop, MSIX Store package, Explorer right-click integration & DPAPI Vault) or Linux (`ubuntu-latest` verified; install `libgl1` and `libglib2.0-0` on headless Ubuntu/Debian if RapidOCR OpenCV is used).
- **Python:** System **Python 3.12+** (tested on Python 3.12 and 3.14).
- **Package Manager:** [`uv`](https://docs.astral.sh/uv/) (`powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`).
- **Core Runtime Stack (installed automatically via `uv sync`):** `duckdb>=1.2.0`, `sqlite-vec>=0.1.6`, `onnxruntime`, `tokenizers`, `huggingface-hub`, `rapidocr-onnxruntime`, `pymupdf4llm`, `openpyxl`, `python-docx`, `python-pptx`, `rank-bm25`, `fastapi`, `pywebview`, `pystray`, `cryptography>=43.0.0`.
- **Hardware:** Scales cleanly from **8 GB RAM / 8 GB VRAM laptops** up to **1,000 GB workstation/server memory** via **Brain Picker** hardware profiles. CPU pure-ONNX embeddings + CPU ONNX reranking eliminate VRAM swapping on 8 GB GPUs.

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

## 2. Desktop Interface: Warm Editorial Studio, General vs. Developer Mode & Shortcuts

Nullis serves a **Warm Editorial Proof Studio** interface (**Auto / Light / Dark**) on `http://127.0.0.1:8420`:
- **Chats-First Left Studio Rail:** Opens on your **Chats** list first so returning conversations stay one click away, with the **Files** scope panel in the second tab.
- **Air-Gap Shield Badge:** Live top-bar indicator confirming local-only execution (vs. when the **Web** toggle is turned on for a turn or Deep Research).
- **Interactive Tour (`Proof Tour`):** Built-in walkthrough highlighting citations, source previews, and mode controls.

### General Mode (Default) vs. Developer Mode
- **General Mode (Default):** Minimal, plain-English UI presenting clean hardware-safe **Brain Picker** profiles, simple toggles, model/template pickers, **AI Models**, and unlimited **Extract to Table**.
- **Developer Mode:** Switch anytime in **Settings** (`ui_mode = "developer"`) or via `Ctrl+K` Command Palette to unlock full context/chunk/OCR parameters, Retrieval Debugger, **Benchmarks**, **Self-Improve (HF)**, and **Templates & Admin**.

### Views Overview

| View | Availability | Purpose |
| --- | :---: | --- |
| **Chat** | All Modes | Streaming **4-Mode Switch** (**General Chat** default, **Ask My Files**, **Spreadsheets & Charts**, **Deep Research** with editable plan checkpoint), **Quick Replies**, follow-up steer chips, **Trust Score** + **CiteFix** badges, **User Memory** drawer, interactive SVG charts, visual PDF Source Inspector, **Evidence Locker**, & Art. 50 signed exports |
| **Knowledge Base (`My Files`)** | All Modes | Workspace/Project management (create/activate/delete), drag-and-drop upload, OCR/Vision/Contextual/Late Chunking toggles, Watchdog sync status, indexed files, and (Dev Mode) Retrieval Debugger |
| **Models (HF) (`AI Models`)** | All Modes | Built-in Hugging Face GGUF Model Hub, live HF repo search, custom quant selector + **Brain Picker** hardware fit badges (`8 GB`–`1,000 GB`), `llama-server` backend installer (`CUDA`/`Vulkan`/`Metal`/`CPU`, `--mmproj`), and `Switch Back to Ollama` |
| **Batch Extract (`Extract to Table`)** | All Modes | Structured schema extraction across all active documents in your workspace into downloadable CSV tables |
| **Nullis Geo** | All Modes | Toggleable On/Off scientific & geospatial suite (`enable_nullis_geo`), Five-Pillar workflows, `-9999` sentinel QA/QC, Watershed Sample Lab, and local **Nullis Apex Geo** checkpoint bridge |
| **Settings** | All Modes | Hardware **Brain Picker** & General presets vs. Developer parameter form, Ollama/HF/OpenAI-Compat switching, CPU ONNX & OCR presets, **Ollama KV Cache** tuning, **Reconnect**, and Theme |
| **Self-Improve (HF)** | Developer Mode | Inspect 👍/👎 & corrected answers and export restraint-safe GRPO / SEAL / ShareGPT / Alpaca / OpenAI / SFT / DPO ZIP bundles for Unsloth |
| **Benchmarks** | Developer Mode | Displays the verified `v0.2.2` performance baseline (`eval/results_performance.json`) and runs live single-file ablations or the **4-Pillar Public Suite** (`FRAMES`, `Legal`, `FinanceBench`, `KramaBench`) |
| **Templates & Admin** | Developer Mode | Domain templates, Windows Explorer integration, and SHA-256 audit log viewer/verifier |
| **User Guide** | All Modes | Searchable, filterable in-app documentation hub with quick-jump buttons and copyable CLI recipes |

### Global Keyboard Shortcuts
- **`Ctrl + K`**: Open the **Command Palette** (jump to views, switch workspaces, switch General/Developer mode, reconnect AI provider, toggle theme)
- **`Ctrl + B`**: Collapse or expand the sidebar
- **`Ctrl + Shift + L`**: Cycle theme (`Auto` -> `Light` -> `Dark`)

---

## 3. Built-In Hugging Face Models (`Models (HF)`) & Brain Picker

If Ollama is not installed or is offline, Nullis can download and run GGUF models completely inside the app via its managed `llama-server` integration.

1. Open **Models (HF)** (**AI Models**) in the sidebar.
2. **Engine Setup (`llama-server`):** Choose `Auto Backend` (or explicitly `CUDA`, `Vulkan`, `Metal`, or `CPU`) and click **Install Engine**.
   - In **Microsoft Store (MSIX)** builds, the Vulkan `llama-server` runtime is pre-bundled inside the package and in-app runtime downloads are disabled automatically to comply with Microsoft Store Policy 10.2.3.
3. **Download a Model & Check Hardware Fit:**
   - Pick a curated GGUF model (or type a query in **Search Hugging Face Hub** / enter any `owner/repo` in **Custom Repo** and click **Inspect Quants**).
   - Nullis inspects all `.gguf` files (plus vision `--mmproj` projectors) and computes hardware fit (`Recommended`, `Fits GPU`, `Tight`, `Too Large`) across **8 GB–1,000 GB** system profiles.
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
- Quantized shortlist tables (`vec_bit` / `vec_int8`) accelerate initial candidate selection before exact float32 rescoring, while deletions and updates run in **O(k)** per document. Older `embeddings.npy` workspaces migrate transparently on open.

### Supported Formats & Deterministic Spreadsheet Chunking
- **Documents:** `.pdf`, `.docx`, `.pptx`
- **Spreadsheets & Structured Data:** `.csv`, `.xlsx` (plus `.xlsm` supported by `query_table`)
- **Text & Markdown:** `.md`, `.txt`
- **CSV `NA` & Missing-Value Typing:** DuckDB ingestion automatically treats `''`, `'NA'`, `'N/A'`, `'NaN'`, `'null'`, `'NULL'`, and `'-'` as SQL `NULL` so numeric columns type cleanly as `DOUBLE`/`BIGINT` rather than `VARCHAR`.
- **Spreadsheet Schema Summary:** Every `.csv` and `.xlsx` starts with a `Dataset Summary` chunk recording exact row counts, column counts, and non-null counts before row-aligned record chunks.

### Temporal Document Superseding & Late Chunking
- **Temporal Revision Tracking:** Re-uploading or ingesting an updated version of a document archives superseded chunks (`archived = 1`, increments `version`) so outdated clauses never pollute vector search, CiteFix, or Batch Extract while preserving prior versions in `/api/workspaces/{name}/documents/{doc_id}/versions`.
- **Late Chunking:** Enable `enable_late_chunking` in **Knowledge Base** / **Settings** to compute contextualized token pooling across longer document spans prior to final chunk splitting.

### OCR Presets, Delta Sync & Watchers
1. **OCR Engines:** CPU `rapidocr` (default, zero VRAM), Ollama `ibm/granite-docling:258m` (DocTags/OTSL tables to Markdown), or Ollama `glm-ocr` (invoices & structured forms). Even when your chat provider is `huggingface` or `openai_compatible`, Ollama OCR routes cleanly to your configured `ollama_host`.
2. **Vision (`--vision`) & Contextual (`--contextual`):** Generate multimodal captions for embedded figures (`qwen2.5vl`) or short contextual summaries per chunk during ingestion.
3. **Per-File & Per-Page Delta Indexing (`--prune`, Watchdog):** Watchdog skips unchanged files (`skipped_events`); `document_pages` skips unchanged PDF pages (`pages_skipped` vs. `pages_indexed`).

---

## 5. 4 Chat Modes, Quick Replies, Anti-Hallucination Grounding, CiteFix & Deep Research

Nullis provides a **4-Mode Chat Switch** directly above the composer (persisted via `nullis.assistantMode` with balanced 2×2 starter prompts in General Chat):

### 1. General Chat *(Default)*
- **Workspace File Isolation:** Never pulls saved workspace files behind your back—it reads **only** files/images you explicitly attach to the message (`POST /api/chat/attachments/parse`, clipboard `Ctrl+V` paste, or drag-and-drop), while keeping attached-file turns **CaMeL-isolated** from live web search and auto-memory. (To search indexed workspace files, switch to **Ask My Files**.)
- **Quick Replies (`_effective_think`):** Even when **Thinking** is enabled globally, General Chat automatically skips hidden reasoning (`think=False`) on greetings, capability/meta questions, and concise conversational or drafting turns (<= 20 / <= 18 words without coding/comparison/step-by-step math cues) for instant 1–2s replies, while preserving full `think=True` reasoning on debugging, architecture, comparisons, and attached files.
- **Opt-In Live Web Toggle:** Turn **Web** on in the composer bar for ONNX-reranked live web search with freshness publication dates and built-in weather lookup (Open-Meteo).

### 2. Ask My Files *(Workspace RAG)*
- **Strict Workspace Grounding & Smart Auto-Scope:** Searches only your active workspace documents (or scoped `#Files` selection), auto-resolving natural file/topic references when applicable.
- **CiteFix Auto-Attribution & Conformal Trust Score:** Verifies numbers, units, dates, and entities against matched chunks on cited pages (`Verified X/Y citations`), fusing retrieval margin, CiteFix support, logprobs, and neural span checks into **Verified / Verify / Abstain** (`Verified in your files` / `Double-check source`).
- **Source Inspector & PDF Preview:** Click any inline `[filename, p.X]` badge to view chunk text, rerank score, DocTags bounding-box highlights, and rendered PDF page previews.

### 3. Spreadsheets & Charts *(Data Analyst)*
- **DuckDB-First Tooling:** Pre-injects workspace table names and columns, prioritizes read-only DuckDB `query_table` SQL (omitting fuzzy `search_documents` when structured tables exist so rankings and sums never mix prose guesses), uses `run_python_calc` for exact derived statistics, and enforces strict numeric sorting (`TRY_CAST` + `NULLS LAST`).
- **Automatic XML Tool-Call Recovery & Clean Charts:** Handles small-model malformed XML tool calls via `ToolCallParseError` single-retry (`temperature=0.0`) + direct schema-injected fallback, avoids blank post-tool synthesis (`think=False` + tabular summary fallback), hides raw JSON inside an animated **"Building visualization..."** indicator until rendered, and outputs interactive SVG charts (`bar`, `horizontal_bar`, `line`, `area`, `pie`, `donut`) with **Copy CSV** and **Download SVG**.

### 4. Deep Research *(Plan → Approve → Execute → Synthesize)*
- **Transparent Editable Plan:** Generates a multi-step web and/or local research plan (`quick` / `standard` / `deep`) you can edit, add/remove sub-questions on, or **Cancel** mid-stream with instant stop and partial report preservation.
- **CaMeL Two-Phase Isolation & Rich Connectors:** Runs all outbound Web Track queries (DuckDuckGo, Hacker News, arXiv, GitHub) and **Deep Reflection** gap checks strictly *before* private local workspace chunks or spreadsheets enter context, followed by **ONNX web reranking**, **table-preserving page extraction**, a **Your Files vs. Live Web** delta comparison table, **Evidence Locker** re-synthesis chips, and contextual follow-ups.

### Anti-Hallucination & URL Grounding Across All 4 Modes
- **Conservative Factual Sampling:** Tuned low temperatures across General Chat intents (`greeting: 0.35`, `writing: 0.45`, `conversational: 0.2`, `meta: 0.15`, `analysis: 0.15`, `coding: 0.1`, `attached_file: 0.15`), Data Analyst (`0.1`), Ask My Files (`0.15`), and Deep Research synthesis (`<= 0.15`, `think=False`), while honoring any custom user temperature override in non-Research synthesis paths.
- **Deterministic Ungrounded-URL Guard:** Before returning any answer in **General Chat**, **Ask My Files**, **Spreadsheets & Charts**, or **Deep Research**, Nullis checks Markdown HTTP links `[label](url)` against URLs actually returned in retrieved web results, document chunks, tool outputs, attachments, or chat history, stripping invented/404 links back to plain text while leaving verified links, Markdown images, code blocks, and `[filename, p.X]` citations untouched.
- **Empty-Synthesis Protection:** Both Agent synthesis and Deep Research automatically recover with grounded table or findings summaries instead of leaving a blank message bubble.

### EU AI Act Art. 50 Export Provenance & Read-Only Local MCP Server
- **Cryptographic Export Verification:** Sign exported `.md`, `.docx` (`customXml/nullis_provenance.json`), and `.pdf` threads with Ed25519 keys, inspect output paths via `GET /api/compliance/output-path-map`, and verify offline via `nullis verify-export <file>`.
- **Hardened Read-Only Local MCP Server:** Launch `nullis mcp --transport stdio` (or `--transport http --port <port> --token <bearer>` bound strictly to `127.0.0.1`) to expose read-only tools (`search_documents`, `exact_text_search`, `query_table`, `list_documents`) protected by SHA-256 tool schema pins (`schemaPins`) and OWASP MCP08 audit logging.

### Persistent User Memory & Thread Persistence
- Open the **Memory** drawer in Chat (or ask General/Analyst modes via `save_user_memory`) to manage durable preferences in `index/memory.db` (taint-blocked when reading attachments/untrusted docs).
- Conversations, Evidence Locker snapshots, bookmarks, Copy, Regenerate, and `.md`/`.docx`/`.pdf` exports persist in `index/chats.db`.

---

## 6. Agent Tools, Read-Only DuckDB SQL, Templates & Extract Info to a Spreadsheet

### Built-In 8-Tool Loop
1. `search_documents(query, top_k)` — Hybrid `sqlite-vec` + `BM25Okapi` + RRF + ONNX reranking
2. `read_surrounding_context(doc_id, chunk_index, window)` — Expands adjacent chunks across page/table breaks
3. `exact_text_search(pattern)` — Exact case-insensitive substring or regex lookup for error codes and IDs
4. `list_documents()` — Lists active indexed files and registered `duckdb_tables`
5. `query_table(sql, max_rows)` — Single-statement read-only DuckDB SQL over `.csv`/`.xlsx`/`.xlsm` (`enable_external_access = false`, 5s timeout, `max=500` rows, CSV `NA` null-string handling)
6. `run_python_calc(code)` — AST-filtered isolated Python/`pydantic-monty` math evaluator
7. `web_search(query, max_results)` — Opt-in live web search (`enable_web_search = false` by default)
8. `save_user_memory(content, category, key)` — Persists cross-session user memory (`General` / `Spreadsheets & Charts`)

### Templates & Extract Info to a Spreadsheet
- **Built-In Templates:** `general` (balanced citation-first retrieval), `engineering` (tolerances, SLAs, error codes, SI units).
- **Extract Info to a Spreadsheet (`Extract to Table` / `nullis extract`):** Extracts structured schema fields across all active workspace documents into a clean downloadable CSV table (`evidence_pages` + verbatim values).

---

## 7. Self-Improving Loop, Benchmarks & 8 GB–1,000 GB Hardware Tuning

- **Restraint-Safe GRPO/SEAL Self-Improvement (`Self-Improve (HF)` / `finetune-export`):** Rate messages (`1–5` stars), record expected corrections, and export bundles defaulting to verifiable-reward **GRPO** with **SEAL** atomic study edits (`seal_study_edits.jsonl`), automatic PII scrubbing, benchmark prompt hash decontamination (`eval/` + `eval/pillars/`), and restraint balance warnings.
- **Verified `v0.2.2` Benchmark Baseline & 4-Pillar Suite:** Run custom benchmark JSON sets, the built-in **4-Pillar Suite** (`FRAMES`, `Legal`, `FinanceBench`, `KramaBench`), or the full reproducible suite via `.\.venv\Scripts\python.exe scripts\run_benchmarks.py` -> [eval/results_performance.json](../eval/results_performance.json) (surfaced inside Developer **Benchmarks**). Measured `v0.2.2` baseline (`qwen3.5:4b`, `think=False`, `rag_mode=direct`, `cross-encoder/ettin-reranker-32m-v1`): **100.0%** Retrieval Recall@5 (`MRR@5 = 1.000`), **100.0%** Sample QA Answerable Keyword Accuracy (vs. **31.9%** raw baseline), **100.0%** Unanswerable Refusal Accuracy (`0` hallucinations), **75.0%** 4-Pillar Avg Pass Rate (**100.0%** on KramaBench), and sub-millisecond (`0.041 ms`) CiteFix + Trust Score calibration.
- **Zero-VRAM CPU Embeddings & KV Cache Auto-Tuning:** Keep Ollama/GGUF chat weights pinned in 8 GB GPU VRAM by setting `embed_provider = "onnx"` and `reranker_device = "cpu"`. On Ollama, setting `OLLAMA_FLASH_ATTENTION=1` and `OLLAMA_KV_CACHE_TYPE=q8_0` (or `q4_0`) lets **Settings** safely unlock `16K–32K` context (`recommended_num_ctx`) while preventing CUDA crash `0xc0000409`. On high-memory machines (`64 GB–1,000 GB`), **Brain Picker** unlocks larger context windows and heavyweight GGUF quants automatically.

---

## 8. Nullis Geo Section (Optional Scientific & Geospatial Mode)

Nullis includes a dedicated **Nullis Geo** section in the sidebar that stays cleanly separated from everyday Nullis and can be turned **On** or **Off** anytime (`enable_nullis_geo`):

1. **Five-Pillar Domain Intelligence:** When enabled, Chat routes **Climate & Ecology**, **Environmental Health (`PM2.5`, nitrate, arsenic, WHO/EPA)**, **Metadata Normalization (`CF-1.8`, `STAC 1.1`, `ISO 19115`, `Darwin Core`)**, **Sensor Stream QA/QC (`-9999`/`NaN` sentinels)**, and **Geo Scripts (`GDAL/OGR`, `PyQGIS`, `GeoPandas`, `Rasterio`, `Xarray`, `PostGIS`, `R`)**.
2. **Supported Scientific Files & Sentinel Safety:** Ingest or attach `.geojson`, `.json` (STAC), `.xml` (ISO 19115/EML), `.cdl` (NetCDF `ncdump -h`), `.tsv`/`.csv`, and `.r` files. DuckDB SQL automatically treats `-9999`, `-9999.0`, `-999`, `-999.0`, `-99999`, `NaN`, and `ND` as SQL `NULL` so station averages and charts stay accurate.
3. **Nullis Apex Geo Local Bridge (`v0.3.7`):** Optionally run `python scripts/serve_apex.py --checkpoint checkpoints/nullis_apex_geo_135m/latest.pt --use-ema` locally (`http://127.0.0.1:8088/v1`) and connect in one click from **Nullis Geo**, or use any open GGUF / Ollama model in **AI Models**.
4. **Watershed Sample Lab:** Click **Load Sample Lab** inside **Nullis Geo** to ingest a watershed protocol PDF, a USGS sensor CSV with `-9999` sentinels, and a GeoJSON site map into your active workspace.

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

### Troubleshooting

| Issue | Resolution |
| --- | --- |
| **Clicking `X` hides to tray vs. exits** | Closing `X` exits cleanly by default. Use `--minimize-to-tray` if you want background tray minimization. Relaunching focuses the open instance. |
| **Smart App Control blocks `.venv\Scripts\*.exe` (`os error 4551`)** | Always run `.\.venv\Scripts\python.exe -m rag_agent ...` with leading `.\`, or sign release binaries per [SIGNING_AND_RELEASE.md](SIGNING_AND_RELEASE.md). |
| **General Chat says live web search is off** | Click the **Web** toggle below the composer box, or switch to **Deep Research** for multi-source web + local synthesis. |
| **Thinking models feel slow on simple greetings/chat** | **Quick Replies** in `v0.2.5` automatically disables hidden reasoning for greetings, capability questions, and short General Chat turns; for heavy prompts, you can also toggle **Thinking** off in the composer. |
| **Ollama offline or switching back from HF `.gguf`** | Click **Reconnect** in the sidebar/Settings or **Switch Back to Ollama** in **Models (HF)** (automatically clears `.gguf` from `llm_model`), or stay offline with **Models (HF)** + CPU ONNX embeddings. |
| **`EmbeddingMismatchError` after switching embedder** | Rebuild the workspace index once: `.\.venv\Scripts\python.exe -m rag_agent ingest --workspace default --force`. |
| **Ollama `exit status 0xc0000409` on 8 GB VRAM** | Use `embed_provider = "onnx"`, `reranker_device = "cpu"`, keep `num_ctx = 8192`, or enable `OLLAMA_FLASH_ATTENTION=1` + `OLLAMA_KV_CACHE_TYPE=q8_0`. |
| **Scanned PDFs miss tables or values** | Enable OCR (`--ocr --force`), or switch `ocr_engine = "ollama"` with `ibm/granite-docling:258m` or `glm-ocr`. |
