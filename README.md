<p align="left">
  <img src="docs/assets/nullis-icon.svg" alt="Nullis" width="64" height="64">
</p>

# Nullis — Local-First Agentic Hybrid RAG Desktop & CLI Suite

[![License](https://img.shields.io/badge/License-Apache_2.0-black.svg)](LICENSE)
[![CI](https://github.com/SiddhantRattu/Nullis/actions/workflows/ci.yml/badge.svg)](https://github.com/SiddhantRattu/Nullis/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/SiddhantRattu/Nullis?color=black&label=Release)](https://github.com/SiddhantRattu/Nullis/releases)
[![Python](https://img.shields.io/badge/Python-3.12%2B-black.svg)](pyproject.toml)
[![Local-First](https://img.shields.io/badge/Runtime-100%25_Local_%2F_Ollama_%2B_ONNX-black.svg)](docs/ARCHITECTURE.md)

**Nullis** is an offline-first, citation-grounded agentic RAG desktop application and CLI workspace engineered by **Siddhant Rattu**. It combines single-file `sqlite-vec` + `BM25Okapi` hybrid retrieval, pure-ONNX cross-encoder reranking and optional CPU pure-ONNX embeddings (zero PyTorch overhead and zero GPU VRAM swapping), read-only embedded DuckDB SQL analytics (`query_table`) over CSV/XLSX spreadsheets, multi-format parsing with next-gen local OCR (`ibm/granite-docling:258m`, `glm-ocr`, and CPU `rapidocr`), a 7-tool research agent, batch structured extraction, Unsloth fine-tuning dataset export, and tamper-evident audit logging.

> **100% local by default.** Documents, single-file vector indices, ONNX inference, DuckDB analytics, and chat history stay on your machine, with optional OpenAI-compatible remote endpoints when explicitly configured.

---

## Key Capabilities

- **Agentic 8-Tool Research Loop (`search_documents`, `read_surrounding_context`, `exact_text_search`, `list_documents`, `query_table`, `run_python_calc`, `web_search`, `save_user_memory`)**: Expands page/chunk windows, matches exact identifiers, queries CSV/XLSX files with read-only DuckDB SQL, runs sandboxed Python math, saves recurring user preferences to `memory.db`, and attaches clickable `[filename, p.X]` citations.
- **3-Mode Chat Switch (`Workspace RAG` / `General` / `Data Analyst`) + Persistent Memory & Inline Charts**:
  - **Workspace RAG Mode:** Strict citation-grounded document & spreadsheet Q&A (`[file, p.X]`).
  - **General Assistant Mode:** Works even on empty workspaces (`0` indexed files) for brainstorming, drafting emails/reports, translating, coding/debugging, and Python math, injecting editable preferences from `index/memory.db` (**Memory** drawer / `/api/memory`).
  - **Data Analyst Mode + Inline SVG Charts:** Combines read-only DuckDB SQL, Python stats, and zero-dependency monochrome SVG charts (`bar`, `horizontal_bar`, `line`, `area`, `pie`, `donut`) rendered directly in chat with one-click **Copy CSV** and **Download SVG**.
- **Single-File `sqlite-vec` Hybrid Retrieval + Delta Indexing**: Stores normalized `<f4` vectors inside `index/<workspace>/store.db` via `sqlite-vec` (`vec0` cosine metric, O(k) delete, auto-migration from `embeddings.npy`, NumPy fallback), paired with `BM25Okapi` via Reciprocal Rank Fusion (`RRF`), `BAAI/bge-reranker-v2-m3` INT8 ONNX reranking, and per-file Watchdog + per-page SHA-256 delta indexing (`document_pages`) that skips unchanged PDF pages on re-sync.
- **Zero-VRAM-Swap CPU Pure-ONNX Embeddings**: Keep your chat LLM pinned in GPU VRAM (crucial on 8 GB cards) by running INT8/quantized ONNX embeddings on CPU (`embed_provider="onnx"`):
  - `nomic-ai/nomic-embed-text-v1.5` (768-dim, INT8)
  - `onnx-community/embeddinggemma-300m-ONNX` (768-dim, quantized)
  - `onnx-community/Qwen3-Embedding-0.6B-ONNX` (1024-dim, INT8)
  - `Xenova/bge-base-en-v1.5` (768-dim, INT8)
- **Read-Only DuckDB SQL Over Spreadsheets (`query_table`)**: Auto-registers workspace `.csv`, `.xlsx`, and `.xlsm` files into in-memory DuckDB with `enable_external_access = false`, locked configuration, single-statement read-only SQL validation (`SELECT`/`WITH`/`DESCRIBE`/`SHOW`/`SUMMARIZE`/`EXPLAIN`), 5-second interrupt timeout, and strict row caps (`default=100`, `max=500`). Plus deterministic `Dataset Summary` schema headers and row-aligned chunking during ingestion.
- **Multi-Format Ingestion & Next-Gen Local OCR**: Parses `.pdf` (PyMuPDF / `pymupdf4llm`), `.docx`, `.pptx`, `.xlsx`, `.csv`, `.md`, and `.txt`. Choose between CPU `rapidocr` (zero VRAM), Ollama `ibm/granite-docling:258m` (DocTags/OTSL conversion to clean Markdown tables), or `glm-ocr` (fields & Markdown tables for scanned invoices and forms), alongside multimodal vision captioning (`--vision`) and contextual chunk prefixes (`--contextual`).
- **Modern Monochrome Desktop UI (Phases 1–7 & 9)**:
  - Native desktop window (`pywebview`) with system tray (`pystray`) or browser mode (`--browser`), backed by FastAPI at `http://127.0.0.1:8420`.
  - Minimalist **Auto / Light / Dark** monochrome design with 7 views: **Chat**, **Knowledge Base**, **Batch Extract**, **Self-Improve (HF)**, **Settings & Hardware**, **Benchmarks**, and **Templates & Admin**.
  - Drag-and-drop upload directly into Chat, segmented **Workspace RAG / General / Data Analyst** mode switch, editable **User Memory** drawer, inline monochrome SVG chart rendering, clickable inline `[file, p.X]` Source Inspector with rerank confidence bars, saved chat sessions, Markdown/DOCX/PDF export, and keyboard shortcuts (`Ctrl+K` Command Palette, `Ctrl+B` sidebar toggle, `Ctrl+Shift+L` theme cycle).
  - Automated `GET /api/hardware` check inspects `OLLAMA_FLASH_ATTENTION=1` and `OLLAMA_KV_CACHE_TYPE=q8_0`/`q4_0` (process env + Windows Registry) to safely unlock `16K–32K` context on 8 GB GPUs without CUDA crash `0xc0000409`.
- **Self-Improving Loop & True Open-Core Enterprise Features**:
  - Rate answers (`1–5` stars), record grounded corrections, run `eval` benchmarks, and export ShareGPT / Alpaca / OpenAI / SFT / DPO / GRPO datasets (`finetune-export`) for Unsloth QLoRA fine-tuning.
  - Tamper-evident SHA-256 hash-chained audit logs (`audit list`, `audit verify`, `audit export`), asymmetric **Ed25519** offline licensing (`NULLIS2.<payload>.<sig>`), and public Community domain templates (`general`, `engineering`) extensible via the private `Nullis-Pro` plugin (`legal`, `financial`, `medical`, audit exports).
  - Windows Start Menu / Desktop shortcuts (`scripts/create_shortcuts.ps1`), Explorer `"Add to Nullis"` context menu (`win-setup`), and GitHub Releases update checker (`check-updates`).

---

## Architecture Overview

```mermaid
flowchart LR
    Docs["PDF / DOCX / PPTX / XLSX / CSV / MD / TXT"] --> Ingest["PyMuPDF4LLM + Schema-Aware Tables + RapidOCR / Granite-Docling / GLM-OCR"]
    Ingest --> Index["Single-File Workspace Index: store.db (sqlite-vec vec0 + Chunks + BM25)"]
    Docs -.->|"Auto-registered CSV/XLSX"| DuckDB["Embedded Read-Only DuckDB Engine (query_table)"]
    Query["User Query (Desktop UI / CLI / FastAPI :8420)"] --> Retrieve["Hybrid Search (sqlite-vec + BM25 + RRF)"]
    Embed["CPU Pure-ONNX or Ollama Embeddings"] --> Index
    Embed --> Retrieve
    Retrieve --> Rerank["Pure ONNX Cross-Encoder Reranker (bge-reranker-v2-m3 INT8)"]
    Rerank --> Agent["7-Tool Agent Loop (Ollama / OpenAI-Compatible)"]
    Agent -->|"search_documents / read_surrounding_context / exact_text_search / list_documents"| Index
    Agent -->|"query_table (SELECT / WITH / DESCRIBE)"| DuckDB
    Agent --> Output["Cited Answer [filename, p.X] + Audit Hash Chain + Feedback Log"]
```

Deep architectural details are documented in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/Nullis_Full_Report.pdf](docs/Nullis_Full_Report.pdf).

---

## Verified Benchmark Results

Evaluated against [`eval/sample_questions.json`](eval/sample_questions.json) on a Windows 11 laptop (NVIDIA RTX 5060 8 GB VRAM, Ollama `0.40.16`, `qwen3.5:4b`, `nomic-embed-text:latest`, CPU INT8 `BAAI/bge-reranker-v2-m3`):

| Metric | Raw `qwen3.5:4b` Baseline | Nullis Hybrid RAG + ONNX Reranker |
| --- | :---: | :---: |
| Source Recall@5 (`MRR@5`) | N/A | **100.0%** (`1.000`) |
| Answerable Keyword Accuracy | 16.7% | **91.7%** |
| Inline Citation Rate (`[file, p.X]`) | 0.0% | **100.0%** |
| Unanswerable Refusal Accuracy | 0.0% | **100.0%** |

---

## Prerequisites & Quickstart

### 1. System & Software Prerequisites
- **Operating System:** Windows 11 (primary desktop target) or Linux (CI verified on `ubuntu-latest`; install `libgl1` and `libglib2.0-0` on headless Linux if using RapidOCR OpenCV dependencies).
- **Hardware:** 8 GB+ system RAM (16 GB recommended). An 8 GB VRAM NVIDIA GPU runs `qwen3.5:4b` smoothly at `num_ctx=8192`; off-loading embeddings and reranking to CPU avoids GPU VRAM swapping.
- **Python:** System **Python 3.12+** (tested on Python 3.12 in CI and Python 3.14 on Windows).
- **Package Manager:** [`uv`](https://docs.astral.sh/uv/) (recommended — installs all runtime libraries automatically from `uv.lock`: `duckdb`, `sqlite-vec`, `onnxruntime`, `tokenizers`, `rapidocr-onnxruntime`, `pymupdf4llm`, `openpyxl`, `python-docx`, `python-pptx`, `fastapi`, `pywebview`, `pystray`, `cryptography`).
- **Local Model Runtime:** [Ollama](https://ollama.com) running locally on `http://127.0.0.1:11434` (unless using an OpenAI-compatible remote/local server).

### 2. Required & Optional Ollama Models

| Purpose | Command | Required? | Notes |
| --- | --- | :---: | --- |
| **Chat / Reasoning LLM** | `ollama pull qwen3.5:4b` | Yes | Tool calling + thinking support; fits in 8 GB VRAM at `num_ctx=8192` |
| **Ollama Embeddings** | `ollama pull nomic-embed-text:latest` | Optional if using CPU ONNX | Default embedder (`embed_provider=ollama`); skip if using `embed_provider=onnx` |
| **Complex Layout OCR** | `ollama pull ibm/granite-docling:258m` | Optional | Converts PDFs with complex tables via DocTags/OTSL to Markdown |
| **Invoice / Form OCR** | `ollama pull glm-ocr` | Optional | High-accuracy structured key-value & table extraction for scanned pages |
| **Vision Captioning** | `ollama pull qwen2.5vl` | Optional | Required only when ingesting with `--vision` |

> **Tip — Zero-VRAM-Swap CPU Embeddings:** To keep your LLM pinned in GPU VRAM without Ollama swapping embedding weights, switch embeddings to CPU ONNX (first run downloads the quantized ONNX weights from Hugging Face Hub and caches them locally):
> ```powershell
> .\.venv\Scripts\python.exe -m rag_agent config set embed_provider onnx
> .\.venv\Scripts\python.exe -m rag_agent config set embed_model nomic-ai/nomic-embed-text-v1.5
> ```

### 3. Clone & Set Up (Windows 11 / PowerShell)

```powershell
git clone https://github.com/SiddhantRattu/Nullis.git
cd Nullis
```

#### Option A — Automated Windows Setup
```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\install_windows.ps1
powershell -ExecutionPolicy Bypass -File .\scripts\create_shortcuts.ps1
powershell -ExecutionPolicy Bypass -File .\launch_app.ps1
```

#### Option B — Manual `uv` Virtual Environment Setup
```powershell
uv sync --python-preference only-system
.\.venv\Scripts\python.exe -m rag_agent status
.\.venv\Scripts\python.exe -m rag_agent init-samples
.\.venv\Scripts\python.exe -m rag_agent ingest --workspace default
.\.venv\Scripts\python.exe -m rag_agent desktop
```

Confirm `Vector Backend` reports `sqlite-vec` in `status`. If switching embedding providers or models on an existing workspace, rebuild its index once with `ingest --workspace default --force`.

> **Windows Smart App Control note:** Run Python via `.\.venv\Scripts\python.exe -m rag_agent ...` with the leading `.\` rather than calling unsigned `.venv\Scripts\*.exe` shims directly, which Windows Smart App Control may block (`os error 4551`). See [docs/SIGNING_AND_RELEASE.md](docs/SIGNING_AND_RELEASE.md) for code-signing instructions.

---

## CLI Command Reference

Run any command using `.\.venv\Scripts\python.exe -m rag_agent <command>` (or `nullis <command>` when installed into an active environment):

| Command | Purpose |
| --- | --- |
| `desktop` | Launch native desktop window + system tray (`--browser` for browser tab at `http://127.0.0.1:8420`, `--no-watch` to disable watcher) |
| `serve` | Run the FastAPI backend & Web UI without native pywebview (`http://127.0.0.1:8420`) |
| `status` / `models` | Show active workspace, `Vector Backend` (`sqlite-vec` / `numpy`), embedder/reranker/OCR config, and provider models |
| `ingest` | Index documents (`--workspace`, `--force`, `--prune`, `--ocr/--no-ocr`, `--vision/--no-vision`, `--contextual/--no-contextual`) |
| `sync` | Re-ingest watched folders across workspaces |
| `search` / `query` / `chat` | Run raw hybrid search, one-shot cited Q&A, or interactive terminal chat |
| `extract` | Batch-extract comma-separated schema fields across workspace documents to CSV |
| `eval` | Run retrieval & grounded generation benchmarks (`eval/sample_questions.json`) |
| `finetune-export` | Export rated answers (`min_rating`) to ShareGPT / Alpaca / OpenAI / SFT / DPO / GRPO datasets |
| `workspace {list,create,use,delete,watch,unwatch}` | Manage isolated document workspaces and watched directories |
| `config {path,show,set,reset}` | Inspect or modify persistent JSON settings (`embed_provider`, `embed_model`, `ocr_engine`, `ocr_model`, `reranker`, `num_ctx`, `theme`, etc.) |
| `audit {list,verify,export}` | Inspect, verify SHA-256 hash chain integrity, or export audit logs |
| `license {status,activate,keygen,issue}` | Manage Ed25519 `NULLIS2` licenses (`keygen`/`issue` for vendor offline issuance) |
| `quick-add` / `win-setup` / `check-updates` | Ingest a file/folder, register Explorer `"Add to Nullis"`, or check release updates |

---

## Roadmap Status

- **Phases 1–7 & Phase 9 (Completed):** Agentic 8-tool loop with read-only DuckDB SQL (`query_table`) and persistent user memory (`save_user_memory` / `memory.db`), 3-mode Chat switch (`Workspace RAG` / `General` / `Data Analyst`) with inline monochrome SVG charts, single-file `sqlite-vec` vector index, per-file/per-page SHA-256 delta indexing, `GET /api/hardware` KV cache auto-tuning check, CPU pure-ONNX embeddings + pure-ONNX reranker, next-gen OCR presets (`rapidocr`, `ibm/granite-docling:258m`, `glm-ocr`), deterministic CSV/XLSX schema headers & row-aligned chunking, native desktop app & tray, monochrome Auto/Light/Dark UI, batch extraction, Unsloth dataset export, workspace isolation & watcher, hash-chained audit logs, Ed25519 licensing, True Open-Core split (`Nullis-Pro`), and Windows packaging scripts.
- **Phase 8 (Deferred / Future):** External MCP tool connectors and optional cloud connectors.

---

## Documentation & Project Files

| Document | Description |
| --- | --- |
| [docs/USER_GUIDE.md](docs/USER_GUIDE.md) | Complete end-user & power-user manual (Prerequisites, Desktop UI, DuckDB SQL, CPU ONNX Embeddings, OCR Presets, CLI, Licensing) |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | System internals, `sqlite-vec` hybrid index layout, pure-ONNX pipeline, DuckDB tool sandbox, and agent architecture |
| [docs/Nullis_Full_Report.pdf](docs/Nullis_Full_Report.pdf) | Multi-page technical, benchmark & commercialization report PDF |
| [docs/SIGNING_AND_RELEASE.md](docs/SIGNING_AND_RELEASE.md) | Release builds, SHA-256 checksums, Windows signing, and Ed25519 key workflows |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Contribution guidelines, development setup, and offline test instructions |
| [CHANGELOG.md](CHANGELOG.md) | Release history and phase changelog |
| [LICENSE](LICENSE) & [NOTICE](NOTICE) | Apache License 2.0 & third-party attribution |

---

## Development & Testing

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
powershell -ExecutionPolicy Bypass -File .\scripts\build_release.ps1
```

Offline test coverage includes **34** unit & FastAPI integration tests across Phases 1–9 (no GPU or running Ollama required). CI runs automatically on **Windows (`windows-latest`)** and **Ubuntu (`ubuntu-latest`)** via [`.github/workflows/ci.yml`](.github/workflows/ci.yml), and tagged releases (`v*.*.*`) trigger [`.github/workflows/release.yml`](.github/workflows/release.yml).

## License

Licensed under the **Apache License, Version 2.0**. Copyright © 2026 **Siddhant Rattu**. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
