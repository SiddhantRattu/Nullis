<p align="left">
  <img src="docs/assets/nullis-icon.svg" alt="Nullis" width="64" height="64">
</p>

# Nullis — Local-First Agentic Hybrid RAG Desktop & CLI Suite

[![Version](https://img.shields.io/badge/Version-0.2.6-black.svg)](CHANGELOG.md)
[![License](https://img.shields.io/badge/License-Apache_2.0-black.svg)](LICENSE)
[![CI](https://github.com/SiddhantRattu/Nullis/actions/workflows/ci.yml/badge.svg)](https://github.com/SiddhantRattu/Nullis/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/SiddhantRattu/Nullis?color=black&label=Release)](https://github.com/SiddhantRattu/Nullis/releases)
[![Python](https://img.shields.io/badge/Python-3.12%2B-black.svg)](pyproject.toml)
[![Platforms](https://img.shields.io/badge/Platform-Windows_11_%7C_Ubuntu_Linux-black.svg)](#3-clone--launch-windows--linux-ubuntu)
[![Local-First](https://img.shields.io/badge/Runtime-Hugging_Face_GGUF_%2B_Ollama_%2B_Magnitude_%2B_ONNX-black.svg)](docs/ARCHITECTURE.md)

**Nullis (`v0.2.6`)** is a 100% free, open-source (`Apache-2.0`), privacy-first agentic Hybrid RAG desktop application and CLI workbench engineered by **Siddhant Rattu**. It runs completely locally on open-weight models across multiple local inference engines — a **built-in Hugging Face Model Hub** supporting both **managed `llama-server` GGUF** and **native in-process ONNX Runtime** (`Nullis-Apex-Geo-135M` INT8 ONNX, zero Ollama or `llama-server` install required), **Ollama**, **Magnitude** (`magnitudedev/magnitude`, Apache-2.0 — streaming large/MoE models across GPU VRAM + system RAM + NVMe SSD), and OpenAI-compatible endpoints — paired with single-file `sqlite-vec` + `FTS5` / quantized shortlist cascade retrieval, CPU pure-ONNX cross-encoder reranking (`cross-encoder/ettin-reranker-32m-v1`) and embeddings, embedded read-only DuckDB SQL analytics (`query_table`), deterministic **CiteFix** + conformal **Trust Score**, EU AI Act Art. 50 Ed25519 export provenance, a hardened read-only local MCP server, and a toggleable **Nullis Geo** scientific & geospatial workspace.

> **100% local & \$0 runtime.** Documents, single-file vector stores, GGUF/ONNX weights, DuckDB queries, user memory, and audit trails remain on your hardware with zero paid API keys or subscriptions required.

---

## Core Capabilities (Apache-2.0 Open Source)

### Built-In Hugging Face Model Hub & Local Engines
- **Built-In Hugging Face GGUF Model Hub (`Models (HF)`):** Search Hugging Face Hub live, inspect repositories and quantization files (`Q4_K_M`, `Q5_K_M`, `Q8_0`, etc.) with automatic **VRAM / RAM Hardware Fit** badges, download with pause/cancel/resume + disk-space checks, configure `HF_TOKEN` for gated repos, and manage the prebuilt `llama-server` engine (`CUDA`, `Vulkan`, `Metal`, or `CPU`) directly from the app — **no Ollama installation required**.
- **Magnitude Local Engine (Optional VRAM + RAM + NVMe MoE Inference):** Connect Nullis directly to a running [Magnitude](https://github.com/magnitudedev/magnitude) (`Apache-2.0`) local server at `http://127.0.0.1:10100/inference/v1` (with optional Bearer network key) to run large and MoE models spread across GPU VRAM, system RAM, and NVMe SSD.
- **Microsoft Store Compliance (MSIX):** Packaged Windows Store builds bundle the signed Vulkan `llama-server` runtime cleanly and disable in-app executable runtime installers to comply with Microsoft Store Policy 10.2.3 while keeping `.gguf` and native `.onnx` model-weight downloads enabled.
- **Ollama + One-Click Reconnect & OpenAI-Compatible Endpoints:** Auto-probes `tools`, `thinking`, `vision`, and `context_length`, provides one-click **Reconnect** (auto-starting Ollama when needed), switches cleanly between Hugging Face GGUF models, Ollama, and Magnitude, and supports LM Studio, external `llama-server`, or vLLM endpoints.

### Agentic Retrieval, Verification & Ingestion
- **Agentic 8-Tool Research Loop (`RagAgent`):** `search_documents`, `read_surrounding_context`, `exact_text_search`, `list_documents`, `query_table` (read-only DuckDB SQL), `run_python_calc` (sandboxed Python math), `web_search` (opt-in), and `save_user_memory` (`memory.db`), plus automatic fallback to Direct Hybrid+Rerank RAG when a model lacks native tool calling.
- **Single-File `sqlite-vec` + `FTS5` + Quantized Cascade Retrieval:** Stores L2-normalized vectors in `index/<workspace>/store.db` via `sqlite-vec` (`vec0` float32/`int8` + binary `vec_bit` shortlist cascade and disk-backed `chunks_fts` FTS5 BM25, plus NumPy fallback), fused via Reciprocal Rank Fusion (`RRF`).
- **Deterministic CiteFix, Conformal Trust Score & PDF Visual Inspector:** Verifies `[filename, p.X]` claims deterministically against cited source pages, fuses retrieval margin, logprobs, CiteFix, and optional neural span checks into calibrated **Verified / Verify / Abstain** Trust Scores, and opens clickable Source Inspector citations with rerank confidence bars and **live PDF page image previews**.
- **Temporal Document Superseding & Late Chunking:** Tracks document revisions (`version`, `archived = 1`, superseding history endpoints) so outdated document versions are excluded from active search/extraction while remaining inspectable in version history; optionally runs **Late Chunking** for contextualized token pooling before splitting chunks.
- **Per-File & Per-Page SHA-256 Delta Indexing + Watchdog:** Skips unchanged files in Watchdog (`skipped_events`) and re-embeds only edited PDF pages (`document_pages`).
- **Zero-VRAM CPU Pure-ONNX Reranker & Embeddings:** Offloads `cross-encoder/ettin-reranker-32m-v1` (or `BAAI/bge-reranker-v2-m3` INT8 ONNX) and CPU ONNX embeddings to system RAM so your chat LLM stays pinned in GPU VRAM on 8 GB cards (`nomic-ai/nomic-embed-text-v1.5`, `onnx-community/embeddinggemma-300m-ONNX`, `onnx-community/Qwen3-Embedding-0.6B-ONNX`, `Xenova/bge-base-en-v1.5`).
- **Locked Read-Only DuckDB SQL (`query_table`) + Next-Gen OCR:** Auto-registers `.csv`, `.tsv`, `.xlsx`, and `.xlsm` sheets in locked read-only DuckDB (`enable_external_access = false`, `lock_configuration = true`, `-9999`/`-999`/`NaN` sensor sentinel NULL mapping, 5s interrupt timeout, 100/500 row cap) with deterministic `Dataset Summary` schema chunks; parses `.pdf`, `.docx`, `.pptx`, `.xlsx`, `.csv`, `.tsv`, `.geojson`, `.json`, `.xml`, `.cdl`, `.r`, `.md`, and `.txt` using CPU `rapidocr`, Ollama `ibm/granite-docling:258m` (DocTags/OTSL + bounding boxes), or `glm-ocr`.

### Minimalist Desktop Experience, Security & Cross-Platform (Windows + Ubuntu Linux)
- **Zero-Config General Mode (Default) vs. Developer Mode:** Starts in a minimal, uncluttered **General Mode** that automatically pre-configures hardware-safe defaults (CPU ONNX embeddings & reranking, `RapidOCR`, adaptive `num_ctx`, `auto` RAG, sandboxed Python math, local-only privacy) so end users only need to pick an AI model and drop files. Switch anytime to **Developer Mode** in **Settings** or `Ctrl+K` for manual parameters, Magnitude connect card, Retrieval Debugger, Benchmarks, Self-Improve GRPO/SEAL, and Admin tools.
- **4-Mode Chat (`General Chat` / `Ask My Files` / `Spreadsheets & Charts` / `Deep Research`) + Concurrent Multi-Thread Streaming:** Chat cleanly with intent routing and Quick Replies, get grounded citations with clickable `[file, p.X]` PDF bounding-box proofs and Trust Score badges, inspect CSV/XLSX tables with DuckDB SQL + downloadable SVG charts, or run **Deep Research** with an interactive human-approved editable plan checkpoint, **Evidence Locker**, and ungrounded URL stripping — while switching freely across background-streaming threads.
- **Windows 11 & Linux (Ubuntu 22.04 / 24.04) Native Support:** Single-instance desktop app (`pywebview` + `pystray` tray on Windows; Browser UI or native GTK3/WebKit2GTK window on Ubuntu Linux) on `http://127.0.0.1:8420`, clean shutdown on window close (`--minimize-to-tray` opt-in), full XDG path compliance on Linux (`~/.config/nullis`, `~/.local/share/nullis`), NVIDIA CUDA & Linux DRM/Vulkan GPU auto-detection, one-command installers (`scripts/install_windows.ps1`, `scripts/install_linux.sh`), `Ctrl+K` Command Palette, `Ctrl+B` sidebar toggle, and `Ctrl+Shift+L` Auto/Light/Dark theme cycle.
- **Defense-in-Depth Local Security, Provenance & Read-Only MCP:** Loopback-only binding with Origin/Referer verification and optional `RAG_API_TOKEN` Bearer auth, DuckDB pre-load configuration locking (`enable_external_access = false`), sandboxed Python calculator (`pydantic-monty` + POSIX `RLIMIT_*` / memory & timeout caps), SSRF-checked model downloads with atomic writes, EU AI Act Art. 50 Ed25519 export provenance (`verify-export`), read-only local MCP (`nullis mcp` with SHA-256 tool schema pins & OWASP MCP08 audit logs), and restraint-safe GRPO + SEAL study exports (`finetune-export`).

### Nullis Geo & Built-In Open-Weight Geo Models
- **Toggleable `Nullis Geo` Section (On / Off) with 1-Click `Nullis-Apex-Geo-135M` (INT8 ONNX) & `Nullis-Geo-4B` (GGUF):** Dedicated sidebar view keeping scientific/geospatial workflows neatly separated from general Nullis — turn Geo Mode On/Off anytime for Five-Pillar climate, environmental health (`WHO`/`EPA`), metadata (`CF-1.8`/`STAC 1.1`/`Darwin Core`), sensor QA/QC (`-9999` sentinels), and `GDAL`/`PostGIS`/`GeoPandas` workflows. Download **Nullis Apex Geo 135M** (`siddhantrattu/Nullis-Apex-Geo-135M`, `0.20 GB` INT8 ONNX — runs natively in-process on CPU via built-in ONNX Runtime with zero PyTorch or `llama-server` required) or **Nullis Geo 4B** (`siddhantrattu/Nullis-Geo-4B-GGUF`, `2.33 GB` Q4_K_M GGUF) in one click directly inside **Nullis Geo** or **AI Models**, or optionally connect an external `serve_apex.py` bridge.

---

## Architecture Overview

```mermaid
flowchart LR
    Docs["PDF / DOCX / PPTX / XLSX / CSV / TSV / GeoJSON / XML / CDL"] --> Ingest["PyMuPDF4LLM + Schema Tables + RapidOCR / Granite-Docling + Versioning"]
    Ingest --> Index["Single-File store.db (sqlite-vec + vec_int8/vec_bit + chunks_fts FTS5)"]
    Docs -.->|"Auto-registered CSV/TSV/XLSX (-9999 safe)"| DuckDB["Embedded Read-Only DuckDB Engine (query_table)"]
    Attach["Direct Chat Attachments (Files / Ctrl+V Images / Drag-Drop)"] -->|"Vision or RapidOCR"| Agent
    Query["User Prompt (4-Mode Chat + Toggleable Nullis Geo)"] --> Retrieve["Quantized Shortlist Cascade + FTS5 RRF + Late Chunking"]
    Embed["CPU Pure-ONNX or Ollama Embeddings"] --> Index
    Embed --> Retrieve
    Retrieve --> Rerank["Pure ONNX Cross-Encoder (ettin-reranker-32m-v1 / bge-reranker-v2-m3)"]
    Rerank --> Agent["8-Tool Agent Loop (Built-in HF llama-server / Ollama / Magnitude / OpenAI-Compat)"]
    Agent -->|"Deep Research Human Plan Gate + SQL + RagTools"| Output["CiteFix + Trust Score + Art. 50 Ed25519 Provenance + Local MCP"]
```

Further technical details are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/Nullis_Full_Report.pdf](docs/Nullis_Full_Report.pdf).

---

## Verified Benchmark Results (`v0.2.2`)

Reproducibly measured with [scripts/run_benchmarks.py](scripts/run_benchmarks.py) -> [eval/results_performance.json](eval/results_performance.json) on **Windows 11** (`NVIDIA GeForce RTX 5060 Laptop GPU`, `15.71 GB RAM`, Ollama Flash Attention enabled with `q4_0` KV cache, `qwen3.5:4b`, `nomic-embed-text:latest`, CPU ONNX `cross-encoder/ettin-reranker-32m-v1`, `num_ctx=8192`, `think=False`, `rag_mode=direct`).

### 1. Grounded Sample QA vs. Raw Baseline (`eval/sample_questions.json`)

| Metric | Raw `qwen3.5:4b` Baseline | Nullis `v0.2.2` Direct Hybrid RAG + `ettin-32m` |
| --- | :---: | :---: |
| Retrieval Recall@5 (`Dense` / `Hybrid` / `Reranked`) | N/A | **100.0%** / **100.0%** / **100.0%** (`MRR@5 = 1.000`) |
| Answerable Keyword Accuracy (`6` answerable) | 31.9% | **100.0%** (`+68.1 pp`) |
| CiteFix Citation Support Rate | N/A | **100.0%** (`citation_rate = 16.7%` in single-pass `direct`) |
| Unanswerable Refusal Accuracy (`2` unanswerable) | — | **100.0%** (`0` hallucinations, `0` retrieval errors) |
| Mean / Median End-to-End Latency | 7.32s / 8.07s | **10.56s / 10.29s** |

### 2. 4-Pillar Public Benchmark Suite (`12` Questions Across 4 Domains)

| Pillar | Dataset | Recall@5 | MRR@5 | Answerable KW Acc | CiteFix Support | Refusal Acc | Strict Pass Rate |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `financebench` | SEC 10-K Numerical QA | **100.0%** | **1.000** | **100.0%** | **100.0%** | **100.0%** | 66.7% |
| `frames` | Harvard FRAMES Multi-Hop | **100.0%** | **1.000** | **100.0%** | **100.0%** | **100.0%** | 66.7% |
| `kramabench` | MIT KramaBench Synthesis | **100.0%** | **1.000** | **100.0%** | **100.0%** | **100.0%** | **100.0%** |
| `legal_rag_bench` | Legal Clause Grounding | **100.0%** | **1.000** | **100.0%** | **100.0%** | **100.0%** | 66.7% |
| **Overall (4 Pillars)** | **12 items (`9/12` pass)** | **100.0%** | **1.000** | — | — | — | **75.0%** (`0` retrieval errors, `0` hallucinations) |

### 3. Core Engine Microbenchmarks (Deterministic, Zero Network)

| Engine Operation | Workload | Median | P95 | Result / Throughput |
| --- | --- | :---: | :---: | --- |
| **Quantized Shortlist Cascade** | 2,000 × 768-d vectors (`sqlite-vec`) | **1.50 ms** | **1.76 ms** | **1.73x faster** than exact float32 (`2.59 ms` median; `36.0%` top-5 overlap on uniform Gaussian test vectors) |
| **Hybrid Search (`sqlite-vec` + `FTS5`)** | 2,000 chunks (`RRF`) | **6.27 ms** | **6.75 ms** | Full dense + disk-backed BM25 fusion (`20` runs) |
| **Local MCP RPC + Schema Pins** | `initialize` + `tools/list` + `tools/call` | **6.21 ms** | **7.35 ms** | SHA-256 tool schema pins verified (`30` runs) |
| **Read-Only DuckDB SQL Aggregation** | 10,000-row ledger (`GROUP BY`) | **47.71 ms** | **50.18 ms** | 4 grouped rows returned inside locked sandbox (`10` runs) |
| **CiteFix + Conformal Trust Score** | Multi-citation verification | **0.041 ms** | **0.045 ms** | Sub-millisecond `verified` tier scoring (`50` runs) |
| **EU AI Act Art. 50 Sign + Verify** | Ed25519 sign + verify (`.md`/`.docx`/`.pdf`) | **70.59 ms** | **75.87 ms** | All 3 formats cryptographically verified (`12` runs) |

Reproduce on your own hardware anytime (`--skip-llm` runs engine microbenchmarks offline):

```powershell
.\.venv\Scripts\python.exe scripts\run_benchmarks.py
```

---

## User Guide

Nullis includes both an **interactive in-app User Guide** and a complete Markdown manual:

1. **In-App User Guide (`User Guide` in Sidebar):** Available in both **General Mode** and **Developer Mode** inside the desktop/web UI ([src/rag_agent/ui/views/guide.js](src/rag_agent/ui/views/guide.js)), featuring live topic search, category filters (`Quickstart`, `Ask & Verify`, `Files & Tables`, `AI Models`, `Nullis Geo`, `Architecture & MCP`, `Shortcuts & CLI`, `Help & Fixes`), one-click view jumps, and copyable CLI snippets.
2. **Full Reference Manual:** Read [docs/USER_GUIDE.md](docs/USER_GUIDE.md) for step-by-step installation, local Hugging Face / Ollama runtime setup, 4-mode Chat + Deep Research human checkpoints, DuckDB SQL + SVG charts, Nullis Geo workflows, EU AI Act Art. 50 `verify-export`, and read-only `nullis mcp` setup.

---

## Prerequisites & Quickstart

### 1. System & Software Prerequisites
- **Operating System:** **Windows 11** (native desktop app, Inno Setup installer, MSIX Store package, Explorer right-click integration) or **Linux — Ubuntu 22.04 / 24.04 LTS & Debian** (`ubuntu-latest` CI & release bundle verified).
- **Hardware:** 8 GB+ system RAM (16 GB recommended). Works on CPU-only laptops or with **NVIDIA CUDA** / **AMD & Intel Vulkan** GPUs (8 GB VRAM runs 4B–7B GGUF/Ollama models smoothly at `num_ctx=8192`; CPU ONNX embeddings + CPU ONNX reranking keep your LLM pinned in VRAM).
- **Python:** System **Python 3.12+** (tested on Python 3.12 and 3.14).
- **Package Manager:** [`uv`](https://docs.astral.sh/uv/) (installs `duckdb`, `sqlite-vec`, `onnxruntime`, `tokenizers`, `rapidocr-onnxruntime`, `pymupdf4llm`, `openpyxl`, `python-docx`, `python-pptx`, `fastapi`, `pywebview`, `pystray`, `cryptography`, `pydantic-monty`).

### 2. Choose Your Local AI Runtime (Zero-Install HF, Ollama, or Magnitude)

#### Path A — Built-In Hugging Face GGUF Models (No Ollama Required)
1. Launch Nullis Desktop and open **Models (HF)**.
2. Click **Install Engine** (auto-selects CUDA, Vulkan, Metal, or CPU `llama-server`).
3. Download a recommended `.gguf` (or search Hugging Face Hub for any GGUF repo & quant) and click **Use Model**.
4. Use CPU ONNX embeddings (`nomic-ai/nomic-embed-text-v1.5`, automatically selected when activating HF while Ollama is offline) for a 100% self-contained stack.

#### Path B — Local Ollama Runtime
Install [Ollama](https://ollama.com) (`http://127.0.0.1:11434`) and pull the models you need:

| Purpose | Command | Required? | Notes |
| --- | --- | :---: | --- |
| **Chat / Reasoning LLM** | `ollama pull qwen3.5:4b` | Yes (for Ollama) | Tool calling + thinking support; fits 8 GB VRAM at `num_ctx=8192` |
| **Ollama Embeddings** | `ollama pull nomic-embed-text:latest` | Optional if using CPU ONNX | Default Ollama embedder; skip if using `embed_provider=onnx` |
| **Complex Layout OCR** | `ollama pull ibm/granite-docling:258m` | Optional | Converts PDFs with complex tables via DocTags/OTSL to Markdown |
| **Invoice / Form OCR** | `ollama pull glm-ocr` | Optional | Structured key-value & table extraction for scanned pages |
| **Vision Captioning** | `ollama pull qwen2.5vl` | Optional | Required only when ingesting with `--vision` |

#### Path C — Magnitude (Optional Large / MoE Local Engine)
1. Install and start [Magnitude](https://github.com/magnitudedev/magnitude) locally so its OpenAI-compatible inference server listens on `http://127.0.0.1:10100/inference/v1`.
2. Open **AI Models** (`Models (HF)`) or **Settings** in Nullis, review the Base URL (`http://127.0.0.1:10100/inference/v1`), and paste your optional Magnitude Network Key if authentication is enabled.
3. Click **Connect Magnitude** — Nullis probes `/models` before switching providers so your existing setup stays intact if Magnitude is offline. Keep CPU pure-ONNX embeddings (`embed_provider=onnx`) enabled so large Magnitude models keep full GPU/RAM/SSD headroom.

### 3. Clone & Launch (Windows & Linux Ubuntu)

#### Windows 11 (PowerShell)
```powershell
git clone https://github.com/SiddhantRattu/Nullis.git
cd Nullis
```

##### Automated Windows Setup & Launch
```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\install_windows.ps1
powershell -ExecutionPolicy Bypass -File .\scripts\create_shortcuts.ps1
powershell -ExecutionPolicy Bypass -File .\launch_app.ps1
```

##### Manual `uv` Setup (Windows)
```powershell
uv sync --python-preference only-system
.\.venv\Scripts\python.exe -m rag_agent status
.\.venv\Scripts\python.exe -m rag_agent init-samples
.\.venv\Scripts\python.exe -m rag_agent ingest --workspace default
.\.venv\Scripts\python.exe -m rag_agent desktop
```

> **Windows Smart App Control note:** Run Python via `.\.venv\Scripts\python.exe -m rag_agent ...` with the leading `.\` rather than calling unsigned `.venv\Scripts\*.exe` shims directly, which Windows Smart App Control may block (`os error 4551`). See [docs/SIGNING_AND_RELEASE.md](docs/SIGNING_AND_RELEASE.md) and [packaging/msix/AppxManifest.xml](packaging/msix/AppxManifest.xml).

#### Linux (Ubuntu 22.04 / 24.04 LTS & Debian)

##### Automated Ubuntu Setup & Launch (Recommended)
```bash
git clone https://github.com/SiddhantRattu/Nullis.git
cd Nullis

# Installs OpenCV/RapidOCR runtime libs, uv, Python 3.12, and syncs .venv
bash scripts/install_linux.sh

# Optional: also install native GTK3/WebKit2GTK window deps and Ubuntu desktop app launcher
# bash scripts/install_linux.sh --native --desktop-entry

# Launch Nullis Web UI at http://127.0.0.1:8420
./launch_linux.sh

# Or launch in a native GTK3/WebKit2GTK desktop window (requires --native above)
# ./launch_linux.sh --native

# Or run headless FastAPI server only
# ./launch_linux.sh --serve
```

##### Manual `uv` Setup (Ubuntu / Debian)
```bash
sudo apt-get update
sudo apt-get install -y --no-install-recommends \
  git curl ca-certificates libgl1 libglib2.0-0 libsm6 libxext6 libxrender1

# Optional: only needed for native pywebview GTK/WebKit desktop window
# (use gir1.2-webkit2-4.0 on older Ubuntu 22.04 if 4.1 is unavailable)
sudo apt-get install -y python3-gi python3-gi-cairo gir1.2-gtk-3.0 gir1.2-webkit2-4.1

curl -LsSf https://astral.sh/uv/install.sh | sh
source "$HOME/.local/bin/env"

git clone https://github.com/SiddhantRattu/Nullis.git
cd Nullis
uv sync --python 3.12

uv run --no-sync python -m rag_agent status
uv run --no-sync python -m rag_agent init-samples
uv run --no-sync python -m rag_agent ingest --workspace default
uv run --no-sync python -m rag_agent desktop --browser
```

> **Linux paths & GPUs:** Settings live in `~/.config/nullis/config.json` and data/indexes default to your workspace or `$XDG_DATA_HOME/nullis` (`~/.local/share/nullis`). Nullis automatically detects NVIDIA GPUs (`nvidia-smi` -> CUDA) and AMD/Intel GPUs (`/dev/dri/renderD*` -> Vulkan) for the built-in Hugging Face `llama-server`, or works with **Ollama** (`curl -fsSL https://ollama.com/install.sh | sh`) and **Magnitude** (`http://127.0.0.1:10100/inference/v1`).

---

## CLI Command Reference

Run any command via `.\.venv\Scripts\python.exe -m rag_agent <command>` (or `nullis <command>`):

| Command | Purpose |
| --- | --- |
| `desktop` | Launch single-instance desktop window + tray (`--browser`, `--no-watch`, `--minimize-to-tray` to hide instead of exit on close) |
| `serve` | Run the FastAPI backend & Web UI without native pywebview (`http://127.0.0.1:8420`) |
| `status` / `models` | Show active workspace, `Vector Backend` (`sqlite-vec` / `numpy`), embedder/reranker/OCR config, and provider models |
| `ingest` | Index documents (`--workspace`, `--force`, `--prune`, `--ocr/--no-ocr`, `--vision/--no-vision`, `--contextual/--no-contextual`) |
| `sync` | Re-ingest watched folders across workspaces |
| `search` / `query` / `chat` | Run raw hybrid search, one-shot cited Q&A, or interactive terminal chat |
| `extract` | Batch-extract comma-separated schema fields across workspace documents to CSV |
| `verify-export` | Offline Ed25519 verification of EU AI Act Art. 50 signed `.md`, `.docx`, or `.pdf` exports |
| `mcp` | Start the hardened read-only local MCP server (`--transport stdio\|http`, `127.0.0.1` Bearer auth) |
| `eval` / `benchmark-pillars` | Run retrieval & grounded generation benchmarks (`eval/sample_questions.json` or 4-Pillar suite) |
| `finetune-export` | Export rated answers (`min_rating`) to GRPO / SEAL / ShareGPT / Alpaca / OpenAI / SFT / DPO bundles |
| `workspace {list,create,use,delete,watch,unwatch}` | Manage isolated document workspaces and watched directories |
| `config {path,show,set,reset}` | Inspect or modify persistent settings (`provider`, `hf_n_gpu_layers`, `embed_provider`, `embed_model`, `ocr_engine`, `ui_mode`, `theme`, etc.) |
| `audit {list,verify,export}` | Inspect, verify SHA-256 hash chain integrity, or export audit logs |
| `quick-add` / `win-setup` / `check-updates` | Ingest a file/folder, register Explorer `"Add to Nullis"`, or check release updates |

---

## Documentation & Project Files

| Document | Description |
| --- | --- |
| [docs/USER_GUIDE.md](docs/USER_GUIDE.md) | Complete end-user & power-user manual covering Core features, Nullis Geo, MCP, Provenance & CLI |
| [eval/results_performance.json](eval/results_performance.json) | Reproducible `v0.2.2` benchmark snapshot generated by [scripts/run_benchmarks.py](scripts/run_benchmarks.py) |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | System internals, `sqlite-vec` hybrid index layout, pure-ONNX pipeline, DuckDB tool sandbox, and agent architecture |
| [docs/SIGNING_AND_RELEASE.md](docs/SIGNING_AND_RELEASE.md) | Release builds, SHA-256 checksums, Azure Artifact Signing (`.NET 8`), and Microsoft Store MSIX packaging |
| [packaging/msix/AppxManifest.xml](packaging/msix/AppxManifest.xml) & [scripts/build_msix.ps1](scripts/build_msix.ps1) | MSIX Store Policy 10.2.3 packaging with optional bundled Vulkan `llama-server` |
| [CHANGELOG.md](CHANGELOG.md) | Release history (`v0.2.6`, `v0.2.5`, `v0.2.4`, `v0.2.2`, `v0.2.1`, and `v0.1.0`) |
| [LICENSE](LICENSE) & [NOTICE](NOTICE) | Apache License 2.0 & third-party attribution |

---

## Development & Testing

```powershell
# Windows (PowerShell) — Run full offline test suite (no GPU or live Ollama required)
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v
```

```bash
# Linux (Ubuntu / Debian) — Run full offline test suite
uv run --no-sync python -m unittest discover -s tests -p "test_*.py" -v
```

Automated offline test coverage includes **185 tests** across the Core suite (requiring no GPU or live Ollama). CI runs on **Windows (`windows-latest`)** and **Ubuntu (`ubuntu-latest`)** via [`.github/workflows/ci.yml`](.github/workflows/ci.yml), and release bundles are built for both platforms via [`.github/workflows/release.yml`](.github/workflows/release.yml).

## License

`Nullis` is licensed under the **Apache License, Version 2.0**. Copyright © 2026 **Siddhant Rattu**. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
