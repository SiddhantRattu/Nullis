<p align="left">
  <img src="docs/assets/nullis-icon.svg" alt="Nullis" width="64" height="64">
</p>

# Nullis — Local-First Agentic Hybrid RAG Desktop & CLI Suite

[![Version](https://img.shields.io/badge/Version-0.2.1-black.svg)](CHANGELOG.md)
[![License](https://img.shields.io/badge/License-Apache_2.0-black.svg)](LICENSE)
[![CI](https://github.com/SiddhantRattu/Nullis/actions/workflows/ci.yml/badge.svg)](https://github.com/SiddhantRattu/Nullis/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/SiddhantRattu/Nullis?color=black&label=Release)](https://github.com/SiddhantRattu/Nullis/releases)
[![Python](https://img.shields.io/badge/Python-3.12%2B-black.svg)](pyproject.toml)
[![Local-First](https://img.shields.io/badge/Runtime-Hugging_Face_GGUF_%2B_Ollama_%2B_ONNX-black.svg)](docs/ARCHITECTURE.md)

**Nullis (`v0.2.1`)** is a privacy-first, citation-grounded agentic Hybrid RAG desktop application and CLI workbench engineered by **Siddhant Rattu**. It runs 100% locally on your machine with dual local inference options — a **built-in Hugging Face GGUF Model Hub + managed `llama-server` engine** (zero Ollama install required) alongside **Ollama** and OpenAI-compatible endpoints — paired with single-file `sqlite-vec` + `BM25Okapi` hybrid search, CPU pure-ONNX cross-encoder reranking and embeddings, embedded read-only DuckDB SQL analytics (`query_table`), deterministic **CiteFix** verification, and a True Open-Core commercial extension (**[Nullis Pro](#nullis-pro-commercial-plugin)**).

> **100% local by default.** Documents, single-file vector stores, GGUF/ONNX weights, DuckDB queries, user memory, audit trails, and encrypted vaults remain on your hardware, with optional remote OpenAI-compatible endpoints only when explicitly configured.

---

## Core Capabilities (Community Edition · Apache-2.0)

### Built-In Hugging Face Model Hub & Dual Local Engines
- **Built-In Hugging Face GGUF Model Hub (`Models (HF)`):** Search Hugging Face Hub live, inspect repositories and quantization files (`Q4_K_M`, `Q5_K_M`, `Q8_0`, etc.) with automatic **VRAM / RAM Hardware Fit** badges, download with pause/cancel/resume + disk-space checks, configure `HF_TOKEN` for gated repos, and manage the prebuilt `llama-server` engine (`CUDA`, `Vulkan`, `Metal`, or `CPU`) directly from the app — **no Ollama installation required**.
- **Microsoft Store Compliance (MSIX):** Packaged Windows Store builds bundle the signed Vulkan `llama-server` runtime cleanly and disable in-app executable runtime installers to comply with Microsoft Store Policy 10.2.3 while keeping `.gguf` data-weight downloads enabled.
- **Ollama + One-Click Reconnect & OpenAI-Compatible Endpoints:** Auto-probes `tools`, `thinking`, `vision`, and `context_length`, provides one-click **Reconnect** (auto-starting Ollama when needed), switches cleanly between Hugging Face GGUF models and Ollama models, and supports LM Studio, external `llama-server`, or vLLM endpoints.

### Agentic Retrieval, Verification & Ingestion
- **Agentic 8-Tool Research Loop (`RagAgent`):** `search_documents`, `read_surrounding_context`, `exact_text_search`, `list_documents`, `query_table` (read-only DuckDB SQL), `run_python_calc` (sandboxed Python math), `web_search` (opt-in), and `save_user_memory` (`memory.db`), plus automatic fallback to Direct Hybrid+Rerank RAG when a model lacks native tool calling.
- **Single-File `sqlite-vec` + `BM25Okapi` Hybrid Retrieval:** Stores L2-normalized `<f4` embeddings inside `index/<workspace>/store.db` via `sqlite-vec` (`vec0` cosine metric, O(k) document deletion, automatic `embeddings.npy` migration, and NumPy fallback), fused with `BM25Okapi` via Reciprocal Rank Fusion (`RRF`).
- **Deterministic CiteFix & PDF Visual Inspector:** Verifies `[filename, p.X]` claims deterministically against cited source pages, displays **Verified** / **Unverified** citation badges in Chat, and lets you click any citation to open the Source Inspector with rerank confidence bars and **live PDF page image previews**.
- **Temporal Document Superseding & Late Chunking:** Tracks document revisions (`version`, `archived = 1`, superseding history endpoints) so outdated document versions are excluded from active search/extraction while remaining inspectable in version history; optionally runs **Late Chunking** for contextualized token pooling before splitting chunks.
- **Per-File & Per-Page SHA-256 Delta Indexing + Watchdog:** Skips unchanged files in Watchdog (`skipped_events`) and re-embeds only edited PDF pages (`document_pages`).
- **Zero-VRAM CPU Pure-ONNX Reranker & Embeddings:** Offloads `BAAI/bge-reranker-v2-m3` (INT8 ONNX) and CPU ONNX embeddings to system RAM so your chat LLM stays pinned in GPU VRAM on 8 GB cards (`nomic-ai/nomic-embed-text-v1.5`, `onnx-community/embeddinggemma-300m-ONNX`, `onnx-community/Qwen3-Embedding-0.6B-ONNX`, `Xenova/bge-base-en-v1.5`).
- **Read-Only Embedded DuckDB SQL (`query_table`) + Next-Gen OCR:** Auto-registers `.csv`, `.xlsx`, and `.xlsm` sheets in locked read-only DuckDB (`enable_external_access = false`, 5s interrupt timeout, 100/500 row cap) with deterministic `Dataset Summary` schema chunks; parses `.pdf`, `.docx`, `.pptx`, `.xlsx`, `.csv`, `.md`, and `.txt` using CPU `rapidocr`, Ollama `ibm/granite-docling:258m` (DocTags/OTSL tables), or `glm-ocr`.

### Modern Monochrome Desktop Experience
- **General Mode (Default) vs. Developer Mode:** New users start in a clean **General Mode** with hardware-safe presets (`Balanced`, `Fast & Lightweight`, `Deep Research`) and simple toggles; switch anytime to **Developer Mode** for full manual control (`num_ctx`, chunk size, ONNX presets, Retrieval Debugger, 4-Pillar Benchmarks, Unsloth Fine-Tuning, and Admin tools).
- **3-Mode Chat (`Workspace RAG` / `General` / `Data Analyst`) + User Memory + Inline SVG Charts:** Ask grounded questions with clickable `[file, p.X]` citations, use **General** mode on empty workspaces for coding/drafting/math with persistent `memory.db` preferences, or switch to **Data Analyst** for DuckDB SQL + monochrome SVG charts (`bar`, `horizontal_bar`, `line`, `area`, `pie`, `donut`) with **Copy CSV** and **Download SVG**.
- **Single-Instance Native Windows Desktop App:** `pywebview` window + `pystray` tray on `http://127.0.0.1:8420`, Win32 single-instance mutex (relaunching focuses the running window instead of spawning duplicates), clean full shutdown on window close (`--minimize-to-tray` opt-in), `Ctrl+K` Command Palette, `Ctrl+B` sidebar toggle, `Ctrl+Shift+L` Auto/Light/Dark theme cycle, Explorer `"Add to Nullis"` context menu (`win-setup`), and Start Menu shortcuts (`scripts/create_shortcuts.ps1`).
- **Self-Improvement, 4-Pillar Benchmarks & Compliance Foundations:** Rate/correct answers to export ShareGPT / Alpaca / OpenAI / SFT / DPO / GRPO Unsloth bundles (`finetune-export`), run single-file evaluations or the **4-Pillar Public Benchmark Suite** (`FRAMES`, `Legal`, `FinanceBench`, `KramaBench`), export batch attributes to CSV (`extract`), verify SHA-256 hash-chained audit logs (`audit`), and check signed GitHub Releases (`check-updates`).

---

## Nullis Pro (Commercial Plugin)

The optional private **`Nullis-Pro`** extension integrates cleanly into Nullis and enforces strict open-core separation:

- **Multi-Document Review Matrix (`Review Matrix` View):** Run structured extraction playbooks (`legal_msa`, `finance_invoice`, custom playbooks) across multiple documents concurrently with a visual column/rule editor, unique column keys, live SSE grid streaming, verbatim quote + page inspector, and styled `.xlsx` (Excel), `.docx` (Word), and `.csv` reports.
- **AES-256-GCM Encrypted Workspace Vault:** Encrypt all local SQLite `.db` stores into `.db.nlsv` using **Windows DPAPI (Automatic)** or **Custom Passphrase (Scrypt)**, with `WAL`-checkpointed atomic sealing, configurable idle auto-lock, HTTP `423` write protection when sealed, and a guaranteed **Community Unlock** path so users can always decrypt their own data.
- **Automatic Local PII Redaction & Export Stamping:** Scrub emails, phone numbers, SSNs, credit cards, and sensitive tokens (`redact_pii_text`) automatically before LLM prompts (`before_llm_request`) and before exports (`before_export`), plus confidential document banners and a live Redaction Preview tool.
- **Enterprise IT Governance Policies (`policy.json` / Registry):** Lock models (`allowed_models`), disable web search or Python tools, enforce local-only providers (`allow_external_endpoints = false`), require vault encryption or PII redaction, and gray out locked UI controls.
- **Vertical Domain Packs & Compliance Audit Exports:** Unlocks `legal`, `financial`, and `medical` system prompts + extraction schemas alongside compliance CSV and signed hash-chain JSON audit exporters.
- **Hardened Ed25519 Offline Licensing (`NULLIS2`):** Cryptographic asymmetric license verification (`NULLIS2.<payload>.<sig>`), plus **Pause Pro / Restore Pro** inside **Pro Suite** for side-by-side Community vs. Pro evaluation.

### Community vs. Pro Comparison

| Capability | Nullis Community (`Apache-2.0`) | Nullis Pro (`Commercial Plugin`) |
| --- | :---: | :---: |
| Built-in HF GGUF Hub (`Models (HF)`) & `llama-server` | Included | Included |
| Ollama & OpenAI-Compat Providers + 8-Tool Agent | Included | Included |
| Single-File `sqlite-vec` + BM25 + CPU ONNX Reranker & Embeddings | Included | Included |
| DuckDB SQL (`query_table`), CiteFix, PDF Visual Preview & Charts | Included | Included |
| 3-Mode Chat, User Memory, Batch Extract, 4-Pillar Evals & Unsloth Export | Included | Included |
| Domain Templates | `general`, `engineering` | + `legal`, `financial`, `medical` |
| Tamper-Evident Audit Log (`audit list` / `verify`) | Included | + Signed CSV & JSON Compliance Exports |
| Multi-Document Review Matrix (`.xlsx` / `.docx` / `.csv`) | — | Included |
| AES-256-GCM Encrypted Workspace Vault (DPAPI / Scrypt + Auto-Lock) | — | Included (with free Community Unlock) |
| Automatic PII Redaction (Pre-LLM & Pre-Export) & IT Governance | — | Included |

---

## Architecture Overview

```mermaid
flowchart LR
    Docs["PDF / DOCX / PPTX / XLSX / CSV / MD / TXT"] --> Ingest["PyMuPDF4LLM + Schema Tables + RapidOCR / Granite-Docling / GLM-OCR + Versioning"]
    Ingest --> Index["Single-File store.db (sqlite-vec vec0 + BM25Okapi + document_pages)"]
    Docs -.->|"Auto-registered CSV/XLSX"| DuckDB["Embedded Read-Only DuckDB Engine (query_table)"]
    Query["User Prompt (General / Dev Desktop UI · FastAPI 98 Routes)"] --> Retrieve["Hybrid Search (sqlite-vec + BM25 + RRF + Late Chunking)"]
    Embed["CPU Pure-ONNX or Ollama Embeddings"] --> Index
    Embed --> Retrieve
    Retrieve --> Rerank["Pure ONNX Cross-Encoder (bge-reranker-v2-m3 INT8)"]
    Rerank --> Agent["8-Tool Agent Loop (Built-in HF llama-server / Ollama / OpenAI-Compat)"]
    Agent -->|"RagTools + query_table + save_user_memory"| Output["CiteFix Verified Answer [file, p.X] + Charts + Audit Chain"]
    Output -.-> Pro["Nullis-Pro: Review Matrix · AES-256-GCM Vault · PII Redaction · IT Policy"]
```

Further technical details are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/Nullis_Full_Report.pdf](docs/Nullis_Full_Report.pdf).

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
- **Operating System:** Windows 11 (primary desktop target) or Linux (`ubuntu-latest` CI verified; install `libgl1` and `libglib2.0-0` on headless Linux if using RapidOCR OpenCV dependencies).
- **Hardware:** 8 GB+ system RAM (16 GB recommended). An 8 GB VRAM NVIDIA GPU runs 4B–7B GGUF/Ollama models smoothly at `num_ctx=8192`; CPU ONNX embeddings + CPU ONNX reranking keep your LLM pinned in VRAM.
- **Python:** System **Python 3.12+** (tested on Python 3.12 and 3.14).
- **Package Manager:** [`uv`](https://docs.astral.sh/uv/) (installs `duckdb`, `sqlite-vec`, `onnxruntime`, `tokenizers`, `rapidocr-onnxruntime`, `pymupdf4llm`, `openpyxl`, `python-docx`, `python-pptx`, `fastapi`, `pywebview`, `pystray`, `cryptography`).

### 2. Choose Your Local AI Runtime (Zero-Install HF Option or Ollama)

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

### 3. Clone & Launch (Windows 11 / PowerShell)

```powershell
git clone https://github.com/SiddhantRattu/Nullis.git
cd Nullis
```

#### Automated Windows Setup & Launch
```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\install_windows.ps1
powershell -ExecutionPolicy Bypass -File .\scripts\create_shortcuts.ps1
powershell -ExecutionPolicy Bypass -File .\launch_app.ps1
```

#### Manual `uv` Setup
```powershell
uv sync --python-preference only-system
.\.venv\Scripts\python.exe -m rag_agent status
.\.venv\Scripts\python.exe -m rag_agent init-samples
.\.venv\Scripts\python.exe -m rag_agent ingest --workspace default
.\.venv\Scripts\python.exe -m rag_agent desktop
```

> **Windows Smart App Control note:** Run Python via `.\.venv\Scripts\python.exe -m rag_agent ...` with the leading `.\` rather than calling unsigned `.venv\Scripts\*.exe` shims directly, which Windows Smart App Control may block (`os error 4551`). See [docs/SIGNING_AND_RELEASE.md](docs/SIGNING_AND_RELEASE.md) and [docs/MICROSOFT_STORE_AND_SIGNING.md](docs/MICROSOFT_STORE_AND_SIGNING.md).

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
| `eval` | Run retrieval & grounded generation benchmarks (`eval/sample_questions.json`) |
| `finetune-export` | Export rated answers (`min_rating`) to ShareGPT / Alpaca / OpenAI / SFT / DPO / GRPO datasets |
| `workspace {list,create,use,delete,watch,unwatch}` | Manage isolated document workspaces and watched directories |
| `config {path,show,set,reset}` | Inspect or modify persistent settings (`provider`, `hf_n_gpu_layers`, `embed_provider`, `embed_model`, `ocr_engine`, `ui_mode`, `theme`, etc.) |
| `audit {list,verify,export}` | Inspect, verify SHA-256 hash chain integrity, or export audit logs |
| `license {status,activate,keygen,issue}` | Manage Ed25519 `NULLIS2` licenses (`keygen`/`issue` for vendor offline issuance) |
| `quick-add` / `win-setup` / `check-updates` | Ingest a file/folder, register Explorer `"Add to Nullis"`, or check release updates |

---

## Documentation & Project Files

| Document | Description |
| --- | --- |
| [docs/USER_GUIDE.md](docs/USER_GUIDE.md) | Complete end-user & power-user manual covering Core + Pro features, Models (HF), Vault, Review Matrix & CLI |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | System internals, `sqlite-vec` hybrid index layout, pure-ONNX pipeline, DuckDB tool sandbox, and agent architecture |
| [docs/Nullis_Full_Report.pdf](docs/Nullis_Full_Report.pdf) | Multi-page technical, benchmark & commercialization report PDF (`v0.2.1`) |
| [docs/SIGNING_AND_RELEASE.md](docs/SIGNING_AND_RELEASE.md) | Release builds, SHA-256 checksums, Windows code signing, and Ed25519 key workflows |
| [docs/MICROSOFT_STORE_AND_SIGNING.md](docs/MICROSOFT_STORE_AND_SIGNING.md) | MSIX packaging, Store Policy 10.2.3 compliance, and bundled Vulkan `llama-server` instructions |
| [CHANGELOG.md](CHANGELOG.md) | Release history (`v0.2.1` and `v0.1.0`) |
| [LICENSE](LICENSE) & [NOTICE](NOTICE) | Apache License 2.0 & third-party attribution |

---

## Development & Testing

```powershell
# Run Core suite
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v

# Run Pro plugin suite (when Nullis-Pro is checked out alongside Nullis)
Set-Location ..\Nullis-Pro
..\Nullis\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v
```

Automated offline test coverage includes **80 tests** (**69** in `Nullis` Core across 10 test modules + **11** in `Nullis-Pro`, requiring no GPU or live Ollama). CI runs on **Windows (`windows-latest`)** and **Ubuntu (`ubuntu-latest`)** via [`.github/workflows/ci.yml`](.github/workflows/ci.yml).

## License

`Nullis` Core is licensed under the **Apache License, Version 2.0**. Copyright © 2026 **Siddhant Rattu**. See [LICENSE](LICENSE) and [NOTICE](NOTICE). Commercial Pro extensions reside in the separate proprietary `Nullis-Pro` repository.
