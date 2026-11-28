# Nullis — Local-First Agentic Hybrid RAG Desktop & CLI Suite

[![License](https://img.shields.io/badge/License-Apache_2.0-black.svg)](LICENSE)
[![CI](https://github.com/SiddhantRattu/Nullis/actions/workflows/ci.yml/badge.svg)](https://github.com/SiddhantRattu/Nullis/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/SiddhantRattu/Nullis?color=black&label=Release)](https://github.com/SiddhantRattu/Nullis/releases)
[![Python](https://img.shields.io/badge/Python-3.12%2B-black.svg)](pyproject.toml)
[![Local-First](https://img.shields.io/badge/Runtime-100%25_Local_%2F_Ollama_%2B_ONNX-black.svg)](docs/ARCHITECTURE.md)

**Nullis** is an offline-first, citation-grounded agentic RAG desktop application and CLI workspace engineered by **Siddhant Rattu**. It combines hybrid dense + BM25 retrieval, pure ONNX cross-encoder reranking (zero PyTorch runtime overhead), multi-format document parsing with OCR and vision support, a tool-calling research agent, batch structured extraction, Unsloth fine-tuning dataset export, and tamper-evident audit logging.

> **100% local by default.** Documents, vector indices, reranker inference, and chat history stay on your machine via Ollama and ONNX Runtime, with optional OpenAI-compatible remote endpoints when explicitly configured.

---

## Key Capabilities

- **Agentic 4-Tool Research Loop (`search_docs`, `read_page`, `list_docs`, `calculator`)**: Inspects full pages, verifies exact numbers, rejects unsupported claims, and attaches clickable `[filename, p.X]` page-level citations.
- **Hybrid Retrieval + Pure ONNX Reranking**: Combines `nomic-embed-text` dense cosine embeddings, BM25 lexical scoring via Reciprocal Rank Fusion (`RRF`), and `BAAI/bge-reranker-v2-m3` INT8 ONNX cross-encoder reranking (`onnxruntime` + `tokenizers`, CPU-friendly to preserve 8 GB GPU VRAM).
- **Multi-Format Ingestion, OCR & Vision**: Parses `.pdf` (via PyMuPDF / `pymupdf4llm`), `.docx`, `.pptx`, `.xlsx`, `.csv`, `.md`, and `.txt`. Includes optional RapidOCR (`--ocr`) for scanned PDFs/images, multimodal vision captioning (`--vision`), contextual chunk prefixes (`--contextual`), SHA-256 deduplication, and real-time folder watching.
- **Modern Monochrome Desktop UI (Phases 1–7 & 9)**:
  - Native desktop window (`pywebview`) with system tray (`pystray`) or browser mode (`--browser`).
  - Minimalist **Auto / Light / Dark** monochrome design with 7 views: **Chat**, **Knowledge Base**, **Batch Extract**, **Self-Improve (HF)**, **Settings & Hardware**, **Benchmarks**, and **Templates & Admin**.
  - Drag-and-drop upload directly into Chat, clickable inline `[file, p.X]` Source Inspector with rerank confidence bars, saved chat sessions, Markdown/JSON export, keyboard shortcuts (`Ctrl+K` Command Palette, `Ctrl+B` sidebar toggle, `Ctrl+Shift+L` theme cycle).
- **Structured Batch Extraction & Domain Templates**: Extract structured tables across all workspace documents directly to CSV (`extract` CLI & UI) and switch system templates (`legal_contract`, `financial_audit`, `engineering_spec`, `general_research`).
- **Self-Improving Fine-Tuning Loop**: Rate answers (`1–5` stars), record grounded corrections, track benchmark runs (`eval`), and export JSONL ShareGPT / Alpaca / OpenAI datasets (`finetune-export`) for Unsloth QLoRA fine-tuning.
- **Enterprise Readiness, Windows Integration & Ed25519 Licensing**:
  - Tamper-evident SHA-256 hash-chained audit logs (`audit list`, `audit verify`, `audit export`).
  - Asymmetric **Ed25519** offline license verification (`NULLIS2.<payload>.<sig>`, public key embedded, vendor private key kept offline).
  - Windows Start Menu / Desktop shortcuts (`scripts/create_shortcuts.ps1`), Explorer `"Add to Nullis"` context menu (`win-setup`), and GitHub Releases update checker (`check-updates`).

---

## Architecture Overview

```mermaid
flowchart LR
    Docs["PDF / DOCX / PPTX / XLSX / CSV / MD / TXT"] --> Ingest["Ingestor + PyMuPDF + RapidOCR + Vision"]
    Ingest --> Index["SQLite-free Workspace Index (Vectors + Chunks + BM25)"]
    Query["User Query (Desktop UI / CLI / FastAPI)"] --> Retrieve["Hybrid Search (Dense + BM25 + RRF)"]
    Retrieve --> Rerank["ONNX Cross-Encoder Reranker (bge-reranker-v2-m3 INT8)"]
    Rerank --> Agent["Tool-Calling Agent Loop (Ollama / OpenAI-Compatible)"]
    Agent -->|"search_docs / read_page / list_docs / calculator"| Index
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

## Quickstart (Windows 11 / PowerShell)

### Prerequisites
- Python **3.12+** and [`uv`](https://docs.astral.sh/uv/) (optional, recommended)
- [Ollama](https://ollama.com) running locally with models pulled:
  ```powershell
  ollama pull qwen3.5:4b
  ollama pull nomic-embed-text:latest
  ```

### Clone the Repository
```powershell
git clone https://github.com/SiddhantRattu/Nullis.git
cd Nullis
```

### Option A — Automated Windows Setup
```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\install_windows.ps1
```
Create Start Menu / Desktop shortcuts and launch the desktop tray app:
```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\create_shortcuts.ps1
powershell -ExecutionPolicy Bypass -File .\launch_app.ps1
```

### Option B — Virtual Environment Setup
```powershell
uv sync
.\.venv\Scripts\python.exe -m rag_agent init-samples
.\.venv\Scripts\python.exe -m rag_agent ingest --workspace default
.\.venv\Scripts\python.exe -m rag_agent desktop
```

> **Windows Smart App Control note:** Run Python via `.\.venv\Scripts\python.exe -m rag_agent ...` with the leading `.\` rather than calling unsigned `.venv\Scripts\*.exe` shims directly, which Windows Smart App Control may block (`os error 4551`). See [docs/SIGNING_AND_RELEASE.md](docs/SIGNING_AND_RELEASE.md) for code-signing instructions.

---

## CLI Command Reference

Run any command using `.\.venv\Scripts\python.exe -m rag_agent <command>` (or `nullis <command>` when installed into an active environment):

| Command | Purpose |
| --- | --- |
| `desktop` | Launch native desktop window + system tray (`--browser` for browser tab, `--no-watch` to disable watcher) |
| `serve` | Run the FastAPI backend & Web UI without native pywebview (`http://127.0.0.1:8000`) |
| `ingest` | Index documents (`--workspace`, `--force`, `--prune`, `--ocr/--no-ocr`, `--vision/--no-vision`, `--contextual/--no-contextual`) |
| `sync` | Re-ingest watched folders across workspaces |
| `search` / `query` / `chat` | Run raw hybrid search, one-shot cited Q&A, or interactive terminal chat |
| `extract` | Batch-extract comma-separated schema fields across workspace documents to CSV |
| `eval` | Run retrieval & grounded generation benchmarks (`eval/sample_questions.json`) |
| `finetune-export` | Export rated answers (`min_rating`) to ShareGPT / Alpaca / OpenAI JSONL |
| `workspace {list,create,use,delete,watch,unwatch}` | Manage isolated document workspaces and watched directories |
| `config {path,show,set,reset}` | Inspect or modify persistent JSON settings (`models`, `reranker`, `num_ctx`, `theme`, etc.) |
| `audit {list,verify,export}` | Inspect, verify SHA-256 hash chain integrity, or export audit logs |
| `license {status,activate,keygen,issue}` | Manage Ed25519 `NULLIS2` licenses (`keygen`/`issue` for vendor offline issuance) |
| `quick-add` / `win-setup` / `check-updates` | Ingest a file/folder, register Explorer `"Add to Nullis"`, or check release updates |

---

## Roadmap Status

- **Phases 1–7 & Phase 9 (Completed):** Agentic tool loop, hybrid RRF + pure ONNX reranker, native desktop app & tray, monochrome Auto/Light/Dark UI, multi-format + OCR/vision ingestion, batch extraction, Unsloth dataset export, workspace isolation & watcher, hash-chained audit logs, Ed25519 licensing, headless Linux CI fix, and Windows packaging scripts.
- **Phase 8 (Deferred / Future):** External MCP tool connectors and optional cloud connectors.

---

## Documentation & Project Files

| Document | Description |
| --- | --- |
| [docs/USER_GUIDE.md](docs/USER_GUIDE.md) | Complete end-user & power-user manual (Desktop UI, CLI, 8 GB VRAM tuning, Licensing, Troubleshooting) |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | System internals, hybrid index layout, ONNX reranking, and agent tool schemas |
| [docs/Nullis_Full_Report.pdf](docs/Nullis_Full_Report.pdf) | 10-page technical, benchmark & commercialization report PDF |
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

CI runs automatically on **Windows (`windows-latest`)** and **Ubuntu (`ubuntu-latest`)** via [`.github/workflows/ci.yml`](.github/workflows/ci.yml), and tagged releases (`v*.*.*`) trigger [`.github/workflows/release.yml`](.github/workflows/release.yml).

## Code Signing Policy

Free code signing provided by [SignPath.io](https://signpath.io/), certificate by [SignPath Foundation](https://signpath.org/).

- **Team Roles:** Committers, Reviewers, and Approvers — **Siddhant Rattu** (Project Maintainer).
- **Privacy Policy:** Nullis executes **100% locally by default** (Ollama + ONNX Runtime) and does not transfer any user documents, queries, or telemetry to external networked systems unless explicitly configured or requested by the user (such as an optional OpenAI-compatible remote endpoint or a manual release update check).

## License

Licensed under the **Apache License, Version 2.0**. Copyright © 2026 **Siddhant Rattu**. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
