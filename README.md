# Nullis

[![CI](https://img.shields.io/badge/CI-unittest%20pass-brightgreen)](#)
[![Python](https://img.shields.io/badge/Python-3.12%2B-blue)](#)
[![License](https://img.shields.io/badge/License-Apache%202.0-orange)](LICENSE)

**Nullis** is a privacy-first local AI desktop & CLI platform (**Local Hybrid RAG + ONNX Reranker + Agentic Loop**) built to make small local LLMs dramatically smarter on your own documents—combining **Hybrid Search** (Ollama embeddings + BM25 RRF), **pure ONNX INT8 Cross-Encoder Reranking** (`BAAI/bge-reranker-v2-m3`, zero PyTorch), **Watchdog auto-sync**, and a monochrome Black & Light **Windows Desktop App** (`PyWebView` + system tray).

---

## Highlights

* **Two-Stage Precision Retrieval:** Stage 1 fuses dense vectors (`nomic-embed-text`) and `BM25Okapi` via Reciprocal Rank Fusion; Stage 2 reranks the top 25 candidates with Hugging Face `BAAI/bge-reranker-v2-m3` so 4B–8B local models see only sharp top-5 excerpts.
* **Model & Provider Agnostic:** Works with **Ollama** (`qwen3.5:4b`, `phi4-mini`, `llama`, `gemma`, `hf.co/...` GGUFs) and any **OpenAI-compatible API** (LM Studio, `llama-server`, vLLM). Models without tool calling automatically fall back to Direct Hybrid+Rerank RAG.
* **Windows Desktop App + System Tray:** Clean dark-mode desktop UI with live SSE streaming (`Searching...` → `Reranking...` → `Thinking...` → tokens), clickable `[filename, p.X]` citation drawer, drag-and-drop PDF upload, Watchdog folder watching, and hardware/VRAM advisor.
* **Built-In Evaluation Harness:** Measures Dense vs. Hybrid vs. Reranked `Recall@5` and compares raw LLM baselines against Agentic RAG end-to-end.

---

## Architecture

```mermaid
flowchart LR
    Docs["PDFs / MD / TXT"] --> Parser["PyMuPDF4LLM + Contextual Chunker"]
    Parser --> Embed["Ollama Embeddings"]
    Embed --> Store["Workspace Store (SQLite + NumPy + BM25 RRF)"]
    Query["User Query"] --> Store
    Store -->|"Top 25 RRF"| Rerank["HF Cross-Encoder (BAAI/bge-reranker-v2-m3)"]
    Rerank -->|"Top 5"| Agent["RagAgent (4-Tool Loop or Direct Fallback)"]
    Agent --> Providers["Ollama / OpenAI-Compatible"]
    Providers --> API["FastAPI SSE (127.0.0.1:8420)"]
    API --> Shell["PyWebView Desktop + System Tray"]
```

---

## Verified Benchmark (`qwen3.5:4b` on 8 GB RTX 5060)

Evaluated on multi-page technical PDFs (`nebula_architecture_spec.pdf` & `nebula_ops_runbook.pdf`, 8 questions including multi-hop & unanswerable prompts):

| Metric | Raw `qwen3.5:4b` Baseline (No RAG) | Agentic Hybrid RAG + HF Reranker |
| :--- | :---: | :---: |
| **Retrieval Source Recall@5 / MRR@5** | — | **100.0% / 1.000** |
| **Answerable Keyword Accuracy** | 16.7% | **91.7%** |
| **Inline Citation Rate (`[file, p.X]`)** | 0% | **100.0%** |
| **Unanswerable Refusal Accuracy** | 0% | **100.0%** |

---

## Windows Quickstart

1. Install [Ollama](https://ollama.com/download/windows) and pull starter models:
   ```powershell
   ollama pull qwen3.5:4b
   ollama pull nomic-embed-text
   ```
2. Install dependencies (and optionally create a Desktop shortcut):
   ```powershell
   powershell -ExecutionPolicy Bypass -File .\scripts\install_windows.ps1 -CreateShortcut
   ```
3. Launch the Windows Desktop App:
   ```powershell
   powershell -ExecutionPolicy Bypass -File .\launch_app.ps1
   ```
   *(If you've enabled local scripts via `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, you can run `.\launch_app.ps1` directly.)*
   On first launch, use the **Setup Checklist** banner to verify models and click **Load Sample PDFs**, or drag-and-drop your own PDFs in the **Knowledge Base** tab.

---

## CLI & API Reference

*(Always prefix `.venv` with `.\` in Windows PowerShell.)*

```powershell
# Desktop app (PyWebView + tray) or browser + tray fallback
.\.venv\Scripts\python.exe -m rag_agent desktop
.\.venv\Scripts\python.exe -m rag_agent desktop --browser

# FastAPI server only (Swagger UI at http://127.0.0.1:8420/docs)
.\.venv\Scripts\python.exe -m rag_agent serve

# CLI workflow
.\.venv\Scripts\python.exe -m rag_agent status
.\.venv\Scripts\python.exe -m rag_agent models
.\.venv\Scripts\python.exe -m rag_agent ingest .\data
.\.venv\Scripts\python.exe -m rag_agent search "ERR-ING-429 retry backoff"
.\.venv\Scripts\python.exe -m rag_agent query "What is the max payload?" --show-sources
.\.venv\Scripts\python.exe -m rag_agent chat
.\.venv\Scripts\python.exe -m rag_agent extract --fields "max_payload,rate_limit" --out exports\specs.csv
.\.venv\Scripts\python.exe -m rag_agent finetune-export --out exports\unsloth_bundle.zip
.\.venv\Scripts\python.exe -m rag_agent win-setup --context-menu --autostart
.\.venv\Scripts\python.exe -m rag_agent audit verify
.\.venv\Scripts\python.exe -m rag_agent check-updates --repo owner/repo
.\.venv\Scripts\python.exe -m rag_agent eval eval\sample_questions.json --compare-baseline
```

---

## Documentation & License

* [User Guide](docs/USER_GUIDE.md) — Daily workflows, switching models, VRAM tuning, and Windows tips
* [Architecture](docs/ARCHITECTURE.md) — Pipeline internals and distribution upgrade path
* [Contributing](CONTRIBUTING.md) — Development setup and offline test suite
* [Changelog](CHANGELOG.md) — Release history
* [License](LICENSE) — Copyright © 2026 Siddhant Rattu — Licensed under the [Apache License 2.0](LICENSE) (see [NOTICE](NOTICE))
