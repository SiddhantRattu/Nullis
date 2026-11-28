<p align="left">
  <img src="assets/nullis-icon.svg" alt="Nullis" width="56" height="56">
</p>

# Nullis User Guide

Welcome to **Nullis** — a local-first agentic Hybrid RAG desktop application and CLI suite built by **Siddhant Rattu**. Every query runs on your own hardware using local Ollama models and pure ONNX cross-encoder reranking, producing verbatim-grounded answers with clickable page-level citations (`[filename, p.X]`).

> **Windows command convention:** Throughout this guide, invoke the Python CLI from the repository root with a leading `.\` (e.g., `.\.venv\Scripts\python.exe -m rag_agent ...`). This avoids PowerShell module resolution issues and avoids Windows Smart App Control `os error 4551` on unsigned `.venv\Scripts\*.exe` shims.

---

## Table of Contents

1. [Installation & First Launch](#1-installation--first-launch)
2. [Desktop Interface & Keyboard Shortcuts](#2-desktop-interface--keyboard-shortcuts)
3. [Workspaces, Multi-Format Ingestion, OCR & Watchers](#3-workspaces-multi-format-ingestion-ocr--watchers)
4. [Chatting, Citations, Bookmarks & Exports](#4-chatting-citations-bookmarks--exports)
5. [Agent Tools, Domain Templates & Batch Extraction](#5-agent-tools-domain-templates--batch-extraction)
6. [Self-Improving Loop & Unsloth Fine-Tuning Export](#6-self-improving-loop--unsloth-fine-tuning-export)
7. [Providers, Model Selection & 8 GB VRAM Tuning](#7-providers-model-selection--8-gb-vram-tuning)
8. [Benchmarks, Audit Logs, Auto-Updater & Ed25519 Licensing](#8-benchmarks-audit-logs-auto-updater--ed25519-licensing)
9. [Complete CLI Reference & Troubleshooting](#9-complete-cli-reference--troubleshooting)

---

## 1. Installation & First Launch

### Step 1: Install Ollama & Pull Models
Install [Ollama](https://ollama.com) and pull a chat model plus the default embedding model:

```powershell
ollama pull qwen3.5:4b
ollama pull nomic-embed-text:latest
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
uv sync
.\.venv\Scripts\python.exe -m rag_agent init-samples
.\.venv\Scripts\python.exe -m rag_agent ingest --workspace default
```

### Step 3: Launch Desktop App or Browser Mode
```powershell
# Native pywebview desktop window + system tray icon
.\.venv\Scripts\python.exe -m rag_agent desktop

# Or open in your default browser at http://127.0.0.1:8000
.\.venv\Scripts\python.exe -m rag_agent desktop --browser
```

Optional Windows conveniences:
- **Start Menu & Desktop Shortcuts:** `powershell -ExecutionPolicy Bypass -File .\scripts\create_shortcuts.ps1`
- **Quick Tray Launch Script:** `powershell -ExecutionPolicy Bypass -File .\launch_app.ps1`
- **Windows Explorer `"Add to Nullis"` Context Menu:** `.\.venv\Scripts\python.exe -m rag_agent win-setup`

---

## 2. Desktop Interface & Keyboard Shortcuts

Nullis uses a minimalist monochrome **Auto / Light / Dark** interface organized into **7 views** in the left sidebar:

| View | Purpose |
| --- | --- |
| **Chat** | Cited streaming Q&A, drag-and-drop upload, tool-call trace, Source Inspector, saved sessions & exports |
| **Knowledge Base** | Workspace selector/creator, file upload, ingestion flags (OCR / Vision / Contextual), folder watcher toggle, indexed file list |
| **Batch Extract** | Extract structured fields across every document in a workspace and export CSV tables |
| **Self-Improve (HF)** | Inspect user ratings/corrections, filter by star threshold, and export JSONL datasets for Unsloth |
| **Settings & Hardware** | Switch Ollama vs. OpenAI-compatible endpoints, tune `num_ctx`, toggle `reranker` / `reranker_device`, change theme & license |
| **Benchmarks** | Run grounded accuracy and latency evaluations directly against workspace test sets |
| **Templates & Admin** | Switch system prompt domain templates, verify/export SHA-256 audit logs, check updates |

### Global Keyboard Shortcuts
- **`Ctrl + K`**: Open the **Command Palette** (jump to any view, switch workspace, run re-ingest, toggle theme)
- **`Ctrl + B`**: Collapse or expand the sidebar
- **`Ctrl + Shift + L`**: Cycle theme (`Auto` → `Light` → `Dark`)

---

## 3. Workspaces, Multi-Format Ingestion, OCR & Watchers

Nullis isolates indices into named **workspaces** (such as `default`, `legal`, or `research`) so unrelated corpora never bleed into each other.

### Supported File Formats
- **Documents:** `.pdf`, `.docx`, `.pptx`
- **Spreadsheets & Structured Text:** `.xlsx`, `.csv`
- **Plain Text & Notes:** `.md`, `.txt`

### Advanced Ingestion Flags
1. **Local OCR (`--ocr`)**: Uses `rapidocr-onnxruntime` when a PDF page yields little or no selectable text (scanned documents, diagrams, screenshots).
2. **Vision Descriptions (`--vision`)**: Sends pages/images to a configured multimodal vision model (such as `qwen2.5vl`) to index embedded charts and figures.
3. **Contextual Chunking (`--contextual`)**: Prepends a short document-level summary header to each chunk before embedding, improving recall on ambiguous pronoun/section references.
4. **SHA-256 Deduplication & `--prune`**: Re-running `ingest` skips unchanged files via content hash. Pass `--prune` to remove deleted source files from the index, or `--force` to rebuild everything.

### Drag-and-Drop, Explorer Menu & Folder Watchers
- **In Chat or Knowledge Base:** Drag files straight onto the Chat pane or drop zone to ingest into the active workspace immediately.
- **Right-click in Windows Explorer:** After running `win-setup`, right-click any supported file or folder → **Add to Nullis** (`quick-add` CLI).
- **Real-time Folder Watchers:** Attach a folder to automatically re-index changes while Nullis Desktop runs:
  ```powershell
  .\.venv\Scripts\python.exe -m rag_agent workspace watch C:\Users\You\Documents\Papers --workspace research
  ```

---

## 4. Chatting, Citations, Bookmarks & Exports

### Asking Grounded Questions & Inspecting Sources
- Ask natural-language questions in **Chat**. Nullis displays live agent steps (`search_docs`, `read_page`, `list_docs`, `calculator`) as it verifies evidence.
- Every factual claim includes clickable inline citations such as `[nebula_architecture_spec.pdf, p.1]`. Clicking a citation opens the **Source Inspector** drawer with the exact retrieved text, page number, and ONNX rerank confidence bar.
- If the corpus does not support an answer, Nullis explicitly states that the documents do not contain the information instead of guessing.

### Saved Sessions, Bookmarks & Export
- Conversations are saved locally in your session list so you can revisit or resume threads.
- Bookmark high-value answers for fast retrieval later.
- Export any conversation as clean **Markdown (`.md`)** or structured **JSON (`.json`)**.

---

## 5. Agent Tools, Domain Templates & Batch Extraction

### Built-In 4-Tool Agent Loop
1. `search_docs(query, top_k)` — Hybrid Dense + BM25 + RRF + ONNX Cross-Encoder retrieval.
2. `read_page(source, page)` — Reads the full verbatim page or slide so the agent never stops at a truncated snippet.
3. `list_docs()` — Lists every indexed document and page/chunk count in the workspace.
4. `calculator(expression)` — Exact Python math evaluation for percentages, totals, ratios, and conversions.

### Domain Templates (**Templates & Admin** Tab)
Select specialized system prompts tailored to your document set:
- `general_research` — Balanced technical/research citation prompt (default)
- `legal_contract` — Clause-exact contract obligation, liability, and date analysis
- `financial_audit` — Strict numerical verification and variance commentary
- `engineering_spec` — Precise limits, protocols, tolerances, and system specs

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
3. Export JSONL in **ShareGPT**, **Alpaca**, or **OpenAI** format:
   ```powershell
   .\.venv\Scripts\python.exe -m rag_agent finetune-export --min-rating 4 --format sharegpt --out logs/train_sharegpt.jsonl
   ```
4. Train a custom LoRA/QLoRA adapter with Unsloth, export to GGUF, register it in Ollama, and select your fine-tuned model inside **Settings & Hardware**.

---

## 7. Providers, Model Selection & 8 GB VRAM Tuning

Nullis exposes persistent JSON settings via `config show`, `config set`, and the **Settings & Hardware** UI tab.

### Local Ollama vs. OpenAI-Compatible Endpoints
- **Local Ollama (Default):** `provider = "ollama"`, `base_url = "http://localhost:11434"`.
- **OpenAI-Compatible (`openai_compat`):** Point `base_url` and optional `api_key` to LM Studio, vLLM, OpenRouter, or an enterprise gateway when external endpoints are permitted.

### Recommended Settings for 8 GB VRAM GPUs (e.g., RTX 5060 Laptop)
Nullis defaults are specifically tuned so an 8 GB GPU runs smoothly without CUDA OOM crashes (`exit status 0xc0000409`):
- **`reranker_enabled = true`**, **`reranker_model = "BAAI/bge-reranker-v2-m3"`** (`onnx_model` INT8 quantized), and **`reranker_device = "cpu"`**: Offloads the ~570 MB ONNX cross-encoder to system RAM so your entire 8 GB GPU stays dedicated to Ollama KV cache and weights.
- **`num_ctx = 8192`**: Safe default context window alongside `qwen3.5:4b` and `nomic-embed-text:latest`.
- **Running `16384+` context:** Enable quantized KV cache in your environment before starting Ollama:
  ```powershell
  $env:OLLAMA_FLASH_ATTENTION = "1"
  $env:OLLAMA_KV_CACHE_TYPE = "q8_0"
  ```

---

## 8. Benchmarks, Audit Logs, Auto-Updater & Ed25519 Licensing

### Grounded Evaluation (`eval`)
Run retrieval (`Recall@5`, `MRR@5`) and grounded answer accuracy against [`../eval/sample_questions.json`](../eval/sample_questions.json):
```powershell
.\.venv\Scripts\python.exe -m rag_agent eval --file .\eval\sample_questions.json --workspace default
```

### Tamper-Evident Audit Log (`audit`)
Every workspace mutation, license change, and query event is appended to a SHA-256 hash-chained log:
```powershell
.\.venv\Scripts\python.exe -m rag_agent audit list --limit 25
.\.venv\Scripts\python.exe -m rag_agent audit verify
.\.venv\Scripts\python.exe -m rag_agent audit export --out audit_report.json
```

### Release Update Checker (`check-updates`)
Checks GitHub Releases (or **Templates & Admin → Check for Updates**) without phoning home automatically unless requested:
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
| **Ollama `exit status 0xc0000409` or slow generation on 8 GB VRAM** | Confirm `reranker_device` is `"cpu"` and lower `num_ctx` to `8192` in **Settings & Hardware**, or enable `OLLAMA_FLASH_ATTENTION=1` + `OLLAMA_KV_CACHE_TYPE=q8_0`. |
| **Scanned PDF returns empty chunks** | Re-run ingestion with OCR enabled: `.\.venv\Scripts\python.exe -m rag_agent ingest --workspace default --ocr --force`. |
| **First ONNX reranker run takes a few seconds** | The quantized `BAAI/bge-reranker-v2-m3` ONNX model downloads once from Hugging Face Hub and caches locally for subsequent instant startups. |
| **First-time port `8000` conflict** | Pass a custom port: `.\.venv\Scripts\python.exe -m rag_agent serve --port 8010`. |

---

## Further Reading

- [Project README](../README.md)
- [Architecture Specification](ARCHITECTURE.md)
- [Full Technical Report PDF](Nullis_Full_Report.pdf)
- [Signing & Release Guide](SIGNING_AND_RELEASE.md)
- [License (Apache-2.0)](../LICENSE) & [Notice](../NOTICE)
