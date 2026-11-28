# User Guide — Nullis

## 1. Quick Start on Windows

1. Install **Ollama** from `https://ollama.com/download/windows` and ensure it is running.
2. Pull the starter models:
   ```powershell
   ollama pull qwen3.5:4b
   ollama pull nomic-embed-text
   ```
3. Run the installer script (and optionally create a Desktop shortcut):
   ```powershell
   powershell -ExecutionPolicy Bypass -File .\scripts\install_windows.ps1 -CreateShortcut
   ```
4. Launch the Desktop App:
   ```powershell
   powershell -ExecutionPolicy Bypass -File .\launch_app.ps1
   ```
   *(If you run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, you can invoke `.\launch_app.ps1` directly without `-ExecutionPolicy Bypass`.)*
   On first run, the **Setup Checklist** banner inside Chat verifies Ollama connectivity, checks your LLM and embedding models, and lets you click **Load Sample PDFs** to test immediately.

*(Note: Clicking the window close button minimizes the app to the Windows system tray. Right-click the tray icon to reopen, sync watched folders, open in browser, or quit.)*

---

## 2. Using Your Own PDFs, Markdown & Text Files

### Via the Desktop UI
1. Open the **Knowledge Base** tab.
2. Select or create a workspace (for example, `papers` or `manuals`).
3. Drag and drop `.pdf`, `.md`, or `.txt` files into the upload box—or add a local folder under **Watched Folders** so Watchdog indexes new or edited files automatically.

### Via the CLI
Always invoke Python via `.\.venv\Scripts\python.exe` (with the leading `.\`):

```powershell
# Index a folder into the active workspace
.\.venv\Scripts\python.exe -m rag_agent ingest .\data

# Sync watched folders and prune deleted files
.\.venv\Scripts\python.exe -m rag_agent sync

# Inspect Stage 1 Hybrid vs. Stage 2 HF Reranker scores
.\.venv\Scripts\python.exe -m rag_agent search "your technical term"

# Ask a question with thinking & citations
.\.venv\Scripts\python.exe -m rag_agent query "Summarize section 2 limits" --show-sources

# Interactive terminal chat
.\.venv\Scripts\python.exe -m rag_agent chat
```

---

## 3. Switching Models & Providers

You can switch models live in the **Chat** top bar, in **Settings & Hardware**, or via CLI:

```powershell
# List installed models and detected capabilities (tools, thinking, vision, context)
.\.venv\Scripts\python.exe -m rag_agent models

# Persist a different Ollama model
.\.venv\Scripts\python.exe -m rag_agent config set llm_model phi4-mini:latest

# Or connect to LM Studio / llama-server (OpenAI-compatible)
.\.venv\Scripts\python.exe -m rag_agent config set provider openai_compatible
.\.venv\Scripts\python.exe -m rag_agent config set openai_base_url http://127.0.0.1:1234/v1
```

If you select a model that does not support tool calling (for example `dolphin-void-runner:latest`), `rag_mode = "auto"` automatically switches to **Direct Hybrid+Rerank RAG** so every model works out of the box.

---

## 4. Managing Workspaces & Embedding Models

Each workspace under `index/<name>/` stores its own SQLite database, NumPy embedding matrix, and embedding model metadata (`embed_model`, `embed_dim`):

```powershell
.\.venv\Scripts\python.exe -m rag_agent workspace list
.\.venv\Scripts\python.exe -m rag_agent workspace create manuals
.\.venv\Scripts\python.exe -m rag_agent workspace use manuals
```

If you change `embed_model`, create a new workspace or run `ingest --force` to rebuild the vectors cleanly—mixing vectors from different embedding models is blocked automatically.

---

## 5. Evaluation Benchmarks

Create a JSON test set modeled after [eval/sample_questions.json](../eval/sample_questions.json) (including 2–3 `"unanswerable": true` questions) and run it from the **Benchmarks** tab or CLI:

```powershell
.\.venv\Scripts\python.exe -m rag_agent eval eval\sample_questions.json --compare-baseline --no-think
```

* Check **Retrieval Recall@5** first—if it is low, adjust chunk size (`RAG_CHUNK_SIZE_CHARS`) or test queries in the **Retrieval Debugger**.
* Check **QA Pass Rate & Citations** second—lower `temperature` (`0.1–0.15`), enable thinking mode, or compare another model.

---

## 6. Hardware & VRAM Tuning (8 GB GPUs)

* Keep `reranker_device = "cpu"` on 8 GB VRAM GPUs so `BAAI/bge-reranker-v2-m3` does not compete with Ollama for VRAM.
* Keep `num_ctx = 8192` unless you enable quantized KV cache in Ollama:
  ```powershell
  [Environment]::SetEnvironmentVariable("OLLAMA_FLASH_ATTENTION", "1", "User")
  [Environment]::SetEnvironmentVariable("OLLAMA_KV_CACHE_TYPE", "q8_0", "User")
  ```
  After restarting Ollama, `num_ctx = 16384` runs reliably in 8 GB VRAM.

---

## 7. Windows Troubleshooting

* **`CouldNotAutoLoadModule` in PowerShell:** Always include the leading `.\` (`.\.venv\Scripts\python.exe -m rag_agent ...`).
* **Windows Application Control (`os error 4551`):** Unsigned `.exe` shims like `.venv\Scripts\rag-agent.exe` may be blocked by Windows Smart App Control. Always launch via `.\launch_app.ps1` or `.\.venv\Scripts\python.exe -m rag_agent ...`.
* **Scanned image PDFs:** Install RapidOCR (`uv pip install --python .\.venv\Scripts\python.exe rapidocr-onnxruntime`) and toggle **Enable RapidOCR** in Settings (or pass `--ocr` to `ingest`).
