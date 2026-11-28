# Changelog

All notable changes to **Nullis** are documented in this file.

## [0.1.0] - 2026-11-28

### Added
* **Phase 9 — Nullis Rebrand, Packaging, Native Windows Integration & Commercial Readiness:**
  * User-scope Windows Explorer right-click integration (`"Add to Nullis"`) and login autostart via `HKCU` Registry (`win_integration.py` / `win-setup` / `quick-add`).
  * Built-in GitHub Releases auto-updater (`updater.py` / `check-updates`) with `SHA256SUMS.txt` verification (`build_release.ps1` + `.github/workflows/release.yml`).
  * Open-core licensing (`NULLIS2.*` asymmetric **Ed25519** offline signed keys—public key only in client code), tamper-evident SHA-256 hash-chained SQLite audit log (`audit.db`), and 5 vertical domain templates (`general`, `engineering`, `legal`, `financial`, `medical`) in **Templates & Admin**.
  * Monochrome Black & Light UI (Ollama / OpenCode style), custom `nullis.ico`, Inno Setup 6 (`packaging/windows/nullis.iss`), PyInstaller (`packaging/windows/nullis.spec`), Tauri v2 sidecar wrapper (`packaging/tauri/`), and GitHub Actions signed installer pipeline (Azure Trusted Signing + SignPath.io).
* **Phase 7 — Deeper Agent Intelligence, Saved Chats & Self-Improvement:**
  * Persistent SQLite chat threads (`chats.db`) with full-text search, answer bookmarking, and Markdown / Word (`.docx`) / PDF export with Cited Sources appendix.
  * Sandboxed Python math/table runner (`run_python_calc`), optional DuckDuckGo web search fallback (`web_search`), and batch structured extraction across documents into CSV (`extract` / **Batch Extract** tab).
  * Feedback-to-Fine-Tuning loop: 👍 / 👎 + inline answer corrections in Chat exported directly as SFT/DPO/GRPO JSONL + ready-to-run Unsloth Colab/Kaggle notebook (`finetune-export` / **Self-Improve (HF)** tab).
* **Phase 6 — ONNX Reranker & Multi-Format Ingestion:**
  * Structure-aware PDF/Markdown/TXT parser (`pymupdf4llm`) with page numbers, hierarchical section paths, and contextual chunk headers.
  * Two-stage retrieval: Stage 1 Dense (`nomic-embed-text`) + `BM25Okapi` RRF -> Stage 2 Hugging Face Cross-Encoder (`BAAI/bge-reranker-v2-m3`).
  * Bounded 4-tool agentic loop (`search_documents`, `read_surrounding_context`, `exact_text_search`, `list_documents`) with inline `[filename, p.X]` citations and low-confidence retry hints.
  * Step 5 retrieval ablation & end-to-end QA benchmark harness (`eval`).
* **Phase 1 — Model-Agnostic Engine & Workspaces:**
  * `OllamaProvider` (capability probing for `tools`, `thinking`, `vision`, `context_length`) and `OpenAICompatibleProvider` (LM Studio, `llama-server`, vLLM).
  * Automatic fallback from agentic tool calling to Direct Hybrid+Rerank RAG when a model lacks tool support.
  * Isolated workspaces (`index/<name>/`) with embedding compatibility checks, legacy index migration, and file deletion compaction.
  * Persistent user settings in `%APPDATA%\LocalRAG\config.json`.
* **Phase 2 — FastAPI Server & SSE Streaming (`localhost:8420`):**
  * Streaming chat (`POST /api/chat/stream`), drag-and-drop multipart uploads, Watchdog live folder sync, hardware/VRAM guidance (`GET /api/hardware`), retrieval debugger, and eval endpoints.
* **Phase 3 — Windows Desktop App & System Tray:**
  * Dark-mode desktop web UI (`Chat`, `Knowledge Base`, `Settings & Hardware`, `Benchmarks`) with clickable citation drawer.
  * `PyWebView` window + `pystray` system tray (`launch_app.ps1` / `rag-agent desktop`).
* **Phase 4 & 5 — Onboarding, Windows Packaging & GitHub CI/CD:**
  * First-run onboarding status check, one-click Ollama model pulling, and sample PDF loader in UI & `/api/onboarding/*`.
  * Windows installer (`scripts/install_windows.ps1`), release archiver (`scripts/build_release.ps1`), docs, and GitHub Actions CI/Release workflows.
