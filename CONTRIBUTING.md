# Contributing to Nullis

Thank you for contributing! This project keeps local-first AI simple, inspectable, and benchmark-driven.

## Development Setup

```powershell
# Clone and install dependencies using system Python 3.12+
uv sync --python-preference only-system

# Run the offline unit & API test suite (requires no GPU or running Ollama)
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

*(Note on Windows PowerShell: always prefix `.venv` with `.\` so PowerShell does not treat `.venv` as a module name.)*

## Project Structure

* `src/rag_agent/providers/` — `LLMProvider` abstraction (`OllamaProvider`, `OpenAICompatibleProvider`)
* `src/rag_agent/ingestion.py` — `pymupdf4llm` Markdown extraction, heading-aware contextual chunking, and folder sync
* `src/rag_agent/store.py` — SQLite + NumPy + `BM25Okapi` hybrid store with RRF fusion and deletion compaction
* `src/rag_agent/reranker.py` — Lazy-loaded Hugging Face Cross-Encoder (`BAAI/bge-reranker-v2-m3`)
* `src/rag_agent/agent.py` — Bounded 4-tool agentic loop with automatic `direct` RAG fallback and SSE streaming
* `src/rag_agent/server/` — FastAPI server, Watchdog folder watcher, and hardware advisor
* `src/rag_agent/ui/` — Zero-build vanilla HTML/CSS/ES6 desktop UI
* `src/rag_agent/desktop.py` — `PyWebView` desktop window + `pystray` system tray

## Pull Request Guidelines

1. Keep changes focused and modular.
2. Add or update unit tests in `tests/` using mocked providers/embedders so CI passes offline on both Windows and Linux.
3. Run `.\.venv\Scripts\python.exe -m unittest discover -s tests -v` before opening a PR.
4. Preserve existing CLI flags and API response shapes unless updating `docs/USER_GUIDE.md` and `README.md` alongside the change.
