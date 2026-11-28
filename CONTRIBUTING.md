# Contributing to Nullis

Thank you for contributing! This project keeps local-first AI simple, inspectable, and benchmark-driven.

## Prerequisites & Development Setup

- **System Python:** 3.12+ (tested on Python 3.12 in CI and Python 3.14 on Windows)
- **Package Manager:** [`uv`](https://docs.astral.sh/uv/) (installs `duckdb`, `sqlite-vec`, `onnxruntime`, `tokenizers`, `rapidocr-onnxruntime`, `pymupdf4llm`, `openpyxl`, `python-docx`, `python-pptx`, `fastapi`, etc.)
- **Linux headless note:** On Ubuntu/Debian without a desktop environment, ensure `libgl1` and `libglib2.0-0` are installed for OpenCV (`rapidocr-onnxruntime`).

```powershell
# Clone and install dependencies using system Python 3.12+
uv sync --python-preference only-system

# Run the offline unit & API test suite (31 tests; requires no GPU or running Ollama)
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

*(Note on Windows PowerShell: always prefix `.venv` with `.\` so PowerShell does not treat `.venv` as a module name.)*

## Project Structure

* `src/rag_agent/providers/` — `LLMProvider` abstraction (`OllamaProvider`, `OpenAICompatibleProvider`)
* `src/rag_agent/embeddings.py` — `OllamaEmbedder` and zero-VRAM-swap CPU pure-ONNX `OnnxEmbedder` (`onnxruntime` + `tokenizers`)
* `src/rag_agent/ingestion.py` — Multi-format parser (`pymupdf4llm`, `.docx`, `.pptx`, `.xlsx`, `.csv`, `.md`, `.txt`), deterministic spreadsheet schema summaries, `rapidocr` / `ibm/granite-docling:258m` / `glm-ocr` OCR, vision, and contextual sync
* `src/rag_agent/store.py` — Single-file SQLite hybrid store (`sqlite-vec` `vec0` cosine vectors + `BM25Okapi` + RRF + legacy `.npy` auto-migration + NumPy fallback)
* `src/rag_agent/duckdb_tool.py` — Read-only embedded DuckDB SQL analytics (`query_table`) over workspace CSV/XLSX files with strict validation & row/timeout caps
* `src/rag_agent/reranker.py` — Lazy-loaded pure-ONNX Cross-Encoder (`BAAI/bge-reranker-v2-m3`)
* `src/rag_agent/agent.py` — Bounded 7-tool agentic loop (`search_documents`, `read_surrounding_context`, `exact_text_search`, `list_documents`, `query_table`, `run_python_calc`, `web_search`) with automatic `direct` RAG fallback and SSE streaming
* `src/rag_agent/server/` — FastAPI server (`127.0.0.1:8420`), Watchdog folder watcher, and hardware advisor
* `src/rag_agent/ui/` — Zero-build vanilla HTML/CSS/ES6 monochrome desktop UI
* `src/rag_agent/desktop.py` — `PyWebView` desktop window + `pystray` system tray

## Pull Request Guidelines

1. Keep changes focused and modular.
2. Add or update unit tests in `tests/` using mocked providers/embedders so CI passes offline on both Windows and Linux.
3. Run `.\.venv\Scripts\python.exe -m unittest discover -s tests -v` before opening a PR.
4. Preserve existing CLI flags and API response shapes unless updating `docs/USER_GUIDE.md` and `README.md` alongside the change.
