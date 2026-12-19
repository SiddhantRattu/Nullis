# Contributing to Nullis

Thank you for contributing! This project keeps local-first AI simple, inspectable, and benchmark-driven.

## Prerequisites & Development Setup

- **Operating Systems:** Windows 11 and Linux (Ubuntu 22.04 / 24.04 LTS & Debian — CI runs on both `windows-latest` and `ubuntu-latest`)
- **System Python:** 3.12+ (tested on Python 3.12 in CI and Python 3.14 on Windows)
- **Package Manager:** [`uv`](https://docs.astral.sh/uv/) (installs `duckdb`, `sqlite-vec`, `onnxruntime`, `tokenizers`, `rapidocr-onnxruntime`, `pymupdf4llm`, `openpyxl`, `python-docx`, `python-pptx`, `fastapi`, `pydantic-monty`, etc.)
- **Linux runtime libraries:** On Ubuntu/Debian, run `bash scripts/install_linux.sh` (or install `libgl1 libglib2.0-0 libsm6 libxext6 libxrender1` for OpenCV / RapidOCR).

### Windows (PowerShell)
```powershell
# Clone and install dependencies using system Python 3.12+
uv sync --python-preference only-system

# Run the offline unit & API test suite (185 tests; requires no GPU or running Ollama)
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
*(Note on Windows PowerShell: always prefix `.venv` with `.\` so PowerShell does not treat `.venv` as a module name and avoids Smart App Control issues on `.venv\Scripts\*.exe` shims.)*

### Linux (Ubuntu / Debian)
```bash
# Bootstrap system libraries, uv, and Python 3.12 environment
bash scripts/install_linux.sh

# Run the offline unit & API test suite (185 tests; requires no GPU or running Ollama)
uv run --no-sync python -m unittest discover -s tests -v
```

## Project Structure

* `src/rag_agent/providers/` — `LLMProvider` abstraction (`HuggingFaceLocalProvider` managed `llama-server`, `OllamaProvider`, `OpenAICompatibleProvider` including **Magnitude**)
* `src/rag_agent/model_hub.py` — Built-in Hugging Face GGUF search, hardware-fit scoring, resumable downloads, and `llama-server` installer (`CUDA`/`Vulkan`/`Metal`/`CPU`)
* `src/rag_agent/embeddings.py` — `OllamaEmbedder` and zero-VRAM-swap CPU pure-ONNX `OnnxEmbedder` (`onnxruntime` + `tokenizers`)
* `src/rag_agent/ingestion.py` — Multi-format parser (`pymupdf4llm` with PyMuPDF fallback, `.docx`, `.pptx`, `.xlsx`, `.csv`, `.tsv`, `.geojson`, `.xml`, `.cdl`, `.md`, `.txt`), deterministic spreadsheet schema summaries, `rapidocr` / `ibm/granite-docling:258m` / `glm-ocr` OCR, vision, and contextual sync
* `src/rag_agent/store.py` — Single-file SQLite hybrid store (`sqlite-vec` `vec0` float32 + quantized `vec_int8`/`vec_bit` shortlist cascade + disk-backed `chunks_fts` FTS5 BM25 + RRF + NumPy fallback)
* `src/rag_agent/duckdb_tool.py` — Read-only embedded DuckDB SQL analytics (`query_table`) over workspace CSV/XLSX files with pre-load configuration lock & row/timeout caps
* `src/rag_agent/reranker.py` — Lazy-loaded pure-ONNX Cross-Encoder (`cross-encoder/ettin-reranker-32m-v1` / `BAAI/bge-reranker-v2-m3`)
* `src/rag_agent/agent.py` & `research.py` — Bounded 8-tool agentic loop (`search_documents`, `read_surrounding_context`, `exact_text_search`, `list_documents`, `query_table`, `run_python_calc`, `web_search`, `save_user_memory`), 4-mode chat, Deep Research human-in-the-loop planning, CiteFix & Trust Score
* `src/rag_agent/server/` — FastAPI SSE server (`127.0.0.1:8420`, loopback Origin guard, optional `RAG_API_TOKEN`), Watchdog folder watcher, and Windows/Linux hardware advisor
* `src/rag_agent/ui/` — Zero-build vanilla HTML/CSS/ES6 desktop UI (auto-preconfigured General Mode + Developer Mode)
* `src/rag_agent/desktop.py` — `PyWebView` desktop window + `pystray` system tray (Windows native + Ubuntu browser / GTK3-WebKit2GTK)

## Pull Request Guidelines

1. Keep changes focused and modular.
2. Add or update unit tests in `tests/` using mocked providers/embedders so CI passes offline on both Windows and Linux.
3. Run `python -m compileall -q src tests` and `python -m unittest discover -s tests -v` before opening a PR.
4. Keep `.sh` scripts using LF line endings (`.gitattributes` enforces `*.sh text eol=lf`).
5. Preserve existing CLI flags and API response shapes unless updating `docs/USER_GUIDE.md` and `README.md` alongside the change.
