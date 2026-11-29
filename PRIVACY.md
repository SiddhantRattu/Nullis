# Privacy Policy for Nullis

**Effective Date:** November 29, 2026  
**Publisher:** Siddhant Rattu  
**Repository:** [https://github.com/SiddhantRattu/Nullis](https://github.com/SiddhantRattu/Nullis)

---

## 1. Zero Telemetry & Local-First Design

**Nullis does not collect, store, track, sell, or transmit your personal information, documents, chat history, queries, or usage analytics to the developer or any third party.**

Nullis operates strictly on your local Windows device. By default, inference runs locally against your own Ollama server (`http://127.0.0.1:11434`), and embeddings/reranking run locally via ONNX Runtime on your CPU or GPU.

---

## 2. Data Stored Locally on Your Device

All data created or processed by Nullis remains exclusively on your computer:
- **Document Indexes & Vector Stores (`store.db`):** Stored locally in your workspace index directory (`%LOCALAPPDATA%\Nullis\index` when installed as a Microsoft Store MSIX package).
- **Chat Threads, Memory & Audit Logs (`chats.db`, `memory.db`, `audit.db`):** Stored locally in the same workspace index/logs directories (`%LOCALAPPDATA%\Nullis` for packaged Store installs).
- **Application Settings (`config.json`):** Stored locally in `%APPDATA%\Nullis\config.json` (or `%LOCALAPPDATA%\Nullis`).

Nullis does not include crash-reporting SDKs, advertising IDs, analytics trackers, or background telemetry services.

---

## 3. Optional User-Initiated Network Connections

While Nullis runs offline after setup, the application only makes outbound network requests when **you explicitly trigger or configure** one of the following optional features:
1. **Model Downloads (Hugging Face Hub — `huggingface.co`):** When downloading open-weight ONNX embedding or reranker models for local caching.
2. **Optional Web Search Fallback (`html.duckduckgo.com`):** Disabled by default (`enable_web_search = false`). Only active if you explicitly enable it in Settings, and automatically blocked by Nullis's egress guard after private workspace documents have been read during a turn.
3. **Optional Update Check (`api.github.com`):** When you request a release check against your configured GitHub repository.
4. **Custom OpenAI-Compatible Endpoints:** Only if you explicitly change the LLM provider from local Ollama (`127.0.0.1`) to an external URL of your choice.

Any requests sent to those optional external services are governed by those services' respective privacy policies.

---

## 4. Data Control & Deletion

You retain full control over all data stored by Nullis. To permanently delete all indexed documents, embeddings, chat threads, memories, logs, and settings, uninstall the application and delete:
- `%LOCALAPPDATA%\Nullis`
- `%APPDATA%\Nullis`

---

## 5. Contact & Privacy Inquiries

If you have questions about this Privacy Policy, please open an issue at:  
[https://github.com/SiddhantRattu/Nullis/issues](https://github.com/SiddhantRattu/Nullis/issues)
