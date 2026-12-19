import { $, copyText, esc, showToast } from "../core/api.js";
import { icon } from "../core/icons.js";
import { appState, getViews, navigate, on, registerView } from "../core/registry.js";

const GUIDE_CATEGORIES = [
  { id: "all", label: "All Topics", mode: "both" },
  { id: "quickstart", label: "Quickstart", mode: "both" },
  { id: "chat", label: "Ask & Verify", mode: "both" },
  { id: "files", label: "Files & Tables", mode: "both" },
  { id: "models", label: "AI Models", mode: "both" },
  { id: "geo", label: "Nullis Geo", mode: "both" },
  { id: "compliance", label: "Architecture & MCP", mode: "dev" },
  { id: "shortcuts", label: "Shortcuts & CLI", mode: "dev" },
  { id: "troubleshooting", label: "Help & Fixes", mode: "both" },
];

const GUIDE_SECTIONS = [
  {
    id: "five-min-quickstart",
    category: "quickstart",
    mode: "both",
    badge: "Start Here",
    title: "5-Minute Quickstart",
    summary: "Start asking private questions about your own files in three simple steps.",
    bullets: [
      "1. Prepare an AI Model: Open AI Models and click Use Model on a recommended option that fits your computer.",
      "2. Add Your Files: Drag and drop PDFs, Word docs, PowerPoints, or Excel spreadsheets right onto Chat or My Files.",
      "3. Ask Anything: Ask a question in plain English and click any page link inside the answer to inspect the exact source page.",
    ],
    actions: [
      { label: "Open My Files", view: "kb" },
      { label: "Open AI Models", view: "models" },
      { label: "Start Chatting", view: "chat" },
    ],
  },
  {
    id: "ui-modes",
    category: "quickstart",
    mode: "both",
    badge: "Modes",
    title: "General Mode vs. Developer Mode",
    summary: "Keep the interface clean by default, or unlock engineering controls whenever you want them.",
    bullets: [
      "General Mode (Default): Automatically pre-configures everything except your AI model (CPU ONNX embeddings & reranking, scanned-PDF OCR, safe context size, and local privacy) with a clean minimal sidebar.",
      "Developer Mode: Unlocks Benchmarks & Ablation, Self-Improve (GRPO/SEAL), Retrieval Debugger, Magnitude & Custom Hugging Face Repo/Quant pickers, and Templates & Admin.",
      "Switch anytime in Settings or press Ctrl+K. Switching back to General Mode restores optimal non-model defaults while keeping your chosen AI model.",
    ],
    actions: [{ label: "Open Settings", view: "settings" }],
  },
  {
    id: "ask-and-verify",
    category: "chat",
    mode: "general",
    badge: "Answers You Can Trust",
    title: "Four Chat Modes, Quick Replies & Verified Answers",
    summary: "Pick the right mode for your task—with instant Quick Replies and anti-hallucination grounding.",
    bullets: [
      "General Chat (Default): Brainstorm, draft, or attach files/images directly (stays isolated from saved workspace files). Simple greetings and short questions use Quick Replies for instant answers, and toggling Web enables live search.",
      "Ask My Files: Searches only your saved workspace documents and shows clickable [filename, p.X] page links.",
      "Spreadsheets & Charts: Queries Excel and CSV files with DuckDB SQL and renders clean downloadable SVG charts.",
      "Deep Research: Builds an editable multi-step Plan across live Web + your files, synthesizes a cited report, and saves Evidence Locker snapshots.",
      "Simple Trust Badges: Green ('Verified in your files') means claims matched your sources; fabricated web links are automatically stripped.",
    ],
    actions: [{ label: "Go to Chat", view: "chat" }],
  },
  {
    id: "chat-trust-dev",
    category: "chat",
    mode: "dev",
    badge: "Grounding",
    title: "4-Mode Chat, Quick Replies, Deep Research & Trust Score",
    summary: "Adaptive thinking speed in General Chat plus deterministic URL/citation grounding across all 4 modes.",
    bullets: [
      "General Chat (Default): Isolated from saved workspace files (reads explicit attachments only, CaMeL-isolated from web search). Uses _effective_think (Quick Replies) for greetings/meta/short turns while preserving full thinking on coding and analysis.",
      "Workspace RAG (Ask My Files): Strictly grounded retrieval with Smart Auto-Scope, CiteFix Auto-Attribution, PDF BBox Inspector, and Conformal Trust Score (Verified / Verify / Abstain).",
      "Data Analyst (Spreadsheets & Charts): query_table-first DuckDB SQL (NA nullstr handling, TRY_CAST + NULLS LAST), XML tool-parse retry recovery, and clean SVG charts with hidden raw JSON.",
      "Deep Research: Interactive Plan -> Approve -> Execute -> Synthesize across DDG/HN/arXiv/GitHub + local files with Deep Reflection, ONNX web reranking, Files-vs-Web table, Evidence Locker, and ungrounded-URL filtering.",
    ],
    actions: [{ label: "Go to Chat", view: "chat" }],
  },
  {
    id: "files-and-ocr-general",
    category: "files",
    mode: "general",
    badge: "Private Storage",
    title: "Adding Files, Extract to Table & Scanned PDFs",
    summary: "Everything you add stays strictly inside a local folder on your PC.",
    bullets: [
      "Supported Formats: PDF, Word (.docx), PowerPoint (.pptx), Excel (.xlsx), CSV, Markdown, and plain text (plus direct Ctrl+V paste and drag-and-drop in Chat, plus GeoJSON/TSV/XML/CDL when Nullis Geo is active).",
      "Extract to Table: Pull structured columns across all documents in your workspace into a clean CSV table.",
      "Scanned PDFs: Turn on 'Read scanned PDFs & images' before uploading scans, receipts, or photographed pages.",
      "Projects: Separate work, personal, or client documents into dedicated Projects so files never mix.",
    ],
    actions: [
      { label: "Open My Files", view: "kb" },
      { label: "Open Extract to Table", view: "extract" },
    ],
  },
  {
    id: "knowledge-storage-dev",
    category: "files",
    mode: "dev",
    badge: "Retrieval",
    title: "Knowledge Base, sqlite-vec Cascade, Temporal Versioning & OCR",
    summary: "Single-file sqlite-vec storage with binary/int8 shortlist acceleration, per-page delta sync, and OCR.",
    bullets: [
      "Single-File Store: L2-normalized embeddings live in index/<workspace>/store.db via sqlite-vec (vec0) + binary vec_bit shortlist paired with disk-backed FTS5 and RRF fusion.",
      "Temporal Superseding: Re-ingesting a revised file archives prior active chunks (archived = 1, version + 1) so stale clauses never leak into active retrieval.",
      "Next-Gen OCR & Late Chunking: Choose zero-VRAM CPU RapidOCR, Ollama ibm/granite-docling:258m (DocTags + layout bounding boxes), or glm-ocr for forms and invoices.",
    ],
    actions: [{ label: "Open Knowledge Base", view: "kb" }],
  },
  {
    id: "models-general",
    category: "models",
    mode: "general",
    badge: "Offline AI",
    title: "Choosing a Private AI Model",
    summary: "Download once and run 100% offline with zero subscriptions or cloud data sharing.",
    bullets: [
      "Follow the Fit Badge: Nullis checks your computer's graphics card and memory and labels each option so you pick one that runs smoothly.",
      "Use Built-In AI, Ollama, or Magnitude: Start right inside AI Models with zero separate setup, switch to Ollama anytime, or connect an external Magnitude server for large/MoE models.",
      "Low Memory? Choose a smaller recommended model in AI Models, try Magnitude for VRAM+RAM+SSD offloading, or switch to 'Fast & Lightweight' in Settings.",
    ],
    actions: [
      { label: "Open AI Models", view: "models" },
      { label: "Open Settings", view: "settings" },
    ],
  },
  {
    id: "magnitude-engine",
    category: "models",
    mode: "both",
    badge: "VRAM + RAM + SSD",
    title: "Magnitude Local Engine (Large & MoE Models)",
    summary: "Optional external local inference engine for spreading large dense and MoE models across GPU VRAM, system RAM, and NVMe SSD.",
    bullets: [
      "What Magnitude Does: Runs oversized or MoE open-weight models locally without requiring all weights to fit strictly inside GPU VRAM.",
      "How to Connect: Start Magnitude locally, then open AI Models -> Magnitude Local Engine (default URL http://127.0.0.1:10100/inference/v1) or select provider 'magnitude' in Settings with your optional Network Key.",
      "Safe Probe-First Switching: Clicking Connect Magnitude checks /models before updating your active provider, keeping your current engine untouched if Magnitude is offline.",
    ],
    actions: [
      { label: "Open AI Models", view: "models" },
      { label: "Open Settings", view: "settings" },
    ],
  },
  {
    id: "nullis-geo-section",
    category: "quickstart",
    mode: "both",
    badge: "Nullis Geo",
    title: "Dedicated Nullis Geo Section (On / Off)",
    summary: "Toggle Nullis Geo independently for scientific, student, and geospatial workflows.",
    bullets: [
      "Dedicated Section: Open Nullis Geo in the sidebar to turn Geo Mode On or Off anytime without cluttering standard Nullis.",
      "1-Click Geo Models (ONNX & GGUF): Download Nullis Apex Geo 135M (0.20 GB INT8 ONNX, runs natively on CPU without llama-server) or Nullis Geo 4B (2.33 GB GGUF) right inside Nullis Geo or AI Models, or connect an optional local serve_apex.py bridge.",
      "Built-In Geo Tools: Includes CF-1.8/STAC/Darwin Core normalization, -9999 sentinel handling, GDAL/PyQGIS/GeoPandas scripts, watershed sample data, and step-by-step instructions.",
    ],
    actions: [{ label: "Open Nullis Geo", view: "geo" }],
  },
  {
    id: "models-hardware-dev",
    category: "models",
    mode: "dev",
    badge: "8 GB VRAM",
    title: "Built-In HF GGUF Models, Ollama, Magnitude & VRAM Tuning",
    summary: "Run GGUF models directly with managed llama-server, Ollama, or Magnitude while keeping GPU VRAM headroom.",
    bullets: [
      "Built-In HF Hub: Search Hugging Face GGUF repos, inspect quants vs GPU VRAM / RAM, pause/resume downloads, set HF_TOKEN for gated models, and switch cleanly between Built-in HF, Ollama, and Magnitude (http://127.0.0.1:10100/inference/v1).",
      "CPU Pure-ONNX Offload: Embeddings and cross-encoder/ettin-reranker-32m-v1 run on CPU RAM so your chat LLM stays pinned in 8 GB GPU VRAM.",
      "Ollama KV Cache Provisioning: Enable OLLAMA_FLASH_ATTENTION=1 and q8_0/q4_0 KV cache quantization from Settings to unlock 16K-32K context windows safely on 8 GB GPUs.",
    ],
    actions: [
      { label: "Open Models (HF)", view: "models" },
      { label: "Hardware Settings", view: "settings" },
    ],
  },
  {
    id: "pro-suite-guide",
    category: "geo",
    mode: "both",
    badge: "Open Source",
    title: "100% Free & Open-Weight Local Stack",
    summary: "Run all Nullis features locally under Apache-2.0 with zero paid API keys or subscriptions.",
    bullets: [
      "Zero Paid Runtime APIs: Built-in Hugging Face GGUF engine (llama-server), Ollama, CPU ONNX embeddings & reranker, and DuckDB SQL all run 100% locally on your hardware.",
      "Human-in-the-Loop Controls: Deep Research stops at an editable plan checkpoint before execution, and clickable [filename, p.X] page proofs let you verify every claim.",
      "Toggleable Nullis Geo: Switch Five-Pillar scientific & geospatial workflows On or Off anytime from the Nullis Geo sidebar tab.",
    ],
    actions: [
      { label: "Open AI Models", view: "models" },
      { label: "Open Nullis Geo", view: "geo" },
    ],
  },
  {
    id: "compliance-mcp",
    category: "compliance",
    mode: "dev",
    badge: "v0.2.6",
    title: "EU AI Act Art. 50 Provenance, Local MCP & Security",
    summary: "Cryptographic export signatures, read-only local MCP access, loopback hardening, and GRPO exports.",
    bullets: [
      "EU AI Act Art. 50 Provenance: Sign Markdown, DOCX (customXml OPC part), and PDF exports with Ed25519 keys and verify offline via nullis verify-export.",
      "Hardened Read-Only Local MCP Server: Start nullis mcp --transport stdio or HTTP on 127.0.0.1 with SHA-256 tool schema pins, Bearer token verification, and OWASP MCP08 audit logging.",
      "Windows & Ubuntu Security Hardening: Loopback Origin guards, optional RAG_API_TOKEN auth, DuckDB pre-load lock, POSIX RLIMIT / sandboxed Python calc, and SSRF-checked downloads.",
      "Restraint-Safe GRPO & SEAL: Self-Improvement defaults to verifiable-reward GRPO with SEAL study edits, automatic PII scrubbing, and eval prompt hash decontamination.",
    ],
    cmd: "nullis verify-export report.docx && nullis mcp --transport stdio --workspace default",
  },
  {
    id: "shortcuts-cli",
    category: "shortcuts",
    mode: "dev",
    badge: "Reference",
    title: "Keyboard Shortcuts & Core CLI Commands",
    summary: "Navigate fast inside Desktop mode or automate workflows cleanly in PowerShell / Bash.",
    bullets: [
      "Ctrl+K — Open Command Palette (jump to views, switch workspaces, toggle General/Developer mode, reconnect AI provider).",
      "Ctrl+B — Collapse or expand the left navigation sidebar.",
      "Ctrl+Shift+L — Cycle color theme (Auto -> Light -> Dark).",
      "Windows Launch: .\\.venv\\Scripts\\python.exe -m rag_agent desktop (or .\\launch_app.ps1).",
      "Ubuntu Linux Launch: ./launch_linux.sh (Browser UI at 127.0.0.1:8420) or ./launch_linux.sh --native (GTK/WebKit2).",
      "CLI Commands: desktop, serve, status, ingest, sync, search, query, chat, extract, verify-export, mcp, eval, benchmark-pillars, finetune-export, audit, workspace, config.",
    ],
    cmd: ".\\.venv\\Scripts\\python.exe -m rag_agent desktop",
  },
  {
    id: "troubleshooting-general",
    category: "troubleshooting",
    mode: "general",
    badge: "Quick Fixes",
    title: "Common Questions & Easy Fixes",
    summary: "Resolve the most common hiccups in seconds.",
    bullets: [
      "AI Paused banner appears: Click Reconnect at the top right, or open AI Models to pick a built-in offline model.",
      "Scanned PDF has blank or missing text: In My Files, check 'Read scanned PDFs & images' before uploading again.",
      "Keyboard Shortcuts: Press Ctrl+K anytime to jump anywhere, Ctrl+B to fold the sidebar, or Ctrl+Shift+L to change Light/Dark theme.",
    ],
  },
  {
    id: "troubleshooting-dev",
    category: "troubleshooting",
    mode: "dev",
    badge: "Developer Help",
    title: "Developer Troubleshooting (Windows & Ubuntu Linux)",
    summary: "Quick fixes for Windows permissions, Ubuntu libraries, embedder switches, and VRAM stability.",
    bullets: [
      "Windows Smart App Control (os error 4551): Always invoke CLI commands via .\\.venv\\Scripts\\python.exe -m rag_agent ... with the leading backslash instead of .venv\\Scripts\\*.exe shims.",
      "Ubuntu Linux OpenCV / GTK libraries: Run bash scripts/install_linux.sh (adds libgl1/libglib2.0-0) and use ./launch_linux.sh (--browser) on headless/Wayland setups.",
      "EmbeddingMismatchError: After changing embed_provider or embed_model, rebuild the workspace once with ingest --workspace <name> --force.",
      "AI Provider Offline Banner: Click Reconnect in the top banner or open Models (HF) to use built-in local GGUF inference or Magnitude.",
    ],
    cmd: ".\\.venv\\Scripts\\python.exe -m rag_agent ingest --workspace default --force",
  },
];

let _activeCat = "all";
let _searchQuery = "";

function visibleCategories() {
  const isDev = appState.uiMode === "developer";
  return GUIDE_CATEGORIES.filter((c) => c.mode === "both" || (isDev && c.mode === "dev"));
}

function visibleSections() {
  const isDev = appState.uiMode === "developer";
  return GUIDE_SECTIONS.filter((s) => s.mode === "both" || (isDev ? s.mode === "dev" : s.mode === "general"));
}

function renderCategoryTabs() {
  const tabsEl = $("guide-cat-tabs");
  if (!tabsEl) return;
  const cats = visibleCategories();
  if (!cats.some((c) => c.id === _activeCat)) {
    _activeCat = "all";
  }
  tabsEl.innerHTML = cats
    .map(
      (c) =>
        `<button type="button" class="btn btn-sm ${c.id === _activeCat ? "btn-primary" : "btn-ghost"} guide-cat-btn" data-cat="${esc(c.id)}">${esc(c.label)}</button>`
    )
    .join("");
}

function renderGuideCards() {
  const host = $("guide-grid");
  const countEl = $("guide-count");
  if (!host) return;
  const isDev = appState.uiMode === "developer";
  const allForMode = visibleSections();
  const q = _searchQuery.trim().toLowerCase();
  const filtered = allForMode.filter((item) => {
    if (_activeCat !== "all" && item.category !== _activeCat) return false;
    if (!q) return true;
    const hay = [item.title, item.summary, item.badge, ...(item.bullets || []), item.cmd || ""].join(" ").toLowerCase();
    return hay.includes(q);
  });

  if (countEl) {
    countEl.textContent = `${filtered.length} of ${allForMode.length} ${isDev ? "developer " : ""}topics`;
  }

  if (!filtered.length) {
    host.innerHTML = `<div class="card"><div class="muted">No topics match "${esc(_searchQuery)}". Try another keyword or click All Topics.</div></div>`;
    return;
  }

  host.innerHTML = filtered
    .map((sec) => {
      const bulletsHtml = (sec.bullets || []).map((b) => `<li>${esc(b)}</li>`).join("");
      const cmdHtml = sec.cmd && isDev
        ? `
          <div class="guide-cmd-row mt-sm">
            <code class="guide-cmd">${esc(sec.cmd)}</code>
            <button type="button" class="btn btn-xs btn-ghost btn-guide-copy" data-cmd="${esc(sec.cmd)}">Copy</button>
          </div>
        `
        : "";
      const actionsHtml = (sec.actions || []).length
        ? `<div class="row-gap wrap mt-sm">${sec.actions
            .map(
              (a) =>
                `<button type="button" class="btn btn-xs btn-ghost btn-guide-nav" data-nav="${esc(a.view)}">${esc(a.label)}</button>`
            )
            .join("")}</div>`
        : "";
      return `
        <article class="card guide-card" data-guide-id="${esc(sec.id)}">
          <div class="row-between">
            <h3>${esc(sec.title)}</h3>
            <span class="badge">${esc(sec.badge)}</span>
          </div>
          <p class="muted small">${esc(sec.summary)}</p>
          <ul class="guide-list mt-sm">${bulletsHtml}</ul>
          ${cmdHtml}
          ${actionsHtml}
        </article>
      `;
    })
    .join("");

  host.querySelectorAll(".btn-guide-copy").forEach((btn) => {
    btn.addEventListener("click", () => {
      void copyText(btn.dataset.cmd || "", "Command copied");
    });
  });

  host.querySelectorAll(".btn-guide-nav").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.nav;
      if (target && !getViews().some((v) => v.id === target)) {
        showToast("This view is not available in the current build.", "info");
        return;
      }
      if (target) navigate(target);
    });
  });
}

export function registerGuideView() {
  registerView({
    id: "guide",
    label: "User Guide",
    icon: "?",
    iconHtml: icon("guide"),
    order: 90,
    hideInGeneralSidebar: true,
    onActivate: () => {
      renderCategoryTabs();
      renderGuideCards();
    },
    render: (panel) => {
      panel.innerHTML = `
        <header class="topbar">
          <div>
            <h2><span class="general-only">How to Use Nullis</span><span class="dev-only">Nullis User Guide (v0.2.6)</span></h2>
            <div class="muted small" id="guide-count">${visibleSections().length} topics</div>
          </div>
          <div class="topbar-group">
            <input type="text" id="guide-search" placeholder="Search help topics..." style="min-width:240px;">
            <button type="button" class="btn btn-ghost btn-sm" id="btn-guide-docs-benchmarks">${appState.uiMode === "developer" ? "View Benchmarks" : "Start Chatting"}</button>
          </div>
        </header>

        <div class="guide-tabs mb-sm" id="guide-cat-tabs" role="tablist" aria-label="User Guide Topics"></div>

        <div class="guide-grid" id="guide-grid"></div>
      `;

      $("guide-search")?.addEventListener("input", (e) => {
        _searchQuery = e.target.value || "";
        renderGuideCards();
      });

      $("guide-cat-tabs")?.addEventListener("click", (e) => {
        const btn = e.target.closest(".guide-cat-btn");
        if (!btn) return;
        _activeCat = btn.dataset.cat || "all";
        renderCategoryTabs();
        renderGuideCards();
      });

      $("btn-guide-docs-benchmarks")?.addEventListener("click", () => {
        navigate(appState.uiMode === "developer" ? "eval" : "chat");
      });

      on("ui:mode-changed", () => {
        const cta = $("btn-guide-docs-benchmarks");
        if (cta) {
          cta.textContent = appState.uiMode === "developer" ? "View Benchmarks" : "Start Chatting";
        }
        renderCategoryTabs();
        renderGuideCards();
      });

      renderCategoryTabs();
      renderGuideCards();
    },
  });
}
