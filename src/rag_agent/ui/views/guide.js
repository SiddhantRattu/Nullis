import { $, copyText, esc, showToast } from "../core/api.js";
import { icon } from "../core/icons.js";
import { appState, getViews, navigate, on, registerView } from "../core/registry.js";

const GUIDE_CATEGORIES = [
  { id: "all", label: "All Topics", mode: "both" },
  { id: "quickstart", label: "Quickstart", mode: "both" },
  { id: "chat", label: "Ask & Verify", mode: "both" },
  { id: "files", label: "Files & Tables", mode: "both" },
  { id: "models", label: "AI Models", mode: "both" },
  { id: "pro", label: "Nullis Pro", mode: "both" },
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
      "General Mode (Default): Plain-English labels and one-click presets for everyday reading, writing, spreadsheets, and document Q&A.",
      "Developer Mode: Unlocks Benchmarks & Ablation, Self-Improve (GRPO/SEAL), Retrieval Debugger, Custom Hugging Face Repo/Quant pickers, and Templates & Admin.",
      "Switch anytime in Settings or press Ctrl+K.",
    ],
    actions: [{ label: "Open Settings", view: "settings" }],
  },
  {
    id: "ask-and-verify",
    category: "chat",
    mode: "general",
    badge: "Answers You Can Trust",
    title: "Three Chat Modes & Verified Answers",
    summary: "Pick the best mode for your task and spot verified facts at a glance.",
    bullets: [
      "Ask My Files: Answers using only your uploaded documents and shows clickable [filename, p.X] page links.",
      "General Chat: Great for brainstorming, drafting emails, rewriting text, or quick math even without files.",
      "Spreadsheets & Charts: Turns Excel and CSV spreadsheets into exact totals, comparisons, and clean downloadable charts.",
      "Simple Trust Badges: Green ('Verified in your files') means every claim matched your sources; Amber ('Double-check source') highlights items to review closely.",
    ],
    actions: [{ label: "Go to Chat", view: "chat" }],
  },
  {
    id: "chat-trust-dev",
    category: "chat",
    mode: "dev",
    badge: "Grounding",
    title: "3-Mode Chat, CiteFix & Conformal Trust Score",
    summary: "Switch agent modes per task while inspecting deterministic citation verification.",
    bullets: [
      "Workspace RAG: Answers strictly from active indexed documents and tables with inline [filename, p.X] citations and unanswerable refusal.",
      "General Mode: Works on empty workspaces for drafting, coding, math, and saving cross-session preferences via save_user_memory.",
      "Data Analyst Mode: Runs read-only DuckDB SQL queries over workspace CSV/XLSX files and renders monochrome SVG charts.",
      "Trust Score & CiteFix: Fuses retrieval margin, CiteFix numerical/claim matching, logprob confidence, and optional neural span checks into Verified / Verify / Abstain tiers.",
    ],
    actions: [{ label: "Go to Chat", view: "chat" }],
  },
  {
    id: "files-and-ocr-general",
    category: "files",
    mode: "general",
    badge: "Private Storage",
    title: "Adding Files, Folders & Scanned PDFs",
    summary: "Everything you add stays strictly inside a local folder on your PC.",
    bullets: [
      "Supported Formats: PDF, Word (.docx), PowerPoint (.pptx), Excel (.xlsx), CSV, Markdown, and plain text.",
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
      "Use Built-In AI or Ollama: Start right inside AI Models with zero separate setup, or switch to Ollama anytime.",
      "Low Memory? Choose a smaller recommended model in AI Models or switch to 'Fast & Lightweight' in Settings.",
    ],
    actions: [
      { label: "Open AI Models", view: "models" },
      { label: "Open Settings", view: "settings" },
    ],
  },
  {
    id: "models-hardware-dev",
    category: "models",
    mode: "dev",
    badge: "8 GB VRAM",
    title: "Built-In HF GGUF Models, Ollama & VRAM Tuning",
    summary: "Run GGUF models directly with managed llama-server or Ollama while keeping GPU VRAM headroom.",
    bullets: [
      "Built-In HF Hub: Search Hugging Face GGUF repos, inspect quants vs GPU VRAM / RAM, pause/resume downloads, set HF_TOKEN for gated models, and switch back to Ollama in one click.",
      "CPU Pure-ONNX Offload: Embeddings and cross-encoder/ettin-reranker-32m-v1 run on CPU RAM so your chat LLM remains pinned in 8 GB GPU VRAM.",
      "Ollama KV Cache Provisioning: Enable OLLAMA_FLASH_ATTENTION=1 and q8_0/q4_0 KV cache quantization from Settings to unlock 16K-32K context windows safely on 8 GB GPUs.",
    ],
    actions: [
      { label: "Open Models (HF)", view: "models" },
      { label: "Hardware Settings", view: "settings" },
    ],
  },
  {
    id: "pro-suite-guide",
    category: "pro",
    mode: "both",
    badge: "Nullis Pro",
    title: "Nullis Pro Business & Compliance Tools",
    summary: "Optional upgrades for accounting, legal teams, and regulated workplaces.",
    bullets: [
      "Review Matrix: Compare dozens of contracts or invoices in a structured spreadsheet grid with verbatim page quotes and Excel/Word export.",
      "Reconcile & Diff (Pro): Cross-check PDF reports against Excel/CSV totals and spot exact wording changes between contract versions.",
      "Encrypted Vault & PII Privacy: Lock your local files with Windows sign-in (DPAPI) or a passphrase, and mask/pseudonymize emails, SSNs, IBANs, and card numbers before AI calls.",
    ],
    actions: [
      { label: "Open Pro Suite", view: "pro-hub" },
      { label: "Open Reconcile & Diff", view: "pro-reconcile" },
    ],
  },
  {
    id: "compliance-mcp",
    category: "compliance",
    mode: "dev",
    badge: "v0.2.2",
    title: "EU AI Act Art. 50 Provenance, Local MCP & GRPO",
    summary: "Cryptographic export signatures, read-only local MCP access, and restraint-safe fine-tuning.",
    bullets: [
      "EU AI Act Art. 50 Provenance: Sign Markdown, DOCX (customXml OPC part), and PDF exports with Ed25519 keys and verify offline via nullis verify-export.",
      "Hardened Read-Only Local MCP Server: Start nullis mcp --transport stdio or HTTP on 127.0.0.1 with SHA-256 tool schema pins, Bearer token verification, and OWASP MCP08 audit logging.",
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
      "Files won't upload because Vault is Locked: Open Pro Suite and click Unlock Vault first.",
      "Scanned PDF has blank or missing text: In My Files, check 'Read scanned PDFs & images' before uploading again.",
      "Keyboard Shortcuts: Press Ctrl+K anytime to jump anywhere, Ctrl+B to fold the sidebar, or Ctrl+Shift+L to change Light/Dark theme.",
    ],
  },
  {
    id: "troubleshooting-dev",
    category: "troubleshooting",
    mode: "dev",
    badge: "Developer Help",
    title: "Developer Troubleshooting",
    summary: "Quick fixes for Windows permissions, vault locks, embedder switches, and VRAM stability.",
    bullets: [
      "Smart App Control (os error 4551): Always invoke CLI commands via .\\.venv\\Scripts\\python.exe -m rag_agent ... with the leading backslash instead of .venv\\Scripts\\*.exe shims.",
      "HTTP 423 Vault Locked: Unlock your encrypted workspace in Pro Suite before indexing documents, deleting files, or creating Review Matrix / Reconcile runs.",
      "EmbeddingMismatchError: After changing embed_provider or embed_model, rebuild the workspace once with ingest --workspace <name> --force.",
      "AI Provider Offline Banner: Click Reconnect in the top banner or open Models (HF) to use built-in local GGUF inference.",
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
      let target = btn.dataset.nav;
      if ((target === "pro-reconcile" || target === "pro-matrix") && !appState.proActive) {
        target = "pro-hub";
      }
      if (target && !getViews().some((v) => v.id === target)) {
        showToast("Nullis Pro plugin is not installed in this Community build.", "info");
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
    icon: "📖",
    iconHtml: icon("guide"),
    order: 90,
    onActivate: () => {
      renderCategoryTabs();
      renderGuideCards();
    },
    render: (panel) => {
      panel.innerHTML = `
        <header class="topbar">
          <div>
            <h2><span class="general-only">How to Use Nullis</span><span class="dev-only">Nullis User Guide (v0.2.2)</span></h2>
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
