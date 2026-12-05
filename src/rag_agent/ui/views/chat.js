import { $, apiJson, copyText, esc, extractErrorDetail, renderMarkdown, showToast } from "../core/api.js";
import { icon } from "../core/icons.js";
import { appState, emit, navigate, on, registerView } from "../core/registry.js";

let _showingBookmarks = false;
let _activeStreamController = null;
let _streamSeq = 0;
let _onboardingDismissed = false;
let _lastSyncedProvider = null;
let _pendingAttachments = [];
let _chatModeUserPicked = false;
let _chatThinkUserPicked = false;
const _WS_INDEX_EXTS = new Set(["pdf", "docx", "pptx", "xlsx", "xlsm", "csv", "md", "txt"]);

function cancelActiveStream() {
  _streamSeq += 1;
  if (_activeStreamController) {
    try {
      _activeStreamController.abort();
    } catch {
      // ignore abort errors
    }
    _activeStreamController = null;
  }
  appState.streaming = false;
  setStepper(null);
  const sendBtn = $("btn-send");
  if (sendBtn) sendBtn.disabled = false;
}

function autoSizeInput(el) {
  if (!el) return;
  el.style.height = "auto";
  el.style.height = `${Math.min(Math.max(el.scrollHeight, 40), 180)}px`;
}

function updateSourceBadge() {
  const badge = $("source-count-badge");
  if (!badge) return;
  const n = (appState.lastSources || []).length;
  badge.textContent = String(n);
  badge.classList.toggle("hidden", n === 0);
}

function renderSourceDrawer(sources, highlightFile = null, highlightPage = null) {
  const list = $("source-list");
  if (!list) return;
  updateSourceBadge();
  if (!sources || !sources.length) {
    list.innerHTML = `<p class="muted small">Click any citation pill like <code>[file.pdf, p.1]</code> to inspect the retrieved passage and confidence score.</p>`;
    return;
  }
  list.innerHTML = "";
  sources.forEach((s) => {
    const match =
      highlightFile &&
      s.filename.toLowerCase() === highlightFile.toLowerCase() &&
      Number(s.page) === Number(highlightPage);
    const numScore = s.rerank_score != null ? Number(s.rerank_score) : null;
    const scoreText = numScore != null ? numScore.toFixed(3) : "-";
    const pct = numScore != null ? Math.max(4, Math.min(100, Math.round(numScore * 100))) : 0;
    const barCls =
      numScore == null ? "score-low" : numScore >= 0.7 ? "score-high" : numScore >= 0.35 ? "score-mid" : "score-low";

    const card = document.createElement("div");
    card.className = `source-card${match ? " highlight" : ""}`;
    const isPdf = String(s.filename || "").toLowerCase().endsWith(".pdf") && Boolean(s.doc_id);
    const ws = encodeURIComponent(appState.workspace || "default");
    const previewUrl = isPdf
      ? `/api/workspaces/${ws}/documents/${encodeURIComponent(s.doc_id)}/page-preview?page=${encodeURIComponent(s.page)}&q=${encodeURIComponent(String(s.text || "").slice(0, 260))}`
      : "";
    const inspectBtnHtml = isPdf
      ? `<button type="button" class="btn btn-ghost btn-xs btn-inspect-pdf" title="Visual bounding-box inspection">Inspect PDF Page</button>`
      : "";
    card.innerHTML = `
      <div class="source-card-header">
        <span class="source-card-title">${esc(s.filename)} · p.${esc(s.page)}</span>
        <div class="row-gap">
          <span class="badge ${numScore != null && numScore >= 0.7 ? "badge-ok" : ""}">${esc(scoreText)}</span>
          ${inspectBtnHtml}
          <button type="button" class="btn btn-ghost btn-xs btn-copy-src" title="Copy excerpt">${icon("copy")}</button>
        </div>
      </div>
      <div class="source-card-sub">${esc(s.section)} · chunk ${esc(s.chunk_index)}</div>
      <div class="score-bar"><div class="score-fill ${barCls}" style="width:${pct}%"></div></div>
      <div class="source-card-text">${esc(s.text)}</div>
      ${isPdf ? `<div class="pdf-preview-wrap${match ? "" : " hidden"} mt-sm"><img class="pdf-preview-img" loading="lazy" alt="PDF Page ${esc(s.page)}" style="width:100%;border-radius:6px;border:1px solid var(--border,#334155);"${match ? ` src="${previewUrl}"` : ""}></div>` : ""}
    `;
    if (isPdf) {
      const inspBtn = card.querySelector(".btn-inspect-pdf");
      const wrap = card.querySelector(".pdf-preview-wrap");
      const imgEl = card.querySelector(".pdf-preview-img");
      imgEl?.addEventListener("error", () => {
        if (!wrap) return;
        wrap.innerHTML =
          '<div class="muted small" style="padding:8px 10px;border:1px dashed var(--border,#334155);border-radius:6px;">PDF page preview unavailable (source file moved/deleted or vault is locked).</div>';
      });
      inspBtn?.addEventListener("click", () => {
        if (imgEl && imgEl.isConnected && !imgEl.getAttribute("src")) {
          imgEl.setAttribute("src", previewUrl);
        }
        wrap?.classList.toggle("hidden");
      });
    }
    card.querySelector(".btn-copy-src")?.addEventListener("click", async () => {
      await copyText(s.text || "", "Excerpt copied");
    });
    list.appendChild(card);
    if (match) card.scrollIntoView({ behavior: "smooth", block: "nearest" });
  });
}

function openDrawerForCitation(filename, page) {
  $("memory-drawer")?.classList.add("hidden");
  $("source-drawer")?.classList.remove("hidden");
  renderSourceDrawer(appState.lastSources, filename, page);
}

function setStepper(stage) {
  const stepper = $("stream-stepper");
  if (!stepper) return;
  if (!stage) {
    stepper.classList.add("hidden");
    return;
  }
  stepper.classList.remove("hidden");
  const mapped =
    stage === "agent_step"
      ? "thinking"
      : stage === "tool"
        ? "searching"
        : stage;
  const order = ["searching", "reranking", "thinking", "generating"];
  const idx = order.indexOf(mapped);
  stepper.querySelectorAll(".step-pill").forEach((el) => {
    const sIdx = order.indexOf(el.dataset.stage);
    el.classList.toggle("active", el.dataset.stage === mapped);
    el.classList.toggle("done", idx >= 0 && sIdx >= 0 && sIdx < idx);
  });
}

function bindAssistantFooter(botEl, msgData, userQuestion = "") {
  const msgId = msgData.msg_id;
  const actions = botEl.querySelector(".msg-actions");
  if (!actions) return;

  const regenBtn = actions.querySelector(".btn-regen");
  if (regenBtn && userQuestion) {
    regenBtn.classList.remove("hidden");
    regenBtn.addEventListener("click", () => {
      if (!appState.streaming) sendChat(userQuestion);
    });
  }

  actions.classList.remove("hidden");

  const bmBtn = actions.querySelector(".btn-bookmark");
  const upBtn = actions.querySelector(".btn-thumb-up");
  const downBtn = actions.querySelector(".btn-thumb-down");
  if (!msgId) {
    bmBtn?.classList.add("hidden");
    upBtn?.classList.add("hidden");
    downBtn?.classList.add("hidden");
    return;
  }
  bmBtn?.classList.remove("hidden");
  upBtn?.classList.remove("hidden");
  downBtn?.classList.remove("hidden");

  const corrBox = botEl.querySelector(".correction-box");
  const corrInput = botEl.querySelector(".correction-input");
  const corrSave = botEl.querySelector(".btn-save-correction");
  const corrCancel = botEl.querySelector(".btn-cancel-correction");

  if (msgData.bookmarked) bmBtn.classList.add("btn-active");
  if (msgData.feedback_rating === 1) upBtn.classList.add("btn-active");
  if (msgData.feedback_rating === -1) downBtn.classList.add("btn-active");
  if (msgData.corrected_answer) corrInput.value = msgData.corrected_answer;

  bmBtn.addEventListener("click", async () => {
    try {
      const updated = await apiJson(`/api/messages/${encodeURIComponent(msgId)}/bookmark`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({}),
      });
      bmBtn.classList.toggle("btn-active", Boolean(updated.bookmarked));
      showToast(updated.bookmarked ? "Answer bookmarked" : "Bookmark removed", "ok");
      refreshThreadsList();
    } catch (err) {
      showToast(err.message, "err");
    }
  });

  upBtn.addEventListener("click", async () => {
    try {
      await apiJson(`/api/messages/${encodeURIComponent(msgId)}/feedback`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ rating: 1, corrected_answer: "" }),
      });
      upBtn.classList.add("btn-active");
      downBtn.classList.remove("btn-active");
      corrBox.classList.add("hidden");
      showToast("Saved positive example for fine-tuning", "ok");
    } catch (err) {
      showToast(err.message, "err");
    }
  });

  downBtn.addEventListener("click", () => {
    corrBox.classList.toggle("hidden");
    if (!corrBox.classList.contains("hidden")) {
      if (!corrInput.value.trim()) corrInput.value = msgData.content || "";
      corrInput.focus();
    }
  });

  corrCancel.addEventListener("click", () => corrBox.classList.add("hidden"));

  corrSave.addEventListener("click", async () => {
    try {
      await apiJson(`/api/messages/${encodeURIComponent(msgId)}/feedback`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          rating: -1,
          corrected_answer: corrInput.value.trim(),
        }),
      });
      downBtn.classList.add("btn-active");
      upBtn.classList.remove("btn-active");
      corrBox.classList.add("hidden");
      showToast("Saved DPO/SFT correction", "ok");
    } catch (err) {
      showToast(err.message, "err");
    }
  });
}

function createAssistantElement(modelLabel = "Nullis") {
  const botEl = document.createElement("div");
  botEl.className = "msg msg-assistant";
  botEl.innerHTML = `
    <div class="msg-head">
      <span class="bot-avatar">${icon("sparkles")}</span>
      <span>${esc(modelLabel)}</span>
    </div>
    <details class="thinking-box hidden"><summary><span class="general-only">Show AI reasoning</span><span class="dev-only">Reasoning &amp; Tool Calls</span></summary><pre class="thinking-pre"></pre></details>
    <div class="answer-body"></div>
    <div class="msg-footer">
      <span class="msg-meta"></span>
      <div class="msg-actions hidden">
        <button type="button" class="btn btn-ghost btn-xs btn-bookmark" title="Bookmark answer">${icon("bookmark")}</button>
        <button type="button" class="btn btn-ghost btn-xs btn-thumb-up" title="Good answer">${icon("thumbUp")}</button>
        <button type="button" class="btn btn-ghost btn-xs btn-thumb-down" title="Correct answer">${icon("thumbDown")}</button>
        <button type="button" class="btn btn-ghost btn-xs btn-regen hidden" title="Regenerate answer">${icon("refresh")}</button>
        <button type="button" class="btn btn-ghost btn-xs btn-copy-ans" title="Copy markdown">${icon("copy")} Copy</button>
      </div>
    </div>
    <div class="correction-box hidden">
      <textarea class="correction-input" rows="3" placeholder="Write the ideal corrected answer (with [file, p.X] citations) for DPO/SFT export..."></textarea>
      <div class="row-gap mt-sm">
        <button type="button" class="btn btn-primary btn-xs btn-save-correction">Save Correction</button>
        <button type="button" class="btn btn-ghost btn-xs btn-cancel-correction">Cancel</button>
      </div>
    </div>
  `;
  return botEl;
}

function emptyWelcomeHtml(mode = "rag") {
  if (mode === "general") {
    return `
      <div class="empty-state">
        <div class="hero-emblem">${icon("sparkles")}</div>
        <h2><span class="general-only">Private AI Chat</span><span class="dev-only">General Assistant Mode</span></h2>
        <p><span class="general-only">Brainstorm, draft emails &amp; memos, explain topics, or do quick calculations — 100% private on your computer.</span><span class="dev-only">Brainstorm, draft emails &amp; reports, translate, debug code, run Python math, and save preferences into persistent <code>memory.db</code> — even in an empty workspace.</span></p>
        <div class="starter-grid">
          <button type="button" class="starter-card chip" data-prompt="Draft a clear, concise update email summarizing key highlights from this week.">
            <div class="starter-title">Draft Email</div>
            <div class="starter-desc">Write and refine polished emails, memos, and reports locally.</div>
          </button>
          <button type="button" class="starter-card chip" data-prompt="Explain a complex topic clearly with pros, cons, and an easy-to-scan table.">
            <div class="starter-title">Brainstorm &amp; Compare</div>
            <div class="starter-desc">Break down ideas, compare options, and organize next steps.</div>
          </button>
          <button type="button" class="starter-card chip" data-prompt="Remember that I prefer concise, bulleted summaries with key numbers highlighted.">
            <div class="starter-title">Save Preferences</div>
            <div class="starter-desc">Persist your preferred tone and style across future chats.</div>
          </button>
        </div>
      </div>
    `;
  }
  if (mode === "analyst") {
    return `
      <div class="empty-state">
        <div class="hero-emblem">${icon("sparkles")}</div>
        <h2><span class="general-only">Spreadsheets &amp; Charts</span><span class="dev-only">Data Analyst &amp; BI Mode</span></h2>
        <p><span class="general-only">Upload Excel or CSV spreadsheets and ask for totals, rankings, comparisons, or clean downloadable charts.</span><span class="dev-only">Run exact read-only DuckDB SQL over workspace CSV/XLSX tables, compute statistics in Python, and render monochrome inline charts.</span></p>
        <div class="starter-grid">
          <button type="button" class="starter-card chip" data-prompt="Inspect all CSV/XLSX tables in this workspace and list their column names and row counts.">
            <div class="starter-title">Inspect Spreadsheets</div>
            <div class="starter-desc">See columns, row counts, and what data is ready.</div>
          </button>
          <button type="button" class="starter-card chip" data-prompt="Find the top 10 items by total value and plot them as a horizontal bar chart.">
            <div class="starter-title">Create a Bar Chart</div>
            <div class="starter-desc">Turn spreadsheet numbers into an interactive visual chart.</div>
          </button>
          <button type="button" class="starter-card chip" data-prompt="Calculate summary totals, averages, minimums, and maximums for the main numeric columns.">
            <div class="starter-title">Summary Numbers</div>
            <div class="starter-desc">Get exact totals and download clean CSV tables.</div>
          </button>
        </div>
      </div>
    `;
  }
  return `
    <div class="empty-state">
      <div class="hero-emblem">${icon("sparkles")}</div>
      <h2><span class="general-only">Ask anything about your files</span><span class="dev-only">What would you like to discover?</span></h2>
      <p><span class="general-only">100% private on your computer. Drop PDFs, Word docs, or Excel sheets here and get answers backed by clickable page proofs.</span><span class="dev-only">Two-stage Hybrid Dense + FTS5/BM25 retrieval with ONNX reranking, embedded DuckDB SQL, and clickable page citations.</span></p>
      <div class="welcome-steps general-only">
        <div class="welcome-step">
          <div class="welcome-step-num">Step 1 · AI Model</div>
          <div class="small muted">Make sure an offline AI model is ready on your PC.</div>
          <button type="button" class="btn btn-ghost btn-xs mt-sm" id="btn-empty-pick-model">Choose AI Model</button>
        </div>
        <div class="welcome-step">
          <div class="welcome-step-num">Step 2 · Add Files</div>
          <div class="small muted">Drop PDFs, Word, PowerPoint, or Excel files right here.</div>
          <button type="button" class="btn btn-ghost btn-xs mt-sm" id="btn-empty-attach-step">${icon("paperclip")} Upload Files</button>
        </div>
        <div class="welcome-step">
          <div class="welcome-step-num">Step 3 · Ask</div>
          <div class="small muted">Click any starter question below or type your own.</div>
        </div>
      </div>
      <div class="starter-grid">
        <button type="button" class="starter-card chip" data-prompt="What documents are indexed and what key topics do they cover?">
          <div class="starter-title"><span class="general-only">Summarize My Files</span><span class="dev-only">Summarize Workspace</span></div>
          <div class="starter-desc"><span class="general-only">Get a clean overview of all PDFs, slides, and spreadsheets.</span><span class="dev-only">Overview of all indexed PDFs, slides, spreadsheets &amp; notes.</span></div>
        </button>
        <button type="button" class="starter-card chip" data-prompt="List the key dates, dollar amounts, limits, and obligations with source citations.">
          <div class="starter-title"><span class="general-only">Key Dates &amp; Numbers</span><span class="dev-only">Specs &amp; Limits</span></div>
          <div class="starter-desc"><span class="general-only">Pull out exact amounts, deadlines, and rules with page links.</span><span class="dev-only">Extract concrete configuration thresholds with exact citations.</span></div>
        </button>
        <button type="button" class="starter-card chip" data-prompt="Explain the main findings in plain English using bullet points and citations.">
          <div class="starter-title"><span class="general-only">Explain Simply</span><span class="dev-only">Plain-English Brief</span></div>
          <div class="starter-desc"><span class="general-only">Turn dense reports or contracts into clear takeaways.</span><span class="dev-only">Synthesize multi-page findings with verifiable citations.</span></div>
        </button>
      </div>
      <div class="row-gap mt-sm" style="justify-content:center;">
        <button type="button" class="btn btn-ghost btn-sm" id="btn-empty-attach">${icon("paperclip")} <span class="general-only">Add Files to Project</span><span class="dev-only">Upload Files to Workspace</span></button>
      </div>
    </div>
  `;
}

async function refreshMemoryList() {
  const listEl = $("memory-list");
  const badge = $("memory-count-badge");
  if (!listEl) return;
  try {
    const data = await apiJson("/api/memory");
    const items = data.memories || [];
    const enabledCount = items.filter((m) => m.enabled).length;
    if (badge) {
      badge.textContent = String(enabledCount);
      badge.classList.toggle("hidden", enabledCount === 0);
    }
    listEl.innerHTML = "";
    if (!items.length) {
      listEl.innerHTML = `<p class="muted small">No saved memories yet. Add your role, tone, or coding stack so every chat adapts automatically.</p>`;
      return;
    }
    items.forEach((m) => {
      const card = document.createElement("div");
      card.className = "memory-item";
      card.innerHTML = `
        <div class="memory-item-head">
          <div class="row-gap">
            <input type="checkbox" class="mem-toggle" data-mem-id="${esc(m.memory_id)}" ${m.enabled ? "checked" : ""} title="Enable in system prompt">
            <span class="badge">${esc(m.category)}</span>
            ${m.key ? `<code class="small">${esc(m.key)}</code>` : ""}
          </div>
          <button type="button" class="btn btn-ghost btn-xs mem-del" data-mem-id="${esc(m.memory_id)}" title="Delete memory">✕</button>
        </div>
        <div class="memory-item-text">${esc(m.content)}</div>
      `;
      listEl.appendChild(card);
    });
  } catch {
    // Non-fatal
  }
}

async function refreshThreadsList() {
  const listEl = $("thread-list");
  if (!listEl) return;
  try {
    if (_showingBookmarks) {
      const data = await apiJson("/api/bookmarks");
      listEl.innerHTML = "";
      if (!(data.bookmarks || []).length) {
        listEl.innerHTML = `<div class="muted small">No bookmarked answers yet.</div>`;
        return;
      }
      data.bookmarks.forEach((b) => {
        const div = document.createElement("div");
        div.className = "thread-item";
        div.innerHTML = `
          <div class="thread-item-main" data-open-thread="${esc(b.thread_id)}">
            <div class="thread-title">★ ${esc(b.question || b.thread_title)}</div>
            <div class="muted small">${esc(b.thread_title)} · ${esc(b.workspace)}</div>
          </div>
        `;
        listEl.appendChild(div);
      });
      return;
    }

    const q = $("thread-search")?.value?.trim() || "";
    const data = await apiJson(`/api/threads?q=${encodeURIComponent(q)}`);
    listEl.innerHTML = "";
    if (!(data.threads || []).length) {
      listEl.innerHTML = `<div class="muted small">No saved chats yet.</div>`;
      return;
    }
    data.threads.forEach((t) => {
      const div = document.createElement("div");
      div.className = `thread-item${t.thread_id === appState.threadId ? " active" : ""}`;
      div.innerHTML = `
        <div class="thread-item-main" data-open-thread="${esc(t.thread_id)}">
          <div class="thread-title">${esc(t.title)}</div>
          <div class="muted small">${esc(t.workspace)} · ${esc(t.message_count)} msgs</div>
        </div>
        <button type="button" class="btn btn-ghost btn-xs" data-del-thread="${esc(t.thread_id)}" title="Delete thread">✕</button>
      `;
      listEl.appendChild(div);
    });
  } catch {
    // Non-fatal
  }
}

async function openThread(threadId) {
  cancelActiveStream();
  try {
    const thread = await apiJson(`/api/threads/${encodeURIComponent(threadId)}`);
    appState.threadId = thread.thread_id;
    appState.history = [];
    appState.lastSources = [];
    if (thread.workspace && appState.workspace !== thread.workspace) {
      appState.workspace = thread.workspace;
      const wsSel = $("chat-ws-select");
      if (wsSel) {
        if (![...wsSel.options].some((o) => o.value === thread.workspace)) {
          wsSel.add(new Option(thread.workspace, thread.workspace, false, true));
        }
        wsSel.value = thread.workspace;
      }
      const sbWs = $("sidebar-ws");
      if (sbWs) sbWs.textContent = thread.workspace;
      apiJson(`/api/workspaces/${encodeURIComponent(thread.workspace)}/activate`, {
        method: "POST",
      }).catch(() => null);
    }

    const scrollWrap = $("chat-messages");
    const feed = $("chat-feed-inner");
    feed.innerHTML = "";
    let lastUserText = "";
    (thread.messages || []).forEach((m) => {
      if (m.role === "user") {
        lastUserText = m.content;
        const uEl = document.createElement("div");
        uEl.className = "msg msg-user";
        uEl.innerHTML = renderMarkdown(m.content);
        feed.appendChild(uEl);
        appState.history.push({ role: "user", content: m.content });
      } else {
        const botEl = createAssistantElement(m.model || "Nullis");
        const ansBody = botEl.querySelector(".answer-body");
        ansBody.innerHTML = renderMarkdown(m.content);
        const thinkBox = botEl.querySelector(".thinking-box");
        const thinkPre = botEl.querySelector(".thinking-pre");
        if (m.thinking || (m.tool_calls && m.tool_calls.length)) {
          thinkBox.classList.remove("hidden");
          const parts = [];
          if (m.tool_calls && m.tool_calls.length) {
            parts.push(
              `Tools:\n${m.tool_calls.map((tc) => `• step ${tc.step}: ${tc.name}(${JSON.stringify(tc.arguments || {})})`).join("\n")}`
            );
          }
          if (m.thinking) parts.push(`Thinking:\n${m.thinking}`);
          thinkPre.textContent = parts.join("\n\n");
        }
        botEl.querySelector(".msg-meta").textContent =
          `Mode=${m.mode || "-"} · Tools=${(m.tool_calls || []).length} · Rerank=${Number(m.top_rerank_score || 0).toFixed(3)} · ${Number(m.latency_s || 0).toFixed(2)}s`;
        botEl.querySelector(".btn-copy-ans").addEventListener("click", async () => {
          await copyText(m.content, "Copied answer");
        });
        bindAssistantFooter(botEl, m, lastUserText);
        feed.appendChild(botEl);
        appState.history.push({ role: "assistant", content: m.content });
        if (m.sources && m.sources.length) appState.lastSources = m.sources;
      }
    });
    renderSourceDrawer(appState.lastSources);
    scrollWrap.scrollTop = scrollWrap.scrollHeight;
    await refreshThreadsList();
  } catch (err) {
    showToast(err.message, "err");
  }
}

async function refreshOnboarding() {
  try {
    const banner = $("onboarding-banner");
    const items = $("onboarding-items");
    if (!banner || !items) return;
    if (_onboardingDismissed) {
      banner.classList.add("hidden");
      return;
    }
    const ob = await apiJson("/api/onboarding");
    if (ob.vault_locked) {
      if (!appState.proInstalled) {
        banner.classList.add("hidden");
        return;
      }
      banner.classList.remove("hidden");
      items.innerHTML = "";
      const lockBadge = document.createElement("span");
      lockBadge.className = "badge badge-err";
      lockBadge.textContent = "Vault Locked · Encrypted workspace sealed";
      items.appendChild(lockBadge);
      const unlockBtn = document.createElement("button");
      unlockBtn.type = "button";
      unlockBtn.className = "btn btn-primary btn-sm";
      unlockBtn.textContent = "Unlock Vault";
      unlockBtn.addEventListener("click", () => navigate("pro-hub"));
      items.appendChild(unlockBtn);
      return;
    }
    if (!ob.needs_onboarding && ob.has_documents) {
      banner.classList.add("hidden");
      return;
    }
    banner.classList.remove("hidden");
    items.innerHTML = "";

    const addPill = (ok, label) => {
      const span = document.createElement("span");
      span.className = `badge ${ok ? "badge-ok" : "badge-err"}`;
      span.textContent = `${ok ? "OK" : "Missing"} · ${label}`;
      items.appendChild(span);
    };
    addPill(ob.provider_ok, `Provider (${ob.provider})`);
    addPill(ob.has_llm_model, `LLM (${ob.llm_model})`);
    addPill(ob.has_embed_model, `Embed (${ob.embed_model})`);
    addPill(ob.has_documents, `Documents (${ob.doc_count})`);

    if (!ob.provider_ok) {
      const recBtn = document.createElement("button");
      recBtn.type = "button";
      recBtn.className = "btn btn-primary btn-sm";
      recBtn.textContent = "Reconnect";
      recBtn.addEventListener("click", () => emit("provider:reconnect"));
      items.appendChild(recBtn);
    }

    if ((ob.provider === "huggingface" && (!ob.provider_ok || !ob.has_llm_model)) || (!ob.provider_ok && ob.provider !== "huggingface")) {
      const hfBtn = document.createElement("button");
      hfBtn.type = "button";
      hfBtn.className = "btn btn-ghost btn-sm";
      hfBtn.textContent = "Open Models (HF)";
      hfBtn.addEventListener("click", () => navigate("models"));
      items.appendChild(hfBtn);
    }

    if (ob.provider === "ollama" && ob.provider_ok && !ob.has_llm_model) {
      const origLabel = `Pull ${ob.llm_model}`;
      const b = document.createElement("button");
      b.type = "button";
      b.className = "btn btn-primary btn-sm";
      b.textContent = origLabel;
      b.addEventListener("click", async () => {
        b.disabled = true;
        b.textContent = `Pulling ${ob.llm_model}...`;
        try {
          await apiJson("/api/onboarding/pull-model", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ model: ob.llm_model }),
          });
          showToast(`Pulled ${ob.llm_model}`, "ok");
          emit("app:refresh");
        } catch (err) {
          showToast(`Pull failed: ${err.message}`, "err");
          b.disabled = false;
          b.textContent = origLabel;
        }
      });
      items.appendChild(b);
    }

    if (ob.provider === "ollama" && ob.provider_ok && !ob.has_embed_model) {
      const origLabel = `Pull ${ob.embed_model}`;
      const b = document.createElement("button");
      b.type = "button";
      b.className = "btn btn-primary btn-sm";
      b.textContent = origLabel;
      b.addEventListener("click", async () => {
        b.disabled = true;
        b.textContent = `Pulling ${ob.embed_model}...`;
        try {
          await apiJson("/api/onboarding/pull-model", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ model: ob.embed_model }),
          });
          showToast(`Pulled ${ob.embed_model}`, "ok");
          emit("app:refresh");
        } catch (err) {
          showToast(`Pull failed: ${err.message}`, "err");
          b.disabled = false;
          b.textContent = origLabel;
        }
      });
      items.appendChild(b);
    }

    if (!ob.vault_locked && !ob.has_documents && ob.has_embed_model) {
      const origLabel = "Load Sample PDFs";
      const b = document.createElement("button");
      b.type = "button";
      b.className = "btn btn-primary btn-sm";
      b.textContent = origLabel;
      b.addEventListener("click", async () => {
        b.disabled = true;
        b.textContent = "Indexing samples...";
        try {
          await apiJson("/api/onboarding/init-samples", { method: "POST" });
          showToast("Sample PDFs indexed!", "ok");
          emit("app:refresh");
        } catch (err) {
          showToast(`Init samples failed: ${err.message}`, "err");
          b.disabled = false;
          b.textContent = origLabel;
        }
      });
      items.appendChild(b);
    }
  } catch {
    // Non-fatal
  }
}

function renderAttachmentsTray() {
  const tray = $("chat-attachments-tray");
  if (!tray) return;
  if (!_pendingAttachments.length) {
    tray.innerHTML = "";
    tray.classList.add("hidden");
    return;
  }
  tray.classList.remove("hidden");
  const hasIndexableDoc = _pendingAttachments.some((a) => {
    const ext = String(a.filename || "").split(".").pop().toLowerCase();
    return a._rawFile && _WS_INDEX_EXTS.has(ext);
  });
  tray.innerHTML = `
    <div class="chat-att-list">
      ${_pendingAttachments
        .map((a) => {
          const isImg = a.kind === "image" && a.image_b64;
          const meta = isImg
            ? a.ocr_text
              ? "Image + OCR text"
              : "Image"
            : `${a.page_count || 1}p`;
          return `
            <div class="chat-att-chip" data-att-id="${esc(a.id)}">
              ${isImg ? `<img class="chat-att-thumb" src="data:image/png;base64,${esc(a.image_b64)}" alt="${esc(a.filename)}">` : ""}
              <span class="chat-att-name" title="${esc(a.filename)}">${esc(a.filename)}</span>
              <span class="muted small">(${esc(meta)})</span>
              <button type="button" class="btn-att-remove" data-att-remove="${esc(a.id)}" title="Remove attachment">&times;</button>
            </div>
          `;
        })
        .join("")}
    </div>
    ${
      hasIndexableDoc
        ? `<button type="button" class="btn btn-ghost btn-xs" id="btn-att-save-ws" title="Also save &amp; index attached documents into your active Project permanently">Save to Project</button>`
        : ""
    }
  `;
}

async function attachFilesToChat(fileList) {
  const arr = [...(fileList || [])].filter(Boolean);
  if (!arr.length) return;
  const formData = new FormData();
  arr.forEach((f, idx) => {
    const fname = f.name && f.name !== "blob" ? f.name : `pasted_image_${Date.now()}_${idx + 1}.png`;
    formData.append("files", f, fname);
  });
  showToast(`Reading ${arr.length} attached file(s) for chat...`, "info", 2200);
  try {
    const res = await apiJson("/api/chat/attachments/parse", {
      method: "POST",
      body: formData,
    });
    const parsed = res.attachments || [];
    parsed.forEach((item, idx) => {
      _pendingAttachments.push({ ...item, _rawFile: arr[idx] || null });
    });
    renderAttachmentsTray();
    showToast(`Attached ${parsed.length} file(s) to message`, "ok");
  } catch (err) {
    showToast(`Could not attach file: ${err.message}`, "err");
  }
}

async function uploadQuickFiles(fileList) {
  if (!fileList || !fileList.length) return;
  const ws = $("chat-ws-select")?.value || appState.workspace;
  const formData = new FormData();
  [...fileList].forEach((f) => formData.append("files", f));
  showToast(`Indexing ${fileList.length} file(s) into '${ws}'...`, "info", 2400);
  try {
    const res = await apiJson(`/api/workspaces/${encodeURIComponent(ws)}/upload`, {
      method: "POST",
      body: formData,
    });
    const sync = res.sync || {};
    if (sync.ocr_warning) {
      showToast(sync.ocr_warning, "warn", 5000);
    } else if (Number(sync.empty || 0) > 0 && Number(sync.indexed || 0) === 0) {
      showToast("Uploaded file contained no readable text (enable OCR for scans).", "warn", 4500);
    } else {
      showToast(`Added ${res.uploaded_files.length} file(s) (${sync.total_chunks} total chunks)`, "ok");
    }
    emit("app:refresh");
  } catch (err) {
    showToast(`Upload failed: ${err.message}`, "err");
  }
}

async function sendChat(question) {
  const hasAtts = _pendingAttachments.length > 0;
  if ((!String(question || "").trim() && !hasAtts) || appState.streaming) return;
  const outgoingAttachments = _pendingAttachments.map(({ _rawFile, ...rest }) => rest);
  _pendingAttachments = [];
  renderAttachmentsTray();

  const displayQuestion = String(question || "").trim() || "Analyze the attached file(s).";
  appState.streaming = true;
  $("btn-send").disabled = true;

  const scrollWrap = $("chat-messages");
  const feed = $("chat-feed-inner");
  const empty = feed.querySelector(".empty-state");
  if (empty) empty.remove();

  const userEl = document.createElement("div");
  userEl.className = "msg msg-user";
  const attHtml = outgoingAttachments.length
    ? `<div class="msg-user-atts">${outgoingAttachments
        .map((a) =>
          a.kind === "image" && a.image_b64
            ? `<div class="chat-att-chip"><img class="chat-att-thumb" src="data:image/png;base64,${esc(a.image_b64)}" alt="${esc(a.filename)}"><span>${esc(a.filename)}</span></div>`
            : `<div class="chat-att-chip"><span>${esc(a.filename)}</span></div>`
        )
        .join("")}</div>`
    : "";
  userEl.innerHTML = `${attHtml}${renderMarkdown(displayQuestion)}`;
  feed.appendChild(userEl);

  const selectedModel = $("chat-model-select").value || appState.activeModel || "Nullis";
  const botEl = createAssistantElement(selectedModel);
  feed.appendChild(botEl);
  scrollWrap.scrollTop = scrollWrap.scrollHeight;

  const thinkBox = botEl.querySelector(".thinking-box");
  const thinkPre = botEl.querySelector(".thinking-pre");
  const ansBody = botEl.querySelector(".answer-body");
  const metaEl = botEl.querySelector(".msg-meta");
  const copyAnsBtn = botEl.querySelector(".btn-copy-ans");

  const aMode = appState.assistantMode || "rag";
  setStepper("searching");
  $("stream-status-text").textContent =
    aMode === "general"
      ? "Thinking..."
      : aMode === "analyst"
        ? "Analyzing data..."
        : "Searching workspace...";

  let thinkingText = "";
  let toolTrace = [];
  let answerText = "";
  let finalMeta = null;
  const seq = ++_streamSeq;
  const controller = new AbortController();
  _activeStreamController = controller;

  try {
    const ragModeVal = appState.uiMode === "developer" ? ($("chat-mode-select").value || "auto") : null;
    const resp = await fetch("/api/chat/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: controller.signal,
      body: JSON.stringify({
        question: displayQuestion,
        thread_id: appState.threadId || null,
        workspace: $("chat-ws-select").value || appState.workspace,
        history: appState.history.slice(-10),
        model: $("chat-model-select").value || null,
        rag_mode: ragModeVal,
        assistant_mode: aMode,
        think: $("chat-think-check").checked,
        attachments: outgoingAttachments,
      }),
    });

    if (!resp.ok || !resp.body) {
      const rawErr = await resp.text().catch(() => "");
      let parsedErr = {};
      try {
        parsedErr = rawErr ? JSON.parse(rawErr) : {};
      } catch {
        parsedErr = { detail: rawErr };
      }
      throw new Error(extractErrorDetail(parsedErr, `HTTP ${resp.status}`));
    }

    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    const updateTraceView = () => {
      if (!thinkingText && !toolTrace.length) return;
      thinkBox.classList.remove("hidden");
      const parts = [];
      if (toolTrace.length) parts.push(`Tools:\n${toolTrace.join("\n")}`);
      if (thinkingText) parts.push(`Thinking:\n${thinkingText}`);
      thinkPre.textContent = parts.join("\n\n");
    };

    const handleFrame = (block) => {
      let evName = "message";
      let dataStr = "{}";
      block.split(/\r?\n/).forEach((line) => {
        if (line.startsWith("event:")) evName = line.slice(6).trim();
        else if (line.startsWith("data:")) dataStr = line.slice(5).trim();
      });
      let payload = {};
      try {
        payload = JSON.parse(dataStr);
      } catch {
        return;
      }

      if (evName === "status") {
        $("stream-status-text").textContent = payload.text || "Working...";
        if (payload.stage) setStepper(payload.stage);
      } else if (evName === "tool_call") {
        $("stream-status-text").textContent = `Calling ${payload.name}...`;
        toolTrace.push(`• step ${payload.step}: ${payload.name}(${JSON.stringify(payload.arguments || {})})`);
        updateTraceView();
      } else if (evName === "tool_result") {
        toolTrace.push(`  ↳ ${payload.name} top_rerank=${payload.top_rerank_score}`);
        updateTraceView();
      } else if (evName === "thinking") {
        setStepper("thinking");
        thinkingText += payload.text || "";
        updateTraceView();
      } else if (evName === "token") {
        setStepper("generating");
        answerText += payload.text || "";
        ansBody.innerHTML = renderMarkdown(answerText);
        scrollWrap.scrollTop = scrollWrap.scrollHeight;
      } else if (evName === "answer_reset") {
        if (payload.preamble) {
          toolTrace.push(`Draft before tool call:\n${payload.preamble}`);
          updateTraceView();
        }
        answerText = "";
        ansBody.innerHTML = "";
      } else if (evName === "sources") {
        appState.lastSources = payload.sources || [];
        renderSourceDrawer(appState.lastSources);
      } else if (evName === "done") {
        finalMeta = payload;
        if (payload.answer) {
          answerText = payload.answer;
          ansBody.innerHTML = renderMarkdown(answerText);
        }
      } else if (evName === "error") {
        throw new Error(payload.detail || "Stream error");
      }
    };

    while (true) {
      const { value, done } = await reader.read();
      if (seq !== _streamSeq) return;
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const parts = buffer.split(/\r?\n\r?\n/);
      buffer = parts.pop() || "";
      parts.forEach((p) => {
        if (seq === _streamSeq && p.trim()) handleFrame(p);
      });
    }
    if (seq !== _streamSeq) return;
    if (buffer.trim()) handleFrame(buffer);

    if (finalMeta) {
      appState.threadId = finalMeta.thread_id || appState.threadId;
      const toolCount = (finalMeta.tool_calls || []).length;
      const cv = finalMeta.citation_verification;
      let citeBadgeHtml = "";
      if (cv && cv.total_citations > 0) {
        const ok = cv.unsupported_count === 0;
        const badgeCls = ok ? "badge-ok" : "badge-warn";
        const badgeTxt = ok
          ? `✓ Verified ${cv.supported_count}/${cv.total_citations} citations`
          : `⚠ ${cv.unsupported_count} unverified citation(s)`;
        citeBadgeHtml = ` · <span class="badge ${badgeCls}" title="CiteFix deterministic claim verification">${esc(badgeTxt)}</span>`;
      }
      const tc = finalMeta.trust_calibration;
      let trustBadgeHtml = "";
      let genTrustHtml = "";
      if (tc && tc.tier) {
        const tCls = tc.tier === "verified" ? "badge-ok" : tc.tier === "abstain" ? "badge-err" : "badge-warn";
        const tLbl =
          tc.tier === "verified"
            ? "● High Confidence"
            : tc.tier === "abstain"
              ? "○ Low Grounding"
              : "◐ Verify Sources";
        const gLbl =
          tc.tier === "verified"
            ? "✓ Verified in your files"
            : tc.tier === "abstain"
              ? "○ Not found in your files"
              : "◐ Double-check source";
        trustBadgeHtml = ` · <span class="badge ${tCls}" title="${esc(tc.summary || "")} (score=${Number(tc.score || 0).toFixed(2)})">${esc(tLbl)}</span>`;
        genTrustHtml = `<span class="badge ${tCls}" title="${esc(tc.summary || "")}">${esc(gLbl)}</span> · `;
      } else if (cv && cv.total_citations > 0) {
        genTrustHtml = cv.unsupported_count === 0
          ? `<span class="badge badge-ok">✓ Verified in your files</span> · `
          : `<span class="badge badge-warn">◐ Double-check source</span> · `;
      }
      metaEl.innerHTML = `<span class="general-only">${genTrustHtml}${esc(finalMeta.latency_s)}s</span><span class="dev-only">Mode=${esc(finalMeta.mode)} · Tools=${toolCount} · Rerank=${Number(finalMeta.top_rerank_score || 0).toFixed(3)} · ${esc(finalMeta.latency_s)}s${citeBadgeHtml}${trustBadgeHtml}</span>`;
      copyAnsBtn.addEventListener("click", async () => {
        await copyText(finalMeta.answer || answerText, "Copied answer to clipboard");
      });
      bindAssistantFooter(
        botEl,
        {
          msg_id: finalMeta.msg_id,
          content: finalMeta.answer || answerText,
          bookmarked: false,
          feedback_rating: 0,
        },
        displayQuestion
      );
      appState.history.push({ role: "user", content: displayQuestion });
      appState.history.push({ role: "assistant", content: finalMeta.answer || answerText });
      refreshThreadsList();
    } else {
      const warnDiv = document.createElement("div");
      warnDiv.className = "mt-sm";
      warnDiv.innerHTML = `<span class="badge badge-warn">Stream ended unexpectedly before completion.</span>`;
      ansBody.appendChild(warnDiv);
      copyAnsBtn.addEventListener("click", async () => {
        await copyText(answerText, "Copied answer to clipboard");
      });
      bindAssistantFooter(
        botEl,
        { msg_id: "", content: answerText, bookmarked: false, feedback_rating: 0 },
        question
      );
    }
  } catch (err) {
    if (err?.name === "AbortError" || seq !== _streamSeq) {
      return;
    }
    const rawMsg = String(err?.message || "Unknown error");
    const looksOffline = /connect|refused|offline|unreachable|ollama|502|503|failed to fetch|timed? ?out/i.test(
      rawMsg
    );
    const reconnectLbl = appState.provider === "huggingface" ? "Reconnect HF Engine" : "Reconnect Ollama";
    const hfBtnLbl = appState.provider === "huggingface" ? "Open Models (HF)" : "Use Built-in HF Models";
    ansBody.innerHTML = `<span class="badge badge-err">Error: ${esc(rawMsg)}</span>${
      looksOffline
        ? `<button type="button" class="btn btn-primary btn-xs btn-inline-reconnect" style="margin-left:8px;">${esc(reconnectLbl)}</button><button type="button" class="btn btn-ghost btn-xs btn-inline-hf" style="margin-left:6px;">${esc(hfBtnLbl)}</button>`
        : ""
    }`;
    ansBody.querySelector(".btn-inline-reconnect")?.addEventListener("click", () => {
      emit("provider:reconnect");
    });
    ansBody.querySelector(".btn-inline-hf")?.addEventListener("click", () => {
      navigate("models");
    });
    emit("provider:check");
  } finally {
    if (seq === _streamSeq) {
      _activeStreamController = null;
      setStepper(null);
      appState.streaming = false;
      $("btn-send").disabled = false;
      scrollWrap.scrollTop = scrollWrap.scrollHeight;
    }
  }
}

export function registerChatView() {
  registerView({
    id: "chat",
    label: "Chat",
    icon: "💬",
    iconHtml: icon("chat"),
    order: 10,
    onActivate: () => {
      refreshOnboarding();
      refreshThreadsList();
      refreshMemoryList();
    },
    render: (panel) => {
      panel.innerHTML = `
        <header class="topbar">
          <div class="topbar-group">
            <button type="button" class="btn btn-ghost btn-sm" id="btn-toggle-threads" title="Saved Chats">${icon("sidebar")} Saved Chats</button>
            <label class="inline-select"><span class="general-only">Project</span><span class="dev-only">Workspace</span> <select id="chat-ws-select"></select></label>
            <label class="inline-select">Model <select id="chat-model-select"></select></label>
          </div>
          <div class="topbar-group">
            <div class="dropdown">
              <button type="button" class="btn btn-ghost btn-sm" id="btn-export-menu">${icon("download")} Export ▾</button>
              <div class="dropdown-menu hidden" id="chat-export-menu">
                <button type="button" class="dropdown-item" data-export-fmt="md">Markdown (.md)</button>
                <button type="button" class="dropdown-item" data-export-fmt="docx">Word Document (.docx)</button>
                <button type="button" class="dropdown-item" data-export-fmt="pdf">PDF Report (.pdf)</button>
              </div>
            </div>
            <button type="button" class="btn btn-ghost btn-sm" id="btn-toggle-memory" title="Saved Preferences">
              <span class="general-only">Preferences</span><span class="dev-only">Memory</span> <span class="badge hidden" id="memory-count-badge">0</span>
            </button>
            <button type="button" class="btn btn-ghost btn-sm" id="btn-toggle-sources">
              Sources <span class="badge hidden" id="source-count-badge">0</span>
            </button>
            <button type="button" class="btn btn-primary btn-sm" id="btn-clear-chat">${icon("plus")} New Chat</button>
          </div>
        </header>

        <div class="chat-body">
          <aside class="thread-sidebar" id="thread-sidebar">
            <div class="row-between">
              <button type="button" class="btn btn-primary btn-sm" id="btn-new-thread" style="flex:1;">${icon("plus")} New Chat</button>
              <button type="button" class="btn btn-ghost btn-sm" id="btn-view-bookmarks" title="Show bookmarked answers">${icon("bookmark")}</button>
            </div>
            <input type="text" id="thread-search" placeholder="Search saved chats...">
            <div class="thread-list" id="thread-list"></div>
          </aside>

          <div class="chat-thread-wrap">
            <div class="onboarding-banner hidden" id="onboarding-banner">
              <div class="onboarding-head">
                <strong>First-Run Setup Checklist</strong>
                <button class="btn btn-ghost btn-xs" id="btn-dismiss-onboarding">Dismiss</button>
              </div>
              <div class="onboarding-items" id="onboarding-items"></div>
            </div>

            <div class="chat-messages" id="chat-messages">
              <div class="chat-feed-inner" id="chat-feed-inner">
                ${emptyWelcomeHtml(appState.assistantMode || "rag")}
              </div>
            </div>

            <div class="stream-stepper hidden" id="stream-stepper">
              <div class="stepper-pills">
                <span class="step-pill" data-stage="searching"><span class="general-only">1. Reading files</span><span class="dev-only">1. Hybrid Search</span></span>
                <span class="step-pill" data-stage="reranking"><span class="general-only">2. Checking matches</span><span class="dev-only">2. ONNX Rerank</span></span>
                <span class="step-pill" data-stage="thinking"><span class="general-only">3. Thinking</span><span class="dev-only">3. Reason</span></span>
                <span class="step-pill" data-stage="generating"><span class="general-only">4. Writing answer</span><span class="dev-only">4. Cite &amp; Answer</span></span>
              </div>
              <span class="muted small" id="stream-status-text">Working...</span>
            </div>

            <div class="composer-shell">
              <form class="composer-box" id="chat-form">
                <div class="chat-attachments-tray hidden" id="chat-attachments-tray"></div>
                <textarea id="chat-input" rows="2" placeholder="Ask a question, drop files, or paste an image (Ctrl+V)... (Enter to send)"></textarea>
                <div class="composer-toolbar">
                  <div class="composer-controls">
                    <div class="mode-switch" id="assistant-mode-switch" role="group" aria-label="Assistant Mode">
                      <button type="button" class="mode-btn ${(appState.assistantMode || "rag") === "rag" ? "active" : ""}" data-assistant-mode="rag"><span class="general-only">Ask My Files</span><span class="dev-only">Workspace RAG</span></button>
                      <button type="button" class="mode-btn ${appState.assistantMode === "general" ? "active" : ""}" data-assistant-mode="general"><span class="general-only">General Chat</span><span class="dev-only">General</span></button>
                      <button type="button" class="mode-btn ${appState.assistantMode === "analyst" ? "active" : ""}" data-assistant-mode="analyst"><span class="general-only">Spreadsheets &amp; Charts</span><span class="dev-only">Data Analyst</span></button>
                    </div>
                    <button type="button" class="composer-pill" id="btn-chat-attach" title="Attach files or images to chat">
                      ${icon("paperclip")} Attach
                    </button>
                    <input type="file" id="chat-quick-upload" multiple accept=".pdf,.md,.txt,.docx,.pptx,.xlsx,.xlsm,.csv,.json,.yaml,.yml,.xml,.log,.py,.js,.ts,.html,.css,.sql,.png,.jpg,.jpeg,.webp,.gif,.bmp" hidden>
                    <span class="composer-pill dev-only">Engine:
                      <select id="chat-mode-select" aria-label="RAG Mode">
                        <option value="auto">auto</option>
                        <option value="agent">agent</option>
                        <option value="direct">direct</option>
                      </select>
                    </span>
                    <label class="composer-pill">
                      <input type="checkbox" id="chat-think-check" checked>
                      <span>Thinking</span>
                    </label>
                  </div>
                  <div class="row-gap">
                    <span class="muted small"><kbd>Enter ↵</kbd></span>
                    <button type="submit" class="btn btn-primary composer-btn-send" id="btn-send">${icon("send")} Send</button>
                  </div>
                </div>
              </form>
            </div>
          </div>

          <aside class="source-drawer hidden" id="source-drawer">
            <div class="drawer-header">
              <h3><span class="general-only">File Sources</span><span class="dev-only">Source Inspector</span></h3>
              <button class="btn btn-ghost btn-xs" id="btn-close-drawer">${icon("close")}</button>
            </div>
            <div class="drawer-list" id="source-list">
              <p class="muted small">Click any citation pill like <code>[file.pdf, p.1]</code> to inspect the retrieved passage.</p>
            </div>
          </aside>

          <aside class="source-drawer hidden" id="memory-drawer">
            <div class="drawer-header">
              <h3><span class="general-only">My Preferences</span><span class="dev-only">User Memory (memory.db)</span></h3>
              <button class="btn btn-ghost btn-xs" id="btn-close-memory">${icon("close")}</button>
            </div>
            <div class="drawer-list">
              <form id="memory-add-form" class="memory-form">
                <div class="row-gap">
                  <select id="mem-category" aria-label="Category">
                    <option value="profile">profile</option>
                    <option value="preferences">preferences</option>
                    <option value="stack">stack</option>
                    <option value="project">project</option>
                    <option value="general" selected>general</option>
                  </select>
                  <input type="text" id="mem-key" placeholder="key (optional)">
                </div>
                <textarea id="mem-content" rows="2" placeholder="Role, preferred tone, tech stack, or recurring context..."></textarea>
                <button type="submit" class="btn btn-primary btn-sm">Save Memory</button>
              </form>
              <div id="memory-list" class="drawer-list" style="padding:0;"></div>
            </div>
          </aside>
        </div>

        <div class="chat-drop-overlay hidden" id="chat-drop-overlay">
          <div class="chat-drop-card">
            <div class="hero-emblem">${icon("upload")}</div>
            <h3>Drop files or images to attach to chat</h3>
            <p class="muted small">PDF, Word, PowerPoint, Excel, CSV, code, screenshots, or photos</p>
          </div>
        </div>
      `;

      const applyAssistantMode = (mode) => {
        appState.assistantMode = mode;
        $("assistant-mode-switch")
          ?.querySelectorAll(".mode-btn")
          .forEach((b) => b.classList.toggle("active", b.dataset.assistantMode === mode));
        const inputEl = $("chat-input");
        if (inputEl) {
          inputEl.placeholder =
            mode === "general"
              ? "Ask anything, paste text to rewrite, brainstorm, or write code... (Enter to send)"
              : mode === "analyst"
                ? "Query CSV/XLSX tables with SQL or request charts... (Enter to send)"
                : "Ask anything about your documents... (Enter to send, Shift+Enter for newline)";
        }
        const feed = $("chat-feed-inner");
        if (feed && feed.querySelector(".empty-state")) {
          feed.innerHTML = emptyWelcomeHtml(mode);
        }
      };

      const resetNewChat = () => {
        cancelActiveStream();
        appState.threadId = null;
        appState.history = [];
        appState.lastSources = [];
        _pendingAttachments = [];
        renderAttachmentsTray();
        $("chat-feed-inner").innerHTML = emptyWelcomeHtml(appState.assistantMode || "rag");
        renderSourceDrawer([]);
        refreshThreadsList();
      };

      $("chat-mode-select")?.addEventListener("change", () => {
        _chatModeUserPicked = true;
      });
      $("chat-think-check")?.addEventListener("change", () => {
        _chatThinkUserPicked = true;
      });

      $("assistant-mode-switch")?.addEventListener("click", (e) => {
        const btn = e.target.closest("[data-assistant-mode]");
        if (!btn) return;
        applyAssistantMode(btn.dataset.assistantMode);
      });

      const inputEl = $("chat-input");
      inputEl.addEventListener("input", () => autoSizeInput(inputEl));
      inputEl.addEventListener("keydown", (e) => {
        if (e.key === "Enter" && !e.shiftKey) {
          e.preventDefault();
          if (appState.streaming) return;
          $("chat-form").requestSubmit();
        }
      });

      $("chat-form").addEventListener("submit", (e) => {
        e.preventDefault();
        if (appState.streaming) return;
        const val = inputEl.value;
        inputEl.value = "";
        autoSizeInput(inputEl);
        sendChat(val);
      });

      $("btn-chat-attach").addEventListener("click", () => $("chat-quick-upload").click());
      $("chat-quick-upload").addEventListener("change", (e) => {
        void attachFilesToChat(e.target.files);
        e.target.value = "";
      });

      $("chat-attachments-tray")?.addEventListener("click", (e) => {
        const rmBtn = e.target.closest("[data-att-remove]");
        if (rmBtn) {
          const rid = rmBtn.dataset.attRemove;
          _pendingAttachments = _pendingAttachments.filter((a) => a.id !== rid);
          renderAttachmentsTray();
          return;
        }
        const saveBtn = e.target.closest("#btn-att-save-ws");
        if (saveBtn) {
          const rawDocs = _pendingAttachments
            .filter((a) => {
              const ext = String(a.filename || "").split(".").pop().toLowerCase();
              return a._rawFile && _WS_INDEX_EXTS.has(ext);
            })
            .map((a) => a._rawFile);
          if (rawDocs.length) void uploadQuickFiles(rawDocs);
        }
      });

      // Clipboard image & file paste (Ctrl+V screenshots / images)
      inputEl.addEventListener("paste", (e) => {
        const dt = e.clipboardData;
        if (!dt) return;
        const pastedFiles = [];
        if (dt.files && dt.files.length) {
          for (const f of dt.files) pastedFiles.push(f);
        } else if (dt.items && dt.items.length) {
          for (const item of dt.items) {
            if (item.kind === "file") {
              const f = item.getAsFile();
              if (f) pastedFiles.push(f);
            }
          }
        }
        if (pastedFiles.length) {
          e.preventDefault();
          void attachFilesToChat(pastedFiles);
        }
      });

      // Drag and drop onto entire chat panel
      let dragCounter = 0;
      const hideDropOverlay = () => {
        dragCounter = 0;
        $("chat-drop-overlay")?.classList.add("hidden");
      };
      panel.addEventListener("dragenter", (e) => {
        if (e.dataTransfer?.types?.includes("Files")) {
          dragCounter++;
          $("chat-drop-overlay").classList.remove("hidden");
        }
      });
      panel.addEventListener("dragover", (e) => {
        if (e.dataTransfer?.types?.includes("Files")) e.preventDefault();
      });
      panel.addEventListener("dragleave", (e) => {
        if (!e.dataTransfer?.types?.includes("Files")) return;
        dragCounter = Math.max(0, dragCounter - 1);
        if (dragCounter === 0) $("chat-drop-overlay").classList.add("hidden");
      });
      panel.addEventListener("dragend", hideDropOverlay);
      panel.addEventListener("drop", (e) => {
        hideDropOverlay();
        if (e.dataTransfer?.files?.length) {
          e.preventDefault();
          void attachFilesToChat(e.dataTransfer.files);
        }
      });

      $("chat-messages").addEventListener("click", async (e) => {
        const attachEmpty = e.target.closest("#btn-empty-attach, #btn-empty-attach-step");
        if (attachEmpty) {
          $("chat-quick-upload").click();
          return;
        }
        const pickModelEmpty = e.target.closest("#btn-empty-pick-model");
        if (pickModelEmpty) {
          navigate("models");
          return;
        }
        const citeBtn = e.target.closest(".cite-btn");
        if (citeBtn) {
          openDrawerForCitation(citeBtn.dataset.file, citeBtn.dataset.page);
          return;
        }
        const chip = e.target.closest(".chip");
        if (chip && chip.dataset.prompt) {
          sendChat(chip.dataset.prompt);
          return;
        }
        const copyCode = e.target.closest(".btn-copy-code");
        if (copyCode) {
          const pre = copyCode.closest(".code-wrap")?.querySelector("code");
          if (pre) {
            await copyText(pre.textContent || "", "Code copied");
          }
          return;
        }
        const csvBtn = e.target.closest(".btn-chart-csv");
        if (csvBtn && csvBtn.dataset.chartCsv) {
          await copyText(decodeURIComponent(csvBtn.dataset.chartCsv), "Chart CSV copied");
          return;
        }
        const svgBtn = e.target.closest(".btn-chart-svg");
        if (svgBtn) {
          const svgEl = svgBtn.closest(".chart-card")?.querySelector("svg");
          if (svgEl) {
            const blob = new Blob([svgEl.outerHTML], { type: "image/svg+xml;charset=utf-8" });
            const url = URL.createObjectURL(blob);
            const a = document.createElement("a");
            a.href = url;
            a.download = svgBtn.dataset.chartName || "chart.svg";
            a.click();
            URL.revokeObjectURL(url);
          }
        }
      });

      $("btn-toggle-threads").addEventListener("click", () => {
        $("thread-sidebar").classList.toggle("hidden");
      });
      $("btn-new-thread").addEventListener("click", resetNewChat);
      $("btn-clear-chat").addEventListener("click", resetNewChat);

      $("btn-view-bookmarks").addEventListener("click", () => {
        _showingBookmarks = !_showingBookmarks;
        $("btn-view-bookmarks").classList.toggle("btn-active", _showingBookmarks);
        refreshThreadsList();
      });

      $("thread-search").addEventListener("input", () => refreshThreadsList());

      $("thread-list").addEventListener("click", async (e) => {
        const openEl = e.target.closest("[data-open-thread]");
        if (openEl) {
          await openThread(openEl.dataset.openThread);
          return;
        }
        const delBtn = e.target.closest("[data-del-thread]");
        if (delBtn) {
          const tid = delBtn.dataset.delThread;
          try {
            await apiJson(`/api/threads/${encodeURIComponent(tid)}`, { method: "DELETE" });
            if (appState.threadId === tid) resetNewChat();
            else refreshThreadsList();
            showToast("Deleted saved chat", "ok");
          } catch (err) {
            showToast(err.message, "err");
          }
        }
      });

      // Export dropdown toggle & actions
      const exportBtn = $("btn-export-menu");
      const exportMenu = $("chat-export-menu");
      exportBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        exportMenu.classList.toggle("hidden");
      });
      document.addEventListener("click", () => exportMenu.classList.add("hidden"));

      exportMenu.querySelectorAll("[data-export-fmt]").forEach((btn) => {
        btn.addEventListener("click", () => {
          exportMenu.classList.add("hidden");
          if (!appState.threadId) {
            showToast("Start or select a saved chat before exporting.", "err");
            return;
          }
          const fmt = btn.dataset.exportFmt;
          window.open(
            `/api/threads/${encodeURIComponent(appState.threadId)}/export?format=${encodeURIComponent(fmt)}`,
            "_blank"
          );
        });
      });

      $("btn-toggle-sources").addEventListener("click", () => {
        $("memory-drawer").classList.add("hidden");
        $("source-drawer").classList.toggle("hidden");
        renderSourceDrawer(appState.lastSources);
      });
      $("btn-close-drawer").addEventListener("click", () => {
        $("source-drawer").classList.add("hidden");
      });
      $("btn-toggle-memory").addEventListener("click", () => {
        $("source-drawer").classList.add("hidden");
        $("memory-drawer").classList.toggle("hidden");
        if (!$("memory-drawer").classList.contains("hidden")) refreshMemoryList();
      });
      $("btn-close-memory").addEventListener("click", () => {
        $("memory-drawer").classList.add("hidden");
      });
      $("memory-add-form").addEventListener("submit", async (e) => {
        e.preventDefault();
        const content = $("mem-content").value.trim();
        if (!content) return;
        try {
          await apiJson("/api/memory", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              category: $("mem-category").value || "general",
              key: $("mem-key").value.trim(),
              content,
              enabled: true,
            }),
          });
          $("mem-key").value = "";
          $("mem-content").value = "";
          showToast("Memory saved", "ok");
          refreshMemoryList();
        } catch (err) {
          showToast(err.message, "err");
        }
      });
      $("memory-list").addEventListener("change", async (e) => {
        const chk = e.target.closest(".mem-toggle");
        if (!chk) return;
        try {
          await apiJson(`/api/memory/${encodeURIComponent(chk.dataset.memId)}`, {
            method: "PATCH",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ enabled: chk.checked }),
          });
          refreshMemoryList();
        } catch (err) {
          chk.checked = !chk.checked;
          showToast(err.message, "err");
        }
      });
      $("memory-list").addEventListener("click", async (e) => {
        const del = e.target.closest(".mem-del");
        if (!del) return;
        try {
          await apiJson(`/api/memory/${encodeURIComponent(del.dataset.memId)}`, {
            method: "DELETE",
          });
          showToast("Memory removed", "ok");
          refreshMemoryList();
        } catch (err) {
          showToast(err.message, "err");
        }
      });
      $("chat-ws-select").addEventListener("change", async (e) => {
        const prev = appState.workspace;
        const next = e.target.value;
        appState.workspace = next;
        $("sidebar-ws").textContent = next;
        try {
          await apiJson(`/api/workspaces/${encodeURIComponent(next)}/activate`, {
            method: "POST",
          });
          emit("app:refresh");
          showToast(`Active workspace: ${next}`, "ok");
        } catch (err) {
          appState.workspace = prev;
          e.target.value = prev;
          $("sidebar-ws").textContent = prev;
          showToast(err.message, "err");
        }
      });
      $("btn-dismiss-onboarding").addEventListener("click", () => {
        _onboardingDismissed = true;
        $("onboarding-banner").classList.add("hidden");
      });

      on("app:state-synced", () => {
        const wsSel = $("chat-ws-select");
        if (wsSel) {
          wsSel.innerHTML = "";
          appState.workspaces.forEach((name) => {
            wsSel.add(new Option(name, name, false, name === appState.workspace));
          });
        }
        const mSel = $("chat-model-select");
        if (mSel) {
          const prevSelected = mSel.value;
          const keepPrev =
            Boolean(prevSelected) &&
            _lastSyncedProvider === appState.provider &&
            appState.models.some((m) => m.name === prevSelected);
          const targetModel = keepPrev ? prevSelected : appState.activeModel;
          _lastSyncedProvider = appState.provider;

          mSel.innerHTML = "";
          const hasActiveInList = appState.models.some((m) => m.name === targetModel);
          if (!keepPrev && appState.activeModel && !hasActiveInList) {
            const suffix = appState.models.length === 0 ? "offline" : "configured";
            mSel.add(
              new Option(
                `${appState.activeModel} (${suffix})`,
                appState.activeModel,
                false,
                true
              )
            );
          }
          appState.models.forEach((m) => {
            const caps = m.capabilities || {};
            const tags = [
              caps.tools ? "tools" : null,
              caps.thinking ? "think" : null,
              caps.vision ? "vision" : null,
            ]
              .filter(Boolean)
              .join(",");
            const label = tags ? `${m.name} (${tags})` : m.name;
            mSel.add(new Option(label, m.name, false, m.name === targetModel));
          });
        }
        if (!_chatModeUserPicked && appState.ragMode && $("chat-mode-select")) {
          $("chat-mode-select").value = appState.ragMode;
        }
        if (!_chatThinkUserPicked && typeof appState.think === "boolean" && $("chat-think-check")) {
          $("chat-think-check").checked = appState.think;
        }
        refreshOnboarding();
        refreshThreadsList();
      });

      on("chat:clear", resetNewChat);
      if (navigate) void 0; // keep reference clean
    },
  });
}
