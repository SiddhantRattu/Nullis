import { $, apiJson, esc, renderMarkdown, showToast } from "../core/api.js";
import { icon } from "../core/icons.js";
import { appState, emit, navigate, on, registerView } from "../core/registry.js";

let _showingBookmarks = false;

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
    card.innerHTML = `
      <div class="source-card-header">
        <span class="source-card-title">${esc(s.filename)} · p.${esc(s.page)}</span>
        <div class="row-gap">
          <span class="badge ${numScore != null && numScore >= 0.7 ? "badge-ok" : ""}">${esc(scoreText)}</span>
          <button type="button" class="btn btn-ghost btn-xs btn-copy-src" title="Copy excerpt">${icon("copy")}</button>
        </div>
      </div>
      <div class="source-card-sub">${esc(s.section)} · chunk ${esc(s.chunk_index)}</div>
      <div class="score-bar"><div class="score-fill ${barCls}" style="width:${pct}%"></div></div>
      <div class="source-card-text">${esc(s.text)}</div>
    `;
    card.querySelector(".btn-copy-src")?.addEventListener("click", async () => {
      await navigator.clipboard.writeText(s.text || "");
      showToast("Excerpt copied", "ok");
    });
    list.appendChild(card);
    if (match) card.scrollIntoView({ behavior: "smooth", block: "nearest" });
  });
}

function openDrawerForCitation(filename, page) {
  $("source-drawer").classList.remove("hidden");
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
  const order = ["searching", "reranking", "thinking", "generating"];
  const idx = order.indexOf(stage);
  stepper.querySelectorAll(".step-pill").forEach((el) => {
    const sIdx = order.indexOf(el.dataset.stage);
    el.classList.toggle("active", el.dataset.stage === stage);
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

  if (!msgId) return;
  actions.classList.remove("hidden");

  const bmBtn = actions.querySelector(".btn-bookmark");
  const upBtn = actions.querySelector(".btn-thumb-up");
  const downBtn = actions.querySelector(".btn-thumb-down");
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
    <details class="thinking-box hidden"><summary>Reasoning &amp; Tool Calls</summary><pre class="thinking-pre"></pre></details>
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
        <h2>General Assistant Mode</h2>
        <p>Brainstorm, draft emails &amp; reports, translate, debug code, run Python math, and save preferences into persistent <code>memory.db</code> — even in an empty workspace.</p>
        <div class="starter-grid">
          <button type="button" class="starter-card chip" data-prompt="Draft a clear, concise engineering update email summarizing milestones delivered this week.">
            <div class="starter-title">Draft Email</div>
            <div class="starter-desc">Write and refine polished emails, memos, and reports locally.</div>
          </button>
          <button type="button" class="starter-card chip" data-prompt="Write a Python function to compute CAGR and plot a sample 5-year revenue chart.">
            <div class="starter-title">Code &amp; Chart</div>
            <div class="starter-desc">Debug code, explain concepts, and render inline SVG charts.</div>
          </button>
          <button type="button" class="starter-card chip" data-prompt="Remember that my preferred coding stack is Python 3.12, FastAPI, DuckDB, and SQLite.">
            <div class="starter-title">Save Memory</div>
            <div class="starter-desc">Persist your role, tone, and stack across future chats.</div>
          </button>
        </div>
      </div>
    `;
  }
  if (mode === "analyst") {
    return `
      <div class="empty-state">
        <div class="hero-emblem">${icon("sparkles")}</div>
        <h2>Data Analyst &amp; BI Mode</h2>
        <p>Run exact read-only DuckDB SQL over workspace CSV/XLSX tables, compute statistics in Python, and render monochrome inline charts.</p>
        <div class="starter-grid">
          <button type="button" class="starter-card chip" data-prompt="Inspect all CSV/XLSX tables in this workspace and list their column names and row counts.">
            <div class="starter-title">Inspect Tables</div>
            <div class="starter-desc">Schema discovery via DuckDB DESCRIBE and list_documents.</div>
          </button>
          <button type="button" class="starter-card chip" data-prompt="Find the top 10 countries by wb_total_researchers_count and plot them as a horizontal bar chart.">
            <div class="starter-title">Top 10 Chart</div>
            <div class="starter-desc">Run exact SQL aggregations and render a bar/line/pie visual.</div>
          </button>
          <button type="button" class="starter-card chip" data-prompt="Calculate summary statistics (count, mean, min, max) across numeric columns using SQL and Python.">
            <div class="starter-title">Summary Metrics</div>
            <div class="starter-desc">Deterministic SQL + Python metrics with CSV export.</div>
          </button>
        </div>
      </div>
    `;
  }
  return `
    <div class="empty-state">
      <div class="hero-emblem">${icon("sparkles")}</div>
      <h2>What would you like to discover?</h2>
      <p>Two-stage Hybrid Dense + BM25 retrieval with ONNX <code>bge-reranker-v2-m3</code>, embedded DuckDB SQL, and clickable page citations.</p>
      <div class="starter-grid">
        <button type="button" class="starter-card chip" data-prompt="What documents are indexed and what key topics do they cover?">
          <div class="starter-title">Summarize Workspace</div>
          <div class="starter-desc">Overview of all indexed PDFs, slides, spreadsheets &amp; notes.</div>
        </button>
        <button type="button" class="starter-card chip" data-prompt="What is the Ingestion Gateway maximum payload size and retry backoff policy?">
          <div class="starter-title">Specs &amp; Limits</div>
          <div class="starter-desc">Extract concrete configuration thresholds with exact citations.</div>
        </button>
        <button type="button" class="starter-card chip" data-prompt="How should on-call handle ERR-ING-429?">
          <div class="starter-title">Error Runbooks</div>
          <div class="starter-desc">Exact keyword search across procedures and remediation steps.</div>
        </button>
      </div>
      <div class="row-gap mt-sm" style="justify-content:center;">
        <button type="button" class="btn btn-ghost btn-sm" id="btn-empty-attach">${icon("paperclip")} Upload Files to Workspace</button>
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
  try {
    const thread = await apiJson(`/api/threads/${encodeURIComponent(threadId)}`);
    appState.threadId = thread.thread_id;
    appState.history = [];
    appState.lastSources = [];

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
          await navigator.clipboard.writeText(m.content);
          showToast("Copied answer", "ok");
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
    const ob = await apiJson("/api/onboarding");
    const banner = $("onboarding-banner");
    const items = $("onboarding-items");
    if (!banner || !items) return;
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

    if (ob.provider === "ollama" && ob.provider_ok && !ob.has_llm_model) {
      const b = document.createElement("button");
      b.className = "btn btn-primary btn-sm";
      b.textContent = `Pull ${ob.llm_model}`;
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
        }
      });
      items.appendChild(b);
    }

    if (ob.provider === "ollama" && ob.provider_ok && !ob.has_embed_model) {
      const b = document.createElement("button");
      b.className = "btn btn-primary btn-sm";
      b.textContent = `Pull ${ob.embed_model}`;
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
        }
      });
      items.appendChild(b);
    }

    if (!ob.has_documents && ob.has_embed_model) {
      const b = document.createElement("button");
      b.className = "btn btn-primary btn-sm";
      b.textContent = "Load Sample PDFs";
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
        }
      });
      items.appendChild(b);
    }
  } catch {
    // Non-fatal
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
    showToast(`Added ${res.uploaded_files.length} file(s) (${res.sync.total_chunks} total chunks)`, "ok");
    emit("app:refresh");
  } catch (err) {
    showToast(`Upload failed: ${err.message}`, "err");
  }
}

async function sendChat(question) {
  if (!question.trim() || appState.streaming) return;
  appState.streaming = true;
  $("btn-send").disabled = true;

  const scrollWrap = $("chat-messages");
  const feed = $("chat-feed-inner");
  const empty = feed.querySelector(".empty-state");
  if (empty) empty.remove();

  const userEl = document.createElement("div");
  userEl.className = "msg msg-user";
  userEl.innerHTML = renderMarkdown(question);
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

  try {
    const resp = await fetch("/api/chat/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question,
        thread_id: appState.threadId || null,
        workspace: $("chat-ws-select").value || appState.workspace,
        history: appState.history.slice(-10),
        model: $("chat-model-select").value || null,
        rag_mode: $("chat-mode-select").value || "auto",
        assistant_mode: aMode,
        think: $("chat-think-check").checked,
      }),
    });

    if (!resp.ok || !resp.body) {
      throw new Error(`HTTP ${resp.status}`);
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
      } else if (evName === "sources") {
        appState.lastSources = payload.sources || [];
        renderSourceDrawer(appState.lastSources);
      } else if (evName === "done") {
        finalMeta = payload;
        if (payload.answer && !answerText) {
          answerText = payload.answer;
          ansBody.innerHTML = renderMarkdown(answerText);
        }
      } else if (evName === "error") {
        throw new Error(payload.detail || "Stream error");
      }
    };

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const parts = buffer.split(/\r?\n\r?\n/);
      buffer = parts.pop() || "";
      parts.forEach((p) => {
        if (p.trim()) handleFrame(p);
      });
    }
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
      metaEl.innerHTML = `Mode=${esc(finalMeta.mode)} · Tools=${toolCount} · Rerank=${Number(finalMeta.top_rerank_score || 0).toFixed(3)} · ${esc(finalMeta.latency_s)}s${citeBadgeHtml}`;
      copyAnsBtn.addEventListener("click", async () => {
        await navigator.clipboard.writeText(finalMeta.answer || answerText);
        showToast("Copied answer to clipboard", "ok");
      });
      bindAssistantFooter(
        botEl,
        {
          msg_id: finalMeta.msg_id,
          content: finalMeta.answer || answerText,
          bookmarked: false,
          feedback_rating: 0,
        },
        question
      );
      appState.history.push({ role: "user", content: question });
      appState.history.push({ role: "assistant", content: finalMeta.answer || answerText });
      refreshThreadsList();
    }
  } catch (err) {
    ansBody.innerHTML = `<span class="badge badge-err">Error: ${esc(err.message)}</span>`;
  } finally {
    setStepper(null);
    appState.streaming = false;
    $("btn-send").disabled = false;
    scrollWrap.scrollTop = scrollWrap.scrollHeight;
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
            <label class="inline-select">Workspace <select id="chat-ws-select"></select></label>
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
            <button type="button" class="btn btn-ghost btn-sm" id="btn-toggle-memory" title="Persistent User Memory">
              Memory <span class="badge hidden" id="memory-count-badge">0</span>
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
                <span class="step-pill" data-stage="searching">1. Hybrid Search</span>
                <span class="step-pill" data-stage="reranking">2. ONNX Rerank</span>
                <span class="step-pill" data-stage="thinking">3. Reason</span>
                <span class="step-pill" data-stage="generating">4. Cite &amp; Answer</span>
              </div>
              <span class="muted small" id="stream-status-text">Working...</span>
            </div>

            <div class="composer-shell">
              <form class="composer-box" id="chat-form">
                <textarea id="chat-input" rows="2" placeholder="Ask anything about your documents... (Enter to send, Shift+Enter for newline)"></textarea>
                <div class="composer-toolbar">
                  <div class="composer-controls">
                    <div class="mode-switch" id="assistant-mode-switch" role="group" aria-label="Assistant Mode">
                      <button type="button" class="mode-btn ${(appState.assistantMode || "rag") === "rag" ? "active" : ""}" data-assistant-mode="rag">Workspace RAG</button>
                      <button type="button" class="mode-btn ${appState.assistantMode === "general" ? "active" : ""}" data-assistant-mode="general">General</button>
                      <button type="button" class="mode-btn ${appState.assistantMode === "analyst" ? "active" : ""}" data-assistant-mode="analyst">Data Analyst</button>
                    </div>
                    <button type="button" class="composer-pill" id="btn-chat-attach" title="Upload files into active workspace">
                      ${icon("paperclip")} Attach
                    </button>
                    <input type="file" id="chat-quick-upload" multiple accept=".pdf,.md,.txt,.docx,.pptx,.xlsx,.csv" hidden>
                    <span class="composer-pill">Engine:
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
              <h3>Source Inspector</h3>
              <button class="btn btn-ghost btn-xs" id="btn-close-drawer">${icon("close")}</button>
            </div>
            <div class="drawer-list" id="source-list">
              <p class="muted small">Click any citation pill like <code>[file.pdf, p.1]</code> to inspect the retrieved passage.</p>
            </div>
          </aside>

          <aside class="source-drawer hidden" id="memory-drawer">
            <div class="drawer-header">
              <h3>User Memory (memory.db)</h3>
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
            <h3>Drop files to index</h3>
            <p class="muted small">PDF, Word, PowerPoint, Excel, CSV, Markdown, or TXT -> active workspace</p>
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
        appState.threadId = null;
        appState.history = [];
        appState.lastSources = [];
        $("chat-feed-inner").innerHTML = emptyWelcomeHtml(appState.assistantMode || "rag");
        renderSourceDrawer([]);
        refreshThreadsList();
      };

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
          $("chat-form").requestSubmit();
        }
      });

      $("chat-form").addEventListener("submit", (e) => {
        e.preventDefault();
        const val = inputEl.value;
        inputEl.value = "";
        autoSizeInput(inputEl);
        sendChat(val);
      });

      $("btn-chat-attach").addEventListener("click", () => $("chat-quick-upload").click());
      $("chat-quick-upload").addEventListener("change", (e) => {
        uploadQuickFiles(e.target.files);
        e.target.value = "";
      });

      // Drag and drop onto entire chat panel
      let dragCounter = 0;
      panel.addEventListener("dragenter", (e) => {
        if (e.dataTransfer?.types?.includes("Files")) {
          dragCounter++;
          $("chat-drop-overlay").classList.remove("hidden");
        }
      });
      panel.addEventListener("dragover", (e) => {
        if (e.dataTransfer?.types?.includes("Files")) e.preventDefault();
      });
      panel.addEventListener("dragleave", () => {
        dragCounter = Math.max(0, dragCounter - 1);
        if (dragCounter === 0) $("chat-drop-overlay").classList.add("hidden");
      });
      panel.addEventListener("drop", (e) => {
        dragCounter = 0;
        $("chat-drop-overlay").classList.add("hidden");
        if (e.dataTransfer?.files?.length) {
          e.preventDefault();
          uploadQuickFiles(e.dataTransfer.files);
        }
      });

      $("chat-messages").addEventListener("click", async (e) => {
        const attachEmpty = e.target.closest("#btn-empty-attach");
        if (attachEmpty) {
          $("chat-quick-upload").click();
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
            await navigator.clipboard.writeText(pre.textContent || "");
            showToast("Code copied", "ok");
          }
          return;
        }
        const csvBtn = e.target.closest(".btn-chart-csv");
        if (csvBtn && csvBtn.dataset.chartCsv) {
          await navigator.clipboard.writeText(decodeURIComponent(csvBtn.dataset.chartCsv));
          showToast("Chart CSV copied", "ok");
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
          await apiJson(`/api/threads/${encodeURIComponent(tid)}`, { method: "DELETE" });
          if (appState.threadId === tid) resetNewChat();
          else refreshThreadsList();
          showToast("Deleted saved chat", "ok");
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
        await apiJson(`/api/memory/${encodeURIComponent(chk.dataset.memId)}`, {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ enabled: chk.checked }),
        });
        refreshMemoryList();
      });
      $("memory-list").addEventListener("click", async (e) => {
        const del = e.target.closest(".mem-del");
        if (!del) return;
        await apiJson(`/api/memory/${encodeURIComponent(del.dataset.memId)}`, {
          method: "DELETE",
        });
        showToast("Memory removed", "ok");
        refreshMemoryList();
      });
      $("chat-ws-select").addEventListener("change", (e) => {
        appState.workspace = e.target.value;
        $("sidebar-ws").textContent = appState.workspace;
      });
      $("btn-dismiss-onboarding").addEventListener("click", () => {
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
          mSel.innerHTML = "";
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
            mSel.add(new Option(label, m.name, false, m.name === appState.activeModel));
          });
        }
        refreshOnboarding();
        refreshThreadsList();
      });

      on("chat:clear", resetNewChat);
      if (navigate) void 0; // keep reference clean
    },
  });
}
