import { $, apiJson, copyText, esc, extractErrorDetail, renderMarkdown, showToast } from "../core/api.js";
import { icon } from "../core/icons.js";
import { appState, emit, navigate, on, registerView } from "../core/registry.js";

let _showingBookmarks = false;
const _activeStreams = new Map();
let _activeDraftRunKey = "";
let _activePlanController = null;
let _streamSeq = 0;
let _openThreadSeq = 0;
let _onboardingDismissed = false;
let _lastSyncedProvider = null;
let _lastSyncedServerModel = null;
let _lastSyncedServerThink = null;
let _lastSyncedServerWebSearch = null;
let _pendingAttachments = [];
let _chatModeUserPicked = false;
let _chatThinkUserPicked = false;
let _chatWebSearchUserPicked = false;
let _workspaceDocs = [];
let _selectedDocIds = new Set();
let _docScopeDirty = false;
let _lastUserQuestion = "";
let _leftRailTab = "chats";
let _rightDrawerTab = "proof";
let _lastResearchState = null;
const _msgSourcesMap = new WeakMap();
let _activePopoverCtx = null;
let _popoverHideTimer = null;
const _WS_INDEX_EXTS = new Set(["pdf", "docx", "pptx", "xlsx", "xlsm", "csv", "tsv", "geojson", "json", "xml", "cdl", "md", "txt", "r"]);
const GENERAL_FOLLOWUP_ACTIONS = [
  { label: "Simpler", prompt: "Explain your previous answer more simply and concisely in plain English." },
  { label: "More detail", prompt: "Go deeper on your previous answer with more detail, nuances, and practical next steps." },
  { label: "Examples", prompt: "Give 2–3 concrete, real-world examples illustrating your previous answer." },
  { label: "Table", prompt: "Summarize the key points from your previous answer in a clean comparison table." },
];
const GEO_FOLLOWUP_ACTIONS = [
  { label: "Simpler", prompt: "Explain your previous answer more simply and step by step for a student in plain English." },
  { label: "Geo Script", prompt: "Turn your previous answer into a clean, copy-paste-ready Python (GeoPandas/Rasterio/Xarray) or GDAL script with CRS notes." },
  { label: "QA/QC Check", prompt: "Audit your previous answer for CRS/EPSG assumptions, physical units, edge cases, and -9999/NaN sentinel handling." },
  { label: "Table", prompt: "Summarize the key parameters, units, fields, or comparisons from your previous answer in a clean Markdown table." },
];

function clearGeneralFollowupBars() {
  document.querySelectorAll("#chat-feed-inner .general-followup-bar").forEach((el) => el.remove());
}

function renderGeneralFollowupBar(botEl, answerText) {
  clearGeneralFollowupBars();
  if (!botEl || (appState.assistantMode || "general") !== "general") return;
  if (String(answerText || "").trim().length < 24) return;
  const bar = document.createElement("div");
  bar.className = "general-followup-bar";
  bar.setAttribute("role", "group");
  bar.setAttribute("aria-label", "Refine this answer");
  const actions = appState.enableNullisGeo ? GEO_FOLLOWUP_ACTIONS : GENERAL_FOLLOWUP_ACTIONS;
  actions.forEach((act) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "followup-chip";
    btn.textContent = act.label;
    btn.addEventListener("click", () => {
      if (appState.streaming) return;
      clearGeneralFollowupBars();
      const input = $("chat-input");
      if (input) {
        input.value = "";
        autoSizeInput(input);
      }
      sendChat(act.prompt);
    });
    bar.appendChild(btn);
  });
  const corrBox = botEl.querySelector(".correction-box");
  if (corrBox) {
    botEl.insertBefore(bar, corrBox);
  } else {
    botEl.appendChild(bar);
  }
}

function activeScopedDocIds() {
  if (!_workspaceDocs.length) return null;
  if (_selectedDocIds.size === 0) return [];
  if (_selectedDocIds.size >= _workspaceDocs.length) return null;
  return _workspaceDocs.filter((d) => _selectedDocIds.has(d.doc_id)).map((d) => d.doc_id);
}

function updateScopeUi() {
  const total = _workspaceDocs.length;
  const selectedCount = _workspaceDocs.filter((d) => _selectedDocIds.has(d.doc_id)).length;
  const scoped = activeScopedDocIds();
  const countEl = $("scope-doc-count");
  if (countEl) countEl.textContent = total ? `${selectedCount}/${total}` : "0";
  const pill = $("composer-scope-pill");
  if (pill) {
    if ((appState.assistantMode || "general") === "general") {
      pill.textContent = "";
      pill.classList.add("hidden");
    } else if (Array.isArray(scoped)) {
      pill.textContent = scoped.length
        ? `Scoped: ${scoped.length}/${total} file${scoped.length === 1 ? "" : "s"}`
        : "Workspace files: None";
      pill.classList.remove("hidden");
    } else {
      pill.textContent = "";
      pill.classList.add("hidden");
    }
  }
  const rerunBtn = $("btn-rerun-scoped");
  if (rerunBtn) {
    rerunBtn.disabled = !_lastUserQuestion || appState.streaming || selectedCount === 0;
  }
}

function setLeftRailTab(tab) {
  _leftRailTab = tab === "files" ? "files" : "chats";
  document.querySelectorAll("[data-left-tab]").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.leftTab === _leftRailTab);
  });
  $("left-panel-files")?.classList.toggle("hidden", _leftRailTab !== "files");
  $("left-panel-chats")?.classList.toggle("hidden", _leftRailTab !== "chats");
}

function setRightDrawerTab(tab) {
  _rightDrawerTab = tab === "studio" || tab === "evidence" ? tab : "proof";
  document.querySelectorAll("[data-drawer-tab]").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.drawerTab === _rightDrawerTab);
  });
  $("source-list")?.classList.toggle("hidden", _rightDrawerTab !== "proof");
  $("evidence-panel")?.classList.toggle("hidden", _rightDrawerTab !== "evidence");
  $("studio-panel")?.classList.toggle("hidden", _rightDrawerTab !== "studio");
}

function renderScopeDocsList() {
  const listEl = $("scope-doc-list");
  if (!listEl) return;
  if (appState.vaultLocked) {
    listEl.innerHTML = `<p class="muted small">Vault locked. Unlock encrypted workspace to view files.</p>`;
    updateScopeUi();
    return;
  }
  if (!_workspaceDocs.length) {
    listEl.innerHTML = `<p class="muted small">No files indexed in this project yet. Use <strong>+ Add Files</strong> above or drop files into chat.</p>`;
    updateScopeUi();
    return;
  }
  listEl.innerHTML = "";
  _workspaceDocs.forEach((doc) => {
    const row = document.createElement("label");
    row.className = "scope-doc-row";
    const checked = _selectedDocIds.has(doc.doc_id);
    const chunks = Number(doc.chunk_count || 0);
    row.innerHTML = `
      <input type="checkbox" class="scope-doc-check" data-doc-id="${esc(doc.doc_id)}"${checked ? " checked" : ""}>
      <div class="scope-doc-meta">
        <span class="scope-doc-name" title="${esc(doc.filename)}">${esc(doc.filename)}</span>
        <span class="scope-doc-sub">${esc(chunks)} section${chunks === 1 ? "" : "s"}</span>
      </div>
    `;
    listEl.appendChild(row);
  });
  updateScopeUi();
}

async function refreshWorkspaceScopeDocs() {
  try {
    const ws = $("chat-ws-select")?.value || appState.workspace || "default";
    const res = await apiJson(`/api/workspaces/${encodeURIComponent(ws)}/documents`);
    const docs = res.documents || [];
    const validIds = new Set(docs.map((d) => d.doc_id));
    if (!_docScopeDirty) {
      _selectedDocIds = new Set(validIds);
    } else {
      const next = new Set([..._selectedDocIds].filter((id) => validIds.has(id)));
      _selectedDocIds = _selectedDocIds.size > 0 && next.size === 0 ? new Set(validIds) : next;
      if (_selectedDocIds.size === validIds.size && validIds.size > 0) _docScopeDirty = false;
    }
    _workspaceDocs = docs;
    renderScopeDocsList();
  } catch {
    renderScopeDocsList();
  }
}

function setStreamingUi(streaming) {
  appState.streaming = Boolean(streaming);
  const sendBtn = $("btn-send");
  const stopBtn = $("btn-stop");
  if (sendBtn) {
    sendBtn.disabled = Boolean(streaming);
    sendBtn.classList.toggle("hidden", Boolean(streaming));
  }
  if (stopBtn) {
    stopBtn.classList.toggle("hidden", !streaming);
    stopBtn.disabled = false;
  }
}

function getVisibleActiveRun() {
  if (appState.threadId && _activeStreams.has(appState.threadId)) {
    return _activeStreams.get(appState.threadId) || null;
  }
  if (!appState.threadId && _activeDraftRunKey && _activeStreams.has(_activeDraftRunKey)) {
    return _activeStreams.get(_activeDraftRunKey) || null;
  }
  return null;
}

function isRunAttached(run) {
  if (!run || !run.botEl || !run.botEl.isConnected) return false;
  if (run.threadId) return appState.threadId === run.threadId;
  return _activeDraftRunKey === run.key && !appState.threadId;
}

function syncStreamingUiForCurrentView() {
  const vis = getVisibleActiveRun();
  setStreamingUi(Boolean(vis));
  if (vis) {
    setStepper(vis.stepperStage || "searching");
    const statusEl = $("stream-status-text");
    if (statusEl && vis.statusText) statusEl.textContent = vis.statusText;
  } else {
    setStepper(null);
  }
}

function bindRunThreadId(run, newThreadId) {
  const tid = String(newThreadId || "").trim();
  if (!run || !tid || run.aborted) return;
  const oldKey = run.key;
  if (oldKey !== tid) {
    _activeStreams.delete(oldKey);
    run.key = tid;
    run.threadId = tid;
    _activeStreams.set(tid, run);
  } else {
    run.threadId = tid;
  }
  if (_activeDraftRunKey === oldKey) {
    _activeDraftRunKey = "";
    if (run.botEl && run.botEl.isConnected && !appState.threadId) {
      appState.threadId = tid;
    }
  }
  refreshThreadsList();
}

function detachVisibleStreamUi() {
  _openThreadSeq += 1;
  _activeDraftRunKey = "";
  if (_activePlanController) {
    try {
      _activePlanController.abort();
    } catch {
      // ignore abort errors
    }
    _activePlanController = null;
  }
  setStreamingUi(false);
  setStepper(null);
}

function cancelRun(run) {
  if (!run) return;
  run.wasAttachedOnCancel = isRunAttached(run);
  run.aborted = true;
  if (_activeStreams.get(run.key) === run) {
    _activeStreams.delete(run.key);
  }
  if (_activeDraftRunKey === run.key) {
    _activeDraftRunKey = "";
  }
  if (run.controller) {
    try {
      run.controller.abort();
    } catch {
      // ignore abort errors
    }
  }
  if (run.researchRunId) {
    const rid = run.researchRunId;
    run.researchRunId = "";
    void fetch(`/api/research/${encodeURIComponent(rid)}/cancel`, { method: "POST" }).catch(() => null);
  }
  syncStreamingUiForCurrentView();
  refreshThreadsList();
}

function cancelActiveStream() {
  _openThreadSeq += 1;
  if (_activePlanController) {
    try {
      _activePlanController.abort();
    } catch {
      // ignore abort errors
    }
  }
  const vis = getVisibleActiveRun();
  if (vis) {
    cancelRun(vis);
  } else {
    setStreamingUi(false);
    setStepper(null);
  }
}

function reattachRunToFeed(run, feed, scrollWrap, threadMessages = []) {
  if (!run || !feed) return;
  if (run.userEl) {
    const lastSaved = threadMessages.length ? threadMessages[threadMessages.length - 1] : null;
    const stripAttSuffix = (s) => String(s || "").replace(/\s*\[Attached:\s*[^\]]+\]\s*$/i, "").trim();
    const alreadySavedUser =
      lastSaved &&
      lastSaved.role === "user" &&
      stripAttSuffix(lastSaved.content) === stripAttSuffix(run.userQuestion);
    if (!alreadySavedUser) {
      feed.appendChild(run.userEl);
    }
  }
  if (run.botEl) {
    feed.appendChild(run.botEl);
  }
  if (typeof run.flushRender === "function") {
    run.flushRender();
  }
  if (Array.isArray(run.sources) && run.sources.length) {
    appState.lastSources = run.sources;
    renderSourceDrawer(appState.lastSources);
  }
  syncStreamingUiForCurrentView();
  maybeAutoScroll(scrollWrap, true);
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
      ${isPdf ? `<div class="pdf-preview-wrap${match ? "" : " hidden"} mt-sm"><img class="pdf-preview-img" loading="lazy" alt="PDF Page ${esc(s.page)}" style="width:100%;border-radius:6px;border:1px solid var(--border,#334155);"${match ? ` src="${esc(previewUrl)}"` : ""}></div>` : ""}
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

function openDrawerForCitation(filename, page, sources = null) {
  $("memory-drawer")?.classList.add("hidden");
  $("source-drawer")?.classList.remove("hidden");
  setRightDrawerTab("proof");
  renderSourceDrawer(sources || appState.lastSources, filename, page);
}

function findSourceForCitation(sources, filename, page) {
  const arr = Array.isArray(sources) ? sources : [];
  const fLow = String(filename || "").trim().toLowerCase();
  const pNum = Number(page || 0);
  if (!fLow) return null;
  return (
    arr.find((s) => String(s.filename || "").toLowerCase() === fLow && Number(s.page) === pNum) ||
    arr.find((s) => String(s.filename || "").toLowerCase() === fLow) ||
    null
  );
}

function hideCitationPopover() {
  if (_popoverHideTimer) {
    clearTimeout(_popoverHideTimer);
    _popoverHideTimer = null;
  }
  const pop = $("citation-popover");
  if (pop) pop.classList.add("hidden");
  _activePopoverCtx = null;
}

function scheduleHideCitationPopover() {
  if (_popoverHideTimer) clearTimeout(_popoverHideTimer);
  _popoverHideTimer = setTimeout(() => hideCitationPopover(), 220);
}

function showCitationPopover(btn) {
  const pop = $("citation-popover");
  if (!pop || !btn) return;
  if (_popoverHideTimer) {
    clearTimeout(_popoverHideTimer);
    _popoverHideTimer = null;
  }
  const fname = btn.dataset.file || "";
  const page = btn.dataset.page || "1";
  const botEl = btn.closest(".msg-assistant");
  const msgSources = (botEl && _msgSourcesMap.get(botEl)) || appState.lastSources || [];
  const src = findSourceForCitation(msgSources, fname, page) || findSourceForCitation(appState.lastSources, fname, page);
  const msgId = botEl?.dataset?.msgId || "";
  _activePopoverCtx = { btn, fname, page, src, msgId, msgSources };

  const titleEl = $("cite-pop-title");
  const statusEl = $("cite-pop-status");
  const quoteEl = $("cite-pop-quote");
  const flagBtn = $("btn-cite-pop-wrong");
  if (titleEl) titleEl.textContent = `${fname} · p.${page}`;
  if (statusEl) {
    const flagged = btn.classList.contains("cite-flagged");
    statusEl.className = `badge ${flagged ? "badge-err" : src ? "badge-ok" : "badge-warn"}`;
    statusEl.textContent = flagged ? "Flagged" : src ? "Verified" : "Unindexed";
  }
  if (quoteEl) {
    const rawText = String(src?.text || "").trim();
    quoteEl.textContent = rawText
      ? rawText.length > 220
        ? `${rawText.slice(0, 217).trimEnd()}...`
        : rawText
      : "Open the Proof drawer to inspect full retrieved excerpts for this workspace response.";
  }
  if (flagBtn) {
    flagBtn.disabled = btn.classList.contains("cite-flagged");
    flagBtn.textContent = btn.classList.contains("cite-flagged") ? "Flagged" : "Wrong Source";
  }

  pop.classList.remove("hidden");
  const rect = btn.getBoundingClientRect();
  const popRect = pop.getBoundingClientRect();
  const top = rect.bottom + 8 + popRect.height <= window.innerHeight - 12
    ? rect.bottom + 8
    : Math.max(12, rect.top - popRect.height - 8);
  const left = Math.min(Math.max(12, rect.left), Math.max(12, window.innerWidth - popRect.width - 12));
  pop.style.top = `${Math.round(top)}px`;
  pop.style.left = `${Math.round(left)}px`;
}

function renderGeoGroundingBadges(botEl, meta) {
  const slot = botEl?.querySelector(".geo-grounding-slot");
  if (!slot) return;
  const hits = Array.isArray(meta?.geo_reference_hits) ? meta.geo_reference_hits : [];
  const warnings = Array.isArray(meta?.geo_qa_warnings) ? meta.geo_qa_warnings : [];
  const rawTier = String(meta?.geo_tier_used || "").trim();
  if (!hits.length && !warnings.length && !rawTier) {
    slot.innerHTML = "";
    return;
  }
  const parts = [];
  if (rawTier) {
    const tierDisplay =
      rawTier === "apex_135m"
        ? "Apex-135M (CPU ONNX)"
        : rawTier === "geo_4b"
          ? "Nullis-Geo-4B"
          : rawTier === "geo_4b (escalated)"
            ? "Nullis-Geo-4B (Escalated)"
            : rawTier;
    parts.push(`<span class="badge geo-tier-pill" title="Nullis Geo routed engine">${esc(tierDisplay)}</span>`);
  }
  if (hits.length) {
    const lat = Number(meta?.geo_reference_latency_ms || 0).toFixed(1);
    const itemsHtml = hits
      .map((h) => {
        const domain = esc(h.domain || "geo");
        const code = esc(h.code || "");
        const title = esc(h.title || "");
        const summary = esc(h.summary || h.details || "");
        return `<div class="geo-ref-item"><span class="badge">${domain}</span> <code>${code}</code>${title && title !== code ? ` <strong>${title}</strong>` : ""}<div class="muted small">${summary}</div></div>`;
      })
      .join("");
    parts.push(
      `<details class="geo-ref-pill"><summary>Reference Lookup Used (${esc(lat)} ms · ${esc(hits.length)})</summary><div class="geo-ref-list">${itemsHtml}</div></details>`
    );
  }
  if (warnings.length) {
    const warnHtml = warnings.map((w) => `<li>${esc(w)}</li>`).join("");
    parts.push(`<div class="geo-qa-warnings"><strong>Geo QA/QC Check:</strong><ul>${warnHtml}</ul></div>`);
  }
  slot.innerHTML = parts.join("");
}

function renderProgressSteps(botEl, steps, { open = false, autoScoped = false, autoAttributed = 0, done = false } = {}) {
  const box = botEl?.querySelector(".progress-steps-box");
  if (!box) return;
  const rows = Array.isArray(steps) ? steps.filter(Boolean) : [];
  if (!rows.length) {
    box.classList.add("hidden");
    return;
  }
  box.classList.remove("hidden");
  box.open = Boolean(open);
  const summaryEl = box.querySelector(".progress-steps-summary");
  const listEl = box.querySelector(".progress-steps-list");
  if (summaryEl) {
    const totalMs = rows.reduce((acc, s) => acc + Number(s.ms || 0), 0);
    const extras = [];
    if (autoScoped) extras.push("Full-doc context");
    if (autoAttributed > 0) extras.push(`+${autoAttributed} CiteFix`);
    const metaStr = totalMs > 0 ? `${Math.round(totalMs)} ms` : done ? "Verified" : "Running...";
    summaryEl.innerHTML = `<span>${esc(rows.length)} step${rows.length === 1 ? "" : "s"}${extras.length ? ` · ${esc(extras.join(" · "))}` : ""}</span><span class="progress-step-meta">${esc(metaStr)}</span>`;
  }
  if (listEl) {
    listEl.innerHTML = rows
      .map((s) => {
        const parts = [];
        if (s.count != null) parts.push(`${s.count} match${Number(s.count) === 1 ? "" : "es"}`);
        if (s.ms != null) parts.push(`${Math.round(Number(s.ms))} ms`);
        return `
          <div class="progress-step-row">
            <span class="progress-step-label"><span class="step-dot"></span><span>${esc(s.label || s.id)}</span></span>
            <span class="progress-step-meta">${esc(parts.join(" · "))}</span>
          </div>
        `;
      })
      .join("");
  }
}

function decorateVerifiedCitations(botEl, sources, citationVerification = null) {
  if (!botEl || !Array.isArray(sources) || !sources.length) return;
  const claims = Array.isArray(citationVerification?.claims) ? citationVerification.claims : null;
  botEl.querySelectorAll(".cite-btn[data-file]").forEach((btn) => {
    const fLow = String(btn.dataset.file || "").trim().toLowerCase();
    const pNum = Number(btn.dataset.page || 0);
    const inSources = Boolean(findSourceForCitation(sources, fLow, pNum));
    if (claims && claims.length) {
      const matchingClaims = claims.filter(
        (c) => String(c.filename || "").trim().toLowerCase() === fLow && Number(c.page || 0) === pNum
      );
      if (matchingClaims.length) {
        const anySupported = matchingClaims.some((c) => Boolean(c.supported));
        btn.classList.toggle("cite-verified", anySupported);
        btn.classList.toggle("cite-warn", !anySupported);
        return;
      }
    }
    if (!inSources) {
      btn.classList.add("cite-warn");
    }
  });
}

function _webHostFromUrl(url) {
  try {
    return new URL(url).hostname.replace(/^www\./i, "");
  } catch {
    return "web";
  }
}

function renderBottomSourceChips(botEl, sources, webSources = []) {
  const strip = botEl?.querySelector(".msg-sources-strip");
  if (!strip) return;
  const arr = Array.isArray(sources) ? sources : [];
  const webArr = Array.isArray(webSources) ? webSources : [];
  if (!arr.length && !webArr.length) {
    strip.innerHTML = "";
    strip.classList.add("hidden");
    return;
  }
  const seen = new Set();
  const unique = [];
  for (const s of arr) {
    const key = `${String(s.filename || "").toLowerCase()}#${Number(s.page || 1)}`;
    if (seen.has(key)) continue;
    seen.add(key);
    unique.push(s);
    if (unique.length >= 6) break;
  }
  const docHtml = unique
    .map((s) => {
      const fname = String(s.filename || "source");
      const stem = fname.replace(/\.[a-z0-9]{1,5}$/i, "").replace(/[_-]+/g, " ").trim();
      const label = stem.length > 22 ? `${stem.slice(0, 21).trimEnd()}…` : stem || fname;
      return `<button type="button" class="source-chip" data-chip-file="${esc(fname)}" data-chip-page="${esc(s.page || 1)}" title="${esc(fname)}, p.${esc(s.page || 1)}">${esc(label)} · p.${esc(s.page || 1)}</button>`;
    })
    .join("");

  const seenWeb = new Set();
  const uniqueWeb = [];
  for (const w of webArr) {
    const url = String(w.url || "").trim();
    if (!url || !/^https?:\/\//i.test(url) || seenWeb.has(url)) continue;
    seenWeb.add(url);
    uniqueWeb.push(w);
    if (uniqueWeb.length >= 6) break;
  }
  const webHtml = uniqueWeb
    .map((w) => {
      const domain = String(w.domain || _webHostFromUrl(w.url) || "web");
      const rawTitle = String(w.title || domain).trim();
      const shortTitle = rawTitle.length > 46 ? `${rawTitle.slice(0, 45).trimEnd()}…` : rawTitle;
      const snip = String(w.snippet || "").trim().replace(/\s+/g, " ");
      const shortSnip = snip.length > 110 ? `${snip.slice(0, 109).trimEnd()}…` : snip;
      const titleTip = shortSnip ? `${rawTitle} — ${snip.slice(0, 220)}` : `${rawTitle} — ${w.url}`;
      return `<a class="source-chip source-chip-web${shortSnip ? " source-chip-web-rich" : ""}" href="${esc(w.url)}" target="_blank" rel="noopener noreferrer" title="${esc(titleTip)}"><span class="web-chip-head"><span class="web-chip-domain">${esc(domain)}</span><span class="web-chip-title">${esc(shortTitle)}</span></span>${shortSnip ? `<span class="web-chip-snippet">${esc(shortSnip)}</span>` : ""}</a>`;
    })
    .join("");

  strip.classList.remove("hidden");
  strip.innerHTML = `<span class="msg-sources-label">Sources</span>${docHtml}${webHtml}`;
  strip.querySelectorAll(".source-chip[data-chip-file]").forEach((chip) => {
    chip.addEventListener("click", () => {
      openDrawerForCitation(chip.dataset.chipFile, chip.dataset.chipPage, arr);
    });
  });
}

function maybeRenderAbstention(botEl, finalMeta, answerText, question) {
  const slot = botEl?.querySelector(".abstention-slot");
  if (!slot) return;
  const aMode = appState.assistantMode || "general";
  const tier = finalMeta?.trust_calibration?.tier || "";
  const isNotFound = tier === "abstain" || /^\s*Not found in/i.test(String(answerText || ""));
  if (aMode === "general" || !isNotFound) {
    slot.innerHTML = "";
    return;
  }
  const hasScopeFilter = Boolean(activeScopedDocIds());
  slot.innerHTML = `
    <div class="abstention-box">
      <div class="small"><strong>Not verified in the searched passages.</strong> Try adding the right document or widening your file scope:</div>
      <div class="abstention-actions">
        <button type="button" class="btn btn-primary btn-xs btn-abstain-attach">${icon("paperclip")} Attach another file</button>
        ${hasScopeFilter ? `<button type="button" class="btn btn-ghost btn-xs btn-abstain-all-files">Search all files</button>` : ""}
        <button type="button" class="btn btn-ghost btn-xs btn-abstain-kb">${icon("kb")} Open Knowledge Base</button>
      </div>
    </div>
  `;
  slot.querySelector(".btn-abstain-attach")?.addEventListener("click", () => {
    $("chat-quick-upload")?.click();
  });
  slot.querySelector(".btn-abstain-all-files")?.addEventListener("click", () => {
    _docScopeDirty = false;
    _selectedDocIds = new Set(_workspaceDocs.map((d) => d.doc_id));
    renderScopeDocsList();
    if (question && !appState.streaming) void sendChat(question);
  });
  slot.querySelector(".btn-abstain-kb")?.addEventListener("click", () => navigate("kb"));
}

async function exportActiveThread(fmt = "md") {
  if (!appState.threadId) {
    showToast("Start or select a saved chat before exporting.", "err");
    return;
  }
  try {
    const resp = await fetch(
      `/api/threads/${encodeURIComponent(appState.threadId)}/export?format=${encodeURIComponent(fmt)}`
    );
    if (!resp.ok) {
      const txt = await resp.text().catch(() => "");
      let data = {};
      try {
        data = txt ? JSON.parse(txt) : {};
      } catch {
        data = { detail: txt };
      }
      throw new Error(extractErrorDetail(data, `Export failed (${resp.status})`));
    }
    const blob = await resp.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `nullis_chat_${appState.threadId}.${fmt}`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    showToast(`Exported chat (.${fmt})`, "ok");
  } catch (err) {
    showToast(err.message || "Export failed", "err");
  }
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

const _userPromptMap = new WeakMap();

function isNearBottom(el, threshold = 96) {
  if (!el) return true;
  return el.scrollHeight - el.scrollTop - el.clientHeight <= threshold;
}

function updateScrollBottomBtn() {
  const btn = $("btn-scroll-bottom");
  const sc = $("chat-messages");
  if (!btn || !sc) return;
  btn.classList.toggle("hidden", isNearBottom(sc, 180));
}

function maybeAutoScroll(scrollWrap, force = false) {
  if (!scrollWrap) return;
  const sel = window.getSelection ? window.getSelection().toString() : "";
  if (force || (!sel && isNearBottom(scrollWrap))) {
    scrollWrap.scrollTop = scrollWrap.scrollHeight;
  }
  updateScrollBottomBtn();
}

function flashCopyButton(btn, label = "Copied") {
  if (!btn) return;
  if (!btn.dataset.origHtml) {
    btn.dataset.origHtml = btn.innerHTML;
  }
  if (btn._copyTimer) {
    clearTimeout(btn._copyTimer);
  }
  btn.classList.add("btn-copied");
  btn.textContent = label;
  btn._copyTimer = setTimeout(() => {
    btn.classList.remove("btn-copied");
    if (btn.dataset.origHtml) {
      btn.innerHTML = btn.dataset.origHtml;
    }
    btn._copyTimer = null;
  }, 1500);
}

function createUserMessageElement(rawText, attHtml = "") {
  const wrap = document.createElement("div");
  wrap.className = "msg-user-wrap";
  _userPromptMap.set(wrap, String(rawText ?? ""));
  const uEl = document.createElement("div");
  uEl.className = "msg msg-user";
  uEl.innerHTML = `${attHtml}${renderMarkdown(rawText)}`;
  const actions = document.createElement("div");
  actions.className = "msg-user-actions";
  actions.innerHTML = `
    <button type="button" class="btn btn-ghost btn-xs btn-copy-user" title="Copy prompt">${icon("copy")} Copy</button>
    <button type="button" class="btn btn-ghost btn-xs btn-reuse-user" title="Edit prompt in composer">Edit</button>
  `;
  wrap.appendChild(uEl);
  wrap.appendChild(actions);
  return wrap;
}

function createAssistantElement(modelLabel = "Nullis") {
  const botEl = document.createElement("div");
  botEl.className = "msg msg-assistant";
  botEl.innerHTML = `
    <div class="msg-head">
      <span class="bot-avatar">${icon("sparkles")}</span>
      <span>${esc(modelLabel)}</span>
    </div>
    <details class="progress-steps-box hidden"><summary class="progress-steps-summary"></summary><div class="progress-steps-list"></div></details>
    <details class="thinking-box hidden"><summary><span class="general-only">Show AI reasoning</span><span class="dev-only">Reasoning &amp; Tool Calls</span></summary><pre class="thinking-pre"></pre></details>
    <div class="answer-body"></div>
    <div class="msg-sources-strip hidden"></div>
    <div class="geo-grounding-slot"></div>
    <div class="abstention-slot"></div>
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

function emptyWelcomeHtml(mode = "general") {
  const isGeo = Boolean(appState.enableNullisGeo);
  if (mode === "research") {
    if (isGeo) {
      return `
      <div class="empty-state">
        <div class="hero-emblem">${icon("compass")}</div>
        <h2>Deep Research · Science</h2>
        <p>Plan, cross-check papers &amp; live sources, and write a cited brief.</p>
        <div class="starter-grid">
          <button type="button" class="starter-card chip" data-prompt="Compare CF-Conventions 1.8, STAC 1.1, and ISO 19115 metadata standards for archival satellite and hydrology datasets in a structured table.">
            <div class="starter-title">Standards Survey</div>
            <div class="starter-desc">CF-1.8, STAC 1.1 &amp; ISO 19115 table.</div>
          </button>
          <button type="button" class="starter-card chip" data-prompt="Cross-check my selected or attached papers and field logs against recent literature and highlight methodological gaps or updated citations.">
            <div class="starter-title">Papers + Web Audit</div>
            <div class="starter-desc">Verify lab docs against current sources.</div>
          </button>
          <button type="button" class="starter-card chip" data-prompt="Investigate the main QA/QC techniques, uncertainties, and open questions for this environmental topic and write a cited research brief.">
            <div class="starter-title">Cited Research Brief</div>
            <div class="starter-desc">Structured synthesis with citations.</div>
          </button>
        </div>
      </div>
    `;
    }
    return `
      <div class="empty-state">
        <div class="hero-emblem">${icon("compass")}</div>
        <h2>Deep Research</h2>
        <p>Editable multi-step plan across live web sources and your files.</p>
        <div class="starter-grid">
          <button type="button" class="starter-card chip" data-prompt="Research current mid-range GPUs under $800, compare specs and reviews, and summarize trade-offs in a table.">
            <div class="starter-title">Compare Options</div>
            <div class="starter-desc">Specs, pricing, and trade-off tables.</div>
          </button>
          <button type="button" class="starter-card chip" data-prompt="Cross-check my selected or attached files against current live web facts and highlight any outdated figures or risks.">
            <div class="starter-title">Files + Web Audit</div>
            <div class="starter-desc">Cross-check local docs with live web.</div>
          </button>
          <button type="button" class="starter-card chip" data-prompt="Investigate the key technical trends, risks, and open questions on this topic and write an executive brief.">
            <div class="starter-title">Executive Brief</div>
            <div class="starter-desc">Cited multi-section brief with exports.</div>
          </button>
        </div>
      </div>
    `;
  }
  if (mode === "general") {
    if (isGeo) {
      return `
      <div class="empty-state">
        <div class="hero-emblem">${icon("sparkles")}</div>
        <h2><span class="general-only">Nullis Geo Assistant</span><span class="dev-only">Nullis Geo · Five-Pillar Mode</span></h2>
        <p><span class="general-only">Offline Five-Pillar Geo &amp; Environmental AI — paste headers or ask anything.</span><span class="dev-only">CF/STAC/USGS/Env-Health/GDAL intents, Python math &amp; memory.</span></p>
        <div class="starter-grid starter-grid-2x2">
          <button type="button" class="starter-card chip" data-prompt="Normalize this geospatial or environmental metadata into CF-Conventions 1.8, STAC 1.1, ISO 19115, or GBIF Darwin Core (dwc:*) and highlight missing required fields:">
            <div class="starter-title">Normalize Metadata</div>
            <div class="starter-desc">CF-1.8, STAC 1.1, Darwin Core.</div>
          </button>
          <button type="button" class="starter-card chip" data-prompt="Audit and clean this sensor or water/air quality stream: convert -9999/NaN sentinels to null, verify physical units (m3/s, ug/m3, mg/L), flag drift, and give Python QA/QC code:">
            <div class="starter-title">Sensor Stream QA/QC</div>
            <div class="starter-desc">USGS -9999, PM2.5, water quality.</div>
          </button>
          <button type="button" class="starter-card chip" data-prompt="Write a clean, copy-paste-ready geospatial script (GDAL/OGR, PyQGIS, GeoPandas, Rasterio, Xarray, PostGIS SQL, or R sf/terra) with explicit CRS assumptions and safety warnings:">
            <div class="starter-title">Generate Geo Script</div>
            <div class="starter-desc">GDAL, GeoPandas, Xarray, PostGIS.</div>
          </button>
          <button type="button" class="starter-card chip" data-prompt="Explain this scientific or geospatial concept step by step in plain English for a student, including key equations, units, and a worked example:">
            <div class="starter-title">Student Step-by-Step</div>
            <div class="starter-desc">Concepts, equations, worked code.</div>
          </button>
        </div>
      </div>
    `;
    }
    return `
      <div class="empty-state">
        <div class="hero-emblem">${icon("sparkles")}</div>
        <h2><span class="general-only">How can Nullis help today?</span><span class="dev-only">General Assistant Mode</span></h2>
        <p><span class="general-only">Private local AI — drop files or toggle Web below</span><span class="dev-only">Adaptive chat, attachments, ONNX-reranked Web, Python &amp; memory</span></p>
        <div class="starter-grid starter-grid-2x2">
          <button type="button" class="starter-card chip" data-prompt="Draft a clear, natural update email summarizing key progress and next steps.">
            <div class="starter-title">Draft &amp; Polish</div>
            <div class="starter-desc">Emails, memos, and summaries</div>
          </button>
          <button type="button" class="starter-card chip" data-prompt="Compare the top options for this decision, highlight trade-offs, and recommend the best fit.">
            <div class="starter-title">Brainstorm &amp; Compare</div>
            <div class="starter-desc">Trade-offs, options, and plans</div>
          </button>
          <button type="button" class="starter-card chip" data-prompt="Help me debug this problem step by step and give me a clean working fix.">
            <div class="starter-title">Code &amp; Debug</div>
            <div class="starter-desc">Fixes, scripts, and exact math</div>
          </button>
          <button type="button" class="starter-card chip" data-prompt="Summarize the key takeaways from the attached file or check the latest facts if Web is on.">
            <div class="starter-title">Files &amp; Live Web</div>
            <div class="starter-desc">Read attachments or live web</div>
          </button>
        </div>
      </div>
    `;
  }
  if (mode === "analyst") {
    if (isGeo) {
      return `
      <div class="empty-state">
        <div class="hero-emblem">${icon("sparkles")}</div>
        <h2><span class="general-only">Sensor &amp; Data Lab</span><span class="dev-only">Sensor &amp; Geo Table Lab</span></h2>
        <p><span class="general-only">SQL &amp; charts over CSV/TSV/XLSX with automatic -9999/NaN handling.</span><span class="dev-only">Read-only DuckDB SQL with sentinel NULL mapping &amp; SVG charts.</span></p>
        <div class="starter-grid">
          <button type="button" class="starter-card chip" data-prompt="Inspect all CSV/TSV/XLSX tables in this workspace and list column names, inferred types, and total row counts.">
            <div class="starter-title">Inspect Sensor Tables</div>
            <div class="starter-desc">Columns, types &amp; row counts.</div>
          </button>
          <button type="button" class="starter-card chip" data-prompt="Find the top 10 stations or items by mean metric value (ignoring NULL/sentinel values) and plot them as a horizontal bar chart.">
            <div class="starter-title">Station Ranking Chart</div>
            <div class="starter-desc">Plot sentinel-safe rankings.</div>
          </button>
          <button type="button" class="starter-card chip" data-prompt="Compute exact counts, non-null valid counts, means, minimums, and maximums for numeric columns and present a Markdown table.">
            <div class="starter-title">QA/QC Summary Stats</div>
            <div class="starter-desc">Valid counts, means &amp; CSV export.</div>
          </button>
        </div>
      </div>
    `;
    }
    return `
      <div class="empty-state">
        <div class="hero-emblem">${icon("sparkles")}</div>
        <h2><span class="general-only">Spreadsheets &amp; Charts</span><span class="dev-only">Data Analyst Mode</span></h2>
        <p><span class="general-only">Query Excel or CSV spreadsheets and plot clean charts.</span><span class="dev-only">Read-only DuckDB SQL over CSV/XLSX tables with SVG charts.</span></p>
        <div class="starter-grid">
          <button type="button" class="starter-card chip" data-prompt="Inspect all CSV/XLSX tables in this workspace and list their column names and row counts.">
            <div class="starter-title">Inspect Spreadsheets</div>
            <div class="starter-desc">Columns, types &amp; row counts.</div>
          </button>
          <button type="button" class="starter-card chip" data-prompt="Find the top 10 items by total value and plot them as a horizontal bar chart.">
            <div class="starter-title">Create a Bar Chart</div>
            <div class="starter-desc">Instant interactive visual chart.</div>
          </button>
          <button type="button" class="starter-card chip" data-prompt="Calculate summary totals, averages, minimums, and maximums for the main numeric columns.">
            <div class="starter-title">Summary Numbers</div>
            <div class="starter-desc">Exact totals &amp; CSV export.</div>
          </button>
        </div>
      </div>
    `;
  }
  return `
    <div class="empty-state">
      <div class="hero-emblem">${icon("sparkles")}</div>
      <h2><span class="general-only">${isGeo ? "Ask Papers &amp; Geo Files" : "Ask your private files"}</span><span class="dev-only">${isGeo ? "Workspace RAG · Geo &amp; Papers" : "Workspace RAG"}</span></h2>
      <p><span class="general-only">${isGeo ? "100% offline. Cite papers, GeoJSON, STAC, ISO XML, or CDL headers." : "100% offline on your PC. Grounded answers with page proofs."}</span><span class="dev-only">Hybrid Dense + FTS5/BM25 retrieval, ONNX rerank &amp; CiteFix.</span></p>
      <div class="starter-bento">
        <button type="button" class="starter-card starter-card-featured" id="btn-start-proof-tour">
          <div class="starter-title">${icon("shield")} Try 60-Second Proof Tour</div>
          <div class="starter-desc"><span class="general-only">Load sample files and preview live page proofs.</span><span class="dev-only">Instant sample ingest with cited proof check.</span></div>
        </button>
        <button type="button" class="starter-card chip" data-prompt="What documents are indexed and what key topics do they cover?">
          <div class="starter-title"><span class="general-only">Summarize Selected Files</span><span class="dev-only">Summarize Workspace</span></div>
          <div class="starter-desc">Overview of your checked files.</div>
        </button>
        <button type="button" class="starter-card chip" data-prompt="List the key dates, numbers, limits, and obligations with source citations.">
          <div class="starter-title"><span class="general-only">Key Dates &amp; Numbers</span><span class="dev-only">Specs &amp; Limits</span></div>
          <div class="starter-desc">Exact figures with page receipts.</div>
        </button>
        <button type="button" class="starter-card chip" data-prompt="Explain the main findings in plain English using bullet points and citations.">
          <div class="starter-title"><span class="general-only">Explain Simply</span><span class="dev-only">Plain-English Brief</span></div>
          <div class="starter-desc">Clear takeaways with citations.</div>
        </button>
      </div>
      <div class="row-gap mt-sm" style="justify-content:center;">
        <button type="button" class="btn btn-ghost btn-sm" id="btn-empty-attach">${icon("paperclip")} <span class="general-only">Attach Files</span><span class="dev-only">Upload Files</span></button>
        <button type="button" class="btn btn-ghost btn-sm general-only" id="btn-empty-pick-model">${icon("download")} Choose AI Model</button>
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
      const isRunning = _activeStreams.has(t.thread_id);
      div.className = `thread-item${t.thread_id === appState.threadId ? " active" : ""}${isRunning ? " is-running" : ""}`;
      div.innerHTML = `
        <div class="thread-item-main" data-open-thread="${esc(t.thread_id)}">
          <div class="thread-title">${isRunning ? `<span class="thread-running-dot" title="Generating response..."></span>` : ""}${esc(t.title)}</div>
          <div class="muted small">${esc(t.workspace)} · ${isRunning ? "Generating..." : `${esc(t.message_count)} msgs`}</div>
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
  detachVisibleStreamUi();
  const reqSeq = ++_openThreadSeq;
  try {
    const thread = await apiJson(`/api/threads/${encodeURIComponent(threadId)}`);
    if (reqSeq !== _openThreadSeq) return;
    appState.threadId = thread.thread_id;
    appState.history = [];
    appState.lastSources = [];
    if (thread.workspace && appState.workspace !== thread.workspace) {
      appState.workspace = thread.workspace;
      _docScopeDirty = false;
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
      })
        .then(() => emit("app:refresh"))
        .catch(() => null);
    }

    const scrollWrap = $("chat-messages");
    const feed = $("chat-feed-inner");
    feed.innerHTML = "";
    let lastUserText = "";
    let latestResearchCtx = null;
    _lastResearchState = null;
    (thread.messages || []).forEach((m) => {
      if (m.role === "user") {
        lastUserText = m.content;
        feed.appendChild(createUserMessageElement(m.content));
        appState.history.push({ role: "user", content: m.content });
      } else {
        const botEl = createAssistantElement(m.model || "Nullis");
        botEl.dataset.msgId = m.msg_id || "";
        const ansBody = botEl.querySelector(".answer-body");
        ansBody.innerHTML = renderMarkdown(m.content);
        if (m.sources && m.sources.length) {
          _msgSourcesMap.set(botEl, m.sources);
          decorateVerifiedCitations(botEl, m.sources, m.citation_verification || null);
        }
        if ((m.sources && m.sources.length) || (m.web_sources && m.web_sources.length)) {
          renderBottomSourceChips(botEl, m.sources || [], m.web_sources || []);
        }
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
        const latencyTxt = `${Number(m.latency_s || 0).toFixed(2)}s`;
        const devMetaTxt = `Mode=${m.mode || "-"} · Tools=${(m.tool_calls || []).length} · Rerank=${Number(m.top_rerank_score || 0).toFixed(3)} · ${latencyTxt}`;
        botEl.querySelector(".msg-meta").innerHTML =
          `<span class="general-only">${esc(latencyTxt)}</span><span class="dev-only">${esc(devMetaTxt)}</span>`;
        const copyAnsBtn = botEl.querySelector(".btn-copy-ans");
        copyAnsBtn.addEventListener("click", async () => {
          if (await copyText(m.content, "Copied answer")) {
            flashCopyButton(copyAnsBtn);
          }
        });
        bindAssistantFooter(botEl, m, lastUserText);
        feed.appendChild(botEl);
        appState.history.push({ role: "assistant", content: m.content });
        if (m.sources && m.sources.length) appState.lastSources = m.sources;
        if (m.research_meta && Array.isArray(m.research_meta.findings) && m.research_meta.findings.length) {
          const rPlan = m.research_meta.plan && typeof m.research_meta.plan === "object" ? m.research_meta.plan : null;
          const restoredCtx = {
            displayQuestion: m.research_meta.topic || lastUserText || "Research topic",
            rawDraftQuestion: m.research_meta.topic || lastUserText || "",
            rawPendingBackup: [],
            outgoingAttachments: [],
            scopedDocIds: null,
            webSearchOn: Boolean(rPlan ? rPlan.uses_web : true),
            scrollWrap,
            plan: rPlan,
            findings: m.research_meta.findings,
          };
          latestResearchCtx = restoredCtx;
          renderResearchFollowups(botEl, Array.isArray(m.research_meta.followups) ? m.research_meta.followups : [], restoredCtx);
        }
      }
    });
    _lastResearchState = latestResearchCtx;
    renderEvidenceLocker(_lastResearchState);
    renderSourceDrawer(appState.lastSources);
    const activeRun = _activeStreams.get(thread.thread_id);
    if (activeRun) {
      reattachRunToFeed(activeRun, feed, scrollWrap, thread.messages || []);
    } else {
      syncStreamingUiForCurrentView();
      maybeAutoScroll(scrollWrap, true);
    }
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
  const files = Array.from(fileList || []).filter(Boolean);
  if (!files.length) return;
  const ws = $("chat-ws-select")?.value || appState.workspace;
  const formData = new FormData();
  files.forEach((f) => formData.append("files", f));
  showToast(`Indexing ${files.length} file(s) into '${ws}'...`, "info", 2400);
  try {
    const res = await apiJson(`/api/workspaces/${encodeURIComponent(ws)}/upload`, {
      method: "POST",
      body: formData,
    });
    const sync = res.sync || {};
    const failed = Array.isArray(sync.failed) ? sync.failed : [];
    const uploadedCount = Array.isArray(res.uploaded_files) ? res.uploaded_files.length : 0;
    if (failed.length) {
      const failSummary = failed
        .map((f) => `${f.filename || "file"}: ${f.error || "failed"}`)
        .join("; ");
      showToast(
        uploadedCount
          ? `Added ${uploadedCount} file(s), but ${failed.length} failed: ${failSummary}`
          : `Upload failed: ${failSummary}`,
        uploadedCount ? "warn" : "err",
        6000
      );
    } else if (sync.ocr_warning) {
      showToast(sync.ocr_warning, "warn", 5000);
    } else if (Number(sync.empty || 0) > 0 && Number(sync.indexed || 0) === 0) {
      showToast("Uploaded file contained no readable text (enable OCR for scans).", "warn", 4500);
    } else {
      showToast(`Added ${uploadedCount} file(s) (${sync.total_chunks || 0} total chunks)`, "ok");
    }
    emit("app:refresh");
  } catch (err) {
    showToast(`Upload failed: ${err.message}`, "err");
  }
}

function renderResearchPlanCard(botEl, plan, ctx) {
  const ansBody = botEl.querySelector(".answer-body");
  if (!ansBody) return;
  const scopeBits = [];
  if (plan.uses_web) scopeBits.push("Live Web");
  if (plan.uses_local_docs) scopeBits.push("Workspace Files");
  if (Array.isArray(plan.attached_names) && plan.attached_names.length) {
    scopeBits.push(`${plan.attached_names.length} Attached`);
  }
  const scopeLabel = scopeBits.length ? scopeBits.join(" + ") : "Offline Local";

  ansBody.innerHTML = `
    <div class="research-plan-card">
      <div class="research-plan-head">
        <span class="research-plan-title">${icon("compass")} Research Plan</span>
        <span class="badge">${esc(scopeLabel)}</span>
      </div>
      <div class="research-plan-obj">${esc(plan.objective || plan.topic || "")}</div>
      <div class="research-steps-edit"></div>
      <div class="research-plan-actions">
        <div class="row-gap">
          <button type="button" class="btn btn-ghost btn-xs btn-research-add">+ Add step</button>
          <button type="button" class="btn btn-ghost btn-xs btn-research-regen">Regenerate</button>
          <button type="button" class="btn btn-ghost btn-xs btn-research-cancel">Cancel</button>
        </div>
        <button type="button" class="btn btn-primary btn-sm btn-research-start">Start research</button>
      </div>
    </div>
  `;

  const stepsBox = ansBody.querySelector(".research-steps-edit");
  const appendStepRow = (sq) => {
    const row = document.createElement("div");
    row.className = "research-step-item";
    const st = sq.source_type === "local" || sq.source_type === "data" ? sq.source_type : "web";
    const stLabel = st === "data" ? "Data" : st === "local" ? "Files" : "Web";
    row.innerHTML = `
      <input type="checkbox" class="research-step-check" ${sq.enabled !== false ? "checked" : ""}>
      <input type="text" class="research-step-input" value="${esc(sq.question || "")}" placeholder="Enter research sub-question...">
      <button type="button" class="research-source-tag" data-source-type="${esc(st)}" title="Click to switch Web / Files">${esc(stLabel)}</button>
      <button type="button" class="btn btn-ghost btn-xs research-step-del" title="Remove step">&times;</button>
    `;
    const tagBtn = row.querySelector(".research-source-tag");
    tagBtn.addEventListener("click", () => {
      if (!plan.uses_web) return;
      const cur = tagBtn.dataset.sourceType;
      const next = cur === "web" && (plan.uses_local_docs || ctx.outgoingAttachments.length) ? "local" : "web";
      tagBtn.dataset.sourceType = next;
      tagBtn.textContent = next === "local" ? "Files" : "Web";
    });
    row.querySelector(".research-step-del").addEventListener("click", () => row.remove());
    stepsBox.appendChild(row);
  };

  (plan.sub_questions || []).forEach(appendStepRow);

  ansBody.querySelector(".btn-research-add")?.addEventListener("click", () => {
    appendStepRow({
      id: `sq_custom_${Date.now()}`,
      question: "",
      source_type: plan.uses_web ? "web" : "local",
      enabled: true,
    });
    stepsBox.lastElementChild?.querySelector(".research-step-input")?.focus();
  });

  ansBody.querySelector(".btn-research-cancel")?.addEventListener("click", () => {
    ansBody.innerHTML = `<span class="badge badge-warn">Research plan cancelled</span>`;
    setStreamingUi(false);
  });

  ansBody.querySelector(".btn-research-regen")?.addEventListener("click", async () => {
    if (appState.streaming) return;
    await startResearchPlanFlow(ctx.rawDraftQuestion, ctx.rawPendingBackup, ctx.outgoingAttachments, {
      reuseUserEl: ctx.userEl,
      reuseBotEl: botEl,
    });
  });

  ansBody.querySelector(".btn-research-start")?.addEventListener("click", async () => {
    if (appState.streaming) return;
    const editedSteps = [];
    stepsBox.querySelectorAll(".research-step-item").forEach((row, idx) => {
      const enabled = Boolean(row.querySelector(".research-step-check")?.checked);
      const q = String(row.querySelector(".research-step-input")?.value || "").trim();
      const st = row.querySelector(".research-source-tag")?.dataset.sourceType || "web";
      if (q) {
        editedSteps.push({
          id: `sq_${idx + 1}`,
          question: q,
          source_type: st,
          enabled,
        });
      }
    });
    const enabledCount = editedSteps.filter((s) => s.enabled).length;
    if (!enabledCount) {
      showToast("Select or enter at least one research step.", "warn");
      return;
    }
    plan.sub_questions = editedSteps;
    await executeResearchPlan({ ...ctx, botEl, plan });
  });
}

async function executeResearchPlan(ctx) {
  const {
    displayQuestion,
    botEl,
    plan,
    scrollWrap,
    outgoingAttachments,
    scopedDocIds,
    webSearchOn,
    prefilledFindings = null,
    customInstruction = "",
  } = ctx;

  const ansBody = botEl.querySelector(".answer-body");
  const thinkBox = botEl.querySelector(".thinking-box");
  const thinkPre = botEl.querySelector(".thinking-pre");
  const metaEl = botEl.querySelector(".msg-meta");
  const copyAnsBtn = botEl.querySelector(".btn-copy-ans");
  const slot = botEl.querySelector(".abstention-slot");
  if (slot) slot.innerHTML = "";

  const clientRunId = `run_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 7)}`;
  const seq = ++_streamSeq;
  const controller = new AbortController();
  const initialTid = String(appState.threadId || "").trim();
  const run = {
    key: initialTid || `draft:${seq}`,
    threadId: initialTid,
    userQuestion: displayQuestion,
    controller,
    botEl,
    userEl: ctx.userEl || null,
    answerText: "",
    thinkingText: "",
    liveSteps: [],
    sources: [],
    statusText: "Running Deep Research...",
    stepperStage: "searching",
    researchRunId: clientRunId,
    flushRender: null,
    aborted: false,
  };
  _activeStreams.set(run.key, run);
  if (!initialTid) _activeDraftRunKey = run.key;
  syncStreamingUiForCurrentView();
  refreshThreadsList();

  ansBody.innerHTML = `
    <div class="research-activity-card">
      <div class="research-activity-head">
        <span class="research-activity-status">${icon("compass")} <span class="research-status-label">Starting research...</span></span>
        <button type="button" class="btn btn-danger btn-xs" id="btn-stop-research-inline">Stop</button>
      </div>
      <div class="research-activity-list"></div>
    </div>
    <div class="research-report-body"><div class="typing-indicator" aria-label="Researching"><span></span><span></span><span></span></div></div>
  `;
  const activityCard = ansBody.querySelector(".research-activity-card");
  const statusLabelEl = ansBody.querySelector(".research-status-label");
  const activityListEl = ansBody.querySelector(".research-activity-list");
  const reportEl = ansBody.querySelector(".research-report-body");

  ansBody.querySelector("#btn-stop-research-inline")?.addEventListener("click", () => {
    cancelRun(run);
    showToast("Stopped research", "info", 1600);
  });

  let thinkingText = "";
  let answerText = "";
  let finalMeta = null;
  let stoppedMeta = null;
  const liveSteps = run.liveSteps;
  const collectedFindings = Array.isArray(prefilledFindings) ? [...prefilledFindings] : [];
  let renderRaf = 0;

  const flushReportRender = () => {
    if (renderRaf) {
      if (typeof cancelAnimationFrame === "function") cancelAnimationFrame(renderRaf);
      else clearTimeout(renderRaf);
      renderRaf = 0;
    }
    reportEl.innerHTML = answerText ? renderMarkdown(answerText) : "";
    if (thinkingText) {
      thinkBox.classList.remove("hidden");
      thinkPre.textContent = `Thinking:\n${thinkingText}`;
    }
    if (isRunAttached(run)) maybeAutoScroll(scrollWrap);
  };
  run.flushRender = flushReportRender;
  const scheduleReportRender = () => {
    if (renderRaf || !isRunAttached(run)) return;
    const runFrame = () => {
      renderRaf = 0;
      if (run.aborted || !isRunAttached(run)) return;
      reportEl.innerHTML = renderMarkdown(answerText);
      maybeAutoScroll(scrollWrap);
    };
    renderRaf = typeof requestAnimationFrame === "function" ? requestAnimationFrame(runFrame) : setTimeout(runFrame, 16);
  };

  try {
    const resp = await fetch("/api/research/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: controller.signal,
      body: JSON.stringify({
        question: displayQuestion,
        plan,
        run_id: clientRunId,
        thread_id: appState.threadId || null,
        workspace: $("chat-ws-select").value || appState.workspace,
        history: appState.history.slice(-24),
        model: $("chat-model-select").value || null,
        depth: $("research-depth-select")?.value || plan.depth || "standard",
        think: Boolean($("chat-think-check")?.checked),
        web_search: webSearchOn,
        attachments: outgoingAttachments,
        doc_ids: scopedDocIds,
        findings: prefilledFindings,
        custom_instruction: String(customInstruction || ""),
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

      if (evName === "thread" && payload.thread_id) {
        bindRunThreadId(run, payload.thread_id);
      } else if (evName === "status") {
        const txt = payload.text || "Researching...";
        run.statusText = txt;
        if (payload.stage) run.stepperStage = payload.stage;
        if (isRunAttached(run)) {
          $("stream-status-text").textContent = txt;
          if (payload.stage) setStepper(payload.stage);
        }
        if (statusLabelEl) statusLabelEl.textContent = txt;
        if (payload.step && payload.step.id) {
          const idx = liveSteps.findIndex((s) => s.id === payload.step.id);
          if (idx >= 0) liveSteps[idx] = payload.step;
          else liveSteps.push(payload.step);
        }
      } else if (evName === "finding" && payload.finding) {
        collectedFindings.push(payload.finding);
        if (activityListEl) {
          const row = document.createElement("div");
          row.className = "research-activity-row";
          const f = payload.finding;
          const unitLabel = f.source_type === "reflection" ? "gap-check hits" : f.source_type === "web" ? "web hits" : "file hits";
          row.innerHTML = `<span>• ${esc(f.question || "")}</span><span class="muted">${esc(String(f.count || 0))} ${unitLabel}</span>`;
          activityListEl.appendChild(row);
          if (isRunAttached(run)) maybeAutoScroll(scrollWrap);
        }
      } else if (evName === "thinking") {
        run.stepperStage = "thinking";
        if (isRunAttached(run)) setStepper("thinking");
        thinkingText += payload.text || "";
        run.thinkingText = thinkingText;
        if (thinkingText) {
          thinkBox.classList.remove("hidden");
          thinkPre.textContent = `Thinking:\n${thinkingText}`;
        }
      } else if (evName === "token") {
        run.stepperStage = "generating";
        answerText += payload.text || "";
        run.answerText = answerText;
        if (isRunAttached(run)) {
          setStepper("generating");
          scheduleReportRender();
        }
      } else if (evName === "sources") {
        run.sources = payload.sources || [];
        if (isRunAttached(run)) {
          appState.lastSources = run.sources;
          renderSourceDrawer(appState.lastSources);
        }
      } else if (evName === "stopped") {
        stoppedMeta = payload;
        if (payload.answer) {
          answerText = payload.answer;
          run.answerText = answerText;
        }
        if (isRunAttached(run)) flushReportRender();
      } else if (evName === "done") {
        finalMeta = payload;
        if (payload.answer) {
          answerText = payload.answer;
          run.answerText = answerText;
        }
        if (isRunAttached(run)) flushReportRender();
      } else if (evName === "error") {
        throw new Error(payload.detail || "Research error");
      }
    };

    while (true) {
      const { value, done } = await reader.read();
      if (run.aborted) {
        const ae = new Error("Aborted");
        ae.name = "AbortError";
        throw ae;
      }
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const parts = buffer.split(/\r?\n\r?\n/);
      buffer = parts.pop() || "";
      parts.forEach((p) => {
        if (!run.aborted && p.trim()) handleFrame(p);
      });
    }
    if (run.aborted) {
      const ae = new Error("Aborted");
      ae.name = "AbortError";
      throw ae;
    }
    if (buffer.trim()) handleFrame(buffer);

    if (run.aborted) {
      const ae = new Error("Aborted");
      ae.name = "AbortError";
      throw ae;
    }
    const wasAttached = isRunAttached(run);
    _activeStreams.delete(run.key);
    if (_activeDraftRunKey === run.key) _activeDraftRunKey = "";
    if (finalMeta) {
      if (finalMeta.thread_id) run.threadId = finalMeta.thread_id;
      if (!wasAttached) {
        refreshThreadsList();
        showToast("Background research finished", "ok", 2200);
        return;
      }
      appState.threadId = finalMeta.thread_id || appState.threadId;
      botEl.dataset.msgId = finalMeta.msg_id || "";
      activityCard?.remove();
      const finalResearchAnswer = String(finalMeta.answer || answerText || "").trim();
      ansBody.innerHTML = renderMarkdown(
        finalResearchAnswer ||
          "*No report text was generated for this run. Try re-running the plan or switching models.*"
      );
      const finalSources = Array.isArray(finalMeta.sources) ? finalMeta.sources : appState.lastSources || [];
      if (finalMeta.sources) {
        appState.lastSources = finalSources;
        renderSourceDrawer(appState.lastSources);
      }
      _msgSourcesMap.set(botEl, finalSources);
      decorateVerifiedCitations(botEl, finalSources, finalMeta.citation_verification || null);
      renderBottomSourceChips(botEl, finalSources, finalMeta.web_sources || []);
      renderGeoGroundingBadges(botEl, finalMeta);
      renderProgressSteps(
        botEl,
        finalMeta.progress_steps && finalMeta.progress_steps.length ? finalMeta.progress_steps : liveSteps,
        {
          open: false,
          autoScoped: false,
          autoAttributed: Number(finalMeta.auto_attributed_count || 0),
          done: true,
        }
      );
      metaEl.innerHTML = `<span class="general-only">${esc(finalMeta.latency_s)}s</span><span class="dev-only">Mode=research · ${esc(finalMeta.latency_s)}s</span>`;
      copyAnsBtn.addEventListener("click", async () => {
        if (await copyText(finalMeta.answer || answerText, "Copied report to clipboard")) {
          flashCopyButton(copyAnsBtn);
        }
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
      const prevHist = appState.history.length ? appState.history[appState.history.length - 1] : null;
      if (!prevHist || prevHist.role !== "user") {
        appState.history.push({ role: "user", content: displayQuestion });
      }
      appState.history.push({ role: "assistant", content: finalMeta.answer || answerText });
      const researchCtx = {
        displayQuestion,
        rawDraftQuestion: ctx.rawDraftQuestion || displayQuestion,
        rawPendingBackup: ctx.rawPendingBackup || [],
        outgoingAttachments: outgoingAttachments || [],
        scopedDocIds,
        webSearchOn,
        scrollWrap,
        plan: finalMeta.plan || plan,
        findings: Array.isArray(finalMeta.findings) && finalMeta.findings.length ? finalMeta.findings : collectedFindings,
      };
      _lastResearchState = researchCtx;
      renderEvidenceLocker(_lastResearchState);
      renderResearchFollowups(botEl, Array.isArray(finalMeta.followups) ? finalMeta.followups : [], _lastResearchState);
      refreshThreadsList();
    } else if (stoppedMeta) {
      if (!wasAttached) {
        refreshThreadsList();
        return;
      }
      appState.threadId = stoppedMeta.thread_id || appState.threadId;
      botEl.querySelector("#btn-stop-research-inline")?.remove();
      if (statusLabelEl) statusLabelEl.textContent = "Research stopped";
      if (answerText.trim()) {
        reportEl.innerHTML = renderMarkdown(answerText);
        const stopBadge = document.createElement("div");
        stopBadge.className = "mt-sm";
        stopBadge.innerHTML = `<span class="badge badge-warn">Research stopped</span>`;
        reportEl.appendChild(stopBadge);
        copyAnsBtn.addEventListener("click", async () => {
          if (await copyText(answerText, "Copied partial report")) flashCopyButton(copyAnsBtn);
        });
        bindAssistantFooter(
          botEl,
          { msg_id: stoppedMeta.msg_id || "", content: answerText, bookmarked: false, feedback_rating: 0 },
          displayQuestion
        );
      } else if (Array.isArray(stoppedMeta.findings) && stoppedMeta.findings.length && slot) {
        slot.innerHTML = `
          <div class="abstention-box">
            <div class="small">Stopped after gathering <strong>${esc(stoppedMeta.findings.length)}</strong> research step(s).</div>
            <div class="abstention-actions">
              <button type="button" class="btn btn-primary btn-xs btn-summarize-findings">Summarize gathered findings</button>
            </div>
          </div>
        `;
        slot.querySelector(".btn-summarize-findings")?.addEventListener("click", () => {
          if (appState.streaming) return;
          void executeResearchPlan({ ...ctx, prefilledFindings: stoppedMeta.findings });
        });
      }
      renderBottomSourceChips(botEl, stoppedMeta.sources || [], stoppedMeta.web_sources || []);
    }
  } catch (err) {
    const wasAttached = Boolean(run.wasAttachedOnCancel) || isRunAttached(run);
    _activeStreams.delete(run.key);
    if (_activeDraftRunKey === run.key) _activeDraftRunKey = "";
    if (err?.name === "AbortError" || run.aborted) {
      if (renderRaf) {
        if (typeof cancelAnimationFrame === "function") cancelAnimationFrame(renderRaf);
        else clearTimeout(renderRaf);
        renderRaf = 0;
      }
      botEl.querySelector("#btn-stop-research-inline")?.remove();
      if (statusLabelEl) statusLabelEl.textContent = "Research stopped";
      if (!wasAttached) {
        refreshThreadsList();
        return;
      }
      if (answerText.trim()) {
        reportEl.innerHTML = renderMarkdown(answerText);
        const stopBadge = document.createElement("div");
        stopBadge.className = "mt-sm";
        stopBadge.innerHTML = `<span class="badge badge-warn">Research stopped</span>`;
        reportEl.appendChild(stopBadge);
        copyAnsBtn.addEventListener("click", async () => {
          if (await copyText(answerText, "Copied partial report")) flashCopyButton(copyAnsBtn);
        });
        bindAssistantFooter(
          botEl,
          { msg_id: "", content: answerText, bookmarked: false, feedback_rating: 0 },
          displayQuestion
        );
      } else if (collectedFindings.length && slot) {
        reportEl.innerHTML = "";
        slot.innerHTML = `
          <div class="abstention-box">
            <div class="small">Stopped after gathering <strong>${esc(collectedFindings.length)}</strong> research step(s).</div>
            <div class="abstention-actions">
              <button type="button" class="btn btn-primary btn-xs btn-summarize-findings">Summarize gathered findings</button>
            </div>
          </div>
        `;
        slot.querySelector(".btn-summarize-findings")?.addEventListener("click", () => {
          if (appState.streaming) return;
          void executeResearchPlan({ ...ctx, prefilledFindings: collectedFindings });
        });
      } else {
        reportEl.innerHTML = `<span class="badge badge-warn">Research stopped</span>`;
      }
      return;
    }
    if (!wasAttached) {
      refreshThreadsList();
      showToast(`Background research failed: ${err?.message || "Research failed"}`, "err", 4000);
      return;
    }
    ansBody.innerHTML = `<span class="badge badge-err">Error: ${esc(err?.message || "Research failed")}</span>`;
  } finally {
    _activeStreams.delete(run.key);
    if (_activeDraftRunKey === run.key) _activeDraftRunKey = "";
    run.researchRunId = "";
    syncStreamingUiForCurrentView();
    updateScopeUi();
  }
}

function _formatFreshnessHtml(publishedAt) {
  const iso = String(publishedAt || "").trim().slice(0, 10);
  if (!/^\d{4}-\d{2}-\d{2}$/.test(iso)) return "";
  const ts = Date.parse(`${iso}T00:00:00Z`);
  if (!Number.isFinite(ts)) return `<span class="ev-fresh">${esc(iso)}</span>`;
  const ageDays = Math.floor((Date.now() - ts) / 86400000);
  if (ageDays <= 30) {
    return `<span class="ev-fresh ev-fresh-recent" title="Published ${esc(iso)}">${esc(iso)} · Recent</span>`;
  }
  if (ageDays > 730) {
    return `<span class="ev-fresh ev-fresh-stale" title="Published ${esc(iso)} (over 2 years old)">${esc(iso)} · Older</span>`;
  }
  return `<span class="ev-fresh" title="Published ${esc(iso)}">${esc(iso)}</span>`;
}

function renderEvidenceLocker(researchState) {
  const panel = $("evidence-panel");
  const badge = $("evidence-count-badge");
  const findings = Array.isArray(researchState?.findings) ? researchState.findings : [];
  let totalHits = 0;
  findings.forEach((f) => {
    totalHits += (f.web_hits || []).length + (f.doc_hits || []).length;
  });
  if (badge) {
    badge.textContent = String(totalHits);
    badge.classList.toggle("hidden", totalHits === 0);
  }
  if (!panel) return;
  if (!findings.length || totalHits === 0) {
    panel.innerHTML = `<p class="muted small">Run Deep Research to inspect gathered web and document evidence, uncheck noisy sources, and re-synthesize.</p>`;
    return;
  }

  panel.innerHTML = `
    <div class="evidence-toolbar">
      <button type="button" class="btn btn-ghost btn-xs" id="btn-evidence-all">All</button>
      <button type="button" class="btn btn-primary btn-xs" id="btn-evidence-resynth">${icon("refresh")} Re-synthesize Report</button>
    </div>
    <div class="evidence-groups" id="evidence-groups"></div>
  `;
  const groupsEl = panel.querySelector("#evidence-groups");
  findings.forEach((f, fIdx) => {
    const wHits = Array.isArray(f.web_hits) ? f.web_hits : [];
    const dHits = Array.isArray(f.doc_hits) ? f.doc_hits : [];
    if (!wHits.length && !dHits.length) return;
    const card = document.createElement("div");
    card.className = "evidence-group";
    const srcKind = f.source_type === "reflection" ? "Gap Check" : f.source_type === "web" ? "Web" : "Files";
    card.innerHTML = `
      <div class="evidence-group-head">
        <span class="evidence-group-title">${esc(f.question || `Step ${fIdx + 1}`)}</span>
        <span class="badge">${esc(srcKind)}</span>
      </div>
      <div class="evidence-items"></div>
    `;
    const itemsBox = card.querySelector(".evidence-items");
    wHits.forEach((w, hIdx) => {
      const row = document.createElement("label");
      row.className = "evidence-item";
      const domain = String(w.domain || _webHostFromUrl(w.url) || "web");
      const freshHtml = _formatFreshnessHtml(w.published_at);
      const scoreVal = Number(w.rerank_score);
      const scoreHtml = Number.isFinite(scoreVal) && scoreVal > 0
        ? `<span class="ev-score" title="ONNX relevance score">${Math.round(scoreVal * 100)}%</span>`
        : "";
      const safeHref = /^https?:\/\//i.test(String(w.url || "").trim()) ? w.url : "#";
      row.innerHTML = `
        <input type="checkbox" class="evidence-hit-check" data-f-idx="${fIdx}" data-kind="web" data-h-idx="${hIdx}" checked>
        <span class="evidence-item-body">
          <span class="evidence-item-meta"><span>${esc(domain)}</span>${freshHtml}${scoreHtml}</span>
          <a class="evidence-item-link" href="${esc(safeHref)}" target="_blank" rel="noopener noreferrer">${esc(w.title || domain)}</a>
          ${w.snippet ? `<span class="evidence-item-snip">${esc(String(w.snippet).slice(0, 120))}</span>` : ""}
        </span>
      `;
      itemsBox.appendChild(row);
    });
    dHits.forEach((d, hIdx) => {
      const row = document.createElement("label");
      row.className = "evidence-item";
      const preview = String(d.text || d.preview || "").replace(/\s+/g, " ").slice(0, 120);
      row.innerHTML = `
        <input type="checkbox" class="evidence-hit-check" data-f-idx="${fIdx}" data-kind="doc" data-h-idx="${hIdx}" checked>
        <span class="evidence-item-body">
          <span class="evidence-item-meta">${esc(d.filename || "doc")} · p.${esc(d.page || 1)}</span>
          ${preview ? `<span class="evidence-item-snip">${esc(preview)}</span>` : ""}
        </span>
      `;
      itemsBox.appendChild(row);
    });
    groupsEl.appendChild(card);
  });

  panel.querySelector("#btn-evidence-all")?.addEventListener("click", () => {
    panel.querySelectorAll(".evidence-hit-check").forEach((c) => {
      c.checked = true;
    });
  });

  panel.querySelector("#btn-evidence-resynth")?.addEventListener("click", () => {
    if (appState.streaming || !_lastResearchState) return;
    const keepMap = new Map();
    panel.querySelectorAll(".evidence-hit-check").forEach((c) => {
      if (!c.checked) return;
      const key = `${c.dataset.fIdx}:${c.dataset.kind}:${c.dataset.hIdx}`;
      keepMap.set(key, true);
    });
    const prunedFindings = [];
    let keptHits = 0;
    (_lastResearchState.findings || []).forEach((f, fIdx) => {
      const keptWeb = (f.web_hits || []).filter((_, hIdx) => keepMap.has(`${fIdx}:web:${hIdx}`));
      const keptDoc = (f.doc_hits || []).filter((_, hIdx) => keepMap.has(`${fIdx}:doc:${hIdx}`));
      keptHits += keptWeb.length + keptDoc.length;
      if (keptWeb.length || keptDoc.length) {
        prunedFindings.push({
          ...f,
          web_hits: keptWeb,
          doc_hits: keptDoc,
          recompress: true,
        });
      }
    });
    if (!keptHits) {
      showToast("Select at least 1 evidence item to re-synthesize.", "warn");
      return;
    }
    const feed = $("chat-feed-inner");
    const scrollWrap = $("chat-messages");
    const promptLabel = `Re-synthesize report with ${keptHits} selected source${keptHits === 1 ? "" : "s"}`;
    const userEl = createUserMessageElement(promptLabel);
    feed.appendChild(userEl);
    const selectedModel = $("chat-model-select")?.value || appState.activeModel || "Nullis";
    const botEl = createAssistantElement(selectedModel);
    feed.appendChild(botEl);
    maybeAutoScroll(scrollWrap, true);
    void executeResearchPlan({
      ..._lastResearchState,
      displayQuestion: _lastResearchState.displayQuestion,
      userEl,
      botEl,
      prefilledFindings: prunedFindings,
      customInstruction: "Synthesize strictly from the selected evidence sources without inventing missing claims.",
    });
  });
}

function renderResearchFollowups(botEl, followups, researchCtx) {
  const slot = botEl?.querySelector(".abstention-slot");
  if (!slot) return;
  const rows = Array.isArray(followups) ? followups.filter((f) => f && f.label && f.prompt) : [];
  if (!rows.length && !(researchCtx?.findings || []).length) {
    slot.innerHTML = "";
    return;
  }
  slot.innerHTML = `
    <div class="research-followups">
      <button type="button" class="btn btn-ghost btn-xs btn-open-evidence">${icon("compass")} Inspect Evidence</button>
      ${rows.map((f, idx) => `<button type="button" class="research-followup-chip" data-fup-idx="${idx}">${esc(f.label)}</button>`).join("")}
    </div>
  `;
  slot.querySelector(".btn-open-evidence")?.addEventListener("click", () => {
    _lastResearchState = researchCtx;
    renderEvidenceLocker(researchCtx);
    $("source-drawer")?.classList.remove("hidden");
    setRightDrawerTab("evidence");
  });
  slot.querySelectorAll(".research-followup-chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      if (appState.streaming) return;
      const fup = rows[Number(btn.dataset.fupIdx)];
      if (!fup) return;
      const feed = $("chat-feed-inner");
      const scrollWrap = $("chat-messages");
      const userEl = createUserMessageElement(fup.label);
      feed.appendChild(userEl);
      const selectedModel = $("chat-model-select")?.value || appState.activeModel || "Nullis";
      const nextBotEl = createAssistantElement(selectedModel);
      feed.appendChild(nextBotEl);
      maybeAutoScroll(scrollWrap, true);
      void executeResearchPlan({
        ...researchCtx,
        displayQuestion: `${researchCtx.displayQuestion} — ${fup.label}`,
        userEl,
        botEl: nextBotEl,
        prefilledFindings: fup.reuse_evidence ? researchCtx.findings : null,
        customInstruction: fup.prompt,
      });
    });
  });
}

async function startResearchPlanFlow(rawDraftQuestion, rawPendingBackup, outgoingAttachments, opts = {}) {
  const displayQuestion = String(rawDraftQuestion || "").trim() || "Research the attached file(s).";
  _lastUserQuestion = displayQuestion;
  const scrollWrap = $("chat-messages");
  const feed = $("chat-feed-inner");
  const empty = feed.querySelector(".empty-state");
  if (empty) empty.remove();

  const attHtml = outgoingAttachments.length
    ? `<div class="msg-user-atts">${outgoingAttachments
        .map((a) =>
          a.kind === "image" && a.image_b64
            ? `<div class="chat-att-chip"><img class="chat-att-thumb" src="data:image/png;base64,${esc(a.image_b64)}" alt="${esc(a.filename)}"><span>${esc(a.filename)}</span></div>`
            : `<div class="chat-att-chip"><span>${esc(a.filename)}</span></div>`
        )
        .join("")}</div>`
    : "";
  const userEl = opts.reuseUserEl || createUserMessageElement(displayQuestion, attHtml);
  if (!opts.reuseUserEl) feed.appendChild(userEl);

  const selectedModel = $("chat-model-select").value || appState.activeModel || "Nullis";
  const botEl = opts.reuseBotEl || createAssistantElement(selectedModel);
  if (!opts.reuseBotEl) feed.appendChild(botEl);
  botEl.querySelector(".answer-body").innerHTML = `<div class="small muted" style="display:flex;align-items:center;gap:8px;"><div class="typing-indicator" aria-label="Planning"><span></span><span></span><span></span></div><span>Drafting research plan...</span></div>`;
  maybeAutoScroll(scrollWrap, true);

  const webSearchOn = Boolean($("chat-web-search-check")?.checked && !appState.webSearchLocked);
  const depth = $("research-depth-select")?.value || "standard";
  const scopedDocIds = activeScopedDocIds();

  const planController = new AbortController();
  _activePlanController = planController;
  setStreamingUi(true);
  setStepper("thinking");
  $("stream-status-text").textContent = "Drafting research plan...";

  try {
    const res = await fetch("/api/research/plan", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: planController.signal,
      body: JSON.stringify({
        question: displayQuestion,
        thread_id: appState.threadId || null,
        workspace: $("chat-ws-select").value || appState.workspace,
        history: appState.history.slice(-24),
        model: $("chat-model-select").value || null,
        depth,
        web_search: webSearchOn,
        attachments: outgoingAttachments,
        doc_ids: scopedDocIds,
      }),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(extractErrorDetail(data, `HTTP ${res.status}`));
    if (_activePlanController !== planController) return;
    setStreamingUi(false);
    setStepper(null);
    renderResearchPlanCard(botEl, data.plan, {
      displayQuestion,
      rawDraftQuestion,
      rawPendingBackup,
      outgoingAttachments,
      scopedDocIds,
      webSearchOn,
      scrollWrap,
      userEl,
    });
    maybeAutoScroll(scrollWrap);
  } catch (err) {
    if (_activePlanController !== planController) return;
    setStreamingUi(false);
    setStepper(null);
    if (err?.name === "AbortError") {
      botEl.querySelector(".answer-body").innerHTML = `<span class="badge badge-warn">Planning stopped</span>`;
      const inp = $("chat-input");
      if (inp && !inp.value.trim() && String(rawDraftQuestion || "").trim()) {
        inp.value = rawDraftQuestion;
        autoSizeInput(inp);
      }
      if (!_pendingAttachments.length && rawPendingBackup.length) {
        _pendingAttachments = rawPendingBackup;
        renderAttachmentsTray();
      }
      return;
    }
    botEl.querySelector(".answer-body").innerHTML = `<span class="badge badge-err">Plan error: ${esc(err?.message || "Failed")}</span>`;
  } finally {
    if (_activePlanController === planController) _activePlanController = null;
  }
}

async function sendChat(question) {
  const hasAtts = _pendingAttachments.length > 0;
  if ((!String(question || "").trim() && !hasAtts) || appState.streaming) return;
  const rawPendingBackup = [..._pendingAttachments];
  const rawDraftQuestion = String(question || "");
  const outgoingAttachments = _pendingAttachments.map(({ _rawFile, ...rest }) => rest);
  _pendingAttachments = [];
  renderAttachmentsTray();

  if ((appState.assistantMode || "general") === "research") {
    await startResearchPlanFlow(rawDraftQuestion, rawPendingBackup, outgoingAttachments);
    return;
  }

  const displayQuestion = rawDraftQuestion.trim() || "Analyze the attached file(s).";
  _lastUserQuestion = displayQuestion;
  clearGeneralFollowupBars();
  setStreamingUi(true);
  updateScopeUi();

  const scrollWrap = $("chat-messages");
  const feed = $("chat-feed-inner");
  const empty = feed.querySelector(".empty-state");
  if (empty) empty.remove();

  const attHtml = outgoingAttachments.length
    ? `<div class="msg-user-atts">${outgoingAttachments
        .map((a) =>
          a.kind === "image" && a.image_b64
            ? `<div class="chat-att-chip"><img class="chat-att-thumb" src="data:image/png;base64,${esc(a.image_b64)}" alt="${esc(a.filename)}"><span>${esc(a.filename)}</span></div>`
            : `<div class="chat-att-chip"><span>${esc(a.filename)}</span></div>`
        )
        .join("")}</div>`
    : "";
  const userEl = createUserMessageElement(displayQuestion, attHtml);
  feed.appendChild(userEl);

  const selectedModel = $("chat-model-select").value || appState.activeModel || "Nullis";
  const botEl = createAssistantElement(selectedModel);
  botEl.querySelector(".answer-body").innerHTML = `<div class="typing-indicator" aria-label="Generating"><span></span><span></span><span></span></div>`;
  feed.appendChild(botEl);
  maybeAutoScroll(scrollWrap, true);

  const thinkBox = botEl.querySelector(".thinking-box");
  const thinkPre = botEl.querySelector(".thinking-pre");
  const ansBody = botEl.querySelector(".answer-body");
  const metaEl = botEl.querySelector(".msg-meta");
  const copyAnsBtn = botEl.querySelector(".btn-copy-ans");

  const aMode = appState.assistantMode || "general";
  const webSearchOn = Boolean($("chat-web-search-check")?.checked && !appState.webSearchLocked);
  const isPureGreeting = /^\s*(?:hi|hello|hey|yo|sup|hi there|hey there|thanks|thank you|ok|okay|how are you)\s*[!?.]*\s*$/i.test(displayQuestion);
  const initialStatusText =
    aMode === "general"
      ? (hasAtts ? "Reading attached file(s)..." : webSearchOn && !isPureGreeting ? "Searching the web..." : "Thinking...")
      : aMode === "analyst"
        ? "Analyzing data..."
        : "Searching workspace...";

  const seq = ++_streamSeq;
  const controller = new AbortController();
  const initialTid = String(appState.threadId || "").trim();
  const run = {
    key: initialTid || `draft:${seq}`,
    threadId: initialTid,
    userQuestion: displayQuestion,
    controller,
    botEl,
    userEl,
    answerText: "",
    thinkingText: "",
    liveSteps: [],
    sources: [],
    statusText: initialStatusText,
    stepperStage: "searching",
    researchRunId: "",
    flushRender: null,
    aborted: false,
  };
  _activeStreams.set(run.key, run);
  if (!initialTid) _activeDraftRunKey = run.key;
  syncStreamingUiForCurrentView();
  refreshThreadsList();

  let thinkingText = "";
  let toolTrace = [];
  let liveSteps = run.liveSteps;
  let answerText = "";
  let finalMeta = null;

  try {
    const ragModeVal = appState.uiMode === "developer" ? ($("chat-mode-select").value || "auto") : null;
    const scopedDocIds = activeScopedDocIds();
    const resp = await fetch("/api/chat/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: controller.signal,
      body: JSON.stringify({
        question: displayQuestion,
        thread_id: appState.threadId || null,
        workspace: appState.uiMode === "developer" ? ($("chat-ws-select").value || appState.workspace) : appState.workspace,
        history: appState.history.slice(-24),
        model: $("chat-model-select").value || null,
        rag_mode: ragModeVal,
        assistant_mode: aMode,
        think: appState.uiMode === "developer" ? $("chat-think-check").checked : Boolean(appState.think),
        web_search: webSearchOn,
        attachments: outgoingAttachments,
        doc_ids: aMode === "general" ? null : scopedDocIds,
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

    let renderRaf = 0;
    const flushAnswerRender = () => {
      if (renderRaf) {
        if (typeof cancelAnimationFrame === "function") cancelAnimationFrame(renderRaf);
        else clearTimeout(renderRaf);
        renderRaf = 0;
      }
      updateTraceView();
      if (liveSteps.length) {
        renderProgressSteps(botEl, liveSteps, { open: true });
      }
      ansBody.innerHTML = answerText ? renderMarkdown(answerText) : `<div class="typing-indicator" aria-label="Generating"><span></span><span></span><span></span></div>`;
      if (isRunAttached(run)) maybeAutoScroll(scrollWrap);
    };
    run.flushRender = flushAnswerRender;
    const scheduleAnswerRender = () => {
      if (renderRaf || !isRunAttached(run)) return;
      const runFrame = () => {
        renderRaf = 0;
        if (run.aborted || !isRunAttached(run)) return;
        ansBody.innerHTML = renderMarkdown(answerText);
        maybeAutoScroll(scrollWrap);
      };
      renderRaf = typeof requestAnimationFrame === "function" ? requestAnimationFrame(runFrame) : setTimeout(runFrame, 16);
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

      if (evName === "thread" && payload.thread_id) {
        bindRunThreadId(run, payload.thread_id);
      } else if (evName === "status") {
        const txt = payload.text || "Working...";
        run.statusText = txt;
        if (payload.stage) run.stepperStage = payload.stage;
        if (isRunAttached(run)) {
          $("stream-status-text").textContent = txt;
          if (payload.stage) setStepper(payload.stage);
        }
        if (payload.step && payload.step.id) {
          const idx = liveSteps.findIndex((s) => s.id === payload.step.id);
          if (idx >= 0) liveSteps[idx] = payload.step;
          else liveSteps.push(payload.step);
          renderProgressSteps(botEl, liveSteps, { open: true });
        }
      } else if (evName === "tool_call") {
        run.statusText = `Calling ${payload.name}...`;
        if (isRunAttached(run)) $("stream-status-text").textContent = run.statusText;
        toolTrace.push(`• step ${payload.step}: ${payload.name}(${JSON.stringify(payload.arguments || {})})`);
        updateTraceView();
      } else if (evName === "tool_result") {
        toolTrace.push(`  ↳ ${payload.name} top_rerank=${payload.top_rerank_score}`);
        updateTraceView();
      } else if (evName === "thinking") {
        run.stepperStage = "thinking";
        if (isRunAttached(run)) setStepper("thinking");
        thinkingText += payload.text || "";
        run.thinkingText = thinkingText;
        updateTraceView();
      } else if (evName === "token") {
        run.stepperStage = "generating";
        answerText += payload.text || "";
        run.answerText = answerText;
        if (isRunAttached(run)) {
          setStepper("generating");
          scheduleAnswerRender();
        }
      } else if (evName === "answer_reset") {
        if (payload.preamble) {
          toolTrace.push(`Draft before tool call:\n${payload.preamble}`);
          updateTraceView();
        }
        answerText = "";
        run.answerText = "";
        if (isRunAttached(run)) flushAnswerRender();
      } else if (evName === "sources") {
        run.sources = payload.sources || [];
        if (isRunAttached(run)) {
          appState.lastSources = run.sources;
          renderSourceDrawer(appState.lastSources);
        }
      } else if (evName === "done") {
        finalMeta = payload;
        if (payload.answer) {
          answerText = payload.answer;
          run.answerText = answerText;
        }
        if (isRunAttached(run)) flushAnswerRender();
      } else if (evName === "error") {
        throw new Error(payload.detail || "Stream error");
      }
    };

    while (true) {
      const { value, done } = await reader.read();
      if (run.aborted) {
        const ae = new Error("Aborted");
        ae.name = "AbortError";
        throw ae;
      }
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const parts = buffer.split(/\r?\n\r?\n/);
      buffer = parts.pop() || "";
      parts.forEach((p) => {
        if (!run.aborted && p.trim()) handleFrame(p);
      });
    }
    if (run.aborted) {
      const ae = new Error("Aborted");
      ae.name = "AbortError";
      throw ae;
    }
    if (buffer.trim()) handleFrame(buffer);

    if (run.aborted) {
      const ae = new Error("Aborted");
      ae.name = "AbortError";
      throw ae;
    }
    const wasAttached = isRunAttached(run);
    _activeStreams.delete(run.key);
    if (_activeDraftRunKey === run.key) _activeDraftRunKey = "";
    if (finalMeta) {
      if (finalMeta.thread_id) run.threadId = finalMeta.thread_id;
      if (!wasAttached) {
        refreshThreadsList();
        showToast("Background chat finished", "ok", 2200);
        return;
      }
      appState.threadId = finalMeta.thread_id || appState.threadId;
      botEl.dataset.msgId = finalMeta.msg_id || "";
      const renderedSource = String(finalMeta.answer || answerText || "");
      ansBody.innerHTML = renderedSource.trim()
        ? renderMarkdown(renderedSource)
        : `<p class="muted small">No response text was generated by the model. Try re-running or disabling Thinking for this prompt.</p>`;
      const finalSources = Array.isArray(finalMeta.sources) ? finalMeta.sources : appState.lastSources || [];
      if (finalMeta.sources) {
        appState.lastSources = finalSources;
        renderSourceDrawer(appState.lastSources);
      }
      _msgSourcesMap.set(botEl, finalSources);
      decorateVerifiedCitations(botEl, finalSources, finalMeta.citation_verification || null);
      renderBottomSourceChips(botEl, finalSources, finalMeta.web_sources || []);
      renderGeoGroundingBadges(botEl, finalMeta);
      renderProgressSteps(
        botEl,
        (finalMeta.progress_steps && finalMeta.progress_steps.length ? finalMeta.progress_steps : liveSteps),
        {
          open: false,
          autoScoped: Boolean(finalMeta.auto_scoped),
          autoAttributed: Number(finalMeta.auto_attributed_count || 0),
          done: true,
        }
      );
      maybeRenderAbstention(botEl, finalMeta, finalMeta.answer || answerText, displayQuestion);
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
        if (await copyText(finalMeta.answer || answerText, "Copied answer to clipboard")) {
          flashCopyButton(copyAnsBtn);
        }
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
      const prevHist = appState.history.length ? appState.history[appState.history.length - 1] : null;
      if (!prevHist || prevHist.role !== "user") {
        appState.history.push({ role: "user", content: displayQuestion });
      }
      appState.history.push({ role: "assistant", content: finalMeta.answer || answerText });
      const resolvedMode = String(finalMeta.mode || appState.assistantMode || "");
      if (resolvedMode === "general" || resolvedMode === "general_ephemeral") {
        renderGeneralFollowupBar(botEl, finalMeta.answer || answerText);
      }
      refreshThreadsList();
    } else {
      if (!wasAttached) {
        refreshThreadsList();
        return;
      }
      const warnDiv = document.createElement("div");
      warnDiv.className = "mt-sm";
      warnDiv.innerHTML = `<span class="badge badge-warn">Stream ended unexpectedly before completion.</span>`;
      ansBody.appendChild(warnDiv);
      copyAnsBtn.addEventListener("click", async () => {
        if (await copyText(answerText, "Copied answer to clipboard")) {
          flashCopyButton(copyAnsBtn);
        }
      });
      bindAssistantFooter(
        botEl,
        { msg_id: "", content: answerText, bookmarked: false, feedback_rating: 0 },
        displayQuestion
      );
    }
  } catch (err) {
    const wasAttached = Boolean(run.wasAttachedOnCancel) || isRunAttached(run);
    _activeStreams.delete(run.key);
    if (_activeDraftRunKey === run.key) _activeDraftRunKey = "";
    if (err?.name === "AbortError" || run.aborted) {
      if (renderRaf) {
        if (typeof cancelAnimationFrame === "function") cancelAnimationFrame(renderRaf);
        else clearTimeout(renderRaf);
        renderRaf = 0;
      }
      if (!wasAttached) {
        refreshThreadsList();
        return;
      }
      if (answerText.trim()) {
        ansBody.innerHTML = renderMarkdown(answerText);
        const stopBadge = document.createElement("div");
        stopBadge.className = "mt-sm";
        stopBadge.innerHTML = `<span class="badge badge-warn">Generation stopped</span>`;
        ansBody.appendChild(stopBadge);
        copyAnsBtn.addEventListener("click", async () => {
          if (await copyText(answerText, "Copied answer to clipboard")) {
            flashCopyButton(copyAnsBtn);
          }
        });
        bindAssistantFooter(
          botEl,
          { msg_id: "", content: answerText, bookmarked: false, feedback_rating: 0 },
          displayQuestion
        );
      } else {
        ansBody.innerHTML = `<span class="badge badge-warn">Generation stopped</span>`;
      }
      return;
    }
    if (!wasAttached) {
      refreshThreadsList();
      showToast(`Background chat error: ${err?.message || "Unknown error"}`, "err", 4000);
      emit("provider:check");
      return;
    }
    if (!answerText.trim()) {
      const inp = $("chat-input");
      if (inp && !inp.value.trim() && rawDraftQuestion.trim()) {
        inp.value = rawDraftQuestion;
        autoSizeInput(inp);
      }
      if (!_pendingAttachments.length && rawPendingBackup.length) {
        _pendingAttachments = rawPendingBackup;
        renderAttachmentsTray();
      }
    }
    const rawMsg = String(err?.message || "Unknown error");
    const looksEmbedMismatch = /embedding (?:model|dimension)|re-index/i.test(rawMsg);
    const looksOffline = !looksEmbedMismatch && /connect|refused|offline|unreachable|ollama|502|503|failed to fetch|timed? ?out/i.test(
      rawMsg
    );
    const reconnectLbl = appState.provider === "huggingface" ? "Reconnect HF Engine" : "Reconnect Ollama";
    const hfBtnLbl = appState.provider === "huggingface" ? "Open Models (HF)" : "Use Built-in HF Models";
    const targetWs = appState.uiMode === "developer" ? ($("chat-ws-select")?.value || appState.workspace || "default") : (appState.workspace || "default");
    const actionBtnsHtml = looksEmbedMismatch
      ? `<button type="button" class="btn btn-primary btn-xs btn-inline-reindex" style="margin-left:8px;"><span class="general-only">Re-index Files &amp; Retry</span><span class="dev-only">Re-index Workspace &amp; Retry</span></button><button type="button" class="btn btn-ghost btn-xs btn-inline-settings dev-only" style="margin-left:6px;">Open Settings</button>`
      : looksOffline
        ? `<button type="button" class="btn btn-primary btn-xs btn-inline-reconnect" style="margin-left:8px;">${esc(reconnectLbl)}</button><button type="button" class="btn btn-ghost btn-xs btn-inline-hf" style="margin-left:6px;">${esc(hfBtnLbl)}</button>`
        : "";
    ansBody.innerHTML = `<span class="badge badge-err">Error: ${esc(rawMsg)}</span>${actionBtnsHtml}`;
    ansBody.querySelector(".btn-inline-reindex")?.addEventListener("click", async (ev) => {
      const btn = ev.currentTarget;
      btn.disabled = true;
      btn.textContent = "Re-indexing...";
      try {
        const res = await apiJson(`/api/workspaces/${encodeURIComponent(targetWs)}/reindex`, {
          method: "POST",
        });
        showToast(
          `Re-indexed ${res.documents || 0} file(s) with ${res.embed_model || "current embedder"}`,
          "ok"
        );
        emit("app:refresh");
        if (userEl.isConnected) userEl.remove();
        if (botEl.isConnected) botEl.remove();
        if (rawPendingBackup.length && !_pendingAttachments.length) {
          _pendingAttachments = rawPendingBackup;
        }
        if ($("chat-input") && $("chat-input").value === rawDraftQuestion) {
          $("chat-input").value = "";
          autoSizeInput($("chat-input"));
        }
        void sendChat(displayQuestion);
      } catch (reErr) {
        btn.disabled = false;
        btn.textContent = "Re-index Workspace & Retry";
        showToast(reErr.message || "Re-index failed", "err", 5000);
      }
    });
    ansBody.querySelector(".btn-inline-settings")?.addEventListener("click", () => {
      navigate("settings");
    });
    ansBody.querySelector(".btn-inline-reconnect")?.addEventListener("click", () => {
      emit("provider:reconnect");
    });
    ansBody.querySelector(".btn-inline-hf")?.addEventListener("click", () => {
      navigate("models");
    });
    emit("provider:check");
  } finally {
    _activeStreams.delete(run.key);
    if (_activeDraftRunKey === run.key) _activeDraftRunKey = "";
    syncStreamingUiForCurrentView();
    updateScopeUi();
    if (isRunAttached(run)) {
      scrollWrap.scrollTop = scrollWrap.scrollHeight;
    }
  }
}

export function registerChatView() {
  registerView({
    id: "chat",
    label: "Chat",
    icon: "C",
    iconHtml: icon("chat"),
    order: 10,
    onActivate: () => {
      refreshOnboarding();
      refreshWorkspaceScopeDocs();
      refreshThreadsList();
      refreshMemoryList();
    },
    render: (panel) => {
      panel.innerHTML = `
        <header class="topbar">
          <div class="topbar-group">
            <button type="button" class="btn btn-ghost btn-sm" id="btn-toggle-threads" title="Saved Chats">${icon("sidebar")} <span class="general-only">Chats</span><span class="dev-only">Saved Chats</span></button>
            <label class="inline-select dev-only">Workspace <select id="chat-ws-select"></select></label>
            <label class="inline-select">Model <select id="chat-model-select"></select></label>
          </div>
          <div class="topbar-group">
            <div class="dropdown dev-only">
              <button type="button" class="btn btn-ghost btn-sm" id="btn-export-menu">${icon("download")} Export ${icon("chevronDown")}</button>
              <div class="dropdown-menu hidden" id="chat-export-menu">
                <button type="button" class="dropdown-item" data-export-fmt="md">Markdown (.md)</button>
                <button type="button" class="dropdown-item" data-export-fmt="docx">Word Document (.docx)</button>
                <button type="button" class="dropdown-item" data-export-fmt="pdf">PDF Report (.pdf)</button>
              </div>
            </div>
            <button type="button" class="btn btn-ghost btn-sm dev-only" id="btn-toggle-memory" title="Saved Preferences">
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
            <div class="left-rail-tabs" role="tablist" aria-label="Left studio panel">
              <button type="button" class="left-rail-tab active" data-left-tab="chats">Chats</button>
              <button type="button" class="left-rail-tab" data-left-tab="files">Files <span class="badge" id="scope-doc-count">0</span></button>
            </div>
            <div class="left-rail-panel" id="left-panel-chats">
              <div class="row-between">
                <button type="button" class="btn btn-primary btn-sm" id="btn-new-thread" style="flex:1;">${icon("plus")} New Chat</button>
                <button type="button" class="btn btn-ghost btn-sm" id="btn-view-bookmarks" title="Show bookmarked answers">${icon("bookmark")}</button>
              </div>
              <input type="text" id="thread-search" placeholder="Search saved chats...">
              <div class="thread-list" id="thread-list"></div>
            </div>
            <div class="left-rail-panel hidden" id="left-panel-files">
              <div class="row-between">
                <button type="button" class="btn btn-primary btn-xs" id="btn-scope-upload">${icon("plus")} Add Files</button>
                <div class="row-gap">
                  <button type="button" class="btn btn-ghost btn-xs" id="btn-scope-all" title="Select all files">All</button>
                  <button type="button" class="btn btn-ghost btn-xs" id="btn-scope-none" title="Unselect all files">None</button>
                </div>
              </div>
              <input type="file" id="scope-quick-upload" multiple accept=".pdf,.md,.txt,.docx,.pptx,.xlsx,.xlsm,.csv,.tsv,.geojson,.json,.xml,.cdl,.r" hidden>
              <div class="scope-doc-list" id="scope-doc-list"></div>
              <div class="scope-footer">
                <button type="button" class="btn btn-ghost btn-xs" id="btn-rerun-scoped" disabled>${icon("refresh")} Re-run with selected files</button>
              </div>
            </div>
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
                ${emptyWelcomeHtml(appState.assistantMode || "general")}
              </div>
            </div>
            <button type="button" class="btn-scroll-bottom hidden" id="btn-scroll-bottom" title="Jump to bottom">↓ Latest</button>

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
                <textarea id="chat-input" rows="2" placeholder="Ask anything or drop a file"></textarea>
                <div class="composer-toolbar">
                  <div class="composer-controls">
                    <div class="mode-picker" id="mode-picker-wrap">
                      <button type="button" class="mode-picker-btn" id="btn-mode-picker" aria-haspopup="menu" aria-expanded="false" title="Switch assistant mode">
                        <span class="mode-picker-icon" id="mode-picker-icon">${icon("sparkles")}</span>
                        <span id="mode-picker-label">General Chat</span>
                        ${icon("chevronDown")}
                      </button>
                      <div class="mode-picker-menu hidden" id="assistant-mode-switch" role="menu" aria-label="Assistant Mode">
                        <button type="button" class="mode-option active" data-assistant-mode="general" role="menuitem">
                          <span class="mode-option-main">
                            <span class="mode-option-icon">${icon("sparkles")}</span>
                            <span><div class="mode-option-title">General Chat</div><div class="mode-option-desc">Writing, coding, reasoning, attached files &amp; live web Q&amp;A</div></span>
                          </span>
                          <span class="mode-option-check">✓</span>
                        </button>
                        <button type="button" class="mode-option" data-assistant-mode="rag" role="menuitem">
                          <span class="mode-option-main">
                            <span class="mode-option-icon">${icon("kb")}</span>
                            <span><div class="mode-option-title">Ask My Files</div><div class="mode-option-desc">Strict cited answers from selected workspace docs</div></span>
                          </span>
                          <span class="mode-option-check">✓</span>
                        </button>
                        <button type="button" class="mode-option" data-assistant-mode="analyst" role="menuitem">
                          <span class="mode-option-main">
                            <span class="mode-option-icon">${icon("eval")}</span>
                            <span><div class="mode-option-title">Spreadsheets &amp; Charts</div><div class="mode-option-desc">Exact SQL queries and visual charts on CSV/XLSX</div></span>
                          </span>
                          <span class="mode-option-check">✓</span>
                        </button>
                        <button type="button" class="mode-option" data-assistant-mode="research" role="menuitem">
                          <span class="mode-option-main">
                            <span class="mode-option-icon">${icon("compass")}</span>
                            <span><div class="mode-option-title">Deep Research</div><div class="mode-option-desc">Editable plan, multi-source web + file report</div></span>
                          </span>
                          <span class="mode-option-check">✓</span>
                        </button>
                      </div>
                    </div>
                    <button type="button" class="composer-pill" id="btn-chat-attach" title="Attach files or images to chat">
                      ${icon("paperclip")} <span>Attach</span>
                    </button>
                    <input type="file" id="chat-quick-upload" multiple accept=".pdf,.md,.txt,.docx,.pptx,.xlsx,.xlsm,.csv,.tsv,.geojson,.json,.yaml,.yml,.xml,.cdl,.log,.py,.r,.rmd,.qml,.prj,.wkt,.js,.ts,.html,.css,.sql,.png,.jpg,.jpeg,.webp,.gif,.bmp" hidden>
                    <label class="composer-pill composer-toggle-pill is-active dev-only" id="composer-think-pill" title="Enable extended reasoning">
                      <input type="checkbox" id="chat-think-check" checked>
                      <span>Thinking</span>
                    </label>
                    <label class="composer-pill composer-toggle-pill composer-web-pill" id="composer-web-pill" title="Search the live web for current facts and citations">
                      <input type="checkbox" id="chat-web-search-check">
                      ${icon("globe")} <span>Web</span>
                    </label>
                    <span class="composer-pill ${(appState.assistantMode || "general") === "research" ? "" : "hidden"}" id="composer-depth-pill" title="Research depth">
                      <select id="research-depth-select" aria-label="Research depth">
                        <option value="standard">Standard</option>
                        <option value="deep">Deep</option>
                      </select>
                    </span>
                    <span class="composer-pill dev-only">Engine:
                      <select id="chat-mode-select" aria-label="RAG Mode">
                        <option value="auto">auto</option>
                        <option value="agent">agent</option>
                        <option value="direct">direct</option>
                      </select>
                    </span>
                    <span class="badge scope-pill hidden" id="composer-scope-pill" title="Answer is filtered to checked files in the left rail"></span>
                  </div>
                  <div class="composer-submit-group">
                    <button type="submit" class="btn btn-primary composer-btn-send" id="btn-send">${icon("send")} Send</button>
                    <button type="button" class="btn btn-danger composer-btn-stop hidden" id="btn-stop">Stop</button>
                  </div>
                </div>
              </form>
            </div>
          </div>

          <aside class="source-drawer hidden" id="source-drawer">
            <div class="drawer-header">
              <div class="drawer-tabs" role="tablist" aria-label="Proof, Evidence, and Studio tabs" style="flex:1;">
                <button type="button" class="drawer-tab active" data-drawer-tab="proof">Proof</button>
                <button type="button" class="drawer-tab" data-drawer-tab="evidence">Evidence <span class="badge hidden" id="evidence-count-badge">0</span></button>
                <button type="button" class="drawer-tab" data-drawer-tab="studio">Studio</button>
              </div>
              <button class="btn btn-ghost btn-xs" id="btn-close-drawer">${icon("close")}</button>
            </div>
            <div class="drawer-list" id="source-list">
              <p class="muted small">Click any citation pill like <code>[file.pdf, p.1]</code> to inspect the retrieved passage.</p>
            </div>
            <div class="evidence-panel hidden" id="evidence-panel">
              <p class="muted small">Run Deep Research to inspect gathered web and document evidence, uncheck noisy sources, and re-synthesize.</p>
            </div>
            <div class="studio-panel hidden" id="studio-panel">
              <div class="studio-action-card">
                <div class="studio-action-title">Extract Structured Table</div>
                <div class="studio-action-desc">Turn invoices, leases, or specs in this project into a verified Excel/JSON table.</div>
                <button type="button" class="btn btn-primary btn-xs" id="btn-studio-extract">${icon("extract")} Open Data Extractor</button>
              </div>
              <div class="studio-action-card">
                <div class="studio-action-title">Export Cited Proof Pack</div>
                <div class="studio-action-desc">Save this conversation with full source citations and timestamps.</div>
                <div class="row-gap wrap">
                  <button type="button" class="btn btn-ghost btn-xs" data-studio-export="md">Markdown (.md)</button>
                  <button type="button" class="btn btn-ghost btn-xs" data-studio-export="docx">Word (.docx)</button>
                  <button type="button" class="btn btn-ghost btn-xs" data-studio-export="pdf">PDF (.pdf)</button>
                </div>
              </div>
              <div class="studio-action-card">
                <div class="studio-action-title">Cited Summary</div>
                <div class="studio-action-desc">Copy the latest verified answer and source references to clipboard.</div>
                <button type="button" class="btn btn-ghost btn-xs" id="btn-studio-copy-summary">${icon("copy")} Copy Last Answer + Sources</button>
              </div>
            </div>
          </aside>

          <div class="cite-popover hidden" id="citation-popover" role="tooltip">
            <div class="cite-popover-head">
              <span id="cite-pop-title" class="truncate">Source</span>
              <span class="badge badge-ok" id="cite-pop-status">Verified</span>
            </div>
            <div class="cite-popover-quote" id="cite-pop-quote"></div>
            <div class="cite-popover-actions">
              <button type="button" class="btn btn-primary btn-xs" id="btn-cite-pop-open">Open in Proof</button>
              <button type="button" class="btn btn-ghost btn-xs" id="btn-cite-pop-wrong">Wrong Source</button>
            </div>
          </div>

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

      const getChatModeMeta = () => (appState.enableNullisGeo
        ? {
            general: {
              label: "Geo Assistant",
              ico: "sparkles",
              desc: "Five-Pillar Geo, QA/QC, scripts & web",
            },
            rag: {
              label: "Ask My Files",
              ico: "kb",
              desc: "Cited answers from papers & Geo files",
            },
            analyst: {
              label: "Sensor & Data Lab",
              ico: "eval",
              desc: "SQL & charts (-9999 auto-ignored)",
            },
            research: {
              label: "Deep Research",
              ico: "compass",
              desc: "Plan + cited synthesis across sources",
            },
          }
        : {
            general: {
              label: "General Chat",
              ico: "sparkles",
              desc: "Chat, writing, code, files & web",
            },
            rag: {
              label: "Ask My Files",
              ico: "kb",
              desc: "Cited answers from workspace docs",
            },
            analyst: {
              label: "Spreadsheets",
              ico: "eval",
              desc: "SQL queries & charts on CSV/XLSX",
            },
            research: {
              label: "Deep Research",
              ico: "compass",
              desc: "Editable plan + cited web/file brief",
            },
          });

      const _modeMeta = getChatModeMeta();

      let _savedMode = "";
      try {
        const stored = localStorage.getItem("nullis.assistantMode");
        if (stored && _modeMeta[stored]) _savedMode = stored;
      } catch {
        /* ignore storage errors */
      }

      const closeModeMenu = () => {
        $("assistant-mode-switch")?.classList.add("hidden");
        $("btn-mode-picker")?.setAttribute("aria-expanded", "false");
      };

      const syncGeoChatChrome = () => {
        const metaMap = getChatModeMeta();
        const curMode = metaMap[appState.assistantMode] ? appState.assistantMode : "general";
        const isGeo = Boolean(appState.enableNullisGeo);
        const lblEl = $("mode-picker-label");
        const icoEl = $("mode-picker-icon");
        if (lblEl) lblEl.textContent = metaMap[curMode].label;
        if (icoEl) icoEl.innerHTML = icon(metaMap[curMode].ico);

        $("assistant-mode-switch")
          ?.querySelectorAll(".mode-option")
          .forEach((btn) => {
            const mKey = btn.dataset.assistantMode;
            const info = metaMap[mKey];
            if (!info) return;
            const tEl = btn.querySelector(".mode-option-title");
            const dEl = btn.querySelector(".mode-option-desc");
            if (tEl) tEl.textContent = mKey === "analyst" && !isGeo ? "Spreadsheets & Charts" : info.label;
            if (dEl) dEl.textContent = info.desc;
            btn.classList.toggle("active", mKey === curMode);
          });

        const inputEl = $("chat-input");
        if (inputEl) {
          inputEl.placeholder =
            curMode === "research"
              ? "What would you like to research? (Enter to plan)"
              : curMode === "general"
                ? (isGeo
                    ? "Ask Geo/science, paste gdalinfo or ncdump -h... (Enter to send)"
                    : "Ask anything, drop files, or paste... (Enter to send)")
                : curMode === "analyst"
                  ? (isGeo
                      ? "Query CSV/TSV/XLSX (-9999 ignored) or plot chart... (Enter to send)"
                      : "Query CSV/XLSX tables or plot chart... (Enter to send)")
                  : "Ask across your files... (Enter to send)";
        }

        const feed = $("chat-feed-inner");
        if (feed && feed.querySelector(".empty-state")) {
          feed.innerHTML = emptyWelcomeHtml(curMode);
        }
      };

      const applyAssistantMode = (mode) => {
        const metaMap = getChatModeMeta();
        const cleanMode = metaMap[mode] ? mode : "general";
        appState.assistantMode = cleanMode;
        try {
          localStorage.setItem("nullis.assistantMode", cleanMode);
        } catch {
          /* ignore storage errors */
        }
        $("composer-depth-pill")?.classList.toggle("hidden", cleanMode !== "research");
        closeModeMenu();
        updateScopeUi();
        syncGeoChatChrome();
      };

      applyAssistantMode(_savedMode || (appState.assistantMode && _modeMeta[appState.assistantMode] ? appState.assistantMode : "general"));

      $("btn-mode-picker")?.addEventListener("click", (e) => {
        e.stopPropagation();
        const menu = $("assistant-mode-switch");
        const btn = $("btn-mode-picker");
        if (!menu || !btn) return;
        const opening = menu.classList.contains("hidden");
        menu.classList.toggle("hidden", !opening);
        btn.setAttribute("aria-expanded", String(opening));
      });

      document.addEventListener("click", (e) => {
        const wrap = $("mode-picker-wrap");
        if (wrap && !wrap.contains(e.target)) closeModeMenu();
      });
      document.addEventListener("keydown", (e) => {
        if (e.key === "Escape") closeModeMenu();
      });

      const resetNewChat = () => {
        detachVisibleStreamUi();
        appState.threadId = null;
        appState.history = [];
        appState.lastSources = [];
        _lastResearchState = null;
        renderEvidenceLocker(null);
        _pendingAttachments = [];
        renderAttachmentsTray();
        $("chat-feed-inner").innerHTML = emptyWelcomeHtml(appState.assistantMode || "general");
        renderSourceDrawer([]);
        refreshThreadsList();
        updateScrollBottomBtn();
      };

      $("chat-mode-select")?.addEventListener("change", () => {
        _chatModeUserPicked = true;
      });
      $("chat-think-check")?.addEventListener("change", (e) => {
        _chatThinkUserPicked = true;
        $("composer-think-pill")?.classList.toggle("is-active", Boolean(e.target.checked));
      });
      $("chat-web-search-check")?.addEventListener("change", (e) => {
        _chatWebSearchUserPicked = true;
        $("composer-web-pill")?.classList.toggle("is-active", Boolean(e.target.checked));
      });

      $("assistant-mode-switch")?.addEventListener("click", (e) => {
        const btn = e.target.closest("[data-assistant-mode]");
        if (!btn) return;
        applyAssistantMode(btn.dataset.assistantMode);
      });

      const inputEl = $("chat-input");
      inputEl.addEventListener("input", () => autoSizeInput(inputEl));
      inputEl.addEventListener("keydown", (e) => {
        if (e.key === "Enter" && !e.shiftKey && !e.isComposing && e.keyCode !== 229) {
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

      $("btn-stop")?.addEventListener("click", () => {
        cancelActiveStream();
        showToast("Stopped generation", "info", 1600);
      });

      $("btn-chat-attach").addEventListener("click", () => $("chat-quick-upload").click());
      $("chat-quick-upload").addEventListener("change", (e) => {
        const files = Array.from(e.target.files || []);
        e.target.value = "";
        if (files.length) void attachFilesToChat(files);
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
        const files = Array.from(e.dataTransfer?.files || []);
        if (files.length) {
          e.preventDefault();
          void attachFilesToChat(files);
        }
      });

      $("chat-messages")?.addEventListener("scroll", updateScrollBottomBtn);
      $("btn-scroll-bottom")?.addEventListener("click", () => {
        const sc = $("chat-messages");
        if (sc) sc.scrollTo({ top: sc.scrollHeight, behavior: "smooth" });
      });

      $("chat-messages").addEventListener("click", async (e) => {
        const tourBtn = e.target.closest("#btn-start-proof-tour");
        if (tourBtn) {
          tourBtn.disabled = true;
          showToast("Loading 60-Second Proof Tour files...", "info", 2400);
          try {
            const res = await apiJson("/api/onboarding/proof-tour", { method: "POST" });
            showToast("Sample lease & budget loaded! Asking first proof question...", "ok");
            await refreshWorkspaceScopeDocs();
            emit("app:refresh");
            const firstQ =
              (res.suggested_questions && res.suggested_questions[0]) ||
              "What are the monthly rent, security deposit, pet fee, and notice period in sample_apartment_lease.pdf?";
            if (appState.providerConnected !== false) {
              void sendChat(firstQ);
            } else {
              const inp = $("chat-input");
              if (inp) {
                inp.value = firstQ;
                autoSizeInput(inp);
                inp.focus();
              }
            }
          } catch (err) {
            showToast(err.message || "Could not start Proof Tour", "err");
          } finally {
            if (tourBtn.isConnected) tourBtn.disabled = false;
          }
          return;
        }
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
        const citeBtn = e.target.closest(".cite-btn[data-file]");
        if (citeBtn) {
          hideCitationPopover();
          const msgSources = _msgSourcesMap.get(citeBtn.closest(".msg-assistant")) || null;
          openDrawerForCitation(citeBtn.dataset.file, citeBtn.dataset.page, msgSources);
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
            if (await copyText(pre.textContent || "", "Code copied")) {
              flashCopyButton(copyCode);
            }
          }
          return;
        }
        const copyUser = e.target.closest(".btn-copy-user");
        if (copyUser) {
          const wrap = copyUser.closest(".msg-user-wrap");
          const rawPrompt = _userPromptMap.get(wrap) || "";
          if (rawPrompt && await copyText(rawPrompt, "Prompt copied")) {
            flashCopyButton(copyUser);
          }
          return;
        }
        const reuseUser = e.target.closest(".btn-reuse-user");
        if (reuseUser) {
          const wrap = reuseUser.closest(".msg-user-wrap");
          const rawPrompt = _userPromptMap.get(wrap) || "";
          const inp = $("chat-input");
          if (inp && rawPrompt) {
            inp.value = rawPrompt;
            autoSizeInput(inp);
            inp.focus();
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
            const clone = svgEl.cloneNode(true);
            const cs = getComputedStyle(document.documentElement);
            const bgColor = cs.getPropertyValue("--bg-card").trim() || "#0f172a";
            let svgMarkup = clone.outerHTML;
            const cssVars = ["--text-secondary", "--border-strong", "--bg-card", "--text", "--muted", "--border", "--mono"];
            for (const v of cssVars) {
              const resolved = cs.getPropertyValue(v).trim();
              if (resolved) svgMarkup = svgMarkup.replaceAll(`var(${v})`, resolved.replaceAll('"', "'"));
            }
            svgMarkup = svgMarkup.replace(/(<svg[^>]*>)/i, `$1<rect width="100%" height="100%" fill="${bgColor}"/>`);
            const blob = new Blob([svgMarkup], { type: "image/svg+xml;charset=utf-8" });
            const url = URL.createObjectURL(blob);
            const a = document.createElement("a");
            a.href = url;
            a.download = svgBtn.dataset.chartName || "chart.svg";
            document.body.appendChild(a);
            a.click();
            a.remove();
            setTimeout(() => URL.revokeObjectURL(url), 1000);
          }
        }
      });

      if (window.innerWidth < 1280) {
        $("thread-sidebar")?.classList.add("hidden");
      }

      document.querySelectorAll("[data-left-tab]").forEach((btn) => {
        btn.addEventListener("click", () => setLeftRailTab(btn.dataset.leftTab));
      });
      document.querySelectorAll("[data-drawer-tab]").forEach((btn) => {
        btn.addEventListener("click", () => setRightDrawerTab(btn.dataset.drawerTab));
      });
      $("btn-scope-upload")?.addEventListener("click", () => $("scope-quick-upload")?.click());
      $("scope-quick-upload")?.addEventListener("change", (e) => {
        const files = Array.from(e.target.files || []);
        e.target.value = "";
        if (files.length) void uploadQuickFiles(files);
      });
      $("btn-scope-all")?.addEventListener("click", () => {
        _docScopeDirty = false;
        _selectedDocIds = new Set(_workspaceDocs.map((d) => d.doc_id));
        renderScopeDocsList();
      });
      $("btn-scope-none")?.addEventListener("click", () => {
        _docScopeDirty = true;
        _selectedDocIds = new Set();
        renderScopeDocsList();
      });
      $("scope-doc-list")?.addEventListener("change", (e) => {
        const chk = e.target.closest(".scope-doc-check");
        if (!chk) return;
        const id = chk.dataset.docId;
        if (chk.checked) _selectedDocIds.add(id);
        else _selectedDocIds.delete(id);
        _docScopeDirty = _selectedDocIds.size < _workspaceDocs.length;
        updateScopeUi();
      });
      $("btn-rerun-scoped")?.addEventListener("click", () => {
        if (!_lastUserQuestion || appState.streaming) return;
        if (!_selectedDocIds.size) {
          showToast("Select at least 1 file before re-running.", "warn");
          return;
        }
        void sendChat(_lastUserQuestion);
      });
      $("btn-studio-extract")?.addEventListener("click", () => navigate("extract"));
      document.querySelectorAll("[data-studio-export]").forEach((btn) => {
        btn.addEventListener("click", () => void exportActiveThread(btn.dataset.studioExport || "md"));
      });
      $("btn-studio-copy-summary")?.addEventListener("click", async () => {
        const lastBot = [...appState.history].reverse().find((m) => m.role === "assistant");
        if (!lastBot?.content) {
          showToast("Ask a question first to copy a cited summary.", "warn");
          return;
        }
        const refs = (appState.lastSources || [])
          .slice(0, 8)
          .map((s) => `- ${s.filename}, p.${s.page}`)
          .join("\n");
        const payload = refs ? `${lastBot.content}\n\nSources:\n${refs}` : lastBot.content;
        await copyText(payload, "Copied cited summary");
      });

      const chatMessagesEl = $("chat-messages");
      chatMessagesEl?.addEventListener("mouseover", (e) => {
        const citeBtn = e.target.closest(".cite-btn[data-file]");
        if (citeBtn) showCitationPopover(citeBtn);
      });
      chatMessagesEl?.addEventListener("focusin", (e) => {
        const citeBtn = e.target.closest(".cite-btn[data-file]");
        if (citeBtn) showCitationPopover(citeBtn);
      });
      chatMessagesEl?.addEventListener("mouseout", (e) => {
        const citeBtn = e.target.closest(".cite-btn[data-file]");
        if (citeBtn && !e.relatedTarget?.closest?.("#citation-popover")) {
          scheduleHideCitationPopover();
        }
      });
      chatMessagesEl?.addEventListener("scroll", () => hideCitationPopover(), { passive: true });
      $("citation-popover")?.addEventListener("mouseenter", () => {
        if (_popoverHideTimer) {
          clearTimeout(_popoverHideTimer);
          _popoverHideTimer = null;
        }
      });
      $("citation-popover")?.addEventListener("mouseleave", () => scheduleHideCitationPopover());
      $("btn-cite-pop-open")?.addEventListener("click", () => {
        if (!_activePopoverCtx) return;
        const { fname, page, msgSources } = _activePopoverCtx;
        hideCitationPopover();
        openDrawerForCitation(fname, page, msgSources || null);
      });
      $("btn-cite-pop-wrong")?.addEventListener("click", async () => {
        if (!_activePopoverCtx) return;
        const { btn, fname, page, msgId } = _activePopoverCtx;
        btn?.classList.add("cite-flagged");
        const statusEl = $("cite-pop-status");
        if (statusEl) {
          statusEl.className = "badge badge-err";
          statusEl.textContent = "Flagged";
        }
        const wrongBtn = $("btn-cite-pop-wrong");
        if (wrongBtn) wrongBtn.disabled = true;
        if (msgId) {
          try {
            await apiJson(`/api/messages/${encodeURIComponent(msgId)}/feedback`, {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({
                rating: -1,
                note: `Wrong citation: [${fname}, p.${page}]`,
              }),
            });
            showToast(`Flagged [${fname}, p.${page}] as wrong source`, "ok");
          } catch (err) {
            showToast(`Recorded locally (${err.message})`, "warn");
          }
        } else {
          showToast(`Flagged [${fname}, p.${page}] locally`, "ok");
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
          if (_activeStreams.has(tid)) {
            cancelRun(_activeStreams.get(tid));
          }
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
        btn.addEventListener("click", async () => {
          exportMenu.classList.add("hidden");
          await exportActiveThread(btn.dataset.exportFmt || "md");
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
        _docScopeDirty = false;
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
          const serverModelChanged = _lastSyncedServerModel !== null && _lastSyncedServerModel !== appState.activeModel;
          const keepPrev =
            Boolean(prevSelected) &&
            !serverModelChanged &&
            _lastSyncedProvider === appState.provider &&
            appState.models.some((m) => m.name === prevSelected);
          const targetModel = keepPrev ? prevSelected : appState.activeModel;
          _lastSyncedProvider = appState.provider;
          _lastSyncedServerModel = appState.activeModel;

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
        if (typeof appState.think === "boolean" && $("chat-think-check")) {
          const serverThinkChanged = _lastSyncedServerThink !== null && _lastSyncedServerThink !== appState.think;
          if (!_chatThinkUserPicked || serverThinkChanged) {
            $("chat-think-check").checked = appState.think;
          }
          $("composer-think-pill")?.classList.toggle("is-active", Boolean($("chat-think-check").checked));
          _lastSyncedServerThink = appState.think;
        }
        const webCheck = $("chat-web-search-check");
        const webPill = $("composer-web-pill");
        if (webCheck && webPill) {
          if (appState.webSearchLocked) {
            webCheck.checked = false;
            webCheck.disabled = true;
            webPill.classList.remove("is-active");
            webPill.title = "Disabled by IT policy";
          } else {
            webCheck.disabled = false;
            webPill.title = "Search the live web for current facts and citations";
            if (typeof appState.enableWebSearch === "boolean") {
              const serverWsChanged =
                _lastSyncedServerWebSearch !== null &&
                _lastSyncedServerWebSearch !== appState.enableWebSearch;
              if (!_chatWebSearchUserPicked || serverWsChanged) {
                webCheck.checked = appState.enableWebSearch;
              }
              _lastSyncedServerWebSearch = appState.enableWebSearch;
            }
            webPill.classList.toggle("is-active", Boolean(webCheck.checked));
          }
        }
        refreshOnboarding();
        refreshWorkspaceScopeDocs();
        refreshThreadsList();
      });

      on("chat:clear", resetNewChat);
      on("ui:mode-changed", () => {
        _chatThinkUserPicked = false;
        if (typeof appState.think === "boolean" && $("chat-think-check")) {
          $("chat-think-check").checked = appState.think;
          $("composer-think-pill")?.classList.toggle("is-active", Boolean(appState.think));
        }
      });
      on("geo:mode-changed", () => syncGeoChatChrome());
      on("geo:launch-prompt", (prompt) => {
        applyAssistantMode("general");
        const inp = $("chat-input");
        if (inp) {
          inp.value = String(prompt || "");
          autoSizeInput(inp);
          inp.focus();
        }
      });
      if (navigate) void 0; // keep reference clean
    },
  });
}
