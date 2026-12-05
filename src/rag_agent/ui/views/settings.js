import { $, apiJson, esc, showToast } from "../core/api.js";
import { icon } from "../core/icons.js";
import { appState, emit, navigate, on, registerView } from "../core/registry.js";

const _pluginSettingsRendererCache = new Map();
let _pluginSlotRenderSeq = 0;
let _activeLlmModel = "";
let _settingsFormDirty = false;

async function refreshPluginSettingsSlot() {
  const slotEl = $("plugin-settings-slot");
  if (!slotEl) return;
  const mods = Array.isArray(appState.pluginSettingsModules) ? appState.pluginSettingsModules : [];
  if (!mods.length) {
    slotEl.innerHTML = "";
    return;
  }
  const seq = ++_pluginSlotRenderSeq;
  const frag = document.createDocumentFragment();
  for (const mod of mods) {
    const url = mod?.module_url;
    if (typeof url !== "string" || !(url.startsWith("/api/pro/") || url.startsWith("/static/"))) {
      continue;
    }
    const cacheKey = `${url}::${mod.export_name || "render"}`;
    try {
      let fn = _pluginSettingsRendererCache.get(cacheKey);
      if (typeof fn !== "function") {
        const loaded = await import(url);
        fn = loaded?.[mod.export_name || "render"];
        if (typeof fn === "function") {
          _pluginSettingsRendererCache.set(cacheKey, fn);
        }
      }
      if (seq !== _pluginSlotRenderSeq) return;
      if (typeof fn === "function") {
        const box = document.createElement("div");
        frag.appendChild(box);
        await fn(box, { $, apiJson, esc, showToast, appState, emit });
        if (seq !== _pluginSlotRenderSeq) return;
      }
    } catch (err) {
      console.error(`[plugins] failed rendering settings module ${mod?.id}:`, err);
    }
  }
  if (seq !== _pluginSlotRenderSeq) return;
  slotEl.innerHTML = "";
  slotEl.appendChild(frag);
}

function buildGeneralPresets(hw) {
  const recCtx = Number(hw?.guidance?.recommended_num_ctx || 8192);
  const maxCtx = Number(hw?.guidance?.safe_max_num_ctx || 16384);
  return {
    balanced: {
      embed_provider: "onnx",
      embed_device: "cpu",
      embed_model: "nomic-ai/nomic-embed-text-v1.5",
      reranker_model: "cross-encoder/ettin-reranker-32m-v1",
      reranker_device: "cpu",
      rag_mode: "auto",
      temperature: 0.1,
      chunk_size_chars: 1200,
      num_ctx: recCtx,
      think: true,
      enable_ocr: true,
      ocr_engine: "rapidocr",
      enable_late_chunking: false,
      enable_python_tool: true,
    },
    fast: {
      embed_provider: "onnx",
      embed_device: "cpu",
      embed_model: "nomic-ai/nomic-embed-text-v1.5",
      reranker_model: "cross-encoder/ettin-reranker-17m-v1",
      reranker_device: "cpu",
      rag_mode: "direct",
      temperature: 0.1,
      chunk_size_chars: 1000,
      num_ctx: 4096,
      think: false,
      enable_ocr: false,
      enable_vision_parsing: false,
      enable_late_chunking: false,
    },
    research: {
      embed_provider: "onnx",
      embed_device: "cpu",
      embed_model: "nomic-ai/nomic-embed-text-v1.5",
      reranker_model: "cross-encoder/ettin-reranker-32m-v1",
      reranker_device: "cpu",
      rag_mode: "agent",
      temperature: 0.1,
      chunk_size_chars: 1400,
      num_ctx: maxCtx,
      think: true,
      enable_ocr: true,
      ocr_engine: "rapidocr",
      enable_late_chunking: true,
      enable_python_tool: true,
    },
  };
}

function detectActivePreset(eff, hw) {
  const presets = buildGeneralPresets(hw);
  for (const [id, p] of Object.entries(presets)) {
    if (
      String(eff?.rag_mode || "").toLowerCase() === p.rag_mode &&
      String(eff?.reranker_model || "") === p.reranker_model &&
      Boolean(eff?.enable_late_chunking) === Boolean(p.enable_late_chunking)
    ) {
      return id;
    }
  }
  return "custom";
}

function syncModeChoiceButtons(mode) {
  const norm = mode === "developer" ? "developer" : "general";
  document.querySelectorAll(".mode-choice-card").forEach((btn) => {
    const active = btn.dataset.uiMode === norm;
    btn.classList.toggle("active", active);
    const pill = btn.querySelector(".mode-choice-badge");
    if (pill) {
      pill.textContent = active ? "ACTIVE" : "Select";
      pill.className = `badge mode-choice-badge ${active ? "badge-ok" : ""}`;
    }
  });
}

let _lastHw = null;
let _lastLocked = new Set();
let _templatesList = [];
let _activeTemplateId = "general";

function renderGeneralTemplateDropdown(tmplData) {
  const sel = $("gen-active-template");
  if (!sel || !tmplData) return;
  _templatesList = tmplData.templates || [];
  _activeTemplateId = tmplData.active_template || "general";
  sel.innerHTML = _templatesList
    .map((t) => {
      const suffix = t.locked ? " (Pro)" : "";
      return `<option value="${esc(t.id)}"${t.id === _activeTemplateId ? " selected" : ""}>${esc(t.name)}${suffix}</option>`;
    })
    .join("");
}

function renderGeneralModelDropdown(effective) {
  const sel = $("gen-llm-model");
  if (!sel) return;
  const current = String(effective?.llm_model || appState.activeModel || "");
  const names = [];
  const seen = new Set();
  for (const m of appState.models || []) {
    const name = typeof m === "string" ? m : m?.name || m?.model || "";
    if (name && !seen.has(name)) {
      seen.add(name);
      names.push(name);
    }
  }
  if (current && !seen.has(current)) {
    names.unshift(current);
  }
  sel.innerHTML = names.length
    ? names
        .map(
          (name) =>
            `<option value="${esc(name)}"${name === current ? " selected" : ""}>${esc(name)}</option>`
        )
        .join("")
    : `<option value="${esc(current)}">${esc(current || "No local model detected")}</option>`;
  sel.disabled = _lastLocked.has("llm_model");
  sel.title = _lastLocked.has("llm_model") ? "Locked by IT policy" : "";
}

async function loadSettingsAndHardware({ forceForm = false } = {}) {
  try {
    const [hw, cfgData, tmplData] = await Promise.all([
      apiJson("/api/hardware"),
      apiJson("/api/settings"),
      apiJson("/api/templates").catch(() => null),
    ]);
    _lastHw = hw;
    const eff = cfgData.effective || {};
    _activeLlmModel = String(eff.llm_model || "");
    const locked = new Set(cfgData.policy_locked_keys || []);
    _lastLocked = locked;

    const currentUiMode = eff.ui_mode === "developer" ? "developer" : "general";
    syncModeChoiceButtons(currentUiMode);

    const gpu = hw.gpus && hw.gpus[0];
    const kv = hw.ollama_kv_cache || {};
    const kvText = kv.auto_tuned
      ? `Active (${esc(kv.kv_cache_type)} · max ${hw.guidance.safe_max_num_ctx} ctx)`
      : `${kv.status === "partial" ? "Partial" : "Not tuned"} (cap ${hw.guidance.safe_max_num_ctx} ctx)`;

    // General Mode friendly summary & presets
    const activePreset = detectActivePreset(eff, hw);
    const presetLabels = {
      balanced: "Balanced (Recommended)",
      fast: "Fast & Lightweight",
      research: "Deep Research",
      custom: "Custom (Edited in Developer Mode)",
    };
    const genHw = $("gen-hw-summary");
    if (genHw) {
      genHw.innerHTML = `
        <div class="hw-stat"><div class="label">Graphics / AI Acceleration</div><div class="val">${gpu ? `${esc(gpu.name)} (${gpu.vram_total_gb} GB)` : "CPU Mode (No NVIDIA GPU)"}</div></div>
        <div class="hw-stat"><div class="label">System Memory</div><div class="val">${hw.ram.available_gb} / ${hw.ram.total_gb} GB free</div></div>
        <div class="hw-stat"><div class="label">Active Preset Profile</div><div class="val">${esc(presetLabels[activePreset])}</div></div>
        <div class="hw-stat"><div class="label">GPU Memory Optimization</div><div class="val">${gpu ? (kv.auto_tuned ? "Optimized (16K–32K ready)" : "Standard (8K safe limit)") : "CPU Automatic"}</div></div>
      `;
    }
    const genKvBtn = $("btn-gen-enable-kv");
    if (genKvBtn) {
      genKvBtn.classList.toggle("hidden", !gpu || Boolean(kv.auto_tuned));
    }

    document.querySelectorAll(".preset-card").forEach((card) => {
      const isMatch = card.dataset.preset === activePreset;
      card.classList.toggle("active", isMatch);
      const badge = card.querySelector(".preset-active-badge");
      if (badge) {
        badge.textContent = isMatch ? "ACTIVE" : "Apply";
        badge.className = `badge preset-active-badge ${isMatch ? "badge-ok" : ""}`;
      }
    });

    renderGeneralModelDropdown(eff);
    renderGeneralTemplateDropdown(tmplData);
    document.querySelectorAll("[data-gen-toggle]").forEach((cb) => {
      const key = cb.dataset.genToggle;
      cb.checked = Boolean(eff[key]);
      cb.disabled = locked.has(key);
      cb.title = locked.has(key) ? "Locked by IT policy" : "";
    });

    // Developer Mode detailed hardware & manual form
    $("hardware-summary").innerHTML = `
      <div class="hw-stat"><div class="label">CPU</div><div class="val">${hw.cpu.physical_cores}C / ${hw.cpu.logical_cores}T</div></div>
      <div class="hw-stat"><div class="label">System RAM</div><div class="val">${hw.ram.available_gb} / ${hw.ram.total_gb} GB free</div></div>
      <div class="hw-stat"><div class="label">GPU</div><div class="val">${gpu ? `${esc(gpu.name)} (${gpu.vram_total_gb} GB)` : "None detected"}</div></div>
      <div class="hw-stat"><div class="label">Recommended ONNX / Context</div><div class="val">${esc(hw.guidance.recommended_reranker_device)} · ctx=${hw.guidance.recommended_num_ctx}</div></div>
      <div class="hw-stat"><div class="label">Ollama KV Cache</div><div class="val">${kvText}</div></div>
    `;
    $("hardware-tips").innerHTML = (hw.guidance.tips || [])
      .map((t) => `<li>• ${esc(t)}</li>`)
      .join("");
    const kvBtn = $("btn-enable-kv-cache");
    if (kvBtn) {
      kvBtn.classList.toggle("hidden", Boolean(kv.auto_tuned));
    }

    $("settings-path").textContent = `Config file: ${cfgData.config_file}`;
    const form = $("settings-form");
    const shouldHydrateValues = forceForm || !_settingsFormDirty;
    Object.keys(eff).forEach((key) => {
      const el = form.elements.namedItem(key);
      if (!el) return;
      if (shouldHydrateValues) {
        if (el.type === "checkbox") el.checked = Boolean(eff[key]);
        else if ((key === "openai_api_key" || key === "hf_token") && eff[key] === "***set***") el.value = "";
        else el.value = eff[key] ?? "";
      }
      el.disabled = locked.has(key);
      el.title = locked.has(key) ? "Locked by IT policy" : "";
    });
    if (shouldHydrateValues) {
      _settingsFormDirty = false;
    }
    void refreshPluginSettingsSlot();
  } catch (err) {
    const statusEl = $("settings-status");
    if (statusEl) statusEl.textContent = `Load error: ${err.message}`;
  }
}

async function saveSettings() {
  const form = $("settings-form");
  const payload = {};
  for (const el of form.elements) {
    if (!el.name || el.disabled) continue;
    if (el.type === "checkbox") payload[el.name] = el.checked;
    else if ((el.name === "openai_api_key" || el.name === "hf_token") && !el.value) continue;
    else if (el.type === "number") payload[el.name] = Number(el.value);
    else payload[el.name] = el.value;
  }
  $("settings-status").textContent = "Saving...";
  try {
    await apiJson("/api/settings", {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    $("settings-status").textContent = "Settings saved.";
    _settingsFormDirty = false;
    showToast("Settings saved", "ok");
    emit("app:refresh");
    await loadSettingsAndHardware({ forceForm: true });
  } catch (err) {
    $("settings-status").textContent = `Save failed: ${err.message}`;
    showToast(err.message, "err");
  }
}

async function switchExperienceMode(mode) {
  const norm = mode === "developer" ? "developer" : "general";
  try {
    await apiJson("/api/settings", {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ui_mode: norm }),
    });
    appState.uiMode = norm;
    syncModeChoiceButtons(norm);
    emit("ui:mode-changed", norm);
    emit("app:refresh");
    showToast(
      norm === "developer"
        ? "Developer Mode enabled — all tools and manual parameters unlocked"
        : "General Mode enabled — clean workspace with safe presets",
      "ok"
    );
  } catch (err) {
    showToast(err.message, "err");
  }
}

export function registerSettingsView() {
  registerView({
    id: "settings",
    label: "Settings",
    icon: "⚙️",
    iconHtml: icon("settings"),
    order: 30,
    onActivate: () => loadSettingsAndHardware({ forceForm: true }),
    render: (panel) => {
      panel.innerHTML = `
        <header class="topbar">
          <h2>Settings <span class="dev-only">&amp; Hardware Guidance</span></h2>
          <div class="topbar-group dev-only">
            <button class="btn btn-ghost" id="btn-test-conn">Test Provider Connection</button>
            <button class="btn btn-danger" id="btn-reset-settings">Reset Defaults</button>
            <button class="btn btn-primary" id="btn-save-settings">Save Settings</button>
          </div>
        </header>

        <div class="card">
          <div class="row-between mb-sm">
            <h3>Experience Mode</h3>
            <span class="muted small">Starts in General Mode for everyone · switch anytime</span>
          </div>
          <div class="mode-choice-grid">
            <button type="button" class="mode-choice-card" data-ui-mode="general">
              <div class="mode-choice-head">
                <strong>General Mode (Default)</strong>
                <span class="badge mode-choice-badge">ACTIVE</span>
              </div>
              <span class="small muted">Simple navigation, hardware-safe one-click presets, and essential toggles without technical clutter.</span>
            </button>
            <button type="button" class="mode-choice-card" data-ui-mode="developer">
              <div class="mode-choice-head">
                <strong>Developer Mode</strong>
                <span class="badge mode-choice-badge">Select</span>
              </div>
              <span class="small muted">Full manual control of context length, chunking, ONNX models, Retrieval Debugger, Benchmarks, Fine-Tuning &amp; Admin tools.</span>
            </button>
          </div>
        </div>

        <div class="general-only">
          <div class="card mt-md">
            <div class="row-between mb-sm">
              <h3>Your Computer &amp; AI Status</h3>
              <div class="row-gap">
                <button type="button" class="btn btn-primary btn-sm hidden" id="btn-gen-enable-kv">Optimize GPU Memory (Recommended)</button>
                <button type="button" class="btn btn-ghost btn-sm" id="btn-gen-hf-models">HF Models</button>
                <button type="button" class="btn btn-primary btn-sm" id="btn-gen-reconnect">Reconnect</button>
                <button type="button" class="btn btn-ghost btn-sm" id="btn-gen-test-conn">Check Connection</button>
              </div>
            </div>
            <div id="gen-hw-summary" class="hw-grid">Checking your hardware...</div>
            <div class="muted small mt-sm" id="gen-conn-status"></div>
          </div>

          <div class="card mt-md">
            <div class="row-between mb-sm">
              <h3>Performance Preset</h3>
              <span class="muted small">Pre-tuned settings — switch to Developer Mode to customize raw values</span>
            </div>
            <div class="preset-grid">
              <button type="button" class="preset-card" data-preset="balanced">
                <div class="preset-head">
                  <strong>Balanced</strong>
                  <span class="badge preset-active-badge">Apply</span>
                </div>
                <span class="small muted">Best everyday mix of speed and accuracy. Reads scanned PDFs, runs CPU embeddings, and automatically picks hardware-safe context.</span>
              </button>
              <button type="button" class="preset-card" data-preset="fast">
                <div class="preset-head">
                  <strong>Fast &amp; Lightweight</strong>
                  <span class="badge preset-active-badge">Apply</span>
                </div>
                <span class="small muted">Quick answers on laptops or smaller GPUs with minimal memory usage and lighter retrieval steps.</span>
              </button>
              <button type="button" class="preset-card" data-preset="research">
                <div class="preset-head">
                  <strong>Deep Research</strong>
                  <span class="badge preset-active-badge">Apply</span>
                </div>
                <span class="small muted">Maximum citation accuracy for dense PDFs using Late Chunking, Jina-Turbo reranking, OCR, and multi-step reasoning.</span>
              </button>
            </div>
          </div>

          <div class="card mt-md">
            <h3>Everyday Preferences</h3>
            <div class="form-grid">
              <label>AI Model
                <select id="gen-llm-model"></select>
              </label>
              <label>Document Focus (Domain Pack)
                <select id="gen-active-template"></select>
              </label>
              <label class="toggle-row">
                <span class="toggle-copy">
                  <span class="toggle-title">Read Scanned PDFs (OCR)</span>
                  <span class="toggle-desc">Automatically extract text from scans &amp; image PDFs</span>
                </span>
                <span class="toggle-switch"><input type="checkbox" data-gen-toggle="enable_ocr"><span class="toggle-slider"></span></span>
              </label>
              <label class="toggle-row">
                <span class="toggle-copy">
                  <span class="toggle-title">Deep Reasoning (Thinking)</span>
                  <span class="toggle-desc">Show step-by-step reasoning when supported by your model</span>
                </span>
                <span class="toggle-switch"><input type="checkbox" data-gen-toggle="think"><span class="toggle-slider"></span></span>
              </label>
              <label class="toggle-row">
                <span class="toggle-copy">
                  <span class="toggle-title">Math &amp; Table Calculations</span>
                  <span class="toggle-desc">Run isolated calculations for accurate numbers &amp; summaries</span>
                </span>
                <span class="toggle-switch"><input type="checkbox" data-gen-toggle="enable_python_tool"><span class="toggle-slider"></span></span>
              </label>
              <label class="toggle-row">
                <span class="toggle-copy">
                  <span class="toggle-title">Web Search Fallback</span>
                  <span class="toggle-desc">Look up online facts only when your local files lack the answer</span>
                </span>
                <span class="toggle-switch"><input type="checkbox" data-gen-toggle="enable_web_search"><span class="toggle-slider"></span></span>
              </label>
            </div>
            <p class="muted small mt-sm">Raw engine parameters (context size, temperature, chunk size, custom API endpoints, and ONNX devices) stay safely locked to your selected preset in General Mode. Switch to Developer Mode above to edit them manually.</p>
          </div>
        </div>

        <div class="dev-only">
          <div class="card mt-md" id="hardware-card">
            <div class="row-between mb-sm">
              <h3>Local Hardware &amp; ONNX Tuning Guidance</h3>
              <button type="button" class="btn btn-primary btn-sm hidden" id="btn-enable-kv-cache">Enable Q8 KV Cache (16K–32K)</button>
            </div>
            <div id="hardware-summary" class="hw-grid">Loading hardware info...</div>
            <ul id="hardware-tips" class="tips-list"></ul>
          </div>

          <div class="card mt-md">
            <div class="row-between mb-sm">
              <h3>Provider, ONNX Embeddings, Reranker &amp; Ingestion Configuration</h3>
              <div class="topbar-group">
                <button type="button" class="btn btn-ghost btn-sm preset-embed" data-model="nomic-ai/nomic-embed-text-v1.5">nomic-v1.5 (ONNX CPU · 131 MB)</button>
                <button type="button" class="btn btn-ghost btn-sm preset-embed" data-model="onnx-community/embeddinggemma-300m-ONNX">embeddinggemma-300m (CPU · 295 MB)</button>
                <button type="button" class="btn btn-ghost btn-sm preset-embed" data-model="onnx-community/Qwen3-Embedding-0.6B-ONNX">Qwen3-Embed-0.6B (CPU · 585 MB)</button>
                <button type="button" class="btn btn-ghost btn-sm preset-reranker" data-model="cross-encoder/ettin-reranker-32m-v1">Ettin-32M INT8 (English Default)</button>
                <button type="button" class="btn btn-ghost btn-sm preset-reranker" data-model="cross-encoder/ettin-reranker-17m-v1">Ettin-17M (Fast · ~16ms)</button>
                <button type="button" class="btn btn-ghost btn-sm preset-reranker" data-model="jinaai/jina-reranker-v1-turbo-en">Jina-Turbo INT8 (CPU · ~38ms)</button>
                <button type="button" class="btn btn-ghost btn-sm preset-reranker" data-model="mixedbread-ai/mxbai-rerank-xsmall-v1">mxbai-xsmall (Apache-2.0)</button>
                <button type="button" class="btn btn-ghost btn-sm preset-reranker" data-model="BAAI/bge-reranker-v2-m3">bge-reranker-v2-m3 (Multilingual)</button>
                <button type="button" class="btn btn-ghost btn-sm preset-ocr" data-engine="rapidocr" data-model="rapidocr-onnxruntime">RapidOCR (CPU)</button>
                <button type="button" class="btn btn-ghost btn-sm preset-ocr" data-engine="ollama" data-model="ibm/granite-docling:258m">granite-docling:258m (Tables)</button>
                <button type="button" class="btn btn-ghost btn-sm preset-ocr" data-engine="ollama" data-model="glm-ocr">glm-ocr (Invoices/Forms)</button>
              </div>
            </div>
            <div class="muted small mb-sm" id="settings-path"></div>
            <form id="settings-form" class="form-grid">
              <div class="settings-group-title">Provider &amp; Models</div>
              <label>Provider
                <select name="provider">
                  <option value="ollama">ollama</option>
                  <option value="openai_compatible">openai_compatible</option>
                  <option value="huggingface">huggingface (Built-in llama.cpp GGUF)</option>
                </select>
              </label>
              <label>Ollama Host <input type="text" name="ollama_host"></label>
              <label>OpenAI-Compatible Base URL <input type="text" name="openai_base_url"></label>
              <label>OpenAI API Key (optional) <input type="password" name="openai_api_key" placeholder="Leave blank if unchanged"></label>
              <label>Hugging Face Token (optional) <input type="password" name="hf_token" placeholder="Leave blank if unchanged"></label>
              <label>Default LLM Model <input type="text" name="llm_model"></label>
              <label>Embedding Provider (Zero VRAM Swap = onnx)
                <select name="embed_provider">
                  <option value="ollama">ollama</option>
                  <option value="onnx">onnx (CPU Zero-VRAM Swap)</option>
                </select>
              </label>
              <label>Embedding Model <input type="text" name="embed_model"></label>
              <label>Embedding Device
                <select name="embed_device">
                  <option value="cpu">cpu</option>
                  <option value="cuda">cuda</option>
                </select>
              </label>

              <div class="settings-group-title">ONNX Reranker &amp; Retrieval Tuning</div>
              <label>ONNX Reranker Model <input type="text" name="reranker_model"></label>
              <label>Reranker Device
                <select name="reranker_device">
                  <option value="cpu">cpu</option>
                  <option value="cuda">cuda</option>
                </select>
              </label>
              <label>RAG Mode
                <select name="rag_mode">
                  <option value="auto">auto</option>
                  <option value="agent">agent</option>
                  <option value="direct">direct</option>
                </select>
              </label>
              <label>Context Window (num_ctx) <input type="number" name="num_ctx" min="1024" step="512"></label>
              <label>Temperature <input type="number" name="temperature" min="0" max="2" step="0.05"></label>
              <label>Chunk Size (chars) <input type="number" name="chunk_size_chars" min="400" step="100"></label>

              <div class="settings-group-title">Agent Capabilities &amp; Document Parsing</div>
              <label>OCR Engine
                <select name="ocr_engine">
                  <option value="rapidocr">rapidocr (CPU · Zero VRAM)</option>
                  <option value="ollama">ollama (VLM Layout / Tables)</option>
                </select>
              </label>
              <label>Ollama OCR Model
                <input type="text" name="ocr_model" placeholder="ibm/granite-docling:258m or glm-ocr">
              </label>
              <label class="toggle-row">
                <span class="toggle-copy">
                  <span class="toggle-title">Thinking Mode</span>
                  <span class="toggle-desc">Show chain-of-thought reasoning when supported</span>
                </span>
                <span class="toggle-switch"><input type="checkbox" name="think"><span class="toggle-slider"></span></span>
              </label>
              <label class="toggle-row">
                <span class="toggle-copy">
                  <span class="toggle-title">Local OCR (Scanned PDFs &amp; Tables)</span>
                  <span class="toggle-desc">Extract scanned pages using RapidOCR, granite-docling, or glm-ocr</span>
                </span>
                <span class="toggle-switch"><input type="checkbox" name="enable_ocr"><span class="toggle-slider"></span></span>
              </label>
              <label class="toggle-row">
                <span class="toggle-copy">
                  <span class="toggle-title">Vision Chart &amp; Diagram Parsing</span>
                  <span class="toggle-desc">Use multimodal LLM captions on PDF figures</span>
                </span>
                <span class="toggle-switch"><input type="checkbox" name="enable_vision_parsing"><span class="toggle-slider"></span></span>
              </label>
              <label class="toggle-row">
                <span class="toggle-copy">
                  <span class="toggle-title">Late Chunking (Full-Doc Embeddings)</span>
                  <span class="toggle-desc">Compute contextualized token pooling before splitting chunks</span>
                </span>
                <span class="toggle-switch"><input type="checkbox" name="enable_late_chunking"><span class="toggle-slider"></span></span>
              </label>
              <label class="toggle-row">
                <span class="toggle-copy">
                  <span class="toggle-title">Contextual Chunk Summaries</span>
                  <span class="toggle-desc">Prepend 1-sentence LLM context at ingest</span>
                </span>
                <span class="toggle-switch"><input type="checkbox" name="enable_contextual_summaries"><span class="toggle-slider"></span></span>
              </label>
              <label class="toggle-row">
                <span class="toggle-copy">
                  <span class="toggle-title">Sandboxed Python Tool</span>
                  <span class="toggle-desc">Allow isolated math, stats &amp; table analysis</span>
                </span>
                <span class="toggle-switch"><input type="checkbox" name="enable_python_tool"><span class="toggle-slider"></span></span>
              </label>
              <label class="toggle-row">
                <span class="toggle-copy">
                  <span class="toggle-title">Web Search Fallback</span>
                  <span class="toggle-desc">Opt-in DuckDuckGo search when local docs lack facts</span>
                </span>
                <span class="toggle-switch"><input type="checkbox" name="enable_web_search"><span class="toggle-slider"></span></span>
              </label>
            </form>
            <div class="muted small mt-sm" id="settings-status"></div>
          </div>
          <div id="plugin-settings-slot" class="mt-md"></div>
        </div>
      `;

      panel.querySelectorAll(".mode-choice-card").forEach((btn) => {
        btn.addEventListener("click", () => switchExperienceMode(btn.dataset.uiMode));
      });

      panel.querySelectorAll(".preset-card").forEach((card) => {
        card.addEventListener("click", async () => {
          const id = card.dataset.preset;
          const presets = buildGeneralPresets(_lastHw);
          const chosen = presets[id];
          if (!chosen) return;
          const payload = {};
          for (const [k, v] of Object.entries(chosen)) {
            if (!_lastLocked.has(k)) payload[k] = v;
          }
          try {
            await apiJson("/api/settings", {
              method: "PATCH",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify(payload),
            });
            showToast(`Applied preset: ${id}`, "ok");
            emit("app:refresh");
            await loadSettingsAndHardware();
          } catch (err) {
            showToast(err.message, "err");
          }
        });
      });

      const settingsForm = $("settings-form");
      settingsForm?.addEventListener("input", () => {
        _settingsFormDirty = true;
      });
      settingsForm?.addEventListener("change", () => {
        _settingsFormDirty = true;
      });

      $("gen-llm-model")?.addEventListener("change", async (e) => {
        const prev = _activeLlmModel;
        const nextVal = e.target.value;
        try {
          await apiJson("/api/settings", {
            method: "PATCH",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ llm_model: nextVal }),
          });
          _activeLlmModel = nextVal;
          showToast(`Model set to ${nextVal}`, "ok");
          emit("app:refresh");
          await loadSettingsAndHardware();
        } catch (err) {
          e.target.value = prev;
          showToast(err.message, "err");
        }
      });

      $("gen-active-template")?.addEventListener("change", async (e) => {
        const tid = e.target.value;
        const tmpl = _templatesList.find((x) => x.id === tid);
        if (tmpl?.locked) {
          e.target.value = _activeTemplateId;
          showToast(`${tmpl.name} requires an active Nullis Pro license.`, "err");
          navigate("pro-hub");
          return;
        }
        try {
          await apiJson("/api/templates/activate", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ template_id: tid }),
          });
          _activeTemplateId = tid;
          showToast(`Domain focus set to ${tmpl?.name || tid}`, "ok");
          await loadSettingsAndHardware();
        } catch (err) {
          e.target.value = _activeTemplateId;
          showToast(err.message, "err");
        }
      });

      panel.querySelectorAll("[data-gen-toggle]").forEach((cb) => {
        cb.addEventListener("change", async () => {
          const key = cb.dataset.genToggle;
          try {
            await apiJson("/api/settings", {
              method: "PATCH",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ [key]: cb.checked }),
            });
            showToast("Preference saved", "ok");
            emit("app:refresh");
            await loadSettingsAndHardware();
          } catch (err) {
            cb.checked = !cb.checked;
            showToast(err.message, "err");
          }
        });
      });

      const provisionKv = async () => {
        try {
          await apiJson("/api/hardware/enable-kv-cache", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ kv_cache_type: "q8_0" }),
          });
          await loadSettingsAndHardware();
          showToast("Enabled Q8 KV Cache + Flash Attention (restart Ollama to apply)", "ok");
        } catch (err) {
          showToast(`KV provisioning failed: ${err.message}`, "err");
        }
      };

      $("btn-gen-enable-kv")?.addEventListener("click", provisionKv);
      $("btn-gen-hf-models")?.addEventListener("click", () => navigate("models"));
      $("btn-enable-kv-cache")?.addEventListener("click", provisionKv);

      $("btn-gen-reconnect")?.addEventListener("click", async () => {
        const btn = $("btn-gen-reconnect");
        if (btn) {
          btn.disabled = true;
          btn.textContent = "Connecting...";
        }
        try {
          const res = await apiJson("/api/providers/reconnect", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ auto_start: true }),
          });
          const el = $("gen-conn-status");
          if (el) {
            el.textContent = res.ok
              ? `Connected (${res.provider}): ${res.model_count} model(s) ready in ${res.latency_ms} ms`
              : `Connection issue: ${res.error}`;
          }
          showToast(
            res.ok
              ? res.started_ollama
                ? `Started ${res.provider} & connected`
                : "Reconnected to AI provider"
              : res.error || "Reconnect failed",
            res.ok ? "ok" : "err"
          );
          emit(res.ok ? "app:refresh" : "provider:check");
        } catch (err) {
          const el = $("gen-conn-status");
          if (el) el.textContent = `Reconnect failed: ${err.message}`;
          showToast(err.message || "Reconnect failed", "err");
          emit("provider:check");
        } finally {
          if (btn) {
            btn.disabled = false;
            btn.textContent = "Reconnect";
          }
        }
      });

      $("btn-gen-test-conn")?.addEventListener("click", async () => {
        try {
          const res = await apiJson("/api/providers/test", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              provider: appState.provider || "ollama",
            }),
          });
          const msg = res.ok
            ? `Connected (${res.provider}): ${res.model_count} model(s) ready in ${res.latency_ms} ms`
            : `Connection issue: ${res.error}`;
          const el = $("gen-conn-status");
          if (el) el.textContent = msg;
          showToast(res.ok ? "AI connection healthy" : "Connection failed", res.ok ? "ok" : "err");
          emit(res.ok ? "app:refresh" : "provider:check");
        } catch (err) {
          const el = $("gen-conn-status");
          if (el) el.textContent = `Connection issue: ${err.message}`;
          showToast(err.message || "Connection failed", "err");
          emit("provider:check");
        }
      });

      const setPresetField = (form, fieldName, value, isCheck = false) => {
        const el = form?.elements?.namedItem(fieldName);
        if (!el || el.disabled) return false;
        if (isCheck) el.checked = Boolean(value);
        else el.value = value;
        return true;
      };

      panel.querySelectorAll(".preset-embed").forEach((btn) => {
        btn.addEventListener("click", () => {
          const form = $("settings-form");
          const changed =
            setPresetField(form, "embed_provider", "onnx") |
            setPresetField(form, "embed_device", "cpu") |
            setPresetField(form, "embed_model", btn.dataset.model);
          if (changed) _settingsFormDirty = true;
          showToast(`Selected CPU ONNX embedder: ${btn.dataset.model} (re-index workspace if changing dims)`, "info");
        });
      });

      panel.querySelectorAll(".preset-reranker").forEach((btn) => {
        btn.addEventListener("click", () => {
          const form = $("settings-form");
          if (setPresetField(form, "reranker_model", btn.dataset.model)) {
            _settingsFormDirty = true;
          }
          showToast(`Selected ONNX preset: ${btn.dataset.model}`, "info");
        });
      });

      panel.querySelectorAll(".preset-ocr").forEach((btn) => {
        btn.addEventListener("click", () => {
          const form = $("settings-form");
          let changed = setPresetField(form, "enable_ocr", true, true);
          changed = setPresetField(form, "ocr_engine", btn.dataset.engine) || changed;
          if (btn.dataset.engine === "ollama") {
            changed = setPresetField(form, "ocr_model", btn.dataset.model) || changed;
          }
          if (changed) _settingsFormDirty = true;
          const label = btn.dataset.engine === "ollama" ? btn.dataset.model : "RapidOCR CPU";
          showToast(`Selected OCR preset: ${label} (Save Settings to apply)`, "info");
        });
      });

      $("btn-save-settings").addEventListener("click", saveSettings);
      $("btn-reset-settings").addEventListener("click", async () => {
        try {
          await apiJson("/api/settings/reset", { method: "POST" });
          _settingsFormDirty = false;
          await loadSettingsAndHardware({ forceForm: true });
          emit("app:refresh");
          $("settings-status").textContent = "Settings reset to defaults.";
          showToast("Settings reset to defaults", "ok");
        } catch (err) {
          showToast(err.message, "err");
        }
      });
      $("btn-test-conn").addEventListener("click", async () => {
        const form = $("settings-form");
        const body = {
          provider: form.elements.namedItem("provider").value,
          ollama_host: form.elements.namedItem("ollama_host").value,
          openai_base_url: form.elements.namedItem("openai_base_url").value,
        };
        const apiKeyVal = form.elements.namedItem("openai_api_key")?.value?.trim();
        if (apiKeyVal) {
          body.openai_api_key = apiKeyVal;
        }
        try {
          const res = await apiJson("/api/providers/test", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(body),
          });
          $("settings-status").textContent = res.ok
            ? `Connected (${res.provider}): ${res.model_count} models in ${res.latency_ms} ms`
            : `Connection failed: ${res.error}`;
          showToast(res.ok ? "Provider connected" : "Connection failed", res.ok ? "ok" : "err");
          emit(res.ok ? "app:refresh" : "provider:check");
        } catch (err) {
          showToast(err.message, "err");
          emit("provider:check");
        }
      });

      on("ui:mode-changed", (mode) => syncModeChoiceButtons(mode));
      on("app:state-synced", () => {
        if (appState.activeView === "settings") {
          loadSettingsAndHardware();
        }
      });

      void refreshPluginSettingsSlot();
    },
  });
}
