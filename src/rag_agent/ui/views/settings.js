import { $, apiJson, esc, showToast } from "../core/api.js";
import { icon } from "../core/icons.js";
import { appState, emit, registerView } from "../core/registry.js";

async function loadSettingsAndHardware() {
  try {
    const [hw, cfgData] = await Promise.all([
      apiJson("/api/hardware"),
      apiJson("/api/settings"),
    ]);
    const gpu = hw.gpus && hw.gpus[0];
    const kv = hw.ollama_kv_cache || {};
    const kvText = kv.auto_tuned
      ? `Active (${esc(kv.kv_cache_type)} · max ${hw.guidance.safe_max_num_ctx} ctx)`
      : `${kv.status === "partial" ? "Partial" : "Not tuned"} (cap ${hw.guidance.safe_max_num_ctx} ctx)`;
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
    const eff = cfgData.effective;
    const locked = new Set(cfgData.policy_locked_keys || []);
    const form = $("settings-form");
    Object.keys(eff).forEach((key) => {
      const el = form.elements.namedItem(key);
      if (!el) return;
      if (el.type === "checkbox") el.checked = Boolean(eff[key]);
      else if (key === "openai_api_key" && eff[key] === "***set***") el.value = "";
      else el.value = eff[key] ?? "";
      el.disabled = locked.has(key);
      el.title = locked.has(key) ? "Locked by IT policy" : "";
    });
  } catch (err) {
    $("settings-status").textContent = `Load error: ${err.message}`;
  }
}

async function saveSettings() {
  const form = $("settings-form");
  const payload = {};
  for (const el of form.elements) {
    if (!el.name || el.disabled) continue;
    if (el.type === "checkbox") payload[el.name] = el.checked;
    else if (el.name === "openai_api_key" && !el.value) continue;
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
    showToast("Settings saved", "ok");
    emit("app:refresh");
  } catch (err) {
    $("settings-status").textContent = `Save failed: ${err.message}`;
    showToast(err.message, "err");
  }
}

export function registerSettingsView() {
  registerView({
    id: "settings",
    label: "Settings & Hardware",
    icon: "⚙️",
    iconHtml: icon("settings"),
    order: 30,
    onActivate: () => loadSettingsAndHardware(),
    render: (panel) => {
      panel.innerHTML = `
        <header class="topbar">
          <h2>Settings &amp; Hardware Guidance</h2>
          <div class="topbar-group">
            <button class="btn btn-ghost" id="btn-test-conn">Test Provider Connection</button>
            <button class="btn btn-danger" id="btn-reset-settings">Reset Defaults</button>
            <button class="btn btn-primary" id="btn-save-settings">Save Settings</button>
          </div>
        </header>

        <div class="card" id="hardware-card">
          <div class="row-between mb-sm">
            <h3>Local Hardware &amp; ONNX Tuning Guidance</h3>
            <button type="button" class="btn btn-primary btn-sm hidden" id="btn-enable-kv-cache">Enable Q8 KV Cache (16K–32K)</button>
          </div>
          <div id="hardware-summary" class="hw-grid">Loading hardware info...</div>
          <ul id="hardware-tips" class="tips-list"></ul>
        </div>

        <div class="card">
          <div class="row-between mb-sm">
            <h3>Provider, ONNX Embeddings, Reranker &amp; Ingestion Configuration</h3>
            <div class="topbar-group">
              <button type="button" class="btn btn-ghost btn-sm preset-embed" data-model="nomic-ai/nomic-embed-text-v1.5">nomic-v1.5 (ONNX CPU · 131 MB)</button>
              <button type="button" class="btn btn-ghost btn-sm preset-embed" data-model="onnx-community/embeddinggemma-300m-ONNX">embeddinggemma-300m (CPU · 295 MB)</button>
              <button type="button" class="btn btn-ghost btn-sm preset-embed" data-model="onnx-community/Qwen3-Embedding-0.6B-ONNX">Qwen3-Embed-0.6B (CPU · 585 MB)</button>
              <button type="button" class="btn btn-ghost btn-sm preset-reranker" data-model="cross-encoder/ettin-reranker-17m-v1">Ettin-17M (CPU · ~16ms)</button>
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
              </select>
            </label>
            <label>Ollama Host <input type="text" name="ollama_host"></label>
            <label>OpenAI-Compatible Base URL <input type="text" name="openai_base_url"></label>
            <label>OpenAI API Key (optional) <input type="password" name="openai_api_key" placeholder="Leave blank if unchanged"></label>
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
      `;

      panel.querySelectorAll(".preset-embed").forEach((btn) => {
        btn.addEventListener("click", () => {
          const form = $("settings-form");
          form.elements.namedItem("embed_provider").value = "onnx";
          form.elements.namedItem("embed_device").value = "cpu";
          form.elements.namedItem("embed_model").value = btn.dataset.model;
          showToast(`Selected CPU ONNX embedder: ${btn.dataset.model} (re-index workspace if changing dims)`, "info");
        });
      });

      panel.querySelectorAll(".preset-reranker").forEach((btn) => {
        btn.addEventListener("click", () => {
          $("settings-form").elements.namedItem("reranker_model").value = btn.dataset.model;
          showToast(`Selected ONNX preset: ${btn.dataset.model}`, "info");
        });
      });

      panel.querySelectorAll(".preset-ocr").forEach((btn) => {
        btn.addEventListener("click", () => {
          const form = $("settings-form");
          form.elements.namedItem("enable_ocr").checked = true;
          form.elements.namedItem("ocr_engine").value = btn.dataset.engine;
          if (btn.dataset.engine === "ollama") {
            form.elements.namedItem("ocr_model").value = btn.dataset.model;
          }
          const label = btn.dataset.engine === "ollama" ? btn.dataset.model : "RapidOCR CPU";
          showToast(`Selected OCR preset: ${label} (Save Settings to apply)`, "info");
        });
      });

      $("btn-enable-kv-cache")?.addEventListener("click", async () => {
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
      });

      $("btn-save-settings").addEventListener("click", saveSettings);
      $("btn-reset-settings").addEventListener("click", async () => {
        await apiJson("/api/settings/reset", { method: "POST" });
        await loadSettingsAndHardware();
        emit("app:refresh");
        $("settings-status").textContent = "Settings reset to defaults.";
        showToast("Settings reset to defaults", "ok");
      });
      $("btn-test-conn").addEventListener("click", async () => {
        const form = $("settings-form");
        const res = await apiJson("/api/providers/test", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            provider: form.elements.namedItem("provider").value,
            ollama_host: form.elements.namedItem("ollama_host").value,
            openai_base_url: form.elements.namedItem("openai_base_url").value,
          }),
        });
        $("settings-status").textContent = res.ok
          ? `Connected (${res.provider}): ${res.model_count} models in ${res.latency_ms} ms`
          : `Connection failed: ${res.error}`;
        showToast(res.ok ? "Provider connected" : "Connection failed", res.ok ? "ok" : "err");
      });

      const slotEl = panel.querySelector("#plugin-settings-slot");
      if (slotEl && Array.isArray(appState.pluginSettingsModules) && appState.pluginSettingsModules.length) {
        (async () => {
          for (const mod of appState.pluginSettingsModules) {
            const url = mod?.module_url;
            if (typeof url !== "string" || !(url.startsWith("/api/pro/") || url.startsWith("/static/"))) {
              continue;
            }
            try {
              const loaded = await import(url);
              const fn = loaded?.[mod.export_name || "render"];
              if (typeof fn === "function") {
                const box = document.createElement("div");
                slotEl.appendChild(box);
                await fn(box, { $, apiJson, esc, showToast, appState, emit });
              }
            } catch (err) {
              console.error(`[plugins] failed rendering settings module ${mod?.id}:`, err);
            }
          }
        })();
      }
    },
  });
}
