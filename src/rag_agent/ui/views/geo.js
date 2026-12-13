import { $, apiJson, copyText, esc, showToast } from "../core/api.js";
import { icon } from "../core/icons.js";
import { appState, emit, navigate, on, registerView } from "../core/registry.js";

const DEFAULT_APEX_PRESETS = [
  {
    id: "nullis-apex-geo-135m",
    name: "Nullis Apex Geo 135M",
    params: "135M · 15B tok",
    default_base_url: "http://127.0.0.1:8088/v1",
    focus: "Five-Pillar Env (32K Geo BPE, 2K ctx): CF-1.8/STAC 1.1, USGS -9999 QA/QC, env health, GDAL/GeoPandas.",
    launch_cmd: "python scripts/serve_apex.py --checkpoint checkpoints/nullis_apex_geo_135m/latest.pt --use-ema",
  },
  {
    id: "nullis-apex-geo-500m",
    name: "Nullis Apex Geo 500M",
    params: "500M · 30-50B tok",
    default_base_url: "http://127.0.0.1:8088/v1",
    focus: "Multi-band raster pipelines, ISO 19115, PostGIS SQL, and environmental health QA/QC.",
    launch_cmd: "python scripts/serve_apex.py --checkpoint checkpoints/nullis_apex_geo_500m/latest.pt --use-ema",
  },
  {
    id: "nullis-apex-geo-1.5b",
    name: "Nullis Apex Geo 1.5B",
    params: "1.5B · 60-100B tok",
    default_base_url: "http://127.0.0.1:8088/v1",
    focus: "Flagship solo model rivaling 4B generalists on NetCDF/Xarray, hydrology, and GIS wrangling.",
    launch_cmd: "python scripts/serve_apex.py --checkpoint checkpoints/nullis_apex_geo_1.5b/latest.pt --use-ema",
  },
  {
    id: "nullis-apex-geo-4b",
    name: "Nullis Apex Geo 4B",
    params: "4B · Future",
    default_base_url: "http://127.0.0.1:8088/v1",
    focus: "Deep multi-step spatial planning & complex environmental pipelines.",
    launch_cmd: "python scripts/serve_apex.py --checkpoint checkpoints/nullis_apex_geo_4b/latest.pt --use-ema",
  },
];

const GEO_EXTRACT_SCHEMA =
  "study_or_site_name, station_or_dataset_id, crs_or_epsg, variables_and_units, temporal_coverage, qaqc_flags_or_sentinels";

let _geoState = {
  apexPresets: [...DEFAULT_APEX_PRESETS],
  activeProvider: "",
  activeModel: "",
  openaiBaseUrl: "http://127.0.0.1:8088/v1",
};

function renderGeoToggleState(enabled) {
  const isOn = Boolean(enabled);
  const toggle = $("geo-enable-toggle");
  if (toggle) toggle.checked = isOn;
  const pill = $("geo-status-pill");
  if (pill) {
    pill.textContent = isOn ? "Active" : "Off";
    pill.className = `badge ${isOn ? "badge-ok" : ""}`;
  }
  const desc = $("geo-toggle-state-copy");
  if (desc) {
    desc.textContent = isOn
      ? "Geo rules, Five-Pillar intents, and Geo Chat starters are ON."
      : "Standard Nullis runs clean and uncluttered while Geo Mode is off.";
  }
}

function renderApexBridgeState() {
  const sel = $("apex-preset-select");
  const urlEl = $("apex-base-url");
  const noteEl = $("apex-preset-note");
  const cmdEl = $("apex-launch-cmd");
  const statusEl = $("apex-bridge-status");
  const presets = _geoState.apexPresets.length ? _geoState.apexPresets : DEFAULT_APEX_PRESETS;

  if (sel) {
    const prev = sel.value;
    sel.innerHTML = presets
      .map((p) => `<option value="${esc(p.id)}">${esc(p.name)} (${esc(p.params || "")})</option>`)
      .join("");
    if (presets.some((p) => p.id === prev)) {
      sel.value = prev;
    }
    const chosen = presets.find((p) => p.id === sel.value) || presets[0];
    if (chosen && noteEl) {
      noteEl.textContent = chosen.focus || "";
    }
    if (chosen && cmdEl) {
      cmdEl.textContent =
        chosen.launch_cmd || "python scripts/serve_apex.py --checkpoint checkpoints/nullis_apex_geo_135m/latest.pt --use-ema";
    }
  }

  if (urlEl && !urlEl.value.trim()) {
    urlEl.value = _geoState.openaiBaseUrl || "http://127.0.0.1:8088/v1";
  }

  if (statusEl) {
    const prov = _geoState.activeProvider || appState.provider || "";
    const mdl = _geoState.activeModel || appState.activeModel || "";
    const isApex = prov === "openai_compatible" && String(mdl).toLowerCase().includes("apex");
    statusEl.textContent = isApex ? `ACTIVE (${mdl})` : "Optional Local Bridge";
    statusEl.className = `badge ${isApex ? "badge-ok" : ""}`;
  }
}

async function loadGeoView() {
  renderGeoToggleState(appState.enableNullisGeo);
  try {
    const [healthRes, catRes, settingsRes] = await Promise.allSettled([
      apiJson("/api/health"),
      apiJson("/api/hf/catalog"),
      apiJson("/api/settings"),
    ]);
    if (healthRes.status === "fulfilled") {
      const h = healthRes.value || {};
      const enabled = Boolean(h.enable_nullis_geo);
      appState.enableNullisGeo = enabled;
      renderGeoToggleState(enabled);
      _geoState.activeProvider = h.provider || appState.provider || "";
      _geoState.activeModel = h.llm_model || appState.activeModel || "";
    }
    if (catRes.status === "fulfilled" && Array.isArray(catRes.value?.apex_presets) && catRes.value.apex_presets.length) {
      _geoState.apexPresets = catRes.value.apex_presets;
    }
    if (settingsRes.status === "fulfilled") {
      const st = settingsRes.value?.settings || {};
      if (st.openai_base_url && String(st.openai_base_url).includes("8088")) {
        _geoState.openaiBaseUrl = st.openai_base_url;
      }
    }
    renderApexBridgeState();
  } catch {
    renderApexBridgeState();
  }
}

export function registerGeoView() {
  registerView({
    id: "geo",
    label: "Nullis Geo",
    generalLabel: "Nullis Geo",
    icon: "🌐",
    iconHtml: icon("globe"),
    order: 26,
    onActivate: () => loadGeoView(),
    render: (panel) => {
      panel.innerHTML = `
        <header class="topbar">
          <div class="row-gap">
            <h2>Nullis Geo</h2>
            <span class="badge" id="geo-status-pill">Off</span>
          </div>
          <div class="topbar-group">
            <button type="button" class="btn btn-primary btn-sm" id="btn-geo-open-chat">Open Chat</button>
          </div>
        </header>

        <div class="view-scroll">
          <div class="view-narrow">
            <div class="card">
              <div class="row-between wrap" style="gap:10px;">
                <div>
                  <h3>Geo &amp; Environmental Mode</h3>
                  <span class="muted small" id="geo-toggle-state-copy">Standard Nullis runs clean and uncluttered while Geo Mode is off.</span>
                </div>
                <label class="toggle-row" style="margin:0;padding:6px 10px;">
                  <span class="toggle-title" style="margin-right:10px;">Geo Mode</span>
                  <span class="toggle-switch"><input type="checkbox" id="geo-enable-toggle"><span class="toggle-slider"></span></span>
                </label>
              </div>

              <div class="card-divider"></div>

              <div id="apex-bridge-card">
                <div class="row-between mb-sm wrap">
                  <div>
                    <h3>Nullis Apex Geo (v0.3.7 · 15B Five-Pillar)</h3>
                    <span class="muted small">Connect local PyTorch checkpoints via <code>serve_apex.py</code>, or use any GGUF/Ollama model.</span>
                  </div>
                  <span class="badge" id="apex-bridge-status">Optional Local Bridge</span>
                </div>
                <div class="row-gap wrap">
                  <select id="apex-preset-select" style="flex:1.2;min-width:190px;" aria-label="Nullis Apex Geo Model">
                    <option value="nullis-apex-geo-135m">Nullis Apex Geo 135M (135M · 15B tok)</option>
                    <option value="nullis-apex-geo-500m">Nullis Apex Geo 500M (500M · 30-50B tok)</option>
                    <option value="nullis-apex-geo-1.5b">Nullis Apex Geo 1.5B (1.5B · 60-100B tok)</option>
                    <option value="nullis-apex-geo-4b">Nullis Apex Geo 4B (4B · Future)</option>
                  </select>
                  <input type="text" id="apex-base-url" value="http://127.0.0.1:8088/v1" placeholder="http://127.0.0.1:8088/v1" style="flex:1.4;min-width:200px;" aria-label="Nullis Apex Local Server URL">
                  <button type="button" class="btn btn-primary btn-sm" id="btn-apex-connect">Connect</button>
                </div>
                <div class="row-between wrap mt-sm" style="gap:8px;">
                  <span class="muted small" id="apex-preset-note" style="flex:1;">Five-Pillar Env (32K Geo BPE, 2K ctx): CF-1.8/STAC 1.1, USGS -9999 QA/QC, env health, GDAL/GeoPandas.</span>
                </div>
                <div class="row-between wrap mt-sm" style="gap:8px;">
                  <code class="small" id="apex-launch-cmd" style="flex:1;overflow-x:auto;">python scripts/serve_apex.py --checkpoint checkpoints/nullis_apex_geo_135m/latest.pt --use-ema</code>
                  <button type="button" class="btn btn-ghost btn-xs" id="btn-apex-copy-cmd">Copy</button>
                </div>
              </div>
            </div>

            <div class="card mt-md">
              <div class="row-between mb-sm wrap">
                <h3>Geo Workflows &amp; Sample Lab</h3>
                <div class="row-gap">
                  <button type="button" class="btn btn-ghost btn-xs" id="btn-geo-load-samples">Load Sample Lab</button>
                  <button type="button" class="btn btn-ghost btn-xs" id="btn-geo-open-extract">Extract Table</button>
                  <button type="button" class="btn btn-ghost btn-xs" id="btn-geo-copy-schema">Copy Geo Fields</button>
                </div>
              </div>
              <div class="starter-grid starter-grid-2x2" style="margin-top:8px;max-width:none;">
                <button type="button" class="starter-card geo-workflow-card" data-geo-prompt="Normalize this geospatial or environmental metadata into CF-Conventions 1.8, STAC 1.1, ISO 19115, or GBIF Darwin Core (dwc:*) and flag missing fields:">
                  <div class="starter-title">Normalize Metadata</div>
                  <div class="starter-desc">CF-1.8, STAC 1.1, Darwin Core.</div>
                </button>
                <button type="button" class="starter-card geo-workflow-card" data-geo-prompt="Audit this sensor or water/air quality stream: convert -9999/NaN sentinels to null, verify units (m3/s, ug/m3, mg/L), flag drift, and give Python QA/QC code:">
                  <div class="starter-title">Sensor Stream QA/QC</div>
                  <div class="starter-desc">USGS -9999, PM2.5, water quality.</div>
                </button>
                <button type="button" class="starter-card geo-workflow-card" data-geo-prompt="Write a reproducible geospatial script (GDAL/OGR, PyQGIS, GeoPandas, Rasterio, Xarray, PostGIS SQL, or R sf/terra) with explicit CRS checks and safety warnings:">
                  <div class="starter-title">Generate Geo Script</div>
                  <div class="starter-desc">GDAL, GeoPandas, Xarray, PostGIS.</div>
                </button>
                <button type="button" class="starter-card geo-workflow-card" data-geo-prompt="Explain this environmental or geospatial concept step by step in plain English for a student with equations, units, and a worked example:">
                  <div class="starter-title">Student Step-by-Step</div>
                  <div class="starter-desc">Concepts, equations, worked code.</div>
                </button>
              </div>
            </div>

            <details class="minimal-details mt-md" id="geo-instructions-card">
              <summary>Nullis Geo Instructions &amp; Five-Pillar Reference</summary>
              <ul class="tips-list">
                <li><strong>1. Toggle On / Off:</strong> Standard Nullis stays clean for everyday use when Geo Mode is Off. Turn Geo Mode On anytime to enable Five-Pillar intents, starter cards, and steer chips.</li>
                <li><strong>2. Five-Pillar Domain (v0.3.7 · 15B):</strong> Tuned for Climate &amp; Ecology, Environmental Health (PM2.5, groundwater, WHO/EPA), Geo Code (GDAL, GeoPandas, Rasterio, Xarray, PostGIS, R), Metadata/QA/QC (STAC 1.1, CF-1.8, Darwin Core, USGS NWIS), and Scientific Math.</li>
                <li><strong>3. Local Apex Bridge:</strong> Run <code>serve_apex.py</code> on <code>127.0.0.1:8088/v1</code> and click <strong>Connect</strong> above, or select any open GGUF / Ollama model in AI Models.</li>
                <li><strong>4. Formats &amp; Sentinels:</strong> Supports <code>.geojson</code>, <code>.json</code>, <code>.xml</code>, <code>.cdl</code>, <code>.tsv</code>, <code>.csv</code>, <code>.r</code>, <code>.xlsx</code>, <code>.pdf</code>. Data Lab automatically maps <code>-9999</code>, <code>-999</code>, <code>NaN</code>, and <code>ND</code> to SQL <code>NULL</code>.</li>
                <li><strong>5. Open-Weight &amp; CRS Safety:</strong> Always confirm CRS/EPSG codes before running in-place GDAL mutations. Everything runs 100% locally on open-weight models with zero paid APIs or subscriptions.</li>
              </ul>
            </details>
          </div>
        </div>
      `;

      const setGeoEnabled = async (enabled, { silent = false } = {}) => {
        const nextVal = Boolean(enabled);
        try {
          await apiJson("/api/settings", {
            method: "PATCH",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ enable_nullis_geo: nextVal }),
          });
          appState.enableNullisGeo = nextVal;
          renderGeoToggleState(nextVal);
          emit("geo:mode-changed", nextVal);
          emit("app:refresh");
          if (!silent) {
            showToast(
              nextVal ? "Nullis Geo active" : "Nullis Geo turned off",
              "ok"
            );
          }
        } catch (err) {
          renderGeoToggleState(appState.enableNullisGeo);
          showToast(err.message || "Failed to update Nullis Geo state", "err");
        }
      };

      $("geo-enable-toggle")?.addEventListener("change", (e) => {
        void setGeoEnabled(Boolean(e.target.checked));
      });

      $("btn-geo-open-chat")?.addEventListener("click", () => navigate("chat"));
      $("btn-geo-open-extract")?.addEventListener("click", () => navigate("extract"));

      $("apex-preset-select")?.addEventListener("change", () => {
        const chosen = _geoState.apexPresets.find((p) => p.id === $("apex-preset-select")?.value);
        if (chosen && $("apex-preset-note")) {
          $("apex-preset-note").textContent = chosen.focus || "";
        }
        if (chosen && $("apex-launch-cmd")) {
          $("apex-launch-cmd").textContent = chosen.launch_cmd || "";
        }
        if (chosen?.default_base_url && $("apex-base-url") && !$("apex-base-url").value.trim()) {
          $("apex-base-url").value = chosen.default_base_url;
        }
      });

      $("btn-apex-copy-cmd")?.addEventListener("click", async () => {
        const cmd = ($("apex-launch-cmd")?.textContent || "").trim();
        if (!cmd) return;
        await copyText(cmd);
        showToast("Copied command", "ok");
      });

      $("btn-geo-copy-schema")?.addEventListener("click", async () => {
        await copyText(GEO_EXTRACT_SCHEMA);
        showToast("Copied Geo Extract fields", "ok");
      });

      $("btn-apex-connect")?.addEventListener("click", async () => {
        const modelId = ($("apex-preset-select")?.value || "nullis-apex-geo-135m").trim();
        const baseUrl = ($("apex-base-url")?.value || "http://127.0.0.1:8088/v1").trim();
        if (!/^https?:\/\/(127\.0\.0\.1|localhost|\[::1\])(:\d+)?(\/|$)/i.test(baseUrl)) {
          showToast("Use a local loopback URL such as http://127.0.0.1:8088/v1.", "err");
          return;
        }
        try {
          await apiJson("/api/settings", {
            method: "PATCH",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              provider: "openai_compatible",
              openai_base_url: baseUrl,
              llm_model: modelId,
            }),
          });
          const probe = await apiJson("/api/providers/test", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ provider: "openai_compatible", openai_base_url: baseUrl }),
          }).catch(() => ({ ok: false, error: "Server not running yet" }));
          if (probe.ok) {
            showToast(`Connected Nullis Apex Geo (${modelId})`, "ok");
          } else {
            showToast(`Configured (${baseUrl}). Start serve_apex.py before chatting.`, "info", 4500);
          }
          await loadGeoView();
          emit("app:refresh");
        } catch (err) {
          showToast(err.message || "Failed to configure Nullis Apex Geo", "err");
        }
      });

      $("btn-geo-load-samples")?.addEventListener("click", async () => {
        const btn = $("btn-geo-load-samples");
        const prev = btn?.textContent || "Load Sample Lab";
        if (btn) {
          btn.disabled = true;
          btn.textContent = "Loading...";
        }
        try {
          const res = await apiJson("/api/onboarding/geo-samples", { method: "POST" });
          if (!appState.enableNullisGeo) {
            await setGeoEnabled(true, { silent: true });
          }
          showToast(`Loaded ${(res.files || []).length} Geo sample files`, "ok");
          emit("app:refresh");
        } catch (err) {
          showToast(err.message || "Failed to load Geo sample lab", "err");
        } finally {
          if (btn && btn.isConnected) {
            btn.disabled = false;
            btn.textContent = prev;
          }
        }
      });

      panel.querySelectorAll(".geo-workflow-card").forEach((card) => {
        card.addEventListener("click", async () => {
          const prompt = card.dataset.geoPrompt || "";
          if (!appState.enableNullisGeo) {
            await setGeoEnabled(true, { silent: true });
          }
          navigate("chat");
          emit("geo:launch-prompt", prompt);
        });
      });

      on("geo:mode-changed", (enabled) => renderGeoToggleState(enabled));
      on("app:state-synced", () => {
        renderGeoToggleState(appState.enableNullisGeo);
        renderApexBridgeState();
      });
    },
  });
}
