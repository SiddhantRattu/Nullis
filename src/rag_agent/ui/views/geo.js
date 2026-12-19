import { $, apiJson, copyText, esc, showToast } from "../core/api.js";
import { icon } from "../core/icons.js";
import { appState, emit, navigate, on, registerView } from "../core/registry.js";

const GEO_EXTRACT_SCHEMA =
  "study_or_site_name, station_or_dataset_id, crs_or_epsg, variables_and_units, temporal_coverage, qaqc_flags_or_sentinels";

const GEO_4B_FILENAME = "Nullis-Geo-4B-Q4_K_M.gguf";
const GEO_4B_REPO = "siddhantrattu/Nullis-Geo-4B-GGUF";
const APEX_ONNX_FILENAME = "nullis_apex_geo_135m_int8.onnx";
const APEX_REPO = "siddhantrattu/Nullis-Apex-Geo-135M";
const ACTIVE_JOB_STATUSES = new Set(["queued", "downloading", "extracting"]);

let _geoPollTimer = null;
let _geoPollInFlight = false;

let _geoState = {
  activeProvider: "",
  activeModel: "",
  openaiBaseUrl: "http://127.0.0.1:8088/v1",
  activeJobId: "",
  activeApexJobId: "",
  lastErrorJobId: "",
  lastApexErrorJobId: "",
};

function stopGeoJobPolling() {
  if (_geoPollTimer) {
    clearInterval(_geoPollTimer);
    _geoPollTimer = null;
  }
}

function findGeo4bJob(jobs) {
  return (jobs || []).find(
    (j) =>
      j.model_id === "nullis-geo-4b" ||
      j.repo_id === GEO_4B_REPO ||
      j.filename === GEO_4B_FILENAME
  );
}

function findApexJob(jobs) {
  return (jobs || []).find(
    (j) =>
      j.model_id === "nullis-apex-geo-135m" ||
      j.repo_id === APEX_REPO ||
      j.filename === APEX_ONNX_FILENAME
  );
}

function formatMb(bytes) {
  const mb = Number(bytes || 0) / (1024 * 1024);
  return `${mb >= 100 ? mb.toFixed(0) : mb.toFixed(1)} MB`;
}

function renderGeo4bDownloadUi(geoStatus, jobs) {
  const installed = Boolean(geoStatus?.geo_4b?.installed);
  const g4Badge = $("geo-badge-geo4b");
  const dlBtn = $("btn-geo-install-4b");
  const cancelBtn = $("btn-geo-cancel-4b");
  const actBtn = $("btn-geo-activate-4b");
  const activeSpan = $("geo-active-4b-badge");
  const progEl = $("geo-4b-progress");

  const apexInstalled = Boolean(geoStatus?.apex_135m?.onnx_installed || geoStatus?.apex_135m?.installed);
  const apexReady = Boolean(geoStatus?.apex_135m?.ready || apexInstalled);
  const apexBadge = $("geo-badge-apex");
  const apexDlBtn = $("btn-geo-install-apex");
  const apexCancelBtn = $("btn-geo-cancel-apex");
  const apexActBtn = $("btn-geo-activate-apex");
  const apexActiveSpan = $("geo-active-apex-badge");
  const apexProgEl = $("geo-apex-progress");

  const prov = _geoState.activeProvider || appState.provider || "";
  const mdl = _geoState.activeModel || appState.activeModel || "";
  const isActive = installed && prov === "huggingface" && mdl === GEO_4B_FILENAME;
  const isApexActive = apexInstalled && prov === "huggingface" && mdl === APEX_ONNX_FILENAME;

  const job = findGeo4bJob(jobs);
  const isRunning = Boolean(job && ACTIVE_JOB_STATUSES.has(job.status));
  _geoState.activeJobId = isRunning ? String(job.job_id || "") : "";

  const apexJob = findApexJob(jobs);
  const isApexRunning = Boolean(apexJob && ACTIVE_JOB_STATUSES.has(apexJob.status));
  _geoState.activeApexJobId = isApexRunning ? String(apexJob.job_id || "") : "";

  if (apexBadge) {
    apexBadge.textContent = apexReady ? "Apex 135M: Ready (ONNX)" : "Apex 135M: Available (0.20 GB ONNX)";
    apexBadge.className = `badge ${apexReady ? "badge-ok" : ""}`;
  }
  if (apexDlBtn) {
    apexDlBtn.classList.toggle("hidden", apexInstalled || isApexRunning);
    apexDlBtn.disabled = false;
    apexDlBtn.textContent = "Download Apex 135M";
  }
  if (apexCancelBtn) {
    apexCancelBtn.classList.toggle("hidden", !isApexRunning);
    apexCancelBtn.disabled = false;
  }
  if (apexActBtn) {
    apexActBtn.classList.toggle("hidden", !apexInstalled || isApexActive);
    apexActBtn.disabled = false;
    apexActBtn.textContent = "Use Apex 135M";
  }
  if (apexActiveSpan) {
    apexActiveSpan.classList.toggle("hidden", !isApexActive);
  }

  if (apexProgEl) {
    if (isApexRunning && apexJob) {
      const pct = Math.min(100, Math.max(0, Number(apexJob.progress_pct || 0)));
      const totText = apexJob.total_bytes
        ? `${formatMb(apexJob.downloaded_bytes)} / ${formatMb(apexJob.total_bytes)}`
        : `${formatMb(apexJob.downloaded_bytes)}`;
      apexProgEl.classList.remove("hidden");
      apexProgEl.innerHTML = `
        <div class="row-between small muted">
          <span>Apex 135M · ${esc(apexJob.status)} · ${esc(totText)}</span>
          <span>${pct.toFixed(1)}%${apexJob.speed_mb_s ? ` (${esc(apexJob.speed_mb_s)} MB/s)` : ""}</span>
        </div>
        <div class="score-bar" style="margin-top:4px;"><div class="score-fill score-high" style="width:${pct}%;"></div></div>
      `;
    } else if (!apexInstalled && apexJob && apexJob.status === "failed" && apexJob.error) {
      apexProgEl.classList.remove("hidden");
      apexProgEl.innerHTML = `<div class="small" style="color:var(--err, #ef4444);">Apex 135M download failed: ${esc(apexJob.error)}</div>`;
      if (_geoState.lastApexErrorJobId !== apexJob.job_id) {
        _geoState.lastApexErrorJobId = String(apexJob.job_id || "");
        showToast(apexJob.error, "err", 5500);
      }
    } else {
      apexProgEl.classList.add("hidden");
      apexProgEl.innerHTML = "";
    }
  }

  if (g4Badge) {
    g4Badge.textContent = installed ? "Geo 4B: Ready" : "Geo 4B: Available (2.33 GB)";
    g4Badge.className = `badge ${installed ? "badge-ok" : ""}`;
  }
  if (dlBtn) {
    dlBtn.classList.toggle("hidden", installed || isRunning);
    dlBtn.disabled = false;
    dlBtn.textContent = "Download Geo 4B";
  }
  if (cancelBtn) {
    cancelBtn.classList.toggle("hidden", !isRunning);
    cancelBtn.disabled = false;
  }
  if (actBtn) {
    actBtn.classList.toggle("hidden", !installed || isActive);
    actBtn.disabled = false;
    actBtn.textContent = "Use Geo 4B";
  }
  if (activeSpan) {
    activeSpan.classList.toggle("hidden", !isActive);
  }

  if (progEl) {
    if (isRunning && job) {
      const pct = Math.min(100, Math.max(0, Number(job.progress_pct || 0)));
      const totText = job.total_bytes
        ? `${formatMb(job.downloaded_bytes)} / ${formatMb(job.total_bytes)}`
        : `${formatMb(job.downloaded_bytes)}`;
      progEl.classList.remove("hidden");
      progEl.innerHTML = `
        <div class="row-between small muted">
          <span>${esc(job.status)} · ${esc(totText)}</span>
          <span>${pct.toFixed(1)}%${job.speed_mb_s ? ` (${esc(job.speed_mb_s)} MB/s)` : ""}</span>
        </div>
        <div class="score-bar" style="margin-top:4px;"><div class="score-fill score-high" style="width:${pct}%;"></div></div>
      `;
    } else if (!installed && job && job.status === "failed" && job.error) {
      progEl.classList.remove("hidden");
      progEl.innerHTML = `<div class="small" style="color:var(--err, #ef4444);">Download failed: ${esc(job.error)}</div>`;
      if (_geoState.lastErrorJobId !== job.job_id) {
        _geoState.lastErrorJobId = String(job.job_id || "");
        showToast(job.error, "err", 5500);
      }
    } else {
      progEl.classList.add("hidden");
      progEl.innerHTML = "";
    }
  }

  const shouldPoll = (isRunning || isApexRunning) && appState.activeView === "geo" && !document.hidden;
  if (shouldPoll && !_geoPollTimer) {
    _geoPollTimer = setInterval(async () => {
      if (_geoPollInFlight || appState.activeView !== "geo" || document.hidden) {
        if (appState.activeView !== "geo" || document.hidden) stopGeoJobPolling();
        return;
      }
      _geoPollInFlight = true;
      try {
        const res = await apiJson("/api/hf/jobs");
        const nextJobs = res.jobs || [];
        const curJob = findGeo4bJob(nextJobs);
        const curApexJob = findApexJob(nextJobs);
        const stillRunning = Boolean(
          (curJob && ACTIVE_JOB_STATUSES.has(curJob.status)) ||
            (curApexJob && ACTIVE_JOB_STATUSES.has(curApexJob.status))
        );
        renderGeo4bDownloadUi(
          {
            geo_4b: { installed: installed || curJob?.status === "completed" },
            apex_135m: {
              onnx_installed: apexInstalled || curApexJob?.status === "completed",
              ready: apexReady || curApexJob?.status === "completed",
            },
          },
          nextJobs
        );
        if (!stillRunning) {
          stopGeoJobPolling();
          if (curJob?.status === "completed") {
            showToast(`Downloaded ${GEO_4B_FILENAME}`, "ok");
          }
          if (curApexJob?.status === "completed") {
            showToast(`Downloaded ${APEX_ONNX_FILENAME}`, "ok");
          }
          await loadGeoView();
          emit("app:refresh");
        }
      } catch {
        stopGeoJobPolling();
      } finally {
        _geoPollInFlight = false;
      }
    }, 1000);
  } else if (!shouldPoll) {
    stopGeoJobPolling();
  }
}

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
  const statusEl = $("apex-bridge-status");
  if (statusEl) {
    const prov = _geoState.activeProvider || appState.provider || "";
    const mdl = _geoState.activeModel || appState.activeModel || "";
    const isApex = prov === "openai_compatible" && String(mdl).toLowerCase().includes("apex");
    statusEl.textContent = isApex ? `ACTIVE (${mdl})` : "Optional";
    statusEl.className = `badge ${isApex ? "badge-ok" : ""}`;
  }
}

async function loadGeoView() {
  renderGeoToggleState(appState.enableNullisGeo);
  try {
    const [healthRes, settingsRes, geoRes, jobsRes] = await Promise.allSettled([
      apiJson("/api/health"),
      apiJson("/api/settings"),
      apiJson("/api/geo/status"),
      apiJson("/api/hf/jobs"),
    ]);
    if (healthRes.status === "fulfilled") {
      const h = healthRes.value || {};
      const enabled = Boolean(h.enable_nullis_geo);
      appState.enableNullisGeo = enabled;
      renderGeoToggleState(enabled);
      _geoState.activeProvider = h.provider || appState.provider || "";
      _geoState.activeModel = h.llm_model || appState.activeModel || "";
    }
    if (settingsRes.status === "fulfilled") {
      const st = settingsRes.value?.effective || settingsRes.value?.settings || {};
      if (st.apex_sidecar_url) {
        _geoState.openaiBaseUrl = st.apex_sidecar_url;
      } else if (
        st.openai_base_url &&
        (st.provider === "openai_compatible" || String(st.openai_base_url).includes("8088"))
      ) {
        _geoState.openaiBaseUrl = st.openai_base_url;
      }
      if (st.geo_engine_mode) {
        appState.geoEngineMode = st.geo_engine_mode;
      }
    }
    if (geoRes.status === "fulfilled" && geoRes.value) {
      const gs = geoRes.value;
      const curEngine = gs.engine_mode || appState.geoEngineMode || "auto";
      appState.geoEngineMode = curEngine;
      document.querySelectorAll("#geo-workbench-panel .geo-engine-btn").forEach((btn) => {
        btn.classList.toggle("active", btn.dataset.geoEngineMode === curEngine);
      });
      const refBadge = $("geo-badge-refdb");
      if (refBadge) {
        const ref = gs.reference_db || {};
        refBadge.textContent = ref.ready
          ? `Standards DB: ${Number(ref.row_count || 0).toLocaleString()} ready`
          : "Standards DB: Optional";
        refBadge.className = `badge ${ref.ready ? "badge-ok" : ""}`;
      }
      const jobs = jobsRes.status === "fulfilled" ? (jobsRes.value?.jobs || []) : [];
      renderGeo4bDownloadUi(gs, jobs);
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
    icon: "G",
    iconHtml: icon("globe"),
    order: 26,
    showWhenGeo: true,
    onActivate: () => loadGeoView(),
    onDeactivate: () => stopGeoJobPolling(),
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
              <div class="geo-workbench-panel" id="geo-workbench-panel">
                <div class="row-between wrap" style="gap:8px;">
                  <div>
                    <strong class="small">Nullis Geo Workbench</strong>
                  </div>
                  <div class="geo-engine-pills" role="group" aria-label="Geo Engine Mode">
                    <button type="button" class="followup-chip geo-engine-btn active" data-geo-engine-mode="auto">Auto (Apex + 4B)</button>
                    <button type="button" class="followup-chip geo-engine-btn" data-geo-engine-mode="apex_instant">Apex Instant (135M)</button>
                    <button type="button" class="followup-chip geo-engine-btn" data-geo-engine-mode="geo_4b_pro">Geo Pro (4B)</button>
                  </div>
                </div>
                <div class="row-gap wrap mt-sm">
                  <span class="badge" id="geo-badge-refdb">Standards DB: Optional</span>
                  <span class="badge" id="geo-badge-apex">Apex 135M: Available (0.20 GB ONNX)</span>
                  <button type="button" class="btn btn-primary btn-xs hidden" id="btn-geo-install-apex">Download Apex 135M</button>
                  <button type="button" class="btn btn-danger btn-xs hidden" id="btn-geo-cancel-apex">Cancel</button>
                  <button type="button" class="btn btn-primary btn-xs hidden" id="btn-geo-activate-apex">Use Apex 135M</button>
                  <span class="badge badge-ok hidden" id="geo-active-apex-badge">ACTIVE IN CHAT</span>
                  <span class="badge" id="geo-badge-geo4b">Geo 4B: Available (2.33 GB)</span>
                  <button type="button" class="btn btn-primary btn-xs hidden" id="btn-geo-install-4b">Download Geo 4B</button>
                  <button type="button" class="btn btn-danger btn-xs hidden" id="btn-geo-cancel-4b">Cancel</button>
                  <button type="button" class="btn btn-primary btn-xs hidden" id="btn-geo-activate-4b">Use Geo 4B</button>
                  <span class="badge badge-ok hidden" id="geo-active-4b-badge">ACTIVE IN CHAT</span>
                </div>
                <div id="geo-apex-progress" class="hidden mt-sm"></div>
                <div id="geo-4b-progress" class="hidden mt-sm"></div>
                <p class="muted small mt-sm" style="margin-bottom:0;">Nullis Apex 135M (0.20 GB ONNX, runs natively on CPU without llama-server) and Nullis Geo 4B (2.33 GB GGUF) are both ready for 1-click download above or in AI Models.</p>
              </div>

              <div class="card-divider"></div>

              <div id="apex-bridge-card" class="row-between wrap" style="gap:10px;">
                <div>
                  <h3>Local Apex Bridge</h3>
                  <span class="muted small">One-click connect to local Apex server (<code>127.0.0.1:8088/v1</code>) when running.</span>
                </div>
                <div class="row-gap">
                  <span class="badge" id="apex-bridge-status">Optional</span>
                  <button type="button" class="btn btn-primary btn-sm" id="btn-apex-connect">Connect Local Apex</button>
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
              <div class="geo-drawer-chips mt-sm">
                <button type="button" class="followup-chip geo-quick-chip" data-geo-prompt="Check WHO and 2024 US EPA drinking water &amp; PM2.5 air quality limits for nitrate, arsenic, and PM2.5 with exact units:">Check WHO/EPA Limits</button>
                <button type="button" class="followup-chip geo-quick-chip" data-geo-prompt="Write a reproducible GDAL / PostGIS command to reproject a raster or vector layer cleanly (confirm EPSG codes first and avoid overwriting sources):">GDAL / PostGIS Command</button>
                <button type="button" class="followup-chip geo-quick-chip" data-geo-prompt="Validate this STAC v1.0.0 item / CF-1.8 NetCDF metadata / Darwin Core (dwc:*) schema and flag any missing required fields:">Validate STAC / CF-1.8 / DwC</button>
                <button type="button" class="followup-chip geo-quick-chip" data-geo-prompt="Query my workspace sensor CSV/TSV with DuckDB (ignore -9999/-999/NaN sentinels) and summarize clean station statistics:">Query Sensor CSV (DuckDB)</button>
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

      $("geo-workbench-panel")?.querySelectorAll(".geo-engine-btn").forEach((btn) => {
        btn.addEventListener("click", async () => {
          const mode = btn.dataset.geoEngineMode || "auto";
          try {
            await apiJson("/api/settings", {
              method: "PATCH",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ geo_engine_mode: mode }),
            });
            appState.geoEngineMode = mode;
            await loadGeoView();
            emit("geo:mode-changed", appState.enableNullisGeo);
            showToast(`Geo engine mode: ${mode}`, "ok", 1600);
          } catch (err) {
            showToast(err.message || "Failed to update Geo engine mode", "err");
          }
        });
      });

      $("btn-geo-install-apex")?.addEventListener("click", async () => {
        const btn = $("btn-geo-install-apex");
        if (btn) {
          btn.disabled = true;
          btn.textContent = "Starting...";
        }
        try {
          await apiJson("/api/hf/download", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ model_id: "nullis-apex-geo-135m" }),
          });
          showToast("Started Nullis Apex Geo 135M (ONNX) download", "ok", 2200);
          await loadGeoView();
        } catch (err) {
          showToast(err.message || "Failed to start Apex 135M download", "err");
          if (btn) {
            btn.disabled = false;
            btn.textContent = "Download Apex 135M";
          }
        }
      });

      $("btn-geo-cancel-apex")?.addEventListener("click", async () => {
        if (!_geoState.activeApexJobId) return;
        const btn = $("btn-geo-cancel-apex");
        if (btn) btn.disabled = true;
        try {
          await apiJson(`/api/hf/jobs/${encodeURIComponent(_geoState.activeApexJobId)}`, {
            method: "DELETE",
          });
          stopGeoJobPolling();
          showToast("Cancelled Apex 135M download", "info");
          await loadGeoView();
        } catch (err) {
          showToast(err.message || "Failed to cancel download", "err");
          if (btn) btn.disabled = false;
        }
      });

      $("btn-geo-activate-apex")?.addEventListener("click", async () => {
        const btn = $("btn-geo-activate-apex");
        if (btn) {
          btn.disabled = true;
          btn.textContent = "Activating...";
        }
        try {
          const res = await apiJson("/api/hf/activate", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ filename: APEX_ONNX_FILENAME, start_server: true }),
          });
          if (res?.server_error) {
            showToast(`Activated Apex 135M, note: ${res.server_error}`, "warn", 5500);
          } else {
            showToast("Activated Nullis Apex Geo 135M (built-in ONNX Runtime)", "ok");
          }
          await loadGeoView();
          emit("app:refresh");
        } catch (err) {
          showToast(err.message || "Failed to activate Apex 135M", "err");
        } finally {
          if (btn && btn.isConnected) {
            btn.disabled = false;
            btn.textContent = "Use Apex 135M";
          }
        }
      });

      $("btn-geo-install-4b")?.addEventListener("click", async () => {
        const btn = $("btn-geo-install-4b");
        if (btn) {
          btn.disabled = true;
          btn.textContent = "Starting...";
        }
        try {
          await apiJson("/api/hf/download", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ model_id: "nullis-geo-4b" }),
          });
          showToast("Started Nullis Geo 4B download", "ok", 2200);
          await loadGeoView();
        } catch (err) {
          showToast(err.message || "Failed to start Geo 4B download", "err");
          if (btn) {
            btn.disabled = false;
            btn.textContent = "Download Geo 4B";
          }
        }
      });

      $("btn-geo-cancel-4b")?.addEventListener("click", async () => {
        if (!_geoState.activeJobId) return;
        const btn = $("btn-geo-cancel-4b");
        if (btn) btn.disabled = true;
        try {
          await apiJson(`/api/hf/jobs/${encodeURIComponent(_geoState.activeJobId)}`, {
            method: "DELETE",
          });
          stopGeoJobPolling();
          showToast("Cancelled Geo 4B download", "info");
          await loadGeoView();
        } catch (err) {
          showToast(err.message || "Failed to cancel download", "err");
          if (btn) btn.disabled = false;
        }
      });

      $("btn-geo-activate-4b")?.addEventListener("click", async () => {
        const btn = $("btn-geo-activate-4b");
        if (btn) {
          btn.disabled = true;
          btn.textContent = "Activating...";
        }
        try {
          const res = await apiJson("/api/hf/activate", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ filename: GEO_4B_FILENAME, start_server: true }),
          });
          if (res?.server_error) {
            showToast(`Activated Geo 4B, but local engine failed to start: ${res.server_error}`, "warn", 5500);
          } else {
            showToast("Activated Nullis Geo 4B in Chat", "ok");
          }
          await loadGeoView();
          emit("app:refresh");
        } catch (err) {
          showToast(err.message || "Failed to activate Geo 4B", "err");
        } finally {
          if (btn && btn.isConnected) {
            btn.disabled = false;
            btn.textContent = "Use Geo 4B";
          }
        }
      });

      document.addEventListener("visibilitychange", () => {
        if (document.hidden) {
          stopGeoJobPolling();
        } else if (appState.activeView === "geo") {
          void loadGeoView();
        }
      });

      $("btn-geo-open-chat")?.addEventListener("click", () => navigate("chat"));
      $("btn-geo-open-extract")?.addEventListener("click", () => navigate("extract"));

      $("btn-geo-copy-schema")?.addEventListener("click", async () => {
        await copyText(GEO_EXTRACT_SCHEMA, "Copied Geo Extract fields");
      });

      $("btn-apex-connect")?.addEventListener("click", async () => {
        const modelId = "nullis-apex-geo-135m";
        const baseUrl = _geoState.openaiBaseUrl || "http://127.0.0.1:8088/v1";
        try {
          const probe = await apiJson("/api/providers/test", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ provider: "openai_compatible", openai_base_url: baseUrl }),
          }).catch(() => ({ ok: false, error: "Server not running yet" }));
          if (!probe.ok) {
            showToast(`Local Apex server not reachable at ${baseUrl}. Keeping active model unchanged.`, "info", 3800);
            return;
          }
          await apiJson("/api/settings", {
            method: "PATCH",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              provider: "openai_compatible",
              openai_base_url: baseUrl,
              llm_model: modelId,
            }),
          });
          showToast(`Connected Local Apex (${modelId})`, "ok");
          await loadGeoView();
          emit("app:refresh");
        } catch (err) {
          showToast(err.message || "Failed to connect Local Apex", "err");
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

      panel.querySelectorAll(".geo-workflow-card, .geo-quick-chip").forEach((card) => {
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
