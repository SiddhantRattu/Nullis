import { $, apiJson, esc, showToast } from "../core/api.js";
import { icon } from "../core/icons.js";
import { appState, emit, navigate, on, registerView } from "../core/registry.js";

let _hfPollTimer = null;
let _hfPollInFlight = false;
let _hfVisibilityBound = false;
let _hfLatestState = null;
let _hfSearchResults = [];
let _hfInspectedRepo = null;
let _hfBackendUserPicked = false;

const ACTIVE_STATUSES = new Set(["queued", "downloading", "extracting"]);

function stopJobPolling() {
  if (_hfPollTimer) {
    clearInterval(_hfPollTimer);
    _hfPollTimer = null;
  }
}

function fitBadgeClass(fit) {
  if (fit === "recommended" || fit === "fits") return "badge-ok";
  if (fit === "too_large") return "badge-err";
  return "badge-warn";
}

function formatBytesMb(bytes) {
  const b = Number(bytes || 0);
  if (!b) return "0 MB";
  if (b >= 1024 ** 3) return `${(b / 1024 ** 3).toFixed(2)} GB`;
  return `${(b / 1024 ** 2).toFixed(1)} MB`;
}

function extractQuantBadge(filename) {
  const raw = String(filename || "");
  if (raw.toLowerCase().endsWith(".onnx")) {
    if (/int8|q8/i.test(raw)) return "INT8 ONNX";
    if (/fp16|f16/i.test(raw)) return "FP16 ONNX";
    return "ONNX";
  }
  const match = raw.match(/(?:^|[-_.])(IQ\d+_[A-Z0-9]+|Q\d+_[A-Z0-9_]+|BF16|F16|MXFP4)(?:[.-]|$)/i);
  return match ? match[1].toUpperCase() : "GGUF";
}

function activeJobFor(jobs, { kind, modelId, repoId, filename }) {
  return (jobs || []).find((j) => {
    if (!ACTIVE_STATUSES.has(j.status)) return false;
    if (kind && j.kind !== kind) return false;
    if (kind === "runtime") return true;
    if (modelId && j.model_id === modelId) return true;
    if (filename && j.filename === filename) return true;
    if (repoId && !j.filename && j.repo_id === repoId) return true;
    return false;
  });
}

function renderActiveJobsStrip(jobs) {
  const strip = $("hf-active-jobs");
  if (!strip) return;
  const active = (jobs || []).filter((j) => ACTIVE_STATUSES.has(j.status));
  strip.classList.toggle("hidden", !active.length);
  if (!active.length) {
    strip.innerHTML = "";
    return;
  }
  strip.innerHTML = `
    <div class="card" style="margin-bottom:12px;border-color:var(--accent);">
      <div class="row-between mb-sm">
        <strong>Active Downloads (${active.length})</strong>
        <span class="muted small">Live transfer progress</span>
      </div>
      ${active
        .map((j) => {
          const pct = Number(j.progress_pct || 0);
          return `
            <div style="padding:6px 0;border-top:1px solid var(--border,#334155);">
              <div class="row-between small">
                <span><code>${esc(j.filename || j.repo_id)}</code> · <strong>${esc(j.status)}</strong></span>
                <div class="row-gap">
                  <span>${formatBytesMb(j.downloaded_bytes)} / ${formatBytesMb(j.total_bytes)} · ${pct.toFixed(1)}% (${esc(j.speed_mb_s || 0)} MB/s)</span>
                  <button type="button" class="btn btn-danger btn-xs" data-hf-cancel="${esc(j.job_id)}">Cancel</button>
                </div>
              </div>
              <div class="score-bar" style="margin-top:4px;"><div class="score-fill score-high" style="width:${Math.min(100, pct)}%;"></div></div>
            </div>
          `;
        })
        .join("")}
    </div>
  `;
}

function renderSearchResults() {
  const box = $("hf-search-results");
  if (!box) return;
  if (!_hfSearchResults.length) {
    box.innerHTML = "";
    return;
  }
  box.innerHTML = `
    <div class="table-wrap mt-sm">
      <table class="data-table">
        <thead>
          <tr><th>Hugging Face Repo</th><th>Stats</th><th>Access</th><th>Action</th></tr>
        </thead>
        <tbody>
          ${_hfSearchResults
            .map((r) => {
              const safeRepoUrl = `https://huggingface.co/${String(r.repo_id || "").split("/").map(encodeURIComponent).join("/")}`;
              const gatedHtml = r.gated
                ? `<span class="badge badge-warn">Gated</span> <a href="${esc(safeRepoUrl)}" target="_blank" rel="noopener noreferrer" class="small">Accept License</a>`
                : '<span class="badge badge-ok">Open</span>';
              return `
                <tr>
                  <td><code>${esc(r.repo_id)}</code></td>
                  <td class="muted small">⬇ ${esc(Number(r.downloads || 0).toLocaleString())} · ❤ ${esc(Number(r.likes || 0).toLocaleString())}</td>
                  <td>${gatedHtml}</td>
                  <td>
                    <button type="button" class="btn btn-primary btn-xs" data-hf-inspect-repo="${esc(r.repo_id)}">Select Quant / Files</button>
                  </td>
                </tr>
              `;
            })
            .join("")}
        </tbody>
      </table>
    </div>
  `;
}

function renderQuantPanel() {
  const panel = $("hf-quant-panel");
  if (!panel) return;
  if (!_hfInspectedRepo) {
    panel.classList.add("hidden");
    panel.innerHTML = "";
    return;
  }
  const jobs = _hfLatestState?.jobs || [];
  const installedSet = new Set((_hfLatestState?.installed_models || []).map((m) => m.filename));
  const activeProv = _hfLatestState?.active_provider || "ollama";
  const activeModel = _hfLatestState?.active_model || "";
  const data = _hfInspectedRepo;
  const files = data.files || [];
  panel.classList.remove("hidden");
  panel.innerHTML = `
    <div class="card mt-sm" style="background:var(--bg-input,rgba(148,163,184,.06));">
      <div class="row-between mb-sm">
        <div>
          <strong>Quantizations in <code>${esc(data.repo_id)}</code></strong>
          ${data.gated ? ` <span class="badge badge-warn">Gated Model · requires token &amp; license acceptance</span>` : ""}
        </div>
        <button type="button" class="btn btn-ghost btn-xs" id="btn-hf-close-quants">Close</button>
      </div>
      ${
        !files.length
          ? '<div class="muted small">No top-level .gguf files found in this repository.</div>'
          : `
            <div class="table-wrap">
              <table class="data-table">
                <thead>
                  <tr><th>Quant</th><th>Filename</th><th>Size</th><th>Hardware Fit</th><th>Action</th></tr>
                </thead>
                <tbody>
                  ${files
                    .map((f) => {
                      const job = activeJobFor(jobs, { kind: "model", repoId: data.repo_id, filename: f.filename });
                      const isInstalled = installedSet.has(f.filename) || (!_hfLatestState && Boolean(f.installed));
                      const isActive =
                        (_hfLatestState ? activeProv === "huggingface" && activeModel === f.filename : Boolean(f.active));
                      let actionHtml = "";
                      if (job) {
                        actionHtml = `<button type="button" class="btn btn-danger btn-xs" data-hf-cancel="${esc(job.job_id)}">Cancel (${Number(job.progress_pct || 0).toFixed(0)}%)</button>`;
                      } else if (isActive) {
                        actionHtml = '<span class="badge badge-ok">ACTIVE</span>';
                      } else if (isInstalled) {
                        actionHtml = `<button type="button" class="btn btn-primary btn-xs" data-hf-activate="${esc(f.filename)}">Use Model</button>`;
                      } else {
                        actionHtml = `<button type="button" class="btn btn-primary btn-xs" data-hf-dl-repo="${esc(data.repo_id)}" data-hf-dl-file="${esc(f.filename)}">Download${f.size_gb ? ` (${esc(f.size_gb)} GB)` : ""}</button>`;
                      }
                      return `
                        <tr>
                          <td><span class="badge">${esc(f.quant)}</span>${f.is_split ? ' <span class="badge badge-warn">Split Shard</span>' : ""}</td>
                          <td><code>${esc(f.filename)}</code></td>
                          <td>${f.size_gb ? `${esc(f.size_gb)} GB` : "—"}</td>
                          <td><span class="badge ${fitBadgeClass(f.fit)}">${esc(f.fit_label)}</span></td>
                          <td>${actionHtml}</td>
                        </tr>
                      `;
                    })
                    .join("")}
                </tbody>
              </table>
            </div>
          `
      }
    </div>
  `;
  $("btn-hf-close-quants")?.addEventListener("click", () => {
    _hfInspectedRepo = null;
    renderQuantPanel();
  });
}

function renderCatalogAndInstalled(data) {
  _hfLatestState = data;
  const rt = data.runtime || {};
  const jobs = data.jobs || [];
  const activeProv = data.active_provider || "ollama";
  const activeModel = data.active_model || "";
  const recBackend = data.recommended_backend || "cpu";

  renderActiveJobsStrip(jobs);

  const rtJob = activeJobFor(jobs, { kind: "runtime" });
  const downloadAllowed = rt.runtime_download_allowed !== false;
  const runtimeBox = $("hf-runtime-summary");
  if (runtimeBox) {
    const provLabel =
      activeProv === "huggingface"
        ? `Built-in Hugging Face (${activeModel || "none"})`
        : activeProv === "magnitude"
          ? `Magnitude (${activeModel || "default"})`
          : `${activeProv} (${activeModel || "default"})`;
    const backendLabel = String(rt.backend || "installed").toUpperCase();
    const backendText = rt.binary_found
      ? `${rt.bundled ? "Bundled " : ""}${backendLabel}${rt.release_tag ? ` · ${rt.release_tag}` : ""}`
      : downloadAllowed
        ? `Not installed (rec: ${String(recBackend).toUpperCase()})`
        : "Not bundled (install llama-server on PATH or use Ollama)";
    runtimeBox.innerHTML = `
      <div class="hw-stat"><div class="label">Active Provider</div><div class="val">${esc(provLabel)}</div></div>
      <div class="hw-stat"><div class="label">Local Engine (llama-server)</div><div class="val">${esc(backendText)}</div></div>
      <div class="hw-stat"><div class="label">Engine Status</div><div class="val">${rt.running ? `Running (${esc(rt.loaded_model || "ready")})` : "Idle / Stopped"}</div></div>
      <div class="hw-stat"><div class="label">Models Folder</div><div class="val truncate" title="${esc(data.models_dir || "")}">${esc(data.models_dir || "")}</div></div>
    `;
  }

  const backendSel = $("hf-runtime-backend");
  if (backendSel) {
    backendSel.classList.toggle("hidden", !downloadAllowed);
    if (!_hfBackendUserPicked && !rt.binary_found) {
      backendSel.value = "auto";
    }
  }

  const installBtn = $("btn-hf-install-runtime");
  if (installBtn) {
    const hideInGeneralReady = Boolean(rt.binary_found && !rtJob);
    installBtn.classList.toggle("hidden", !downloadAllowed);
    installBtn.classList.toggle("dev-only", hideInGeneralReady);
    installBtn.disabled = Boolean(rtJob) || !downloadAllowed;
    if (rtJob) {
      installBtn.textContent = `Installing (${Number(rtJob.progress_pct || 0).toFixed(0)}%)...`;
    } else if (rt.binary_found) {
      installBtn.innerHTML =
        '<span class="general-only">Engine Ready</span><span class="dev-only">Switch / Reinstall Engine</span>';
    } else {
      installBtn.innerHTML = `<span class="general-only">Prepare Engine</span><span class="dev-only">Install Engine (${esc(String(recBackend).toUpperCase())} rec.)</span>`;
    }
  }
  $("btn-hf-stop-runtime")?.classList.toggle("hidden", !rt.running);
  $("btn-hf-use-ollama")?.classList.toggle("hidden", activeProv === "ollama");

  const tokenBadge = $("hf-token-status");
  if (tokenBadge) {
    const hasTok = Boolean(data.has_hf_token);
    tokenBadge.textContent = hasTok ? "Token Saved" : "Public Models Only";
    tokenBadge.className = `badge ${hasTok ? "badge-ok" : ""}`;
  }
  $("btn-hf-clear-token")?.classList.toggle("hidden", !data.has_hf_token);

  const rtProg = $("hf-runtime-progress");
  if (rtProg) {
    if (rtJob) {
      rtProg.classList.remove("hidden");
      const pct = Number(rtJob.progress_pct || 0);
      rtProg.innerHTML = `
        <div class="row-between small">
          <span>${esc(rtJob.status === "extracting" ? "Extracting llama-server & runtime DLLs..." : `Downloading ${rtJob.filename || "llama-server"}`)}</span>
          <span>${pct.toFixed(1)}% · ${esc(rtJob.speed_mb_s || 0)} MB/s</span>
        </div>
        <div class="score-bar" style="margin-top:6px;"><div class="score-fill score-high" style="width:${Math.min(100, pct)}%;"></div></div>
      `;
    } else {
      rtProg.classList.add("hidden");
      rtProg.innerHTML = "";
    }
  }

  const grid = $("hf-catalog-grid");
  if (grid) {
    const catalog = data.catalog || [];
    const pick =
      catalog.find((m) => m.fit === "recommended") ||
      catalog.find((m) => m.fit === "fits") ||
      catalog[0];
    let bestPickEl = $("hf-best-pick");
    if (!bestPickEl && grid.parentElement) {
      bestPickEl = document.createElement("div");
      bestPickEl.id = "hf-best-pick";
      bestPickEl.className = "mb-sm";
      grid.parentElement.insertBefore(bestPickEl, grid);
    }
    if (bestPickEl) {
      const bp = data.brain_picks || {};
      const renderBrainAction = (item, primaryLabel) => {
        if (!item) return "";
        const j = activeJobFor(jobs, {
          kind: "model",
          modelId: item.id,
          repoId: item.repo_id,
          filename: item.filename,
        });
        if (j) {
          return `<button type="button" class="btn btn-danger btn-xs" data-hf-cancel="${esc(j.job_id)}">Cancel (${Number(j.progress_pct || 0).toFixed(0)}%)</button>`;
        }
        if (item.active) return '<span class="badge badge-ok">ACTIVE IN CHAT</span>';
        if (item.installed) return `<button type="button" class="btn btn-primary btn-xs" data-hf-activate="${esc(item.filename)}">${esc(primaryLabel)}</button>`;
        if (item.status === "in_training" || item.downloadable === false) {
          return '<span class="badge badge-warn">In Training · Coming Soon</span>';
        }
        return `<button type="button" class="btn btn-primary btn-xs" data-hf-download-id="${esc(item.id)}">Download (${esc(item.size_gb)} GB)</button>`;
      };
      const slots = [
        { role: "Fast & Light", sub: "Quickest replies & low memory", item: bp.fast, badgeCls: "", highlight: false },
        { role: "Best Pick for Your PC", sub: "Balanced intelligence & speed", item: bp.balanced || pick, badgeCls: "badge-ok", highlight: true },
        { role: "Deep Thinker", sub: "Maximum accuracy & multi-step synthesis", item: bp.deep, badgeCls: "badge-warn", highlight: false },
      ].filter((s) => Boolean(s.item));

      if (slots.length) {
        const tierSummary = bp.tier_label
          ? `<div class="row-between wrap mb-sm"><span class="small"><strong>Your PC Tier:</strong> ${esc(bp.tier_label)}</span><span class="muted small">${esc(bp.hardware_summary || "")}</span></div>`
          : "";
        bestPickEl.innerHTML = `
          ${tierSummary}
          <div class="brain-picker-grid" style="margin-bottom:14px;">
            ${slots
              .map((s) => {
                const it = s.item;
                const actionHtml = renderBrainAction(it, s.highlight ? "Use Recommended Model" : "Use Model");
                return `
                  <div class="brain-card${s.highlight ? " brain-card-recommended" : ""}">
                    <div class="row-between">
                      <span class="badge ${s.badgeCls}">${esc(s.role)}</span>
                      <span class="badge">${esc(it.size_gb)} GB</span>
                    </div>
                    <strong>${esc(it.name)}</strong>
                    <div class="muted small">${esc(s.sub)}${it.is_moe ? " · MoE hybrid" : ""}${it.mmproj_filename ? " · Vision ready" : ""}</div>
                    <div class="small muted">${esc(it.fit_label || "")}</div>
                    <div class="mt-sm">${actionHtml}</div>
                  </div>
                `;
              })
              .join("")}
          </div>
        `;
      } else {
        bestPickEl.innerHTML = "";
      }
    }
    grid.innerHTML = catalog
      .map((m) => {
        const job = activeJobFor(jobs, {
          kind: "model",
          modelId: m.id,
          repoId: m.repo_id,
          filename: m.filename,
        });
        const caps = (m.capabilities || []).map((c) => `<span class="badge">${esc(c)}</span>`).join(" ");
        let progressHtml = "";
        if (job) {
          const pct = Number(job.progress_pct || 0);
          progressHtml = `
            <div class="mt-sm">
              <div class="row-between small muted">
                <span>${esc(job.status)} · ${formatBytesMb(job.downloaded_bytes)} / ${formatBytesMb(job.total_bytes)}</span>
                <span>${pct.toFixed(1)}% (${esc(job.speed_mb_s || 0)} MB/s)</span>
              </div>
              <div class="score-bar" style="margin-top:4px;"><div class="score-fill score-high" style="width:${Math.min(100, pct)}%;"></div></div>
            </div>
          `;
        }

        let actionsHtml = "";
        if (job) {
          actionsHtml = `<button type="button" class="btn btn-danger btn-xs" data-hf-cancel="${esc(job.job_id)}">Cancel Download</button>`;
        } else if (m.installed) {
          actionsHtml = `
            ${
              m.active
                ? '<span class="badge badge-ok">ACTIVE IN CHAT</span>'
                : `<button type="button" class="btn btn-primary btn-xs" data-hf-activate="${esc(m.filename)}">Use Model</button>`
            }
            <button type="button" class="btn btn-danger btn-xs" data-hf-delete="${esc(m.filename)}">Delete</button>
          `;
        } else if (m.status === "in_training" || m.downloadable === false) {
          actionsHtml = `<span class="badge badge-warn">In Training · Coming Soon</span>`;
        } else {
          actionsHtml = `<button type="button" class="btn btn-primary btn-xs" data-hf-download-id="${esc(m.id)}">Download (${esc(m.size_gb)} GB)</button>`;
        }

        return `
          <div class="card" style="margin:0;">
            <div class="row-between mb-sm">
              <strong>${esc(m.name)}</strong>
              <span class="badge ${fitBadgeClass(m.fit)}">${esc(m.fit_label)}</span>
            </div>
            <div class="muted small mb-sm">${esc(m.description)}</div>
            <div class="row-gap small muted mb-sm" style="flex-wrap:wrap;">
              <span class="badge">${esc(m.quant)}</span>
              <span class="badge">${esc(m.size_gb)} GB</span>
              <span class="badge">${esc(m.license)}</span>
              ${caps}
            </div>
            <div class="small muted truncate" title="${esc(`${m.repo_id}/${m.filename}`)}">${esc(m.repo_id)}</div>
            ${progressHtml}
            <div class="row-gap mt-sm">${actionsHtml}</div>
          </div>
        `;
      })
      .join("");
  }

  renderQuantPanel();

  const installed = data.installed_models || [];
  const countBadge = $("hf-downloaded-count");
  if (countBadge) {
    const totalBytes = installed.reduce(
      (sum, m) => sum + (Number(m.size_bytes || 0) || Math.round(Number(m.size_gb || 0) * 1024 ** 3)),
      0
    );
    const label = `${installed.length} model${installed.length === 1 ? "" : "s"}`;
    countBadge.textContent = installed.length && totalBytes ? `${label} · ${formatBytesMb(totalBytes)}` : label;
    countBadge.className = `badge ${installed.length ? "badge-ok" : ""}`;
  }

  const tbody = $("hf-installed-body");
  if (tbody) {
    if (!installed.length) {
      const colSpan = appState.uiMode === "developer" ? 4 : 3;
      tbody.innerHTML =
        `<tr><td colspan="${colSpan}" class="muted small">No local .gguf models downloaded yet. Download one below to run offline even if Ollama stops.</td></tr>`;
    } else {
      tbody.innerHTML = installed
        .map((m) => {
          const isActive = activeProv === "huggingface" && activeModel === m.filename;
          const quantTag = extractQuantBadge(m.filename);
          const sizeLabel = m.size_bytes ? formatBytesMb(m.size_bytes) : `${esc(m.size_gb)} GB`;
          return `
            <tr>
              <td>
                <code>${esc(m.filename)}</code>
                <span class="badge">${esc(quantTag)}</span>
                ${isActive ? '<span class="badge badge-ok">ACTIVE IN CHAT</span>' : ""}
              </td>
              <td>${esc(sizeLabel)}</td>
              <td class="muted small truncate dev-only" title="${esc(m.path)}">${esc(m.path)}</td>
              <td><div class="row-gap">
                ${
                  isActive
                    ? ""
                    : `<button type="button" class="btn btn-primary btn-xs" data-hf-activate="${esc(m.filename)}">Use in Chat</button>`
                }
                <button type="button" class="btn btn-danger btn-xs" data-hf-delete="${esc(m.filename)}">Delete</button>
              </div></td>
            </tr>
          `;
        })
        .join("");
    }
  }
}

function syncJobPolling(jobs) {
  const hasActive = (jobs || []).some((j) => ACTIVE_STATUSES.has(j.status));
  const shouldPoll = hasActive && appState.activeView === "models" && !document.hidden;
  if (shouldPoll && !_hfPollTimer) {
    _hfPollTimer = setInterval(async () => {
      if (_hfPollInFlight || appState.activeView !== "models" || document.hidden) {
        if (appState.activeView !== "models" || document.hidden) stopJobPolling();
        return;
      }
      _hfPollInFlight = true;
      try {
        const res = await apiJson("/api/hf/jobs");
        const nextJobs = res.jobs || [];
        const stillRunning = nextJobs.some((j) => ACTIVE_STATUSES.has(j.status));
        if (_hfLatestState) {
          _hfLatestState.jobs = nextJobs;
          renderCatalogAndInstalled(_hfLatestState);
        }
        if (!stillRunning) {
          stopJobPolling();
          const finished = nextJobs[0];
          if (finished?.status === "completed") {
            showToast(
              finished.kind === "runtime"
                ? `Installed llama-server (${String(finished.backend || "").toUpperCase()})`
                : `Downloaded ${finished.filename}`,
              "ok"
            );
          } else if (finished?.status === "failed") {
            showToast(finished.error || "Download failed", "err", 5500);
          }
          await loadHfModelsView();
          emit("app:refresh");
        }
      } catch {
        stopJobPolling();
      } finally {
        _hfPollInFlight = false;
      }
    }, 1000);
  } else if (!shouldPoll) {
    stopJobPolling();
  }
}

async function refreshMagnitudeStatus() {
  const badge = $("magnitude-status-badge");
  const urlEl = $("magnitude-base-url");
  const keyEl = $("magnitude-api-key");
  const msgEl = $("magnitude-connect-msg");
  if (!badge) return;
  try {
    const res = await apiJson("/api/providers/magnitude/status");
    if (urlEl && !urlEl.dataset.dirty) {
      urlEl.value = res.base_url || "http://127.0.0.1:10100/inference/v1";
    }
    if (keyEl) {
      keyEl.placeholder = res.has_api_key
        ? "Saved (leave blank to keep)"
        : "Network Key (optional, from Magnitude)";
    }
    if (res.ok) {
      const count = Number(res.model_count || 0);
      badge.textContent = res.active ? `Active · ${count} models` : `Ready · ${count} models`;
      badge.className = "badge badge-ok";
      if (msgEl) {
        const sample = (res.models || []).slice(0, 3).join(", ");
        msgEl.textContent = count
          ? `Magnitude server ready (${count} model${count === 1 ? "" : "s"}${sample ? `: ${sample}` : ""}).`
          : "Magnitude server reachable (no models loaded yet).";
      }
    } else {
      badge.textContent = res.active ? "Active · Offline" : "Offline (Optional)";
      badge.className = `badge ${res.active ? "badge-warn" : ""}`.trim();
      if (msgEl) {
        msgEl.textContent =
          "Optional external engine for running large / MoE models across VRAM + RAM + NVMe SSD.";
      }
    }
  } catch {
    badge.textContent = "Offline (Optional)";
    badge.className = "badge";
  }
}

async function loadHfModelsView() {
  void refreshMagnitudeStatus();
  try {
    const data = await apiJson("/api/hf/catalog");
    renderCatalogAndInstalled(data);
    syncJobPolling(data.jobs || []);
  } catch (err) {
    showToast(err.message || "Failed to load Hugging Face catalog", "err");
  }
}

export function registerModelsView() {
  registerView({
    id: "models",
    label: "Models (HF)",
    generalLabel: "AI Models",
    icon: "M",
    iconHtml: icon("download"),
    order: 24,
    onActivate: () => loadHfModelsView(),
    render: (panel) => {
      panel.innerHTML = `
        <header class="topbar">
          <h2><span class="general-only">AI Models</span><span class="dev-only">Built-in Hugging Face Models (GGUF)</span></h2>
          <div class="topbar-group">
            <select id="hf-runtime-backend" class="dev-only" aria-label="Acceleration Backend" title="Choose GPU/CPU engine build">
              <option value="auto">Auto Backend</option>
              <option value="cuda">CUDA (NVIDIA GPU)</option>
              <option value="vulkan">Vulkan (AMD / Intel / NVIDIA)</option>
              <option value="cpu">CPU Only</option>
            </select>
            <button type="button" class="btn btn-primary btn-sm" id="btn-hf-install-runtime"><span class="general-only">Prepare Engine</span><span class="dev-only">Install Engine</span></button>
            <button type="button" class="btn btn-ghost btn-sm hidden" id="btn-hf-stop-runtime"><span class="general-only">Pause Engine</span><span class="dev-only">Stop Engine (Free VRAM)</span></button>
            <button type="button" class="btn btn-ghost btn-sm hidden" id="btn-hf-use-ollama">Switch Back to Ollama</button>
            <button type="button" class="btn btn-ghost btn-sm" id="btn-hf-refresh">${icon("refresh")} Refresh</button>
          </div>
        </header>

        <div class="view-scroll">
          <div id="hf-active-jobs" class="hidden"></div>
          <div id="hf-runtime-progress" class="card hidden mb-sm"></div>

          <div class="card dev-only mb-sm">
            <div class="row-between mb-sm">
              <h3>Local Engine &amp; Active Provider</h3>
              <span class="muted small">Local llama-server or Ollama</span>
            </div>
            <div id="hf-runtime-summary" class="hw-grid">Loading runtime status...</div>
          </div>

          <div class="card mt-md dev-only" id="magnitude-connect-card">
            <div class="row-between mb-sm wrap">
              <div>
                <h3>Magnitude Local Engine</h3>
                <span class="muted small">Run large / MoE models across GPU VRAM + RAM + NVMe SSD (optional external local engine)</span>
              </div>
              <span class="badge" id="magnitude-status-badge">Checking...</span>
            </div>
            <form id="magnitude-connect-form" class="row-gap" style="flex-wrap:wrap;">
              <input type="text" id="magnitude-base-url" placeholder="http://127.0.0.1:10100/inference/v1" value="http://127.0.0.1:10100/inference/v1" style="flex:2;min-width:230px;" required>
              <input type="password" id="magnitude-api-key" placeholder="Network Key (optional, from Magnitude)" style="flex:1.5;min-width:200px;">
              <button type="submit" class="btn btn-primary btn-sm" id="btn-magnitude-connect">Connect Magnitude</button>
            </form>
            <div id="magnitude-connect-msg" class="muted small mt-xs">Optional external engine for running large / MoE models across VRAM + RAM + NVMe SSD.</div>
          </div>

          <div class="card" id="hf-downloaded-section">
            <div class="row-between mb-sm wrap">
              <div class="row-gap" style="align-items:center;">
                <h3><span class="general-only">Your Models</span><span class="dev-only">Downloaded Local Models</span></h3>
                <span class="badge" id="hf-downloaded-count">0 models</span>
              </div>
              <div class="row-gap" style="align-items:center;">
                <span class="muted small">Stored offline on this device</span>
                <button type="button" class="btn btn-ghost btn-xs" id="btn-hf-jump-catalog">Browse Catalog</button>
              </div>
            </div>
            <div class="table-wrap mt-sm">
              <table class="data-table">
                <thead>
                  <tr><th><span class="general-only">Model</span><span class="dev-only">Filename</span></th><th>Size</th><th class="dev-only">Path</th><th>Actions</th></tr>
                </thead>
                <tbody id="hf-installed-body"></tbody>
              </table>
            </div>
          </div>

          <div class="card mt-md dev-only">
            <div class="row-between mb-sm">
              <div>
                <h3>Hugging Face Access Token (For Gated Models)</h3>
                <span class="muted small">Needed for gated repos like Meta Llama or Google Gemma after accepting their HF license</span>
              </div>
              <span class="badge" id="hf-token-status">Public Models Only</span>
            </div>
            <form id="hf-token-form" class="row-gap" style="flex-wrap:wrap;">
              <input type="password" id="hf-token-input" placeholder="hf_..." style="flex:2;min-width:240px;">
              <button type="submit" class="btn btn-primary btn-sm" id="btn-hf-save-token">Save &amp; Verify Token</button>
              <button type="button" class="btn btn-danger btn-sm hidden" id="btn-hf-clear-token">Clear Token</button>
            </form>
          </div>

          <div class="card mt-md" id="hf-catalog-section">
            <div class="row-between mb-sm wrap">
              <div>
                <h3>Recommended Models</h3>
                <span class="muted small"><span class="general-only">Matched to your hardware and private offline after download</span><span class="dev-only">Auto-fit 8-tier GGUF catalog (multi-GPU &amp; MoE offload)</span></span>
              </div>
              <button type="button" class="btn btn-ghost btn-xs dev-only" id="btn-hf-check-catalog">${icon("refresh")} Check Catalog Updates</button>
            </div>
            <div id="hf-catalog-grid" class="form-grid" style="grid-template-columns:repeat(auto-fit,minmax(270px,1fr));gap:12px;"></div>
            <div class="row-between mt-sm general-only">
              <span class="muted small">Looking for custom Hugging Face repos or quantization controls?</span>
              <button type="button" class="btn btn-ghost btn-xs" id="btn-models-open-dev">Switch Mode in Settings</button>
            </div>
          </div>

          <div class="card mt-md dev-only">
            <div class="row-between mb-sm">
              <h3>Search Hugging Face Hub (Live GGUF) &amp; Quant Selector</h3>
              <span class="muted small">Search any model or inspect all quantizations (Q4_K_M, Q5_K_M, Q8_0) before downloading</span>
            </div>
            <form id="hf-search-form" class="row-gap" style="flex-wrap:wrap;">
              <input type="text" id="hf-search-input" placeholder="Search HF Hub GGUF (e.g. Qwen3, Llama-3.2, Gemma-3, DeepSeek)..." style="flex:2;min-width:240px;" required>
              <button type="submit" class="btn btn-primary">Search HF Hub</button>
            </form>
            <div id="hf-search-results"></div>
            <form id="hf-custom-form" class="row-gap mt-sm" style="flex-wrap:wrap;">
              <input type="text" id="hf-custom-repo" placeholder="Or enter exact owner/repo (e.g. Qwen/Qwen3-4B-GGUF)" style="flex:2;min-width:220px;" required>
              <input type="text" id="hf-custom-file" placeholder="Optional .gguf filename (leave blank to auto-pick Q4_K_M)" style="flex:2;min-width:220px;">
              <button type="button" class="btn btn-ghost" id="btn-hf-inspect-direct">Inspect Quants</button>
              <button type="submit" class="btn btn-primary">Download GGUF</button>
            </form>
            <div id="hf-quant-panel" class="hidden"></div>
          </div>
        </div>
      `;

      const openQuantSelector = async (repoId) => {
        const cleaned = String(repoId || "").trim();
        if (!cleaned) {
          showToast("Enter an owner/repo first.", "err");
          return;
        }
        try {
          const data = await apiJson(`/api/hf/repo-files?repo_id=${encodeURIComponent(cleaned)}`);
          _hfInspectedRepo = data;
          renderQuantPanel();
        } catch (err) {
          showToast(err.message || "Failed to inspect repository files", "err", 4500);
        }
      };

      const startModelDownload = async (payload, toastLabel) => {
        try {
          await apiJson("/api/hf/download", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload),
          });
          showToast(toastLabel, "info");
          await loadHfModelsView();
        } catch (err) {
          showToast(err.message || "Download failed", "err");
        }
      };

      const activateModel = async (filename, triggerBtn = null) => {
        if (triggerBtn?.disabled) return;
        const prevText = triggerBtn?.textContent || "Use Model";
        if (triggerBtn) {
          triggerBtn.disabled = true;
          triggerBtn.textContent = "Starting...";
        }
        try {
          const isOnnx = String(filename || "").toLowerCase().endsWith(".onnx");
          if (!isOnnx && _hfLatestState && !_hfLatestState.runtime?.binary_found) {
            showToast("Install llama-server above before chatting with GGUF models.", "info");
          }
          const res = await apiJson("/api/hf/activate", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ filename, start_server: true }),
          });
          if (res.server_error) {
            showToast(`Activated ${filename}, engine note: ${res.server_error}`, "err", 5000);
          } else if (isOnnx) {
            showToast(`Activated ${filename} (built-in ONNX Runtime)`, "ok");
          } else {
            showToast(`Switched active provider to Hugging Face (${filename})`, "ok");
          }
          await loadHfModelsView();
          emit("app:refresh");
        } catch (err) {
          showToast(err.message || "Failed to activate model", "err");
        } finally {
          if (triggerBtn && triggerBtn.isConnected) {
            triggerBtn.disabled = false;
            triggerBtn.textContent = prevText;
          }
        }
      };

      const deleteModel = async (filename) => {
        if (!confirm(`Delete downloaded model '${filename}' from disk?`)) return;
        try {
          await apiJson(`/api/hf/models/${encodeURIComponent(filename)}`, { method: "DELETE" });
          showToast(`Deleted ${filename}`, "ok");
          await loadHfModelsView();
          emit("app:refresh");
        } catch (err) {
          showToast(err.message || "Delete failed", "err");
        }
      };

      $("hf-runtime-backend")?.addEventListener("change", () => {
        _hfBackendUserPicked = true;
      });

      $("btn-hf-refresh")?.addEventListener("click", () => loadHfModelsView());
      $("btn-hf-check-catalog")?.addEventListener("click", async () => {
        try {
          const res = await apiJson("/api/hf/catalog/refresh", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({}),
          });
          showToast(
            `Catalog up to date (${res.count || 0} models · ${res.updated_at || "built-in"})`,
            "ok"
          );
          await loadHfModelsView();
        } catch (err) {
          showToast(err.message || "Catalog check failed", "err");
        }
      });
      $("btn-models-open-dev")?.addEventListener("click", () => navigate("settings"));
      $("btn-hf-jump-catalog")?.addEventListener("click", () => {
        $("hf-catalog-section")?.scrollIntoView({ behavior: "smooth", block: "start" });
      });

      $("btn-hf-install-runtime")?.addEventListener("click", async () => {
        const backend = $("hf-runtime-backend")?.value || "auto";
        const isReinstall = Boolean(_hfLatestState?.runtime?.binary_found);
        try {
          const res = await apiJson("/api/hf/runtime/install", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ backend, force: isReinstall }),
          });
          if (res.already_installed) {
            showToast("llama-server is already installed", "ok");
          } else {
            showToast(`Downloading prebuilt llama-server (${backend.toUpperCase()})...`, "info");
          }
          await loadHfModelsView();
        } catch (err) {
          showToast(err.message || "Runtime install failed", "err");
        }
      });

      $("btn-hf-stop-runtime")?.addEventListener("click", async () => {
        try {
          await apiJson("/api/hf/runtime/stop", { method: "POST" });
          showToast("Stopped local llama-server engine", "ok");
          await loadHfModelsView();
        } catch (err) {
          showToast(err.message || "Failed to stop engine", "err");
        }
      });

      $("btn-hf-use-ollama")?.addEventListener("click", async () => {
        try {
          await apiJson("/api/hf/runtime/stop", { method: "POST" }).catch(() => null);
          const patchPayload = { provider: "ollama" };
          const curModel = String(_hfLatestState?.active_model || appState.activeModel || "");
          const ollamaRes = await apiJson(
            "/api/models?provider=ollama&include_capabilities=false"
          ).catch(() => ({ models: [] }));
          const available = (ollamaRes.models || []).map((m) => m.name).filter(Boolean);
          if (!curModel || !available.includes(curModel)) {
            const nonEmbed = available.find((n) => !/embed|bge|minilm/i.test(n));
            patchPayload.llm_model = nonEmbed || available[0] || "qwen3.5:4b";
          }
          await apiJson("/api/settings", {
            method: "PATCH",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(patchPayload),
          });
          showToast("Switched active provider back to Ollama", "ok");
          await loadHfModelsView();
          emit("app:refresh");
        } catch (err) {
          showToast(err.message || "Could not switch back to Ollama", "err");
        }
      });

      $("magnitude-base-url")?.addEventListener("input", () => {
        const urlEl = $("magnitude-base-url");
        if (urlEl) urlEl.dataset.dirty = "1";
      });

      $("magnitude-connect-form")?.addEventListener("submit", async (e) => {
        e.preventDefault();
        const urlEl = $("magnitude-base-url");
        const keyEl = $("magnitude-api-key");
        const btn = $("btn-magnitude-connect");
        const msgEl = $("magnitude-connect-msg");
        const baseUrl = (urlEl?.value || "http://127.0.0.1:10100/inference/v1").trim();
        const apiKey = keyEl?.value?.trim() || "";
        if (!baseUrl) {
          showToast("Enter the Magnitude OpenAI-compatible Base URL first.", "err");
          return;
        }
        const prevText = btn?.textContent || "Connect Magnitude";
        if (btn) {
          btn.disabled = true;
          btn.textContent = "Probing...";
        }
        try {
          const testBody = {
            provider: "magnitude",
            magnitude_base_url: baseUrl,
          };
          if (apiKey) testBody.magnitude_api_key = apiKey;
          const res = await apiJson("/api/providers/test", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(testBody),
          });
          if (!res.ok) {
            const reason = res.error || "Connection refused";
            if (msgEl) {
              msgEl.textContent = `Magnitude server not reachable at ${baseUrl}. Start Magnitude locally and try again (${reason}).`;
            }
            showToast(`Magnitude server not reachable at ${baseUrl}.`, "err", 4500);
            return;
          }
          const patchPayload = {
            provider: "magnitude",
            magnitude_base_url: baseUrl,
          };
          if (apiKey) patchPayload.magnitude_api_key = apiKey;
          if (Array.isArray(res.models) && res.models.length && res.models[0]) {
            patchPayload.llm_model = res.models[0];
          }
          await apiJson("/api/settings", {
            method: "PATCH",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(patchPayload),
          });
          if (keyEl) keyEl.value = "";
          if (urlEl) delete urlEl.dataset.dirty;
          showToast("Connected to Magnitude", "ok");
          emit("app:refresh");
          await loadHfModelsView();
        } catch (err) {
          showToast(err.message || "Failed to connect to Magnitude", "err");
        } finally {
          if (btn && btn.isConnected) {
            btn.disabled = false;
            btn.textContent = prevText;
          }
        }
      });

      $("hf-token-form")?.addEventListener("submit", async (e) => {
        e.preventDefault();
        const tok = $("hf-token-input").value.trim();
        if (!tok) {
          showToast("Paste your Hugging Face token first.", "err");
          return;
        }
        try {
          const res = await apiJson("/api/hf/token", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ token: tok, verify: true }),
          });
          $("hf-token-input").value = "";
          showToast(
            res.username ? `Verified & saved HF token (@${res.username})` : "Verified & saved HF token",
            "ok"
          );
          await loadHfModelsView();
        } catch (err) {
          showToast(err.message || "Failed to verify HF token", "err");
        }
      });

      $("btn-hf-clear-token")?.addEventListener("click", async () => {
        try {
          await apiJson("/api/hf/token", { method: "DELETE" });
          showToast("Cleared saved HF token", "ok");
          await loadHfModelsView();
        } catch (err) {
          showToast(err.message || "Failed to clear HF token", "err");
        }
      });

      $("hf-search-form")?.addEventListener("submit", async (e) => {
        e.preventDefault();
        const q = $("hf-search-input").value.trim();
        if (!q) return;
        try {
          const res = await apiJson(`/api/hf/search?q=${encodeURIComponent(q)}&limit=12`);
          _hfSearchResults = res.results || [];
          renderSearchResults();
          if (!_hfSearchResults.length) {
            showToast(`No GGUF repos matched '${q}'`, "info");
          }
        } catch (err) {
          showToast(err.message || "Hugging Face search failed", "err");
        }
      });

      $("btn-hf-inspect-direct")?.addEventListener("click", () => {
        void openQuantSelector($("hf-custom-repo").value);
      });

      $("hf-custom-form")?.addEventListener("submit", async (e) => {
        e.preventDefault();
        const repoId = $("hf-custom-repo").value.trim();
        const filename = $("hf-custom-file").value.trim();
        if (!repoId) return;
        await startModelDownload(
          { repo_id: repoId, filename: filename || null },
          `Started download from ${repoId}`
        );
        $("hf-custom-file").value = "";
      });

      panel.addEventListener("click", async (e) => {
        const inspectBtn = e.target.closest("[data-hf-inspect-repo]");
        if (inspectBtn) {
          await openQuantSelector(inspectBtn.dataset.hfInspectRepo);
          return;
        }
        const dlSpecificBtn = e.target.closest("[data-hf-dl-repo]");
        if (dlSpecificBtn) {
          const repoId = dlSpecificBtn.dataset.hfDlRepo;
          const filename = dlSpecificBtn.dataset.hfDlFile;
          await startModelDownload(
            { repo_id: repoId, filename },
            `Started download: ${filename}`
          );
          return;
        }
        const dlBtn = e.target.closest("[data-hf-download-id]");
        if (dlBtn) {
          await startModelDownload(
            { model_id: dlBtn.dataset.hfDownloadId },
            "Started model download"
          );
          return;
        }
        const cancelBtn = e.target.closest("[data-hf-cancel]");
        if (cancelBtn) {
          try {
            await apiJson(`/api/hf/jobs/${encodeURIComponent(cancelBtn.dataset.hfCancel)}`, {
              method: "DELETE",
            });
            showToast("Cancelling download...", "info");
            await loadHfModelsView();
          } catch (err) {
            showToast(err.message || "Cancel failed", "err");
          }
          return;
        }
        const actBtn = e.target.closest("[data-hf-activate]");
        if (actBtn) {
          await activateModel(actBtn.dataset.hfActivate, actBtn);
          return;
        }
        const delBtn = e.target.closest("[data-hf-delete]");
        if (delBtn) {
          await deleteModel(delBtn.dataset.hfDelete);
        }
      });

      on("view:changed", (viewId) => {
        if (viewId !== "models") {
          stopJobPolling();
        } else if (_hfLatestState?.jobs) {
          syncJobPolling(_hfLatestState.jobs);
        }
      });

      if (!_hfVisibilityBound) {
        _hfVisibilityBound = true;
        document.addEventListener("visibilitychange", () => {
          if (document.hidden || appState.activeView !== "models") {
            stopJobPolling();
          } else if (_hfLatestState?.jobs) {
            syncJobPolling(_hfLatestState.jobs);
          }
        });
      }

      on("app:state-synced", () => {
        if (appState.activeView === "models") {
          void loadHfModelsView();
        }
      });
    },
  });
}
