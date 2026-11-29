import { $, apiJson, esc, showToast } from "../core/api.js";
import { icon } from "../core/icons.js";
import { emit, navigate, on, registerView } from "../core/registry.js";

function downloadText(filename, content, mimeType) {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

export function registerEnterpriseView() {
  let _refreshFn = null;
  registerView({
    id: "enterprise",
    label: "Templates & Admin",
    icon: "🛡️",
    iconHtml: icon("shield"),
    order: 45,
    devOnly: true,
    onActivate: () => _refreshFn && _refreshFn(),
    render: (panel) => {
      panel.innerHTML = `
        <header class="topbar">
          <h2>Domain Templates, Windows Integration, Updates & Compliance</h2>
          <button type="button" class="btn btn-ghost" id="btn-refresh-admin">Refresh All</button>
        </header>

        <div class="card">
          <div class="row-between mb-sm">
            <h3>Vertical Domain Templates</h3>
            <span class="badge" id="active-template-badge">Active: general</span>
          </div>
          <div class="grid-2" id="templates-grid"></div>
        </div>

        <div class="grid-2">
          <div class="card">
            <h3>Windows Shell Integration</h3>
            <p class="muted small">User-scope (HKCU) integration — no Administrator elevation required.</p>
            <div class="mt-sm" style="display:flex;flex-direction:column;gap:8px;">
              <label class="toggle-row">
                <span class="toggle-copy">
                  <span class="toggle-title">Explorer Right-Click Context Menu</span>
                  <span class="toggle-desc">Adds "Add to Nullis" for folders &amp; supported files</span>
                </span>
                <span class="toggle-switch">
                  <input type="checkbox" id="chk-win-ctx-menu">
                  <span class="toggle-slider"></span>
                </span>
              </label>
              <label class="toggle-row">
                <span class="toggle-copy">
                  <span class="toggle-title">Launch on Windows Login</span>
                  <span class="toggle-desc">Starts Nullis &amp; background watcher automatically</span>
                </span>
                <span class="toggle-switch">
                  <input type="checkbox" id="chk-win-autostart">
                  <span class="toggle-slider"></span>
                </span>
              </label>
            </div>
            <div class="row-gap mt-sm">
              <button type="button" class="btn btn-primary" id="btn-save-win-int">Apply Windows Settings</button>
              <span class="muted small" id="win-int-status">Checking...</span>
            </div>
          </div>

          <div class="card">
            <h3>Built-In Auto-Updater (GitHub Releases)</h3>
            <div class="form-grid">
              <label>GitHub Repository (<code>owner/repo</code>)
                <input type="text" id="update-repo-input" placeholder="SiddhantRattu/Nullis">
              </label>
            </div>
            <div class="row-gap mt-sm">
              <button type="button" class="btn btn-primary" id="btn-check-updates">Check for Updates</button>
              <span class="muted small" id="update-status">Checks GitHub Releases API + SHA256SUMS.txt</span>
            </div>
            <div class="muted small mt-sm" id="update-details"></div>
          </div>
        </div>

        <div class="grid-2">
          <div class="card">
            <div class="row-between mb-sm">
              <h3>Open-Core Edition & License</h3>
              <span class="badge" id="license-tier-badge">community</span>
            </div>
            <div class="hw-stat mb-sm">
              <div class="label" id="license-org">Open Source Community</div>
              <div class="val small" id="license-features">hybrid_rag · onnx_reranker · batch_extract</div>
            </div>
            <div class="row-gap">
              <input type="text" id="license-key-input" placeholder="Paste Ed25519 license key (NULLIS2....) or leave blank for Community">
              <button type="button" class="btn btn-primary" id="btn-activate-license">Activate</button>
              <button type="button" class="btn btn-ghost" id="btn-clear-license">Community</button>
            </div>
          </div>

          <div class="card">
            <div class="row-between mb-sm">
              <h3>Audit Trail Integrity</h3>
              <span class="badge" id="audit-integrity-badge">Checking...</span>
            </div>
            <p class="muted small">Every upload, deletion, chat, extraction, and export is SHA-256 hash-chained in SQLite.</p>
            <div class="row-gap wrap mt-sm">
              <button type="button" class="btn btn-ghost" id="btn-verify-audit">Verify Chain</button>
              <button type="button" class="btn btn-primary" id="btn-export-audit-csv">Export CSV</button>
              <button type="button" class="btn btn-ghost" id="btn-export-audit-json">Export JSON</button>
            </div>
          </div>
        </div>

        <div class="card">
          <h3>Recent Audit Events</h3>
          <div class="md-table-wrap">
            <table class="data-table">
              <thead>
                <tr>
                  <th>ID</th>
                  <th>Timestamp</th>
                  <th>Action</th>
                  <th>Workspace</th>
                  <th>Details</th>
                  <th>Entry Hash</th>
                </tr>
              </thead>
              <tbody id="audit-events-body"></tbody>
            </table>
          </div>
        </div>
      `;

      let templatesCache = [];

      const loadTemplates = async () => {
        const data = await apiJson("/api/templates");
        const activeId = data.active_template || "general";
        templatesCache = data.templates || [];
        $("active-template-badge").textContent = `Active: ${activeId}`;

        const grid = $("templates-grid");
        grid.innerHTML = templatesCache
          .map((t) => {
            const isActive = t.id === activeId;
            const isLocked = Boolean(t.locked);
            const badgeText = isActive ? "ACTIVE" : isLocked ? "PRO · LOCKED" : t.tier;
            const btnLabel = isActive ? "Prompt Active" : isLocked ? "Requires Pro" : "Activate Prompt";
            return `
              <div class="hw-stat">
                <div class="row-between">
                  <strong>${esc(t.name)}</strong>
                  <span class="badge ${isActive ? "badge-ok" : ""}">${esc(badgeText)}</span>
                </div>
                <p class="muted small">${esc(t.description)}</p>
                <div class="small muted mb-sm">Fields: <code>${esc((t.extract_fields || []).join(", "))}</code></div>
                <div class="row-gap wrap">
                  <button type="button" class="btn btn-sm btn-primary btn-activate-tmpl" data-id="${esc(t.id)}" ${isLocked ? 'disabled title="Requires an active Nullis Pro license"' : ""}>
                    ${esc(btnLabel)}
                  </button>
                  <button type="button" class="btn btn-sm btn-ghost btn-load-extract" data-id="${esc(t.id)}">
                    Load in Batch Extract
                  </button>
                </div>
              </div>
            `;
          })
          .join("");

        grid.querySelectorAll(".btn-activate-tmpl").forEach((btn) => {
          btn.addEventListener("click", async () => {
            const tid = btn.dataset.id;
            try {
              await apiJson("/api/templates/activate", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ template_id: tid }),
              });
              showToast(`Activated '${tid}' system prompt`, "ok");
              await Promise.all([loadTemplates(), loadAudit()]);
            } catch (err) {
              showToast(err.message, "err");
            }
          });
        });

        grid.querySelectorAll(".btn-load-extract").forEach((btn) => {
          btn.addEventListener("click", () => {
            const tmpl = templatesCache.find((x) => x.id === btn.dataset.id);
            if (!tmpl) return;
            emit("extract:apply-template", {
              fields: tmpl.extract_fields || [],
              instructions: tmpl.extract_instructions || "",
              name: tmpl.name,
            });
            navigate("extract");
          });
        });
      };

      const loadWinIntegration = async () => {
        const st = await apiJson("/api/system/integration");
        $("chk-win-ctx-menu").checked = Boolean(st.context_menu_enabled);
        $("chk-win-autostart").checked = Boolean(st.autostart_enabled);
        $("chk-win-ctx-menu").disabled = !st.supported;
        $("chk-win-autostart").disabled = !st.supported;
        $("btn-save-win-int").disabled = !st.supported;
        $("win-int-status").textContent = st.supported
          ? `Supported (${(st.extensions || []).join(" ")})`
          : "Windows Registry not available on this OS.";
      };

      const loadLicense = async () => {
        const lic = await apiJson("/api/license");
        const badge = $("license-tier-badge");
        const proInstalled = lic.pro_installed !== false;
        badge.textContent = proInstalled
          ? `${lic.label || lic.tier || "community"} · ${lic.algorithm || "Ed25519"}`
          : lic.label || "Community (Apache-2.0)";
        badge.className = `badge ${lic.valid ? "badge-ok" : "badge-err"}`;
        $("license-org").textContent = proInstalled
          ? `${lic.org || "Open Source Community"} · Seats: ${lic.seats || 1}${lic.expires ? ` · Expires ${lic.expires}` : ""}`
          : "Community Core (Apache-2.0) · Install Nullis Pro for commercial license activation";
        $("license-features").textContent = (lic.features || []).join(" · ");
        $("btn-export-audit-csv").title = proInstalled ? "" : "Requires Nullis Pro license";
        $("btn-export-audit-json").title = proInstalled ? "" : "Requires Nullis Pro license";
      };

      const loadAudit = async () => {
        const data = await apiJson("/api/audit?limit=50");
        const integ = data.integrity || {};
        const badge = $("audit-integrity-badge");
        badge.textContent = integ.valid
          ? `Verified · ${integ.total_events || 0} events`
          : `Chain Broken @ #${integ.broken_at_id}`;
        badge.className = `badge ${integ.valid ? "badge-ok" : "badge-err"}`;

        $("audit-events-body").innerHTML = (data.events || [])
          .map(
            (ev) => `
              <tr>
                <td>${esc(ev.id)}</td>
                <td class="small">${esc((ev.timestamp || "").slice(0, 19).replace("T", " "))}</td>
                <td><span class="badge">${esc(ev.action)}</span></td>
                <td>${esc(ev.workspace)}</td>
                <td class="small"><code>${esc(JSON.stringify(ev.details || {}))}</code></td>
                <td class="small"><code>${esc((ev.entry_hash || "").slice(0, 12))}</code></td>
              </tr>
            `
          )
          .join("");
      };

      const loadSettingsDefaults = async () => {
        const s = await apiJson("/api/settings");
        $("update-repo-input").value = (s.effective || {}).github_repo || "";
      };

      const refreshAll = async () => {
        try {
          const results = await Promise.allSettled([
            loadTemplates(),
            loadWinIntegration(),
            loadLicense(),
            loadAudit(),
            loadSettingsDefaults(),
          ]);
          const auditResult = results[3];
          if (auditResult && auditResult.status === "rejected") {
            const badge = $("audit-integrity-badge");
            if (badge) {
              badge.textContent = "Unavailable (vault locked)";
              badge.className = "badge badge-warn";
            }
            const tbody = $("audit-events-body");
            if (tbody) {
              tbody.innerHTML = `<tr><td colspan="6" class="muted small">Audit log unavailable (${esc(auditResult.reason?.message || "vault locked or offline")}).</td></tr>`;
            }
          }
        } catch (err) {
          showToast(err.message || "Failed to refresh admin panel", "err");
        }
      };
      _refreshFn = refreshAll;

      $("btn-refresh-admin").addEventListener("click", () => refreshAll());

      $("btn-save-win-int").addEventListener("click", async () => {
        try {
          await apiJson("/api/system/integration", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              context_menu: $("chk-win-ctx-menu").checked,
              autostart: $("chk-win-autostart").checked,
            }),
          });
          showToast("Windows integration updated", "ok");
          await Promise.all([loadWinIntegration(), loadAudit()]);
        } catch (err) {
          showToast(err.message, "err");
        }
      });

      $("btn-check-updates").addEventListener("click", async () => {
        const repo = $("update-repo-input").value.trim();
        $("update-status").textContent = "Checking GitHub Releases...";
        try {
          if (repo) {
            await apiJson("/api/settings", {
              method: "PATCH",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ github_repo: repo }),
            });
          }
          const qs = repo ? `?repo=${encodeURIComponent(repo)}` : "";
          const res = await apiJson(`/api/updates/check${qs}`);
          if (res.error) {
            $("update-status").textContent = res.error;
            $("update-details").textContent = "";
          } else if (res.update_available) {
            $("update-status").textContent = `Update available: v${res.latest_version} (current v${res.current_version})`;
            $("update-details").innerHTML = `Release: <code>${esc(res.release_url)}</code>${res.asset_name ? ` · Asset: <code>${esc(res.asset_name)}</code>` : ""}`;
            showToast(`New version v${res.latest_version} available`, "ok");
          } else {
            $("update-status").textContent = `Up to date (v${res.current_version})`;
            $("update-details").textContent = res.release_url ? `Latest release checked: ${res.release_url}` : "";
          }
        } catch (err) {
          $("update-status").textContent = err.message;
          showToast(err.message, "err");
        }
      });

      const applyLicense = async (key) => {
        try {
          const lic = await apiJson("/api/license", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ license_key: key }),
          });
          showToast(`Edition: ${lic.label}`, "ok");
          emit("app:refresh");
          await Promise.allSettled([loadLicense(), loadTemplates(), loadAudit()]);
        } catch (err) {
          showToast(err.message, "err");
        }
      };

      $("btn-activate-license").addEventListener("click", () =>
        applyLicense($("license-key-input").value.trim())
      );
      $("btn-clear-license").addEventListener("click", () => {
        $("license-key-input").value = "";
        applyLicense("");
      });

      $("btn-verify-audit").addEventListener("click", async () => {
        try {
          const res = await apiJson("/api/audit/verify");
          showToast(
            res.valid
              ? `Audit hash chain verified (${res.total_events} events)`
              : `Audit chain broken at #${res.broken_at_id}`,
            res.valid ? "ok" : "err"
          );
          await loadAudit();
        } catch (err) {
          showToast(err.message || "Audit verification failed", "err");
        }
      });

      const exportAudit = async (fmt, filename, mimeType) => {
        try {
          const resp = await fetch(`/api/audit/export?format=${fmt}`);
          if (!resp.ok) {
            let msg = `Audit export requires Nullis Pro (${resp.status})`;
            try {
              const errJson = await resp.json();
              if (errJson && errJson.detail) msg = errJson.detail;
            } catch (_err) {
              // keep fallback message
            }
            showToast(msg, "err");
            return;
          }
          downloadText(filename, await resp.text(), mimeType);
        } catch (err) {
          showToast(err.message || "Audit export failed", "err");
        }
      };

      $("btn-export-audit-csv").addEventListener("click", () =>
        exportAudit("csv", "nullis_audit_log.csv", "text/csv;charset=utf-8")
      );

      $("btn-export-audit-json").addEventListener("click", () =>
        exportAudit("json", "nullis_audit_log.json", "application/json;charset=utf-8")
      );
    },
  });
}
