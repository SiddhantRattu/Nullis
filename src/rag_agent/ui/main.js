import { $, apiJson, esc, isSafePluginModuleUrl, showToast } from "./core/api.js";
import { appState, emit, getViews, isViewInSidebar, isViewVisible, navigate, on, registerView } from "./core/registry.js";
import { registerBenchmarksView } from "./views/benchmarks.js";
import { registerChatView } from "./views/chat.js";
import { registerEnterpriseView } from "./views/enterprise.js";
import { registerExtractView } from "./views/extract.js";
import { registerFinetuneView } from "./views/finetune.js";
import { registerGeoView } from "./views/geo.js";
import { registerGuideView } from "./views/guide.js";
import { registerKnowledgeView } from "./views/knowledge.js";
import { registerModelsView } from "./views/models.js";
import { registerSettingsView } from "./views/settings.js";

const _osColorQuery = window.matchMedia("(prefers-color-scheme: light)");

function resolveTheme(mode) {
  if (mode === "light" || mode === "dark") return mode;
  return _osColorQuery.matches ? "light" : "dark";
}

function setThemeMode(mode, { silent = false } = {}) {
  const norm = ["auto", "light", "dark"].includes(mode) ? mode : "auto";
  localStorage.setItem("nullis_theme_mode", norm);
  const effective = resolveTheme(norm);
  document.documentElement.dataset.theme = effective;

  document.querySelectorAll(".theme-opt").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.themeMode === norm);
  });
  const legacyBtn = $("btn-theme-toggle");
  if (legacyBtn) {
    legacyBtn.textContent = effective === "light" ? "Dark Mode" : "Light Mode";
  }
  if (!silent) {
    showToast(`Theme: ${norm === "auto" ? `Auto (${effective})` : norm}`, "info", 1600);
  }
}

function resolveViewLabel(view) {
  if (!view) return "";
  if (!appState.proActive && view.unlicensedLabel) return view.unlicensedLabel;
  if (appState.uiMode !== "developer" && view.generalLabel) return view.generalLabel;
  return view.label;
}

function updateSidebarModelDisplay() {
  const modelEl = $("sidebar-model");
  if (!modelEl) return;
  modelEl.textContent =
    appState.uiMode === "developer"
      ? `Model: ${appState.activeModel || "-"}`
      : appState.activeModel || "Choose AI Model";
}

function updateSidebarDocsDisplay() {
  const el = $("sidebar-docs");
  if (!el) return;
  if (appState.vaultLocked) {
    el.textContent = appState.uiMode === "developer" ? "Vault locked · docs encrypted" : "Vault locked · files encrypted";
    return;
  }
  const docs = Number(appState.docCount || 0);
  const chunks = Number(appState.chunkCount || 0);
  if (appState.uiMode !== "developer") {
    el.textContent = docs === 0 ? "No files added yet" : `${docs} ${docs === 1 ? "file" : "files"} ready`;
  } else {
    el.textContent = `${docs} docs · ${chunks} chunks`;
  }
}

function applyUiModeAndVisibility(mode) {
  const prevMode = appState.uiMode;
  const norm = mode === "developer" ? "developer" : "general";
  appState.uiMode = norm;
  document.documentElement.dataset.uiMode = norm;
  const pill = $("sidebar-mode-pill");
  if (pill) {
    pill.textContent = norm === "developer" ? "Developer Mode" : "General Mode";
  }

  const byId = new Map(getViews().map((v) => [v.id, v]));
  document.querySelectorAll("#sidebar-nav .nav-btn").forEach((btn) => {
    const view = byId.get(btn.dataset.view);
    if (!view) return;
    const visible = isViewInSidebar(view);
    btn.classList.toggle("hidden", !visible);
    const lblText = resolveViewLabel(view);
    btn.title = lblText;
    const lblEl = btn.querySelector(".nav-label");
    if (lblEl) {
      lblEl.textContent = lblText;
    }
  });

  updateSidebarDocsDisplay();
  updateSidebarModelDisplay();
  if (typeof appState.providerConnected === "boolean") {
    applyProviderStatusUi(appState.providerConnected, appState._lastStatusProvider || appState.provider, appState._lastStatusErr || "");
  }

  const active = byId.get(appState.activeView);
  if (active && !isViewVisible(active)) {
    navigate("chat");
  }
  if (prevMode !== norm) {
    emit("ui:mode-changed", norm);
  }
}

function applyNullisGeoState(enabled) {
  const prev = Boolean(appState.enableNullisGeo);
  const next = Boolean(enabled);
  appState.enableNullisGeo = next;
  document.documentElement.dataset.nullisGeo = next ? "on" : "off";
  $("brand-geo-badge")?.classList.toggle("hidden", !next);
  const byId = new Map(getViews().map((v) => [v.id, v]));
  document.querySelectorAll("#sidebar-nav .nav-btn").forEach((btn) => {
    const view = byId.get(btn.dataset.view);
    if (view) btn.classList.toggle("hidden", !isViewInSidebar(view));
  });
  if (prev !== next) {
    emit("geo:mode-changed", next);
  }
}

let _providerHeartbeatInFlight = false;

function applyProviderStatusUi(ok, providerName, errMsg = "") {
  const label = providerName || appState.provider || "ollama";
  const connected = Boolean(ok);
  appState.providerConnected = connected;
  appState._lastStatusProvider = label;
  appState._lastStatusErr = errMsg;
  const isDev = appState.uiMode === "developer";
  $("btn-sidebar-reconnect")?.classList.toggle("hidden", connected);
  $("provider-offline-banner")?.classList.toggle("hidden", connected);
  if (connected) {
    $("health-dot").className = "dot dot-ok";
    $("health-text").textContent = isDev ? `${label} connected` : "AI Ready";
  } else {
    $("health-dot").className = "dot dot-err";
    $("health-text").textContent = isDev ? `${label} offline` : "AI Paused";
    const msgEl = $("provider-offline-msg");
    if (msgEl) {
      if (!isDev) {
        msgEl.textContent = "Your local AI is paused. Click Reconnect or pick a built-in model.";
      } else {
        msgEl.textContent = errMsg
          ? `Unable to reach ${label} (${errMsg}). Click Reconnect to start and connect automatically.`
          : `Unable to reach ${label}. Click Reconnect to start and connect automatically.`;
      }
    }
    const hfBtn = $("btn-banner-hf-fallback");
    if (hfBtn) {
      hfBtn.textContent = label === "huggingface" ? (isDev ? "Open Models (HF)" : "Open AI Models") : (isDev ? "Use Built-in HF Models" : "Pick Built-in AI Model");
    }
  }
}

async function checkProviderHeartbeat({ notify = true } = {}) {
  if (_providerHeartbeatInFlight || appState.streaming) return;
  _providerHeartbeatInFlight = true;
  try {
    const prev = appState.providerConnected;
    const res = await apiJson("/api/providers/status");
    const next = Boolean(res.ok);
    const prov = res.provider || appState.provider || "ollama";
    applyProviderStatusUi(next, prov, res.error || "");
    if (prev !== undefined && prev !== next) {
      if (next) {
        if (notify) showToast(`${prov} connected`, "ok");
        await syncGlobalState();
      } else if (notify) {
        showToast(`${prov} disconnected — click Reconnect to start it`, "err", 4000);
      }
    }
  } catch {
    if (appState.providerConnected !== false) {
      appState.providerConnected = false;
      $("health-dot").className = "dot dot-err";
      $("health-text").textContent = "Offline";
      $("btn-sidebar-reconnect")?.classList.remove("hidden");
      $("provider-offline-banner")?.classList.remove("hidden");
      const msgEl = $("provider-offline-msg");
      if (msgEl) msgEl.textContent = "Server or AI provider offline.";
    }
  } finally {
    _providerHeartbeatInFlight = false;
  }
}

async function reconnectProvider() {
  const btns = [$("btn-sidebar-reconnect"), $("btn-banner-reconnect")].filter(Boolean);
  btns.forEach((b) => {
    b.disabled = true;
    b.textContent = "Connecting...";
  });
  try {
    const res = await apiJson("/api/providers/reconnect", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ auto_start: true }),
    });
    if (res.ok) {
      const msg = res.started_ollama
        ? `Started ${res.provider} (${res.model_count} models ready)`
        : `Reconnected to ${res.provider} (${res.model_count} models ready)`;
      showToast(msg, "ok");
      await syncGlobalState();
    } else {
      applyProviderStatusUi(false, res.provider || appState.provider || "ollama", res.error || "");
      showToast(res.error || `Could not reach ${res.provider}`, "err", 4500);
    }
  } catch (err) {
    applyProviderStatusUi(false, appState.provider || "ollama", err.message || "Reconnect failed");
    showToast(err.message || "Reconnect failed", "err");
  } finally {
    btns.forEach((b) => {
      b.disabled = false;
      b.textContent = "Reconnect";
    });
  }
}

async function syncGlobalState() {
  try {
    const health = await apiJson("/api/health");
    appState.workspace = health.active_workspace || "default";
    appState.activeModel = health.llm_model || "";
    appState.provider = health.provider || "ollama";
    appState.vaultLocked = Boolean(health.vault_locked);
    appState.ragMode = health.rag_mode || "auto";
    if (typeof health.think === "boolean") {
      appState.think = health.think;
    }
    if (typeof health.enable_web_search === "boolean") {
      appState.enableWebSearch = health.enable_web_search;
    }
    if (typeof health.enable_nullis_geo === "boolean") {
      applyNullisGeoState(health.enable_nullis_geo);
    }
    if (health.geo_engine_mode) {
      appState.geoEngineMode = health.geo_engine_mode;
    }
    appState.webSearchLocked = Boolean(health.web_search_locked);
    const shieldLbl = $("airgap-shield-label");
    if (shieldLbl) {
      shieldLbl.textContent = appState.enableWebSearch
        ? "Web Search Ready · Local Files"
        : "100% Local · Air-Gapped";
    }

    $("vault-locked-banner")?.classList.toggle("hidden", !appState.vaultLocked);
    $("sidebar-ws").textContent = appState.workspace;
    updateSidebarModelDisplay();

    if (appState.vaultLocked) {
      appState.docCount = 0;
      appState.chunkCount = 0;
      updateSidebarDocsDisplay();
      let modelsErr = null;
      const [modelsRes, pluginRes] = await Promise.allSettled([
        apiJson("/api/models"),
        apiJson("/api/plugins"),
      ]);
      const modelsData =
        modelsRes.status === "fulfilled"
          ? modelsRes.value
          : ((modelsErr = modelsRes.reason?.message || "Offline"), { models: [] });
      const pluginData = pluginRes.status === "fulfilled" ? pluginRes.value : null;
      applyProviderStatusUi(!modelsErr, health.provider, modelsErr || "");
      appState.workspaces = [appState.workspace];
      appState.models = modelsData.models || [];
      if (pluginData) {
        appState.proInstalled = Boolean(pluginData.pro_installed);
        appState.proActive = Boolean(pluginData.pro_active);
        appState.policy = pluginData.policy || appState.policy || {};
      }
      applyUiModeAndVisibility(health.ui_mode || pluginData?.ui_mode || appState.uiMode);
      emit("app:state-synced", appState);
      return;
    }

    appState.docCount = Number(health.doc_count || 0);
    appState.chunkCount = Number(health.chunk_count || 0);
    updateSidebarDocsDisplay();

    let modelsErr = null;
    let wsErr = null;
    const [wsRes, modelsRes, pluginRes] = await Promise.allSettled([
      apiJson("/api/workspaces").catch((err) => {
        wsErr = err;
        return null;
      }),
      apiJson("/api/models").catch((e) => {
        modelsErr = e.message || "Offline";
        return { models: [] };
      }),
      apiJson("/api/plugins").catch(() => null),
    ]);
    const wsData = wsRes.status === "fulfilled" ? wsRes.value : null;
    const modelsData =
      modelsRes.status === "fulfilled" ? modelsRes.value : { models: [] };
    const pluginData = pluginRes.status === "fulfilled" ? pluginRes.value : null;
    applyProviderStatusUi(!modelsErr, health.provider, modelsErr || "");
    if (wsData && Array.isArray(wsData.workspaces)) {
      const wsSet = new Set(wsData.workspaces.map((w) => w.name));
      wsSet.add(appState.workspace);
      appState.workspaces = [...wsSet].sort();
    } else if (wsErr && !appState.workspaces.includes(appState.workspace)) {
      appState.workspaces = [...new Set([...(appState.workspaces || []), appState.workspace])].sort();
    }
    appState.models = modelsData.models || [];
    if (pluginData) {
      appState.proInstalled = Boolean(pluginData.pro_installed);
      appState.proActive = Boolean(pluginData.pro_active);
      appState.policy = pluginData.policy || appState.policy || {};
    }
    applyUiModeAndVisibility(health.ui_mode || pluginData?.ui_mode || appState.uiMode);
    emit("app:state-synced", appState);
  } catch (err) {
    appState.providerConnected = false;
    $("health-dot").className = "dot dot-err";
    $("health-text").textContent = `Offline`;
    $("btn-sidebar-reconnect")?.classList.remove("hidden");
    $("provider-offline-banner")?.classList.remove("hidden");
    const msgEl = $("provider-offline-msg");
    if (msgEl) msgEl.textContent = err.message || "Server or AI provider offline.";
  }
}

function setupCommandPalette() {
  const modal = $("cmd-palette");
  const input = $("cmd-input");
  const list = $("cmd-results");
  let selectedIndex = 0;
  let currentMatches = [];

  const switchUiModeCmd = async (targetMode) => {
    try {
      const payload =
        targetMode === "general"
          ? { ui_mode: targetMode, apply_general_defaults: true }
          : { ui_mode: targetMode };
      await apiJson("/api/settings", {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      applyUiModeAndVisibility(targetMode);
      emit("app:refresh");
      showToast(`Switched to ${targetMode === "developer" ? "Developer" : "General"} Mode`, "ok");
    } catch (err) {
      showToast(err.message, "err");
    }
  };

  const getCommands = () => {
    const isDev = appState.uiMode === "developer";
    return [
      ...getViews()
        .filter((v) => (isDev ? isViewVisible(v) : isViewInSidebar(v)))
        .map((v) => ({
          label: `Go to ${resolveViewLabel(v)}`,
          hint: "View",
          run: () => navigate(v.id),
        })),
      ...(isDev
        ? (appState.workspaces || []).map((ws) => ({
            label: `Switch Workspace: ${ws}`,
            hint: ws === appState.workspace ? "Active" : "Workspace",
            run: async () => {
              await apiJson(`/api/workspaces/${encodeURIComponent(ws)}/activate`, { method: "POST" });
              await syncGlobalState();
              showToast(`Workspace: ${ws}`, "ok");
            },
          }))
        : []),
      {
        label: "Switch to General Mode (Simple & Presets)",
        hint: appState.uiMode === "general" ? "Active" : "Mode",
        run: () => switchUiModeCmd("general"),
      },
      ...(isDev || appState.enableNullisGeo
        ? [
            {
              label: "Open Nullis Geo (Scientific & Geospatial)",
              hint: appState.enableNullisGeo ? "Active" : "Off",
              run: () => navigate("geo"),
            },
          ]
        : []),
      {
        label: "Switch to Developer Mode (All Tools & Params)",
        hint: appState.uiMode === "developer" ? "Active" : "Mode",
        run: () => switchUiModeCmd("developer"),
      },
      {
        label: "Theme: Dark Mode",
        hint: "Theme",
        run: () => setThemeMode("dark"),
      },
      {
        label: "Theme: Light Mode",
        hint: "Theme",
        run: () => setThemeMode("light"),
      },
      {
        label: "Theme: Auto (Match OS)",
        hint: "Theme",
        run: () => setThemeMode("auto"),
      },
      {
        label: "New Chat Thread",
        hint: "Action",
        run: () => {
          navigate("chat");
          emit("chat:clear");
        },
      },
      ...(isDev
        ? [
            {
              label: "Sync Watched Folders",
              hint: "Action",
              run: () => emit("kb:sync-active"),
            },
          ]
        : []),
      {
        label: isDev ? "Download / Manage Hugging Face Models" : "Choose or Download AI Models",
        hint: "Action",
        run: () => navigate("models"),
      },
      {
        label: "Reconnect / Start AI Provider",
        hint: "Action",
        run: () => reconnectProvider(),
      },
      {
        label: "Refresh Provider & Models",
        hint: "Action",
        run: () => syncGlobalState(),
      },
    ];
  };

  const updateSelectionHighlight = () => {
    const btns = list.querySelectorAll(".cmd-item");
    btns.forEach((btn, idx) => {
      const active = idx === selectedIndex;
      btn.classList.toggle("selected", active);
      if (active) btn.scrollIntoView({ block: "nearest" });
    });
  };

  const runCommand = (cmd) => {
    Promise.resolve()
      .then(() => cmd.run())
      .catch((err) => showToast(err?.message || "Command failed", "err"));
  };

  const renderResults = (query = "") => {
    const q = query.trim().toLowerCase();
    currentMatches = getCommands().filter(
      (c) => c.label.toLowerCase().includes(q) || c.hint.toLowerCase().includes(q)
    );
    selectedIndex = 0;
    list.innerHTML = "";
    if (!currentMatches.length) {
      list.innerHTML = `<div class="muted small" style="padding:12px;">No matching commands.</div>`;
      return;
    }
    currentMatches.forEach((cmd, idx) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `cmd-item${idx === 0 ? " selected" : ""}`;
      btn.innerHTML = `<span>${esc(cmd.label)}</span><span class="badge">${esc(cmd.hint)}</span>`;
      btn.addEventListener("mouseenter", () => {
        selectedIndex = idx;
        updateSelectionHighlight();
      });
      btn.addEventListener("click", () => {
        modal.classList.add("hidden");
        runCommand(cmd);
      });
      list.appendChild(btn);
    });
  };

  const openPalette = () => {
    modal.classList.remove("hidden");
    input.value = "";
    renderResults("");
    input.focus();
  };

  $("btn-cmd-palette").addEventListener("click", openPalette);
  modal.addEventListener("click", (e) => {
    if (e.target === modal) modal.classList.add("hidden");
  });
  input.addEventListener("input", (e) => renderResults(e.target.value));
  input.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      modal.classList.add("hidden");
      return;
    }
    if (e.key === "ArrowDown") {
      e.preventDefault();
      if (currentMatches.length) {
        selectedIndex = (selectedIndex + 1) % currentMatches.length;
        updateSelectionHighlight();
      }
      return;
    }
    if (e.key === "ArrowUp") {
      e.preventDefault();
      if (currentMatches.length) {
        selectedIndex = (selectedIndex - 1 + currentMatches.length) % currentMatches.length;
        updateSelectionHighlight();
      }
      return;
    }
    if (e.key === "Enter" && currentMatches[selectedIndex]) {
      e.preventDefault();
      modal.classList.add("hidden");
      runCommand(currentMatches[selectedIndex]);
    }
  });

  document.addEventListener("keydown", (e) => {
    const mod = (e.ctrlKey || e.metaKey) && !e.altKey;
    if (mod && e.key.toLowerCase() === "k") {
      e.preventDefault();
      if (modal.classList.contains("hidden")) openPalette();
      else modal.classList.add("hidden");
    } else if (mod && !e.shiftKey && e.key.toLowerCase() === "b") {
      e.preventDefault();
      document.querySelector(".app-shell")?.classList.toggle("sidebar-collapsed");
    } else if (mod && e.shiftKey && e.key.toLowerCase() === "l") {
      e.preventDefault();
      const order = ["auto", "light", "dark"];
      const cur = localStorage.getItem("nullis_theme_mode") || localStorage.getItem("localrag_theme_mode") || "auto";
      setThemeMode(order[(order.indexOf(cur) + 1) % order.length]);
    }
  });
}

document.addEventListener("DOMContentLoaded", async () => {
  const initialMode =
    localStorage.getItem("nullis_theme_mode") ||
    localStorage.getItem("localrag_theme_mode") ||
    localStorage.getItem("localrag_theme") ||
    "auto";
  setThemeMode(initialMode, { silent: true });

  _osColorQuery.addEventListener("change", () => {
    const mode = localStorage.getItem("nullis_theme_mode") || localStorage.getItem("localrag_theme_mode") || "auto";
    if (mode === "auto") setThemeMode("auto", { silent: true });
  });

  document.querySelectorAll(".theme-opt").forEach((btn) => {
    btn.addEventListener("click", () => setThemeMode(btn.dataset.themeMode));
  });

  $("btn-theme-toggle")?.addEventListener("click", () => {
    const next = document.documentElement.dataset.theme === "light" ? "dark" : "light";
    setThemeMode(next);
  });

  registerChatView();
  registerKnowledgeView();
  registerModelsView();
  registerExtractView();
  registerFinetuneView();
  registerEnterpriseView();
  registerGeoView();
  registerSettingsView();
  registerBenchmarksView();
  registerGuideView();

  // Discover optional Pro UI modules & IT policy before mounting sidebar views
  appState.proInstalled = false;
  appState.proActive = false;
  appState.uiMode = "general";
  appState.policy = {};
  appState.pluginSettingsModules = [];
  const pluginSdk = {
    $,
    apiJson,
    esc,
    showToast,
    appState,
    registerView,
    navigate,
    on,
    emit,
  };
  try {
    const pluginMeta = await apiJson("/api/plugins");
    appState.proInstalled = Boolean(pluginMeta.pro_installed);
    appState.proActive = Boolean(pluginMeta.pro_active);
    appState.uiMode = pluginMeta.ui_mode === "developer" ? "developer" : "general";
    if (typeof pluginMeta.enable_nullis_geo === "boolean") {
      applyNullisGeoState(pluginMeta.enable_nullis_geo);
    }
    appState.policy = pluginMeta.policy || {};
    for (const mod of pluginMeta.ui_modules || []) {
      const url = mod?.module_url;
      if (!isSafePluginModuleUrl(url)) {
        continue;
      }
      if (mod.slot === "settings") {
        appState.pluginSettingsModules.push(mod);
      } else if (mod.slot === "sidebar") {
        try {
          const loaded = await import(url);
          const fn = loaded?.[mod.export_name || "register"];
          if (typeof fn === "function") fn(pluginSdk);
        } catch (err) {
          console.error(`[plugins] failed loading sidebar module ${mod.id}:`, err);
        }
      }
    }
  } catch {
    // Offline / Community fallback without plugin metadata
  }

  const nav = $("sidebar-nav");
  const main = $("main-area");
  nav.innerHTML = "";
  main.innerHTML = "";

  const vaultBanner = document.createElement("div");
  vaultBanner.id = "vault-locked-banner";
  vaultBanner.className = "hidden";
  vaultBanner.style.cssText =
    "flex-shrink:0;background:var(--err-soft,rgba(239,68,68,.16));border-bottom:1px solid rgba(239,68,68,.38);padding:10px 18px;display:flex;align-items:center;justify-content:space-between;gap:12px;";
  vaultBanner.innerHTML = `
    <div class="small">
      <strong>Encrypted Vault is Locked:</strong> Your workspaces, documents, and chats are safely encrypted on disk.
    </div>
    <button type="button" class="btn btn-primary btn-sm" id="btn-banner-unlock-vault">Unlock Vault</button>
  `;
  main.appendChild(vaultBanner);
  vaultBanner.querySelector("#btn-banner-unlock-vault")?.addEventListener("click", () => {
    navigate("pro-hub");
  });

  const providerBanner = document.createElement("div");
  providerBanner.id = "provider-offline-banner";
  providerBanner.className = "hidden";
  providerBanner.style.cssText =
    "flex-shrink:0;background:var(--warn-soft,rgba(245,158,11,.15));border-bottom:1px solid rgba(245,158,11,.38);padding:9px 18px;display:flex;align-items:center;justify-content:space-between;gap:12px;";
  providerBanner.innerHTML = `
    <div class="small">
      <strong>AI Provider Offline:</strong> <span id="provider-offline-msg">Unable to reach Ollama. Click Reconnect to start and connect automatically.</span>
    </div>
    <div class="row-gap">
      <button type="button" class="btn btn-ghost btn-sm" id="btn-banner-hf-fallback">Use Built-in HF Models</button>
      <button type="button" class="btn btn-primary btn-sm" id="btn-banner-reconnect">Reconnect</button>
    </div>
  `;
  main.appendChild(providerBanner);
  providerBanner.querySelector("#btn-banner-hf-fallback")?.addEventListener("click", () => {
    navigate("models");
  });
  providerBanner.querySelector("#btn-banner-reconnect")?.addEventListener("click", reconnectProvider);
  $("btn-sidebar-reconnect")?.addEventListener("click", reconnectProvider);

  getViews().forEach((v) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "nav-btn";
    btn.dataset.view = v.id;
    const iconHtml = v.iconHtml || `<span class="nav-icon">${esc(v.icon)}</span>`;
    const label = resolveViewLabel(v);
    btn.title = label;
    btn.innerHTML = `${iconHtml}<span class="nav-label">${esc(label)}</span>`;
    if (!isViewInSidebar(v)) btn.classList.add("hidden");
    btn.addEventListener("click", () => navigate(v.id));
    nav.appendChild(btn);

    const section = document.createElement("section");
    section.className = "view";
    section.id = `view-${v.id}`;
    main.appendChild(section);
    v.render(section);
  });

  applyUiModeAndVisibility(appState.uiMode);

  $("sidebar-mode-pill")?.addEventListener("click", () => navigate("settings"));
  $("sidebar-model")?.addEventListener("click", () => navigate("models"));

  const passportDlg = $("privacy-passport-dialog");
  const openPrivacyPassport = async () => {
    if (!passportDlg) return;
    const rowsEl = $("privacy-passport-rows");
    if (rowsEl) {
      let settingsRes = {};
      try {
        settingsRes = await apiJson("/api/settings");
      } catch {
        settingsRes = {};
      }
      const eff = settingsRes.effective || {};
      const provider = appState.provider || eff.provider || "ollama";
      const endpoint =
        provider === "huggingface"
          ? "127.0.0.1 (in-process llama-server)"
          : provider === "ollama"
            ? eff.ollama_host || "http://127.0.0.1:11434"
            : eff.openai_base_url || "Local configured host";
      const webSearchOn = Boolean(eff.enable_web_search);
      const vaultStatus = appState.vaultLocked
        ? "Sealed (Encrypted)"
        : appState.proActive
          ? "Unlocked Encrypted Vault"
          : "Local SQLite + SQLite-Vec";
      rowsEl.innerHTML = `
        <div class="hw-stat"><div class="label">Inference Endpoint</div><div class="val">${esc(endpoint)}</div></div>
        <div class="hw-stat"><div class="label">Cloud Telemetry Sent</div><div class="val" style="color:var(--ok);">0 KB (Air-Gapped)</div></div>
        <div class="hw-stat"><div class="label">Online Web Search</div><div class="val">${webSearchOn ? "Enabled (Opt-in)" : "Off (100% Local)"}</div></div>
        <div class="hw-stat"><div class="label">Vault &amp; Storage</div><div class="val">${esc(vaultStatus)}</div></div>
        <div class="hw-stat"><div class="label">Active Project</div><div class="val">${esc(appState.workspace || "default")}</div></div>
        <div class="hw-stat"><div class="label">Active AI Model</div><div class="val truncate">${esc(appState.activeModel || "Not selected")}</div></div>
      `;
    }
    if (typeof passportDlg.showModal === "function") passportDlg.showModal();
    else passportDlg.setAttribute("open", "");
  };
  const closePrivacyPassport = () => {
    if (!passportDlg) return;
    if (typeof passportDlg.close === "function" && passportDlg.open) passportDlg.close();
    else passportDlg.removeAttribute("open");
  };
  $("btn-airgap-shield")?.addEventListener("click", () => void openPrivacyPassport());
  $("btn-close-privacy-passport")?.addEventListener("click", closePrivacyPassport);
  $("btn-done-privacy-passport")?.addEventListener("click", closePrivacyPassport);
  passportDlg?.addEventListener("click", (e) => {
    if (e.target === passportDlg) closePrivacyPassport();
  });
  on("privacy:open", () => void openPrivacyPassport());

  $("btn-collapse-sidebar").addEventListener("click", () => {
    document.querySelector(".app-shell").classList.toggle("sidebar-collapsed");
  });

  on("ui:mode-changed", (mode) => {
    const norm = mode === "developer" ? "developer" : "general";
    if (appState.uiMode !== norm) applyUiModeAndVisibility(norm);
  });
  on("app:refresh", () => syncGlobalState());
  on("provider:reconnect", () => reconnectProvider());
  on("provider:check", () => checkProviderHeartbeat({ notify: false }));
  setupCommandPalette();

  navigate("chat");
  if (appState.uiMode === "general") {
    try {
      await apiJson("/api/settings/general-defaults", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ overwrite: false }),
      });
    } catch {
      // Non-fatal: continue startup with existing settings
    }
  }
  await syncGlobalState();
  setInterval(() => {
    if (!document.hidden) void checkProviderHeartbeat({ notify: true });
  }, 8000);
  window.addEventListener("dragover", (e) => {
    if (e.dataTransfer?.types?.includes("Files")) e.preventDefault();
  });
  window.addEventListener("drop", (e) => {
    if (e.dataTransfer?.types?.includes("Files")) e.preventDefault();
  });
  window.addEventListener("focus", () => {
    void checkProviderHeartbeat({ notify: true });
  });
  document.addEventListener("visibilitychange", () => {
    if (!document.hidden) void checkProviderHeartbeat({ notify: true });
  });
  window.addEventListener("nullis:vault-locked", () => {
    appState.vaultLocked = true;
    $("vault-locked-banner")?.classList.remove("hidden");
    updateSidebarDocsDisplay();
    showToast("Encrypted Vault is locked", "warn", 4200);
  });
});
