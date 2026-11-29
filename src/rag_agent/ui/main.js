import { $, apiJson, esc, showToast } from "./core/api.js";
import { appState, emit, getViews, navigate, on, registerView } from "./core/registry.js";
import { registerBenchmarksView } from "./views/benchmarks.js";
import { registerChatView } from "./views/chat.js";
import { registerEnterpriseView } from "./views/enterprise.js";
import { registerExtractView } from "./views/extract.js";
import { registerFinetuneView } from "./views/finetune.js";
import { registerKnowledgeView } from "./views/knowledge.js";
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

async function syncGlobalState() {
  try {
    const health = await apiJson("/api/health");
    appState.workspace = health.active_workspace || "default";
    appState.activeModel = health.llm_model || "";
    appState.provider = health.provider || "ollama";

    $("health-dot").className = "dot dot-ok";
    $("health-text").textContent = `${health.provider} connected`;
    $("sidebar-ws").textContent = appState.workspace;
    $("sidebar-model").textContent = `Model: ${health.llm_model}`;
    $("sidebar-docs").textContent = `${health.doc_count} docs · ${health.chunk_count} chunks`;

    const [wsData, modelsData] = await Promise.all([
      apiJson("/api/workspaces"),
      apiJson("/api/models"),
    ]);
    const wsSet = new Set((wsData.workspaces || []).map((w) => w.name));
    wsSet.add(appState.workspace);
    appState.workspaces = [...wsSet].sort();
    appState.models = modelsData.models || [];
    emit("app:state-synced", appState);
  } catch (err) {
    $("health-dot").className = "dot dot-err";
    $("health-text").textContent = `Error: ${err.message}`;
  }
}

function setupCommandPalette() {
  const modal = $("cmd-palette");
  const input = $("cmd-input");
  const list = $("cmd-results");
  let selectedIndex = 0;
  let currentMatches = [];

  const getCommands = () => [
    ...getViews().map((v) => ({
      label: `Go to ${v.label}`,
      hint: "View",
      run: () => navigate(v.id),
    })),
    ...(appState.workspaces || []).map((ws) => ({
      label: `Switch Workspace: ${ws}`,
      hint: ws === appState.workspace ? "Active" : "Workspace",
      run: async () => {
        await apiJson(`/api/workspaces/${encodeURIComponent(ws)}/activate`, { method: "POST" });
        await syncGlobalState();
        showToast(`Workspace: ${ws}`, "ok");
      },
    })),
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
    {
      label: "Sync Watched Folders",
      hint: "Action",
      run: () => emit("kb:sync-active"),
    },
    {
      label: "Refresh Provider & Models",
      hint: "Action",
      run: () => syncGlobalState(),
    },
  ];

  const updateSelectionHighlight = () => {
    const btns = list.querySelectorAll(".cmd-item");
    btns.forEach((btn, idx) => {
      const active = idx === selectedIndex;
      btn.classList.toggle("selected", active);
      if (active) btn.scrollIntoView({ block: "nearest" });
    });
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
        cmd.run();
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
      currentMatches[selectedIndex].run();
    }
  });

  document.addEventListener("keydown", (e) => {
    const mod = e.ctrlKey || e.metaKey;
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
  registerExtractView();
  registerFinetuneView();
  registerEnterpriseView();
  registerSettingsView();
  registerBenchmarksView();

  // Discover optional Pro UI modules & IT policy before mounting sidebar views
  appState.proInstalled = false;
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
    appState.policy = pluginMeta.policy || {};
    for (const mod of pluginMeta.ui_modules || []) {
      const url = mod?.module_url;
      if (typeof url !== "string" || !(url.startsWith("/api/pro/") || url.startsWith("/static/"))) {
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

  getViews().forEach((v) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "nav-btn";
    btn.dataset.view = v.id;
    const iconHtml = v.iconHtml || `<span class="nav-icon">${esc(v.icon)}</span>`;
    btn.innerHTML = `${iconHtml}<span class="nav-label">${esc(v.label)}</span>`;
    btn.addEventListener("click", () => navigate(v.id));
    nav.appendChild(btn);

    const section = document.createElement("section");
    section.className = "view";
    section.id = `view-${v.id}`;
    main.appendChild(section);
    v.render(section);
  });

  $("btn-collapse-sidebar").addEventListener("click", () => {
    document.querySelector(".app-shell").classList.toggle("sidebar-collapsed");
  });

  on("app:refresh", () => syncGlobalState());
  setupCommandPalette();

  navigate("chat");
  await syncGlobalState();
  showToast("Nullis ready · Ctrl+K to quick jump", "info", 2000);
});
