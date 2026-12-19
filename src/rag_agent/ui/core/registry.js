/**
 * Plugin-style view and event registry so future phases (Saved Chats, MCP,
 * Connectors, Fine-Tuning) register cleanly without touching shell code.
 */

export const appState = {
  workspace: "default",
  activeModel: "",
  provider: "ollama",
  workspaces: [],
  models: [],
  history: [],
  lastSources: [],
  streaming: false,
  activeView: "chat",
  assistantMode: "general",
  uiMode: "general",
  enableNullisGeo: false,
  proActive: false,
  proInstalled: false,
  vaultLocked: false,
  providerConnected: true,
};

const _views = [];
const _listeners = new Map();

export function on(event, handler) {
  if (!_listeners.has(event)) _listeners.set(event, []);
  _listeners.get(event).push(handler);
  return () => {
    const arr = _listeners.get(event) || [];
    const idx = arr.indexOf(handler);
    if (idx >= 0) arr.splice(idx, 1);
  };
}

export function emit(event, detail) {
  for (const fn of _listeners.get(event) || []) {
    try {
      fn(detail);
    } catch (err) {
      console.error(`[registry] listener error on ${event}:`, err);
    }
  }
}

export function registerView(def) {
  const existingIdx = _views.findIndex((v) => v.id === def.id);
  const entry = {
    order: 100,
    icon: "◆",
    ...def,
  };
  if (existingIdx >= 0) _views[existingIdx] = entry;
  else _views.push(entry);
  _views.sort((a, b) => a.order - b.order);
}

export function getViews() {
  return [..._views];
}

export function isViewVisible(view) {
  if (!view) return false;
  if (view.devOnly && appState.uiMode !== "developer") return false;
  if (view.requiresActivePro && !appState.proActive) return false;
  return true;
}

export function isViewInSidebar(view) {
  if (!isViewVisible(view)) return false;
  if (view.hideInGeneralSidebar && appState.uiMode !== "developer") return false;
  if (view.showWhenGeo && appState.uiMode !== "developer" && !appState.enableNullisGeo) return false;
  return true;
}

export function navigate(viewId) {
  const view = _views.find((v) => v.id === viewId);
  if (!view) return;
  const prevId = appState.activeView;
  if (prevId && prevId !== viewId) {
    const prevView = _views.find((v) => v.id === prevId);
    if (prevView && typeof prevView.onDeactivate === "function") {
      try {
        prevView.onDeactivate();
      } catch (err) {
        console.error(`[registry] onDeactivate error on ${prevId}:`, err);
      }
    }
  }
  appState.activeView = viewId;

  document.querySelectorAll(".nav-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.view === viewId);
  });
  document.querySelectorAll(".view").forEach((panel) => {
    panel.classList.toggle("active", panel.id === `view-${viewId}`);
  });

  if (typeof view.onActivate === "function") {
    view.onActivate();
  }
  emit("view:changed", viewId);
}
