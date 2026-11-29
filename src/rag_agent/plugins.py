"""Plugin discovery and extension hook interface for optional commercial extensions (nullis-pro)."""

from __future__ import annotations

import copy
import importlib
import importlib.metadata
import os
from datetime import date
from typing import Any, Protocol


class ProFeatureRequiredError(PermissionError):
    """Raised when a feature requires the Nullis Pro plugin or a valid commercial license."""


class NullisProPlugin(Protocol):
    """Contract implemented by the proprietary `nullis_pro` plugin package."""

    def list_pro_templates(self) -> list[dict[str, Any]]: ...

    def verify_license(
        self,
        key: str,
        *,
        public_key: str | None = None,
        today: date | None = None,
    ) -> dict[str, Any]: ...

    def has_feature(
        self,
        feature: str,
        key: str,
        *,
        public_key: str | None = None,
        today: date | None = None,
    ) -> bool: ...

    def generate_keypair(self) -> dict[str, str]: ...

    def issue_license(
        self,
        org: str,
        *,
        tier: str = "pro",
        seats: int = 1,
        expires: str | None = None,
        private_key: str | None = None,
    ) -> str: ...

    def export_audit_csv(self, audit_log: Any) -> str: ...

    def export_audit_json(self, audit_log: Any) -> str: ...

    def register_routes(self, app: Any, runtime: Any) -> list[str]: ...

    def register_ui_modules(self) -> list[dict[str, Any]]: ...

    def get_policy_overrides(self, config: Any | None = None) -> dict[str, Any]: ...

    def before_llm_request(
        self,
        messages: list[dict[str, Any]],
        context: dict[str, Any],
    ) -> tuple[list[dict[str, Any]], dict[str, Any]] | list[dict[str, Any]]: ...

    def before_export(
        self,
        payload: dict[str, Any],
        context: dict[str, Any],
    ) -> dict[str, Any]: ...


_PLUGIN_OVERRIDE: Any | None = None


def set_pro_plugin_override(plugin: Any | None) -> None:
    """Override plugin discovery in tests; pass None to restore normal lookup."""
    global _PLUGIN_OVERRIDE
    _PLUGIN_OVERRIDE = plugin


def _instantiate_entry_point(loaded: Any) -> Any:
    if isinstance(loaded, type) or callable(loaded):
        return loaded()
    return loaded


def get_pro_plugin() -> Any | None:
    """Locate and return the active Nullis Pro plugin instance, or None in Community mode."""
    if _PLUGIN_OVERRIDE is not None:
        return _PLUGIN_OVERRIDE
    if os.getenv("NULLIS_DISABLE_PRO_PLUGIN") == "1":
        return None

    try:
        eps = importlib.metadata.entry_points(group="nullis.plugins")
        for ep in eps:
            if ep.name == "pro":
                return _instantiate_entry_point(ep.load())
    except Exception:
        pass

    try:
        mod = importlib.import_module("nullis_pro.plugin")
        getter = getattr(mod, "get_plugin", None)
        if callable(getter):
            return getter()
        cls = getattr(mod, "NullisProPlugin", None)
        if cls is not None:
            return cls()
    except ImportError:
        return None
    except Exception:
        return None
    return None


def is_pro_plugin_installed() -> bool:
    """Return True when the commercial Nullis Pro extension is available."""
    return get_pro_plugin() is not None


def register_plugin_routes(app: Any, runtime: Any) -> list[str]:
    """Mount plugin-provided FastAPI routes when the loaded plugin implements `register_routes`."""
    plugin = get_pro_plugin()
    if plugin is None:
        return []
    fn = getattr(plugin, "register_routes", None)
    if not callable(fn):
        return []
    routes = fn(app, runtime)
    return [str(r) for r in (routes or [])]


def get_plugin_ui_modules() -> list[dict[str, Any]]:
    """Return validated same-origin UI modules declared by the active plugin."""
    plugin = get_pro_plugin()
    if plugin is None:
        return []
    fn = getattr(plugin, "register_ui_modules", None)
    if not callable(fn):
        return []
    validated: list[dict[str, Any]] = []
    for item in fn() or []:
        if not isinstance(item, dict):
            continue
        mod_id = str(item.get("id") or "").strip()
        label = str(item.get("label") or "").strip()
        slot = str(item.get("slot") or "").strip().lower()
        module_url = str(item.get("module_url") or "").strip()
        if not mod_id or not label or slot not in {"sidebar", "settings"}:
            continue
        if not (module_url.startswith("/api/pro/") or module_url.startswith("/static/")):
            continue
        validated.append(
            {
                "id": mod_id,
                "label": label,
                "slot": slot,
                "module_url": module_url,
                "export_name": str(item.get("export_name") or ("register" if slot == "sidebar" else "render")),
                "order": int(item.get("order", 90)),
            }
        )
    return validated


def get_active_policy_overrides(config: Any | None = None) -> dict[str, Any]:
    """Normalize active IT policy overrides from the plugin into a canonical dict."""
    base: dict[str, Any] = {
        "locked_settings": {},
        "allowed_models": [],
        "source": None,
    }
    plugin = get_pro_plugin()
    if plugin is None:
        return base
    fn = getattr(plugin, "get_policy_overrides", None)
    if not callable(fn):
        return base
    raw = fn(config)
    if not isinstance(raw, dict):
        return base

    if "locked_settings" in raw or "allowed_models" in raw or "source" in raw:
        locked = raw.get("locked_settings")
        allowed = raw.get("allowed_models")
        source = raw.get("source")
        out = dict(raw)
        out["locked_settings"] = dict(locked) if isinstance(locked, dict) else {}
        out["allowed_models"] = [str(m) for m in allowed] if isinstance(allowed, list) else []
        out["source"] = str(source) if source else None
        return out

    # Flat {setting_key: locked_value} shorthand
    return {
        "locked_settings": dict(raw),
        "allowed_models": [],
        "source": None,
    }


def apply_policy_overrides(cfg: Any) -> dict[str, Any]:
    """Apply IT policy locks and allowed-model allowlists to a loaded RagConfig."""
    policy = get_active_policy_overrides(cfg)
    for key, val in policy["locked_settings"].items():
        if hasattr(cfg, key):
            setattr(cfg, key, val)
    allowed_models = policy["allowed_models"]
    if allowed_models and getattr(cfg, "llm_model", None) not in allowed_models:
        cfg.llm_model = allowed_models[0]
    return policy


def run_before_llm_request(
    messages: list[dict[str, Any]],
    context: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Invoke plugin `before_llm_request` hook (e.g. local PII redaction); no-op in Community."""
    plugin = get_pro_plugin()
    if plugin is None:
        return messages, {}
    fn = getattr(plugin, "before_llm_request", None)
    if not callable(fn):
        return messages, {}
    copied = copy.deepcopy(messages)
    res = fn(copied, dict(context))
    if isinstance(res, tuple) and len(res) == 2:
        new_msgs, meta = res
        return list(new_msgs), dict(meta or {})
    if isinstance(res, list):
        return res, {}
    return messages, {}


def run_before_export(
    payload: dict[str, Any],
    context: dict[str, Any],
) -> dict[str, Any]:
    """Invoke plugin `before_export` hook (e.g. redaction & compliance stamping); no-op in Community."""
    plugin = get_pro_plugin()
    if plugin is None:
        return payload
    fn = getattr(plugin, "before_export", None)
    if not callable(fn):
        return payload
    copied = copy.deepcopy(payload)
    res = fn(copied, dict(context))
    return dict(res) if isinstance(res, dict) else payload
