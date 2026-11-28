"""Plugin discovery interface for optional commercial extensions (nullis-pro)."""

from __future__ import annotations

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
