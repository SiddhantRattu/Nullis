"""Built-in GitHub Releases auto-update checker and SHA-256 verification helpers."""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import urllib.error
import urllib.request
from typing import Any, Callable

_SEMVER_RE = re.compile(r"v?(\d+)\.(\d+)(?:\.(\d+))?")


def parse_semver(version: str) -> tuple[int, int, int]:
    """Parse a version tag like 'v0.2.1' or '0.2' into a (major, minor, patch) tuple."""
    match = _SEMVER_RE.search(version.strip())
    if not match:
        raise ValueError(f"Invalid semantic version: {version!r}")
    major = int(match.group(1))
    minor = int(match.group(2))
    patch = int(match.group(3) or 0)
    return (major, minor, patch)


def is_newer_version(latest: str, current: str) -> bool:
    """Return True if `latest` is strictly newer than `current`."""
    try:
        return parse_semver(latest) > parse_semver(current)
    except ValueError:
        return False


def verify_sha256(data: bytes, expected_hex: str) -> bool:
    """Verify bytes against an expected SHA-256 hex digest using constant-time comparison."""
    digest = hashlib.sha256(data).hexdigest().lower()
    return hmac.compare_digest(digest, expected_hex.strip().lower())


def parse_checksums_file(text: str) -> dict[str, str]:
    """Parse `SHA256SUMS.txt` lines (`<sha256>  <filename>`) into {filename: hex}."""
    checksums: dict[str, str] = {}
    for line in text.splitlines():
        cleaned = line.strip()
        if not cleaned or cleaned.startswith("#"):
            continue
        parts = cleaned.split()
        if len(parts) >= 2 and re.fullmatch(r"[0-9a-fA-F]{64}", parts[0]):
            filename = parts[-1].lstrip("*")
            checksums[filename] = parts[0].lower()
    return checksums


def _default_json_fetcher(url: str, *, current_version: str, timeout: float) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": f"Nullis/{current_version}",
        },
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def check_for_updates(
    current_version: str,
    repo: str,
    *,
    fetcher: Callable[[str], dict[str, Any]] | None = None,
    timeout: float = 6.0,
) -> dict[str, Any]:
    """Check GitHub Releases API (`owner/repo`) for a newer release without raising."""
    cleaned_repo = repo.strip().strip("/")
    if not cleaned_repo or not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", cleaned_repo):
        return {
            "configured": False,
            "repo": cleaned_repo,
            "current_version": current_version,
            "latest_version": None,
            "update_available": False,
            "release_url": "",
            "published_at": "",
            "notes": "",
            "asset_name": "",
            "asset_url": "",
            "sha256_url": "",
            "error": "Set GitHub repo (`owner/repo`) in Settings or Admin to enable update checks.",
        }

    api_url = f"https://api.github.com/repos/{cleaned_repo}/releases/latest"
    try:
        data = (
            fetcher(api_url)
            if fetcher is not None
            else _default_json_fetcher(api_url, current_version=current_version, timeout=timeout)
        )
    except urllib.error.HTTPError as exc:
        return {
            "configured": True,
            "repo": cleaned_repo,
            "current_version": current_version,
            "latest_version": None,
            "update_available": False,
            "release_url": f"https://github.com/{cleaned_repo}/releases",
            "published_at": "",
            "notes": "",
            "asset_name": "",
            "asset_url": "",
            "sha256_url": "",
            "error": f"GitHub API returned HTTP {exc.code}",
        }
    except Exception as exc:
        return {
            "configured": True,
            "repo": cleaned_repo,
            "current_version": current_version,
            "latest_version": None,
            "update_available": False,
            "release_url": f"https://github.com/{cleaned_repo}/releases",
            "published_at": "",
            "notes": "",
            "asset_name": "",
            "asset_url": "",
            "sha256_url": "",
            "error": str(exc),
        }

    tag = str(data.get("tag_name") or "").strip()
    latest = tag.lstrip("v") or None
    notes = str(data.get("body") or "").strip()
    if len(notes) > 1500:
        notes = notes[:1497].rstrip() + "..."

    import sys as _sys

    if _sys.platform == "darwin":
        preferred_exts = (".dmg", ".pkg", ".tar.gz", ".zip")
    elif _sys.platform.startswith("linux"):
        preferred_exts = (".appimage", ".deb", ".rpm", ".tar.gz", ".zip")
    else:
        preferred_exts = (".msix", ".exe", ".msi", ".zip")

    asset_name = ""
    asset_url = ""
    sha256_url = ""
    best_rank = len(preferred_exts) + 1
    for asset in data.get("assets") or []:
        name = str(asset.get("name") or "")
        url = str(asset.get("browser_download_url") or "")
        lower = name.lower()
        if lower == "sha256sums.txt":
            sha256_url = url
        else:
            for rank, ext in enumerate(preferred_exts):
                if lower.endswith(ext) and rank < best_rank:
                    best_rank = rank
                    asset_name = name
                    asset_url = url
                    break

    update_available = bool(latest and is_newer_version(latest, current_version))
    return {
        "configured": True,
        "repo": cleaned_repo,
        "current_version": current_version,
        "latest_version": latest,
        "update_available": update_available,
        "release_url": str(data.get("html_url") or f"https://github.com/{cleaned_repo}/releases"),
        "published_at": str(data.get("published_at") or ""),
        "notes": notes,
        "asset_name": asset_name,
        "asset_url": asset_url,
        "sha256_url": sha256_url,
        "error": None,
    }
