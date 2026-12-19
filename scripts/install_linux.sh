#!/usr/bin/env bash
set -euo pipefail

# Nullis — Ubuntu / Debian Linux Setup Script
# Installs optional system runtime libraries, uv, Python 3.12+ environment, and optional .desktop launcher.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

INSTALL_NATIVE=0
CREATE_DESKTOP_ENTRY=0
SKIP_APT=0
PYTHON_VERSION="3.12"

usage() {
  cat <<'EOF'
Usage: ./scripts/install_linux.sh [OPTIONS]

Options:
  --native          Install optional GTK3 / WebKit2GTK packages for the native pywebview window
  --desktop-entry   Install a desktop application menu entry (~/.local/share/applications/nullis.desktop)
  --skip-apt        Skip sudo apt-get package installation (if libraries are already installed)
  --python VER      Python version for uv sync (default: 3.12)
  -h, --help        Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --native)
      INSTALL_NATIVE=1
      shift
      ;;
    --desktop-entry)
      CREATE_DESKTOP_ENTRY=1
      shift
      ;;
    --skip-apt)
      SKIP_APT=1
      shift
      ;;
    --python)
      if [[ $# -lt 2 ]]; then
        echo "ERROR: --python requires a version argument (e.g. 3.12)" >&2
        exit 1
      fi
      PYTHON_VERSION="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "ERROR: Unknown option: $1" >&2
      usage
      exit 1
      ;;
  esac
done

echo "=== Nullis — Linux (Ubuntu / Debian) Installer ==="

# 1. System shared libraries for OpenCV / RapidOCR (and optional GTK/WebKit2 native window)
if [[ "${SKIP_APT}" -eq 0 ]]; then
  if command -v apt-get >/dev/null 2>&1; then
    echo "[1/4] Installing required system libraries via apt-get..."
    APT_PKGS=(git curl ca-certificates libgl1 libglib2.0-0 libsm6 libxext6 libxrender1)
    if [[ "${INSTALL_NATIVE}" -eq 1 ]]; then
      APT_PKGS+=(python3-gi python3-gi-cairo gir1.2-gtk-3.0)
      if apt-cache show gir1.2-webkit2-4.1 >/dev/null 2>&1; then
        APT_PKGS+=(gir1.2-webkit2-4.1)
      elif apt-cache show gir1.2-webkit2-4.0 >/dev/null 2>&1; then
        APT_PKGS+=(gir1.2-webkit2-4.0)
      fi
    fi
    if [[ "$(id -u)" -eq 0 ]]; then
      apt-get update
      apt-get install -y --no-install-recommends "${APT_PKGS[@]}"
    elif command -v sudo >/dev/null 2>&1; then
      sudo apt-get update
      sudo apt-get install -y --no-install-recommends "${APT_PKGS[@]}"
    else
      echo "  Warning: sudo not found; please install: ${APT_PKGS[*]}" >&2
    fi
  else
    echo "[1/4] Non-Debian distro detected (no apt-get); ensure OpenGL/GLib runtime libs are installed."
  fi
else
  echo "[1/4] Skipping apt-get step (--skip-apt)."
fi

# 2. Ensure uv is installed
echo "[2/4] Checking uv package manager..."
if ! command -v uv >/dev/null 2>&1; then
  if [[ -x "${HOME}/.local/bin/uv" ]]; then
    export PATH="${HOME}/.local/bin:${PATH}"
  else
    echo "  Installing uv..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="${HOME}/.local/bin:${PATH}"
  fi
fi

if ! command -v uv >/dev/null 2>&1; then
  echo "ERROR: 'uv' could not be found on PATH. Add \$HOME/.local/bin to PATH and retry." >&2
  exit 1
fi

# 3. Sync virtual environment & verify core imports
echo "[3/4] Installing Python ${PYTHON_VERSION} and syncing Nullis dependencies..."
uv python install "${PYTHON_VERSION}"
uv sync --python "${PYTHON_VERSION}"

uv run --no-sync python -c "import cv2, rapidocr_onnxruntime, onnxruntime, rag_agent; print('  Core imports OK')"
uv run --no-sync python -m rag_agent status

# 4. Hardware / local AI engine hints & optional .desktop launcher
echo "[4/4] Checking local GPU & AI runtime status..."
if command -v nvidia-smi >/dev/null 2>&1; then
  GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 || true)"
  echo "  NVIDIA GPU detected: ${GPU_NAME:-available} (CUDA / Vulkan supported)"
elif ls /dev/dri/renderD* >/dev/null 2>&1; then
  echo "  DRM render node detected (/dev/dri/renderD*) — Vulkan GPU acceleration available"
else
  echo "  No discrete GPU detected — Nullis will run cleanly on CPU with ONNX embeddings & reranking"
fi

if curl -fsS --max-time 2 http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
  echo "  Ollama detected at http://127.0.0.1:11434"
else
  echo "  Tip: Built-in Hugging Face GGUF models work out of the box inside AI Models (no Ollama required)."
  echo "       Optional Ollama install: curl -fsSL https://ollama.com/install.sh | sh"
fi

if [[ "${CREATE_DESKTOP_ENTRY}" -eq 1 ]]; then
  APP_DIR="${HOME}/.local/share/applications"
  ICON_DIR="${HOME}/.local/share/icons/hicolor/scalable/apps"
  mkdir -p "${APP_DIR}" "${ICON_DIR}"
  if [[ -f "${REPO_ROOT}/docs/assets/nullis-icon.svg" ]]; then
    cp "${REPO_ROOT}/docs/assets/nullis-icon.svg" "${ICON_DIR}/nullis.svg"
  fi
  LAUNCH_MODE="--browser"
  if [[ "${INSTALL_NATIVE}" -eq 1 ]]; then
    LAUNCH_MODE="--native"
  fi
  cat > "${APP_DIR}/nullis.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=Nullis
Comment=Local-First Agentic Hybrid RAG Desktop Workbench
Exec="${REPO_ROOT}/launch_linux.sh" ${LAUNCH_MODE}
Icon=nullis
Terminal=false
Categories=Utility;Office;Development;
StartupNotify=true
EOF
  chmod +x "${APP_DIR}/nullis.desktop"
  echo "  Installed desktop launcher: ${APP_DIR}/nullis.desktop"
fi

chmod +x "${REPO_ROOT}/launch_linux.sh" "${REPO_ROOT}/scripts/install_linux.sh"

echo ""
echo "Setup complete! Launch Nullis anytime with:"
echo "  ./launch_linux.sh            # Browser UI at http://127.0.0.1:8420 (recommended)"
echo "  ./launch_linux.sh --native   # Native GTK/WebKit window (requires --native apt deps)"
echo "  ./launch_linux.sh --serve    # Headless FastAPI server"
