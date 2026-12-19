#!/usr/bin/env bash
set -euo pipefail

# Nullis — Linux (Ubuntu / Debian) Launcher
# Defaults to Browser UI mode (http://127.0.0.1:8420); pass --native for PyWebView GTK/WebKit or --serve for headless API.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"
export PYTHONPATH="${SCRIPT_DIR}/src${PYTHONPATH:+:${PYTHONPATH}}"

MODE="browser"
EXTRA_ARGS=()

for arg in "$@"; do
  case "${arg}" in
    --native)
      MODE="native"
      ;;
    --browser)
      MODE="browser"
      ;;
    --serve)
      MODE="serve"
      ;;
    -h|--help)
      cat <<'EOF'
Usage: ./launch_linux.sh [--browser | --native | --serve] [extra rag_agent args...]

  --browser   Start Nullis and open the Web UI in your default browser (default)
  --native    Start Nullis in a native GTK3/WebKit2GTK desktop window
  --serve     Start the headless FastAPI backend & Web UI at http://127.0.0.1:8420
EOF
      exit 0
      ;;
    *)
      EXTRA_ARGS+=("${arg}")
      ;;
  esac
done

if [[ -x "${SCRIPT_DIR}/.venv/bin/python" ]]; then
  PY_CMD=("${SCRIPT_DIR}/.venv/bin/python")
elif command -v uv >/dev/null 2>&1; then
  PY_CMD=(uv run --no-sync python)
else
  echo "ERROR: .venv not found and uv is not on PATH. Run ./scripts/install_linux.sh first." >&2
  exit 1
fi

case "${MODE}" in
  serve)
    exec "${PY_CMD[@]}" -m rag_agent serve "${EXTRA_ARGS[@]}"
    ;;
  native)
    exec "${PY_CMD[@]}" -m rag_agent desktop "${EXTRA_ARGS[@]}"
    ;;
  *)
    exec "${PY_CMD[@]}" -m rag_agent desktop --browser "${EXTRA_ARGS[@]}"
    ;;
esac
