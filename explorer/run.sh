#!/usr/bin/env bash
# Launch the ECG Age & Sex CBM Explorer FastAPI server.
# Usage: ./explorer/run.sh [--precalc] [PORT=8042] [HOST=127.0.0.1]
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
UVICORN="$REPO_ROOT/.venv/bin/uvicorn"

if [[ ! -x "$UVICORN" ]]; then
  echo "uvicorn not found at $UVICORN" >&2
  exit 1
fi

MODE="${ECG_EXPLORER_MODE:-${EXPLORER_MODE:-auto}}"
if [[ "${1:-}" == "--precalc" ]]; then
  MODE="precalc"
  shift
fi

PORT="${1:-${EXPLORER_PORT:-8042}}"
HOST="${2:-${EXPLORER_HOST:-127.0.0.1}}"

cd "$REPO_ROOT"
export ECG_EXPLORER_MODE="$MODE"
export EXPLORER_MODE="$MODE"
echo "Starting ECG Age & Sex CBM Explorer (mode=${MODE}) at http://${HOST}:${PORT}"
exec "$UVICORN" explorer.app:app --host "$HOST" --port "$PORT"
