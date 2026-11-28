#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

setup=false
for arg in "$@"; do
  case "$arg" in
    --setup) setup=true ;;
    --backend-only) ;;
    *) printf 'Usage: %s [--setup] [--backend-only]\n' "$0" >&2; exit 2 ;;
  esac
done

if [[ "$(uname -s)" != Darwin || "$(uname -m)" != arm64 ]]; then
  printf 'ClearStage requires native Apple Silicon macOS.\n' >&2
  exit 1
fi

export AI_PROVIDER=local
export HF_HUB_DISABLE_TELEMETRY=1
if "$setup"; then
  if [[ ! -x .venv/bin/python ]]; then
    python3.12 -m venv .venv
  fi
  if command -v uv >/dev/null; then
    UV_CACHE_DIR="$PWD/.uv-cache" uv pip install --python .venv/bin/python -r backend/requirements.txt
  else
    .venv/bin/python -m pip install -r backend/requirements.txt
  fi
  .venv/bin/python -m backend.config
  exit
fi

if [[ ! -x .venv/bin/python ]]; then
  printf 'Run ./start.sh --setup --backend-only first.\n' >&2
  exit 1
fi
export HF_HUB_OFFLINE=1
exec .venv/bin/python -m uvicorn backend.main:app --host localhost --port 8000 --no-access-log
