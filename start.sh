#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

setup=false
backend_only=false
no_overlay=false
for arg in "$@"; do
  case "$arg" in
    --setup) setup=true ;;
    --backend-only) backend_only=true ;;
    --no-overlay) no_overlay=true ;;
    *) printf 'Usage: %s [--setup] [--no-overlay] [--backend-only]\n' "$0" >&2; exit 2 ;;
  esac
done

if [[ "$(uname -s)" != Darwin || "$(uname -m)" != arm64 ]]; then
  printf 'ClearStage requires native Apple Silicon macOS.\n' >&2
  exit 1
fi

export AI_PROVIDER=local
export HF_HUB_DISABLE_TELEMETRY=1
install_backend() {
  if command -v uv >/dev/null; then
    UV_CACHE_DIR="$PWD/.uv-cache" uv pip install --python .venv/bin/python "$@"
  else
    .venv/bin/python -m pip install "$@"
  fi
}

if "$setup"; then
  if [[ ! -x .venv/bin/python ]]; then
    python3.12 -m venv .venv
  fi
  install_backend -r backend/requirements.txt
  mlx_version=$(.venv/bin/python -c 'from importlib.metadata import version; print(version("mlx"))')
  lm_version=$(.venv/bin/python -c 'from importlib.metadata import version; print(version("mlx-lm"))')
  fast_constraints=(-r backend/requirements.txt "mlx==$mlx_version" "mlx-lm==$lm_version")
  english_data='en-core-web-sm @ https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl'
  if ! install_backend "${fast_constraints[@]}" "$english_data" 'kokoro-mlx==0.1.4' &&
     ! install_backend "${fast_constraints[@]}" "$english_data" 'mlx-audio>=0.4,<1' 'misaki[en]>=0.9.4'; then
    printf 'Kokoro could not be installed with the existing MLX stack. Mode 1 can use offline OmniVoice.\n' >&2
  fi
  .venv/bin/python -m backend.config
  .venv/bin/python -m backend.build_demo_cache --verify
  if ! "$backend_only"; then
    npm --prefix frontend ci --no-audit --no-fund
    npm --prefix frontend run build
    if ! "$no_overlay"; then
      npm --prefix overlay ci --no-audit --no-fund
      node overlay/node_modules/electron/install.js
    fi
  fi
  exit
fi

if [[ ! -x .venv/bin/python ]]; then
  printf 'Run ./start.sh --setup first.\n' >&2
  exit 1
fi

export HF_HUB_OFFLINE=1
backend=(.venv/bin/python -m uvicorn backend.main:app --host localhost --port 8000 --no-access-log)
if "$backend_only"; then
  exec "${backend[@]}"
fi

if ! command -v node >/dev/null || [[ ! -f frontend/node_modules/vite/bin/vite.js ]]; then
  printf 'Frontend dependencies are missing. Run ./start.sh --setup first.\n' >&2
  exit 1
fi
if ! "$no_overlay"; then
  electron="$PWD/overlay/node_modules/electron/dist/Electron.app/Contents/MacOS/Electron"
  if [[ ! -x "$electron" ]]; then
    printf 'Electron is missing. Run ./start.sh --setup or launch with --no-overlay.\n' >&2
    exit 1
  fi
fi

pids=()
cleanup() {
  if [[ -n "${pids[0]-}" ]]; then
    kill -TERM "${pids[@]}" 2>/dev/null || true
    wait "${pids[@]}" 2>/dev/null || true
  fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

await_http() {
  local pid="$1" url="$2" attempt
  for attempt in {1..80}; do
    if ! kill -0 "$pid" 2>/dev/null; then
      break
    fi
    if curl --fail --silent --noproxy '*' --max-time 1 "$url" >/dev/null; then
      return
    fi
    sleep 0.25
  done
  printf 'Service failed to start at %s\n' "$url" >&2
  return 1
}

for url in http://localhost:8000/api/health http://localhost:5173/stage; do
  if curl --silent --noproxy '*' --max-time 1 "$url" >/dev/null; then
    printf 'A service is already running at %s\n' "$url" >&2
    exit 1
  fi
done

"${backend[@]}" &
pids+=("$!")
await_http "$!" http://localhost:8000/api/health

(cd frontend && exec node ./node_modules/vite/bin/vite.js) &
pids+=("$!")
await_http "$!" http://localhost:5173/stage

if ! "$no_overlay"; then
  "$electron" "$PWD/overlay" &
  pids+=("$!")
fi

while true; do
  for pid in "${pids[@]}"; do
    if ! kill -0 "$pid" 2>/dev/null; then
      status=0
      wait "$pid" || status=$?
      exit "$status"
    fi
  done
  sleep 0.5
done
