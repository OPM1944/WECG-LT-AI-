#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IS_WSL=0
if [[ -r /proc/sys/kernel/osrelease ]] && grep -qi microsoft /proc/sys/kernel/osrelease; then
  IS_WSL=1
fi
DEFAULT_HOST="127.0.0.1"
if [[ "$IS_WSL" == "1" ]]; then
  # Binding every WSL interface keeps the normal Windows localhost-forwarding
  # path working and also exposes the WSL VM address as a reliable fallback.
  DEFAULT_HOST="0.0.0.0"
fi
HOST="${ECG_DEMO_HOST:-$DEFAULT_HOST}"
PORT="${ECG_DEMO_PORT:-8000}"
IMAGE="${LTSIM_IMAGE:-ltsim:ccic}"
THREADS="${ECG_LIVE_THREADS:-8}"
CPUSET="${ECG_LIVE_CPUSET:-}"
PREFLIGHT_TEXT="${ECG_LIVE_PREFLIGHT_RECORDS:-}"
FULL_PROCESSES="${ECG_FULL_PROCESSES:-$(nproc)}"
FULL_THREADS="${ECG_FULL_THREADS_PER_PROCESS:-1}"
AUTO_OPEN_BROWSER="${ECG_DEMO_AUTO_OPEN_BROWSER:-1}"
export PYTHONUNBUFFERED=1

info() { printf '[INFO] %s\n' "$*"; }
ok() { printf '[ OK ] %s\n' "$*"; }
fail() { printf '[FAIL] %s\n' "$*" >&2; exit 2; }

require_file() {
  local label="$1" path="$2"
  [[ -f "$path" ]] || fail "$label is missing: $path"
  ok "$label"
}

require_executable() {
  local label="$1" path="$2"
  [[ -x "$path" ]] || fail "$label is missing or not executable: $path"
  ok "$label"
}

select_python() {
  if [[ -n "${PYTHON_BIN:-}" ]]; then
    if [[ ! -x "$PYTHON_BIN" ]] || ! "$PYTHON_BIN" -c 'import numpy, scipy, torch' >/dev/null 2>&1; then
      echo "PYTHON_BIN must point to an executable Python with numpy, scipy and torch installed." >&2
      exit 2
    fi
    return
  fi

  local candidates=("$ROOT/.venv/bin/python")
  if [[ -n "${CONDA_PREFIX:-}" ]]; then
    candidates+=("$CONDA_PREFIX/bin/python")
  fi
  local discovered
  for discovered in python3 python; do
    if command -v "$discovered" >/dev/null 2>&1; then
      candidates+=("$(command -v "$discovered")")
    fi
  done

  local candidate
  for candidate in "${candidates[@]}"; do
    if [[ -x "$candidate" ]] && "$candidate" -c 'import numpy, scipy, torch' >/dev/null 2>&1; then
      PYTHON_BIN="$candidate"
      return
    fi
  done

  echo "No usable Python was found. Set PYTHON_BIN to a Python with numpy, scipy and torch installed." >&2
  exit 2
}

printf '\nWECG-LT live native startup\n'
printf '===========================\n'
info "repository: $ROOT"
if [[ "$IS_WSL" == "1" ]]; then
  info "environment: WSL detected; listening on $HOST for Windows access"
else
  info "environment: Linux; listening on $HOST"
fi

select_python
ok "host Python: $PYTHON_BIN"

[[ -n "${LTSIM_AUTH_CODE:-}" ]] || fail "LTSIM_AUTH_CODE is not exported in the current shell"
ok "runtime authorization variable is exported (value is not printed)"

cd "$ROOT"
require_file "WECG-L3 checkpoint" \
  "outputs/rhythmtail_lt/wecg_twin_tailrisk_20260720/l3/best.pt"
require_file "5x128 ECG feature cache" \
  "outputs/rhythmtail_lt/wecg_sw2_inspired_fast_20260720/qrs_organized_features.npz"
require_file "frontend test evidence" "ecg_frontend/assets/wecg-l3-native-test.json"
require_executable "LTsim license manager" \
  "app/workspace/bitanswer/lt-simulator__LicenseManager64"
if ! command -v docker >/dev/null 2>&1; then
  if [[ "$IS_WSL" == "1" ]]; then
    fail "docker CLI is unavailable; install/start Docker Desktop and enable this distribution under Settings > Resources > WSL Integration"
  fi
  fail "docker CLI is unavailable"
fi
ok "docker CLI: $(command -v docker)"
if ! docker info >/dev/null 2>&1; then
  if [[ "$IS_WSL" == "1" ]]; then
    fail "Docker daemon is unreachable; start Docker Desktop and enable this distribution under Settings > Resources > WSL Integration"
  fi
  fail "Docker daemon is unreachable; start Docker and confirm the current user can access it"
fi
ok "Docker daemon is reachable"
docker image inspect "$IMAGE" >/dev/null 2>&1 || fail "Docker image '$IMAGE' is missing in the current Docker context"
ok "Docker image: $IMAGE"

"$PYTHON_BIN" ecg_frontend/generate_wecg_data.py --check >/dev/null || fail "frontend evidence does not match data.js"
ok "frontend evidence and generated data agree"

args=(
  ecg_frontend/server.py
  --host "$HOST"
  --port "$PORT"
  --enable-live-native
  --live-python-bin "$PYTHON_BIN"
  --live-docker-image "$IMAGE"
  --live-cpu-threads "$THREADS"
  --live-full-processes "$FULL_PROCESSES"
  --live-full-threads-per-process "$FULL_THREADS"
)
if [[ -n "$PREFLIGHT_TEXT" ]]; then
  read -r -a preflight_records <<<"$PREFLIGHT_TEXT"
  args+=(--live-preflight-records "${preflight_records[@]}")
else
  args+=(--live-preflight-records)
fi
if [[ -n "$CPUSET" ]]; then
  args+=(--live-cpuset-cpus "$CPUSET")
fi

printf '\n'
ok "startup checks passed"
if [[ "$IS_WSL" == "1" ]]; then
  echo "[URL ] Inside WSL:       http://127.0.0.1:$PORT/"
  WSL_IP="$(hostname -I 2>/dev/null | awk '{print $1}')"
  if [[ -n "$WSL_IP" ]]; then
    echo "[URL ] Windows fallback: http://$WSL_IP:$PORT/"
  fi
  echo "[NOTE] Keep this WSL terminal open. Try Windows localhost first; if it fails, use the WSL-IP URL above."
else
  echo "[URL ] Browser:     http://$HOST:$PORT/"
fi
echo "[TEST] In a second WSL terminal: curl http://127.0.0.1:$PORT/api/health"
echo "[WAIT] The next 'WECG-L3 ECG frontend' line means the HTTP server is listening."
echo "[INFO] Small runs use the single-worker warm button; full runs have a separate READY/GO pool window."
echo "[INFO] Full-pool warmup: ${FULL_PROCESSES} independent processes x ${FULL_THREADS} thread; this is not scored latency."
printf '\n'

if [[ "$IS_WSL" == "1" && "$AUTO_OPEN_BROWSER" == "1" ]] && command -v powershell.exe >/dev/null 2>&1; then
  BROWSER_URL="http://localhost:$PORT/"
  if [[ -n "${WSL_IP:-}" ]]; then
    BROWSER_URL="http://$WSL_IP:$PORT/"
  fi
  info "Windows browser will open automatically after the health endpoint becomes ready"
  (
    if "$PYTHON_BIN" - "$PORT" <<'PY'
import sys
import time
from urllib.request import urlopen

url = f"http://127.0.0.1:{sys.argv[1]}/api/health"
for _ in range(120):
    try:
        with urlopen(url, timeout=0.5):
            raise SystemExit(0)
    except OSError:
        time.sleep(0.25)
raise SystemExit(1)
PY
    then
      powershell.exe -NoProfile -Command "Start-Process '$BROWSER_URL'" >/dev/null 2>&1 || true
    fi
  ) &
fi

exec "$PYTHON_BIN" "${args[@]}"
