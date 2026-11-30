#!/usr/bin/env bash
set -u

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PORT="${ECG_DEMO_PORT:-8000}"
URL="http://127.0.0.1:$PORT/api/health"
IS_WSL=0
WSL_IP=""

ok() { printf '[ OK ] %s\n' "$*"; }
warn() { printf '[WARN] %s\n' "$*"; }
fail() { printf '[FAIL] %s\n' "$*"; }

printf 'WECG-LT live-demo diagnosis\n'
printf '============================\n'
printf 'repository: %s\n' "$ROOT"

if [[ -r /proc/sys/kernel/osrelease ]] && grep -qi microsoft /proc/sys/kernel/osrelease; then
  IS_WSL=1
  ok "WSL detected"
  WSL_IP="$(hostname -I 2>/dev/null | awk '{print $1}')"
  if [[ -n "$WSL_IP" ]]; then
    printf 'Windows browser fallback: http://%s:%s/\n' "$WSL_IP" "$PORT"
  else
    warn "could not determine the WSL VM address"
  fi
else
  warn "this shell does not look like WSL"
fi

if command -v docker >/dev/null 2>&1; then
  ok "docker CLI: $(command -v docker)"
  if docker info >/dev/null 2>&1; then
    ok "Docker daemon is reachable"
  else
    if [[ "$IS_WSL" == "1" ]]; then
      fail "Docker daemon is unreachable; start Docker Desktop and enable this distribution under Settings > Resources > WSL Integration"
    else
      fail "Docker daemon is unreachable; start Docker and confirm the current user can access it"
    fi
  fi
  if docker image inspect "${LTSIM_IMAGE:-ltsim:ccic}" >/dev/null 2>&1; then
    ok "Docker image: ${LTSIM_IMAGE:-ltsim:ccic}"
  else
    fail "Docker image '${LTSIM_IMAGE:-ltsim:ccic}' is missing in this Docker context"
  fi
else
  fail "docker CLI is unavailable"
fi

if [[ -n "${LTSIM_AUTH_CODE:-}" ]]; then
  ok "LTSIM_AUTH_CODE is exported (value not printed)"
else
  fail "LTSIM_AUTH_CODE is not exported in this shell"
fi

for relative in \
  outputs/rhythmtail_lt/wecg_twin_tailrisk_20260720/l3/best.pt \
  outputs/rhythmtail_lt/wecg_sw2_inspired_fast_20260720/qrs_organized_features.npz \
  ecg_frontend/assets/wecg-l3-native-test.json \
  app/workspace/bitanswer/lt-simulator__LicenseManager64; do
  if [[ -e "$ROOT/$relative" ]]; then
    ok "$relative"
  else
    fail "missing: $ROOT/$relative"
  fi
done

if command -v ss >/dev/null 2>&1 && ss -H -ltn 2>/dev/null | awk '{print $4}' | grep -Eq "(^|:)$PORT$"; then
  ok "TCP port $PORT is listening inside WSL"
else
  warn "TCP port $PORT is not listening inside WSL"
fi

PYTHON="${PYTHON_BIN:-}"
if [[ -z "$PYTHON" ]]; then
  if [[ -x "$ROOT/.venv/bin/python" ]]; then
    PYTHON="$ROOT/.venv/bin/python"
  elif command -v python3 >/dev/null 2>&1; then
    PYTHON="$(command -v python3)"
  elif command -v python >/dev/null 2>&1; then
    PYTHON="$(command -v python)"
  fi
fi

if [[ -z "$PYTHON" ]]; then
  fail "no Python is available to probe $URL"
  exit 1
fi

if "$PYTHON" -c 'import numpy, scipy, torch' >/dev/null 2>&1; then
  ok "host Python imports numpy, scipy and torch: $PYTHON"
else
  fail "host Python cannot import numpy, scipy and torch: $PYTHON"
fi

"$PYTHON" - "$URL" <<'PY'
import json
import sys
from urllib.error import URLError
from urllib.request import urlopen

url = sys.argv[1]
try:
    with urlopen(url, timeout=3) as response:
        payload = json.load(response)
except (OSError, URLError, ValueError) as error:
    print(f"[FAIL] HTTP health endpoint is unreachable: {url}")
    print(f"       {error}")
    print("       Keep the startup terminal open and look for the 'WECG-L3 ECG frontend' line.")
    raise SystemExit(1)

print(f"[ OK ] HTTP health endpoint: {url}")
print(f"       liveNativeEnabled={payload.get('liveNativeEnabled')}")
live = payload.get("liveNative") or {}
print(f"       liveNativeAvailable={live.get('available')}")
failed = [name for name, passed in (live.get("checks") or {}).items() if not passed]
if failed:
    print("[FAIL] live-native checks: " + ", ".join(failed))
else:
    print("[ OK ] live-native checks passed")
worker = live.get("worker") or {}
print(
    "       workerState="
    + str(worker.get("state", "stopped"))
    + "; workerReady="
    + str(bool(worker.get("ready")))
)
PY

if [[ "$IS_WSL" == "1" ]] && command -v powershell.exe >/dev/null 2>&1; then
  WINDOWS_URLS=("http://localhost:$PORT/api/health")
  if [[ -n "$WSL_IP" ]]; then
    WINDOWS_URLS+=("http://$WSL_IP:$PORT/api/health")
  fi
  for WINDOWS_URL in "${WINDOWS_URLS[@]}"; do
    if powershell.exe -NoProfile -Command "try { Invoke-WebRequest -UseBasicParsing -TimeoutSec 3 '$WINDOWS_URL' | Out-Null; exit 0 } catch { exit 1 }" >/dev/null 2>&1; then
      ok "Windows can reach $WINDOWS_URL"
    else
      warn "Windows cannot reach $WINDOWS_URL"
    fi
  done
fi

printf '\nIf WSL health passes but Windows localhost fails:\n'
printf '1. Keep the startup terminal open.\n'
printf '2. Open the printed WSL-IP URL in Windows.\n'
printf '3. Use http://<WSL-IP>:%s/api/health to distinguish networking from the web UI.\n' "$PORT"
