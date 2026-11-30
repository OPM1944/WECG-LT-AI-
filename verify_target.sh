#!/usr/bin/env bash
set -euo pipefail

ROOT="${1:-$PWD}"
ROOT="$(cd "$ROOT" && pwd)"
EXPECTED_CHECKPOINT="890c0dedde017dfc10bb0efc315d246ebcd6aaf1b7414df6e393f071ee7796bb"
EXPECTED_IMAGE_ID="sha256:bef282fe8e4c44e8eb283ee68765691d89c4c354de441f47626c351fff1ab91b"

fail() { echo "[FAIL] $*" >&2; exit 1; }
ok() { echo "[ OK ] $*"; }
warn() { echo "[WARN] $*"; }

[[ "$(uname -m)" == "x86_64" ]] || fail "The supplied LTsim image is amd64/x86_64"
ok "architecture: $(uname -m)"

command -v docker >/dev/null || fail "docker is not installed"
IMAGE_ID="$(docker image inspect ltsim:ccic --format '{{.Id}}' 2>/dev/null)" || fail "docker image ltsim:ccic is missing"
if [[ "$IMAGE_ID" == "$EXPECTED_IMAGE_ID" ]]; then
  ok "Docker image matches the source machine"
else
  warn "ltsim:ccic image ID differs: $IMAGE_ID"
fi

LICENSE="$ROOT/app/workspace/bitanswer/lt-simulator__LicenseManager64"
[[ -x "$LICENSE" ]] || fail "LTsim license manager is missing or not executable"
ok "license manager is present"

CHECKPOINT="$ROOT/outputs/rhythmtail_lt/wecg_twin_tailrisk_20260720/l3/best.pt"
[[ -f "$CHECKPOINT" ]] || fail "checkpoint is missing"
ACTUAL_CHECKPOINT="$(sha256sum "$CHECKPOINT" | awk '{print $1}')"
[[ "$ACTUAL_CHECKPOINT" == "$EXPECTED_CHECKPOINT" ]] || fail "checkpoint hash mismatch"
ok "checkpoint SHA-256 matches"

select_python() {
  if [[ -n "${PYTHON_BIN:-}" ]] && [[ -x "$PYTHON_BIN" ]] && "$PYTHON_BIN" -c 'import numpy, scipy, torch' >/dev/null 2>&1; then
    return
  fi
  local candidates=("$ROOT/.venv/bin/python")
  if [[ -n "${CONDA_PREFIX:-}" ]]; then candidates+=("$CONDA_PREFIX/bin/python"); fi
  local name candidate
  for name in python3 python; do
    if command -v "$name" >/dev/null 2>&1; then candidates+=("$(command -v "$name")"); fi
  done
  for candidate in "${candidates[@]}"; do
    if [[ -x "$candidate" ]] && "$candidate" -c 'import numpy, scipy, torch' >/dev/null 2>&1; then
      PYTHON_BIN="$candidate"
      return
    fi
  done
  fail "set PYTHON_BIN to Python with numpy, scipy and torch"
}
select_python
ok "host Python: $PYTHON_BIN"

"$PYTHON_BIN" -m py_compile \
  "$ROOT/ecg_frontend/server.py" \
  "$ROOT/ecg_frontend/live_native.py" \
  "$ROOT/tools/ecg_wecg_live_native_worker.py" \
  "$ROOT/tools/run_ecg_wecg_live_full_parallel.py" \
  "$ROOT/tools/eval_ecg_wecg_sw2_native_gate.py"
ok "Python sources compile"

"$PYTHON_BIN" "$ROOT/ecg_frontend/generate_wecg_data.py" --check >/dev/null
ok "frontend evidence and generated data agree"

"$PYTHON_BIN" - "$ROOT" <<'PY'
from pathlib import Path
import json
import sys
import numpy as np
import torch

root = Path(sys.argv[1])
manifest = [line.strip() for line in (root / "outputs/rhythmtail_lt/splits/chapman_test.txt").read_text().splitlines() if line.strip()]
assert len(manifest) == 1537 and len(set(manifest)) == 1537
features = np.load(root / "outputs/rhythmtail_lt/wecg_sw2_inspired_fast_20260720/qrs_organized_features.npz", mmap_mode="r")
lookup = {str(value) for value in features["record_ids"]}
assert set(manifest) <= lookup
assert features["values"].shape[1:] == (5, 128)
checkpoint = torch.load(root / "outputs/rhythmtail_lt/wecg_twin_tailrisk_20260720/l3/best.pt", map_location="cpu", weights_only=False)
assert checkpoint["format"] == "ecg_wecg_twin_tailrisk_v1"
assert checkpoint["variant"] == "l3"
evidence = json.loads((root / "ecg_frontend/assets/wecg-l3-native-test.json").read_text())
assert len(evidence["records"]) == 1537
print("data_contract=1537 test records; features=5x128; checkpoint=WECG-L3")
PY
ok "model and data contract"

if [[ -n "${LTSIM_AUTH_CODE:-}" ]]; then
  ok "LTSIM_AUTH_CODE is exported for this shell"
else
  warn "LTSIM_AUTH_CODE is not exported yet; set it only when launching"
fi

echo "PORTABLE_DEMO_CHECK=PASS"
