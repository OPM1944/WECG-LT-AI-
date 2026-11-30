#!/usr/bin/env bash
set -euo pipefail

BUNDLE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PAYLOAD="$BUNDLE_ROOT/payload"

if [[ $# -ne 1 ]]; then
  echo "Usage: $0 /absolute/path/to/LTSimulator" >&2
  echo "The target may be an existing LTSimulator root or a newly created empty directory." >&2
  exit 2
fi
TARGET="$1"

if [[ ! -d "$TARGET" ]]; then
  echo "Target directory does not exist: $TARGET" >&2
  exit 2
fi
TARGET="$(cd "$TARGET" && pwd)"
if [[ "$TARGET" == "/" ]] || [[ "$TARGET" == "$HOME" ]] || [[ "$TARGET" == "$BUNDLE_ROOT" ]]; then
  echo "Refusing unsafe target directory: $TARGET" >&2
  exit 2
fi

if [[ ! -d "$TARGET/app" ]] && [[ ! -d "$TARGET/tropsign_lt" ]]; then
  echo "[INFO] No legacy LTSimulator markers found; bootstrapping the portable demo into: $TARGET"
fi

cp -a "$PAYLOAD/." "$TARGET/"
chmod +x "$TARGET/scripts/start_ecg_live_native_demo.sh"
chmod +x "$TARGET/scripts/diagnose_ecg_live_demo.sh"
chmod +x "$TARGET/app/workspace/bitanswer/lt-simulator__LicenseManager64"

(cd "$TARGET" && sha256sum -c "$BUNDLE_ROOT/manifest-sha256.txt")

echo
echo "WECG-LT live demo installed into: $TARGET"
echo "Next:"
echo "  cd '$TARGET'"
echo "  export LTSIM_AUTH_CODE='your runtime authorization code'"
echo "  ./scripts/start_ecg_live_native_demo.sh"
