#!/usr/bin/env bash
set -euo pipefail

OUTPUT="${1:-ltsim_ccic_amd64.tar.zst}"
docker image inspect ltsim:ccic >/dev/null
if command -v zstd >/dev/null 2>&1; then
  docker save ltsim:ccic | zstd -T0 -6 -o "$OUTPUT"
  echo "Created $OUTPUT"
else
  OUTPUT="${OUTPUT%.zst}"
  [[ "$OUTPUT" == *.tar ]] || OUTPUT="$OUTPUT.tar"
  docker save -o "$OUTPUT" ltsim:ccic
  echo "Created $OUTPUT (zstd was unavailable)"
fi
