#!/usr/bin/env bash
# Check the GGUF files in a model directory against deploy/models/<manifest>.sha256.
# Usage: deploy/verify-models.sh <model dir> [manifest]
# Default manifest: clef-flash (available manifests live in deploy/models/*.sha256).
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
dir="${1:-${CLEF_MODEL_DIR:?usage: $0 <model dir> [manifest] (or set CLEF_MODEL_DIR)}}"
manifest="${2:-clef-flash}"
if [[ -f "$manifest" ]]; then
  checksum_file="$(cd "$(dirname "$manifest")" && pwd)/$(basename "$manifest")"
elif [[ "$manifest" == *.sha256 && -f "$here/models/$manifest" ]]; then
  checksum_file="$here/models/$manifest"
elif [[ -f "$here/models/${manifest}.sha256" ]]; then
  checksum_file="$here/models/${manifest}.sha256"
else
  available="$(ls "$here/models" 2>/dev/null | sed 's/\.sha256$//' | tr '\n' ' ')"
  echo "Unknown model manifest: $manifest (available: ${available% })" >&2
  exit 2
fi
cd "$dir"
# Low I/O priority: model files are multi-GB and production may share the disk.
nice -n 10 ionice -c3 sha256sum --check --strict "$checksum_file"
