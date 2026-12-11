#!/usr/bin/env bash
# Check the GGUF files in CLEF_MODEL_DIR against deploy/models.sha256.
# Source: bartowski/Cloudflare_clef-flash-GGUF (install.py downloads them).
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
dir="${1:-${CLEF_MODEL_DIR:?usage: $0 <model dir> (or set CLEF_MODEL_DIR)}}"
cd "$dir"
# Low I/O priority: the files are 6.9 GB and production may share the disk.
nice -n 10 ionice -c3 sha256sum --check --strict "$here/models.sha256"
