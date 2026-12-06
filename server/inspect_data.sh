#!/usr/bin/env bash
set -euo pipefail
if [[ $# -lt 1 || $# -gt 2 ]]; then
    echo 'Usage: bash server/inspect_data.sh DATA_ROOT [NEW_OUTPUT_DIRECTORY]' >&2
    exit 2
fi
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_root"
python_bin="${PYTHON_BIN:-python}"
output="${2:-artifacts/data/inspection_$(date -u +%Y%m%dT%H%M%SZ)}"
"$python_bin" run.py inspect-data --data-root "$1" --output "$output"
