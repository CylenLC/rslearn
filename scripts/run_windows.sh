#!/usr/bin/env bash
# Unified sequential S1/S2 + CDSE Landsat pipeline. Extra CLI flags are forwarded.
set -euo pipefail
: "${DATASET:?Set DATASET to a local rslearn dataset}"
: "${OSS_PREFIX:?Set OSS_PREFIX to a new, isolated oss:// prefix}"
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python_bin="${PYTHON_BIN:-python}"
exec "$python_bin" "$script_dir/basin_cdse_batch.py" \
  --root "$DATASET" --oss-prefix "$OSS_PREFIX" --s1s2 "$@"
