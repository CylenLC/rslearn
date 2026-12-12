#!/usr/bin/env bash
# Combined S1/S2 and Landsat pipeline. Extra CLI flags select the Landsat route.
set -euo pipefail
: "${DATASET:?Set DATASET to a local rslearn dataset}"
: "${OSS_PREFIX:?Set OSS_PREFIX to the oss:// prefix for this run}"
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python_bin="${PYTHON_BIN:-python}"
exec "$python_bin" "$script_dir/basin_cdse_batch.py" \
  --root "$DATASET" --oss-prefix "$OSS_PREFIX" --s1s2 "$@"
