#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/.." && pwd)
project=$(dirname -- "$root")
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$root/src:$project/Code" TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$root"
exec "$project/.venv/bin/python" "$root/scripts/cluster_smoke_step.py" "$@"
