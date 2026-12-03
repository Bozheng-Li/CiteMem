#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/.." && pwd)
cd "$root"
job=${1:?existing allocation ID}; shift
[[ "$job" =~ ^[0-9]+$ ]] || exit 2
[[ "$(squeue -h -j "$job" -o '%j|%T')" == 'llm-train|RUNNING' ]] || { echo 'Expected a running llm-train allocation' >&2; exit 2; }
log="$root/runs/local_embedding_service/$job"
mkdir -p "$log"
exec 9>"$log/launch.lock"
flock -n 9 || { echo 'Another service launch is active' >&2; exit 1; }
# The running step owns the bound socket; its receipt distinguishes a stale pid or log.
if [[ -f "$log/ready.json" ]]; then
  step=$(../.venv/bin/python -c 'import json,sys;print(json.load(open(sys.argv[1]))["step"])' "$log/ready.json")
  if squeue --steps -h -j "$job" -o '%i' | grep -Fxq "$step"; then echo "Service already running in $step"; exit 0; fi
fi
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
printf -v stamp '%(%Y%m%dT%H%M%S)T' -1
nohup srun --jobid="$job" --job-name=citemem-embedding --overlap --exact -n1 -c1 \
  ../.venv/bin/python -u scripts/serve_local_embeddings.py --output "$log" "$@" \
  >"$log/$stamp.log" 2>&1 </dev/null 9>&- &
launcher=$!
for ((i=0;i<55;i++)); do
  if [[ "$log/ready.json" -nt "$log/$stamp.log" || -s "$log/$stamp.log" ]] && grep -q '"weights_sha256"' "$log/$stamp.log"; then
    cat "$log/ready.json";exit 0
  fi
  if ! kill -0 "$launcher" 2>/dev/null; then tail -n 16 "$log/$stamp.log" >&2;exit 1;fi
  sleep 1
done
echo "Launcher $launcher is still starting. Inspect $log/$stamp.log" >&2
exit 1
