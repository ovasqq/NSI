#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

runs=${RUNS:-/raid/ovasqq/neugn-runs}
out=${OUT:-"$runs/graph-completion-01"}
python=${PYTHON:-"$HOME/subgraph_isomorphism-git/.venv-gpu/bin/python"}
device=${DEVICE:-cuda:0}
raw_dir=${RAW_DIR:-"$HOME/subgraph_isomorphism-git/data/raw"}
dataset=${1:-both}
if (( $# > 0 )); then
    shift
fi
case "$dataset" in
    both) graphs=(dblp_proxy15 wikics) ;;
    dblp|dblp_proxy15) graphs=(dblp_proxy15) ;;
    wikics) graphs=(wikics) ;;
    *) printf 'Usage: %s [both|dblp|wikics] [benchmark options]\n' "$0" >&2; exit 2 ;;
esac

mkdir -p "$out"
exec 8>"$out/.run.lock"
flock -n 8 || { printf 'Run already active: %s\n' "$out" >&2; exit 1; }
revision=$(git rev-parse HEAD)
if [[ -f "$out/revision.txt" && $(<"$out/revision.txt") != "$revision" ]]; then
    printf 'Resume with the same Git revision or choose a new OUT: %s\n' "$out" >&2
    exit 2
fi
printf '%s\n' "$revision" > "$out/revision.txt"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
if [[ "$device" == cuda:0 ]]; then
    uuid=$(nvidia-smi -i "${GPU:-0}" --query-gpu=uuid --format=csv,noheader)
    [[ "$uuid" == GPU-* ]] || { printf 'Invalid GPU: %s\n' "${GPU:-0}" >&2; exit 2; }
    export CUDA_VISIBLE_DEVICES=$uuid
    "$python" -c 'import torch; print(torch.cuda.get_device_name(0), (torch.ones(1, device="cuda:0") + 1).item())'
fi
for graph in "${graphs[@]}"; do
    mkdir -p "$out/$graph"
    printf 'Starting %s at %s\n' "$graph" "$(date -Is)"
    "$python" -u -m experiments.benchmark_completion \
        --graph "$graph" --device "$device" --raw-dir "$raw_dir" --out "$out/$graph" "$@" \
        2>&1 | tee -a "$out/$graph/run.log"
    tar -czf "$out/$graph-reports.tar.gz.tmp" -C "$out" -- \
        revision.txt "$graph"/{settings,manifest,teacher-summary,training,image-cache,summary}.json \
        "$graph"/{run.log,records.jsonl}
    mv "$out/$graph-reports.tar.gz.tmp" "$out/$graph-reports.tar.gz"
    printf 'Reports %s/%s-reports.tar.gz\n' "$out" "$graph"
done
