#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ ${1:-} == --worker ]]; then
    out=$2
    gpu=$3
    py=$4
    checkpoint=$5
    shift 5
    set +e
    (
        set -e
        CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
        export CUDA_VISIBLE_DEVICES OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
        git rev-parse HEAD
        nvidia-smi -i "$gpu"
        "$py" -u -m experiments.benchmark_dblp_fms --checkpoint "$checkpoint" --out "$out" "$@"
    ) 2>&1 | tee -a "$out/run.log"
    status=$?
    printf '%s\n' "$status" > "$out/exit_code"
    printf 'Exit code: %s\nResults: %s\n' "$status" "$out" | tee -a "$out/run.log"
    exec bash -i
fi

repo=${SERVER_REPO:-"$HOME/subgraph_isomorphism-git"}
py=${PYTHON:-"$repo/.venv-gpu/bin/python"}
gpu=${GPU:-0}
root=${RUN_ROOT:-/raid/ovasqq/neugn-runs}
session=${SESSION:-dblp-fms-paper}

[[ -x "$py" && -s data/raw/com-dblp.ungraph.txt.gz ]] || {
    printf 'Check Python and data/raw/com-dblp.ungraph.txt.gz in %s\n' "$PWD" >&2
    exit 1
}
checkpoint=${CHECKPOINT:-}
if [[ -z "$checkpoint" ]]; then
    previous=${PREVIOUS_RUN:-"$root/dblp_paper_vs_dfs_RKdMFOZn"}
    checkpoint=$("$py" -c 'import json,sys; print(json.load(open(sys.argv[1]))["checkpoint"])' "$previous/manifest.json")
fi
[[ -s "$checkpoint" ]] || { printf 'Missing DBLP checkpoint: %s\n' "$checkpoint" >&2; exit 1; }
if tmux has-session -t "=$session" 2>/dev/null; then
    printf 'tmux session already exists: %s\n' "$session" >&2
    exit 1
fi

if [[ -n ${OUT:-} ]]; then
    mkdir -p "$OUT"
    out=$(cd "$OUT" && pwd)
else
    out=$(mktemp -d "$root/dblp_fms_paper_XXXXXXXX")
fi
tmux new-session -d -s "$session" -c "$PWD" bash "$PWD/experiments/launch_dblp_fms.sh" \
    --worker "$out" "$gpu" "$py" "$checkpoint" "$@"
printf 'Session: %s\nLog: %s/run.log\n' "$session" "$out"
