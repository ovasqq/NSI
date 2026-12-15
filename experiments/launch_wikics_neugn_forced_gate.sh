#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ ${1:-} == --worker ]]; then
    out=$2
    py=$3
    checkpoint=$4
    gpu=$5
    allow_busy=$6
    shift 6

    set +e
    (
        set -e
        pids=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader)
        if [[ "$allow_busy" != 1 ]] && grep -Eq '^[[:space:]]*[0-9]+' <<< "$pids"; then
            printf 'GPU %s is occupied. Set ALLOW_BUSY_GPU=1 to run alongside the active job.\n' "$gpu" >&2
            exit 1
        fi
        CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
        export CUDA_VISIBLE_DEVICES OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
        git rev-parse HEAD
        nvidia-smi -i "$gpu"
        "$py" -c 'import torch; print(torch.cuda.get_device_name(0), torch.ones(1, device="cuda:0"))'
        "$py" -u -m experiments.wikics_neugn_forced_gate --device cuda:0 \
            --checkpoint "$checkpoint" --out "$out/results" "$@"
    ) 2>&1 | tee "$out/run.log"

    status=$?
    printf '%s\n' "$status" > "$out/exit_code"
    printf 'Exit code: %s\nResults: %s/results\n' "$status" "$out" | tee -a "$out/run.log"
    exec bash -i
fi

repo=${SERVER_REPO:-"$HOME/subgraph_isomorphism-git"}
py=${PYTHON:-"$repo/.venv-gpu/bin/python"}
checkpoint=${WIKICS_CHECKPOINT:-"$repo/checkpoints/wikics/paper1000_seed0/model.pt"}
gpu=${GPU:-0}
session=${SESSION:-wikics-neugn-forced-gate}
root=${RUN_ROOT:-/raid/ovasqq/neugn-runs}

[[ -x "$py" ]] || { printf 'Missing Python: %s\n' "$py" >&2; exit 1; }
[[ -s "$checkpoint" ]] || { printf 'Missing WikiCS checkpoint: %s\n' "$checkpoint" >&2; exit 1; }
[[ -s data/raw/wikics.json ]] || { printf 'Missing data/raw/wikics.json\n' >&2; exit 1; }
if tmux has-session -t "=$session" 2>/dev/null; then
    printf 'tmux session already exists: %s\n' "$session" >&2
    exit 1
fi

out=$(mktemp -d "$root/wikics_neugn_forced_gate_XXXXXXXX")
tmux new-session -d -s "$session" -c "$PWD" bash "$PWD/experiments/launch_wikics_neugn_forced_gate.sh" \
    --worker "$out" "$py" "$checkpoint" "$gpu" "${ALLOW_BUSY_GPU:-0}" "$@"
printf 'Session: %s\nLog: %s/run.log\n' "$session" "$out"
