#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ $# != 1 || ( "$1" != --now && ! "$1" =~ ^[1-9][0-9]*$ ) ]]; then
    printf 'Usage: GPU=4 bash %s PREVIOUS_LAUNCHER_PID|--now\n' "$0" >&2
    exit 2
fi
previous_pid=$1
gpu=${GPU:-4}
py=${PYTHON:-.venv-gpu/bin/python}
root=${RUN_ROOT:-/raid/ovasqq/neugn-runs}
poll=${POLL_SECONDS:-30}
min_memory=${MIN_FREE_MIB:-70000}
if [[ ! "$min_memory" =~ ^[1-9][0-9]*$ || ! "$poll" =~ ^[1-9][0-9]*$ ]]; then
    printf 'MIN_FREE_MIB and POLL_SECONDS must be positive integers.\n' >&2
    exit 2
fi

process_stat() {
    local stat
    local -a fields
    stat=$(cat "/proc/$previous_pid/stat" 2>/dev/null) || return 1
    read -r -a fields <<< "${stat##*) }"
    [[ ${fields[0]} != Z && ${fields[0]} != X ]] || return 1
    printf '%s\n' "${fields[19]}"
}

if [[ "$previous_pid" != --now ]]; then
    if [[ ! -O /proc/$previous_pid ]] || ! started=$(process_stat); then
        printf 'PID %s must be a live process owned by this user.\n' "$previous_pid" >&2
        exit 2
    fi
    ps -o pid,ppid,etime,args -p "$previous_pid"
fi
uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
export CUDA_VISIBLE_DEVICES="$uuid"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

mkdir -p "$root"
run=$(mktemp -d "$root/dblp_selector_pair_XXXXXXXX")
(
    printf 'Run %s\n' "$run"
    if [[ "$previous_pid" != --now ]]; then
        printf 'Waiting for PID %s on GPU %s (%s)\n' "$previous_pid" "$gpu" "$uuid"
        while [[ $(process_stat) == "$started" ]]; do
            sleep "$poll"
        done
        printf 'Previous launcher exited.\n'
    fi
    printf 'Checking free memory and compute processes on GPU %s (%s).\n' "$gpu" "$uuid"
    while :; do
        active=$(nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader,nounits)
        free=$(nvidia-smi -i "$uuid" --query-gpu=memory.free --format=csv,noheader,nounits)
        read -r free <<< "$free"
        if [[ -z "$active" && "$free" =~ ^[0-9]+$ ]] && (( free >= min_memory )); then
            break
        fi
        printf '%s: GPU %s free MiB=%s, compute PIDs=%s\n' "$(date '+%Y-%m-%dT%H:%M:%S%z')" "$gpu" "$free" "$active"
        sleep "$poll"
    done

    git rev-parse HEAD
    "$py" -c 'import torch; print(torch.cuda.get_device_name(0), torch.ones(1, device="cuda:0"))'
    "$py" -u -m queries.generate --graph dblp_proxy15 --sizes 24 32 40 48 64 \
        --count 300 --seed 19 --output-dir "$run/queries"
    common=(--query-dir "$run/queries" --device cuda:0 --checks prefix --seed 19
        --validation-offset 120 --test-offset 156 --test-sizes 48 64 --test-queries 80
        --depths 10 24 --delay 128 --seconds 2 --steps 100000
        --replay-seconds .35 --replay-steps 30000 --max-calls 48 --train-states 32
        --fresh-train-queries --epochs 100 --batch 32 --test-repeats 3)

    "$py" -u -m experiments.train_branch_selector "${common[@]}" \
        --out "$run/train_24_32_40" --train-sizes 24 32 40 --validation-sizes 24 32 40 \
        --train-queries 80 --validation-queries 24
    "$py" -u -m experiments.train_branch_selector "${common[@]}" \
        --out "$run/train_48_64" --train-sizes 48 64 --validation-sizes 48 64 \
        --train-queries 120 --validation-queries 36

    "$py" - "$run" <<'PY'
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
comparison = {}
expected = None
for name in ('train_24_32_40', 'train_48_64'):
    manifest = json.loads((root / name / 'manifest.json').read_text())
    cases = manifest['splits']['test']
    if expected is not None and cases != expected:
        raise RuntimeError('Test splits differ')
    expected = cases
    comparison[name] = {
        'training_queries': manifest['training_queries'],
        'training_states': manifest['used_training_states'],
        **json.loads((root / name / 'test_summary.json').read_text()),
    }
(root / 'comparison.json').write_text(json.dumps(comparison, indent=2) + '\n')
PY
    printf 'Completed both runs. Results: %s\n' "$run/comparison.json"
) 2>&1 | tee "$run/run.log"
