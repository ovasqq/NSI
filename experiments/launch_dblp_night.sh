#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

: "${NEUGN:?Set NEUGN to the original DBLP model.pt}"
: "${SELECTOR:?Set SELECTOR to the frozen DBLP steps selector}"
gpu=${GPU:-4}
py=${PYTHON:-.venv-gpu/bin/python}
root=${RUN_ROOT:-/raid/ovasqq/neugn-runs}

[[ -r "$NEUGN" && -r "$SELECTOR" && -x "$py" ]] || {
    printf 'Check NEUGN, SELECTOR and PYTHON paths.\n' >&2
    exit 2
}
[[ -s data/raw/com-dblp.ungraph.txt.gz ]] || {
    printf 'Place the verified DBLP archive at data/raw/com-dblp.ungraph.txt.gz first.\n' >&2
    exit 2
}
mkdir -p "$root"
run=$(mktemp -d "$(cd "$root" && pwd)/dblp_night_XXXXXXXX")
printf 'DBLP night run %s\n' "$run"
(
    uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
    export CUDA_VISIBLE_DEVICES="$uuid" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    git rev-parse HEAD
    nvidia-smi -i "$gpu" --query-gpu=index,uuid,name,memory.free --format=csv
    active=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader)
    if [[ -n "$active" ]]; then
        printf 'GPU %s is already running compute processes.\n%s\n' "$gpu" "$active" >&2
        exit 2
    fi
    fixed=(--neugn "$NEUGN" --selector "$SELECTOR" --out "$run")
    phase() {
        printf '\nDBLP phase %s\n' "$1"
        local name=$1
        shift
        "$py" -u -m experiments.run_dblp_night "$name" "${fixed[@]}" "$@"
    }
    phase banks "$@"
    phase before "$@"
    if [[ ${PARALLEL_DFS_LABELS:-1} == 1 ]]; then
        "$py" -u -m experiments.run_dblp_night dfs-labels "${fixed[@]}" "$@" >"$run/dfs_labels.log" 2>&1 &
        labels_pid=$!
        trap 'if [[ -n ${labels_pid:-} ]]; then kill "$labels_pid" 2>/dev/null || true; fi' EXIT
        phase fit "$@"
        wait "$labels_pid"
        labels_pid=
    else
        phase fit "$@"
        phase dfs-labels "$@" >"$run/dfs_labels.log" 2>&1
    fi
    phase final "$@"
    printf 'Completed. Reports: %s\n' "$run"
) 2>&1 | tee "$run/run.log"
