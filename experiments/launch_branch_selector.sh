#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

selector_device="${DEVICE:-cuda:0}"
selector_python="${PYTHON:-.venv-gpu/bin/python}"
selector_root="${RUN_ROOT:-/raid/ovasqq/neugn-runs}"
selector_seed="${SEED:-19}"
selector_count="${QUERY_COUNT:-144}"
read -r -a selector_sizes <<< "${QUERY_SIZES:-48 64}"
if [[ "$selector_device" == cuda || "$selector_device" == cuda:* ]]; then
    : "${GPU:?Set GPU to the physical index of a free GPU}"
    selector_uuid=$(nvidia-smi -i "$GPU" --query-gpu=uuid --format=csv,noheader)
    export CUDA_VISIBLE_DEVICES="$selector_uuid"
fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$selector_root"
selector_run=$(mktemp -d "$selector_root/dblp_branch_selector_XXXXXXXX")
selector_queries="${QUERY_DIR:-$selector_run/queries}"
printf 'Run %s\n' "$selector_run"
(
    git rev-parse HEAD
    "$selector_python" -c 'import sys, torch; d=torch.device(sys.argv[1]); print(torch.ones(1, device=d))' "$selector_device"
    if [[ -z "${QUERY_DIR:-}" ]]; then
        "$selector_python" -u -m queries.generate --graph dblp_proxy15 --sizes "${selector_sizes[@]}" \
            --count "$selector_count" --seed "$selector_seed" --output-dir "$selector_queries"
    fi
    "$selector_python" -u -m experiments.train_branch_selector --query-dir "$selector_queries" \
        --out "$selector_run/results" --device "$selector_device" --seed "$selector_seed" "$@"
) 2>&1 | tee "$selector_run/run.log"
