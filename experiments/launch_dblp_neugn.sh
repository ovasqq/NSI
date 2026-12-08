#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

: "${GPU:?Set GPU to the physical index of a free GPU}"
py=${PYTHON:-.venv-gpu/bin/python}
root=${RUN_ROOT:-/raid/ovasqq/neugn-runs}
resume=()
if [[ -n ${RUN_DIR:-} ]]; then
    out=$(cd "$RUN_DIR" && pwd)
    [[ -f "$out/model.pt" ]] || { printf 'Missing checkpoint in %s\n' "$out" >&2; exit 2; }
    resume=(--resume-from "$out/model.pt")
    run=$(mktemp -d "$out/continuation_XXXXXXXX")
    rank_epochs=${RANK_EPOCHS:-60}
else
    mkdir -p "$root"
    run=$(mktemp -d "$(cd "$root" && pwd)/dblp_neugn_XXXXXXXX")
    rank_epochs=${RANK_EPOCHS:-30}
fi
printf 'NeuGN run %s\n' "$run"
(
    uuid=$(nvidia-smi -i "$GPU" --query-gpu=uuid --format=csv,noheader)
    export CUDA_VISIBLE_DEVICES="$uuid" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    git rev-parse HEAD
    "$py" -c 'import torch; print(torch.cuda.get_device_name(0), torch.ones(1, device="cuda:0"))'
    "$py" -u -m train.train_neugn --graph dblp_proxy15 --run "$run" --device cuda:0 \
        --epochs "$rank_epochs" --batch "${RANK_BATCH:-512}" --workers "${RANK_WORKERS:-2}" \
        --layers 4 --min-size 5 --max-size 19 --seed 19 --save-every 1 ${resume[@]+"${resume[@]}"}
    [[ -s "$run/model.pt" ]] || { printf 'No new checkpoint. Check that RANK_EPOCHS exceeds the source epoch count.\n' >&2; exit 2; }
    printf 'Checkpoint %s/model.pt\n' "$run"
) 2>&1 | tee -a "$run/run.log"
