#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

: "${GPU:?Set GPU to the physical index of a free GPU}"
py=${PYTHON:-.venv-gpu/bin/python}
root=${RUN_ROOT:-/raid/ovasqq/neugn-runs}
resume=()
variant=()
if [[ -n ${NEUGN_INPUT_VARIANT:-} ]]; then
    variant=(--input-variant "$NEUGN_INPUT_VARIANT")
fi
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
    validation_examples=${VALIDATION_EXAMPLES:-0}
    if [[ "$validation_examples" != 0 ]]; then
        : "${RUN_DIR:?Validation before training requires RUN_DIR}"
        "$py" -u -m experiments.validate_dblp_neugn --checkpoint "$out/model.pt" \
            --examples "$validation_examples" --out "$run/validation_before.json"
    fi
    "$py" -u -m train.train_neugn --graph dblp_proxy15 --run "$run" --device cuda:0 \
        --epochs "$rank_epochs" --batch "${RANK_BATCH:-512}" --workers "${RANK_WORKERS:-2}" \
        --layers 4 --min-size 5 --max-size 19 --seed 19 --save-every 1 \
        ${variant[@]+"${variant[@]}"} ${resume[@]+"${resume[@]}"}
    [[ -s "$run/model.pt" ]] || { printf 'No new checkpoint. Check that RANK_EPOCHS exceeds the source epoch count.\n' >&2; exit 2; }
    if [[ "$validation_examples" != 0 ]]; then
        "$py" -u -m experiments.validate_dblp_neugn --checkpoint "$run/model.pt" \
            --examples "$validation_examples" --out "$run/validation_after.json"
        "$py" - "$run" <<'PY'
import json
from pathlib import Path
import sys

run = Path(sys.argv[1])
before, after = [json.loads((run / f'validation_{stage}.json').read_text()) for stage in ('before', 'after')]
if before['validation_sha256'] != after['validation_sha256']:
    raise ValueError('Validation sample changed between checkpoints')
report = dict(before=before, after=after, loss_delta=after['loss'] - before['loss'])
(run / 'validation_comparison.json').write_text(json.dumps(report, indent=2) + '\n')
PY
    fi
    printf 'Checkpoint %s/model.pt\n' "$run"
) 2>&1 | tee -a "$run/run.log"
