#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

: "${GPU:?Set GPU to the physical GPU index}"
phase=${1:-all}
case "$phase" in
    all|selectors|rankers) ;;
    *) printf 'Usage: %s [all|selectors|rankers]\n' "$0" >&2; exit 2 ;;
esac
py=${PYTHON:-.venv-gpu/bin/python}
root=${RUN_ROOT:-/raid/ovasqq/neugn-runs}
night=${SOURCE_NIGHT:-"$root/dblp_night_uO5v5B74"}
legacy=${LEGACY_CHECKPOINT:-"$PWD/checkpoints/dblp_proxy15/dblp_resume_batch512_khhBs8eW/continuation_N5zV36if/continuation_GEtUXohx/model.pt"}

if [[ "$phase" != rankers && ! -s "$night/calibration.json" ]]; then
    printf 'Missing legacy light-gate calibration: %s/calibration.json\n' "$night" >&2
    exit 2
fi
if [[ "$phase" != selectors && ! -s "$legacy" ]]; then
    printf 'Missing pretrained legacy checkpoint: %s\n' "$legacy" >&2
    exit 2
fi
if [[ -n ${RUN_DIR:-} ]]; then
    mkdir -p "$RUN_DIR"
    run=$(cd "$RUN_DIR" && pwd)
else
    mkdir -p "$root"
    run=$(mktemp -d "$(cd "$root" && pwd)/dblp_followup_XXXXXXXX")
fi
printf 'Run directory: %s\n' "$run"
old_banks=()
for saved_bank in "$night"/banks/*.json; do
    if [[ -f "$saved_bank" ]]; then
        old_banks+=(--exclude-bank "$saved_bank")
    fi
done

(
    uuid=$(nvidia-smi -i "$GPU" --query-gpu=uuid --format=csv,noheader)
    export CUDA_VISIBLE_DEVICES="$uuid" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    git rev-parse HEAD
    "$py" -c 'import torch; print(torch.cuda.get_device_name(0), torch.ones(1, device="cuda:0"))'

    if [[ "$phase" != rankers && ! -s "$run/selectors/timed/paired.json" ]]; then
        "$py" -u -m experiments.run_dblp_followup selectors \
            --out "$run/selectors" --calibration "$night/calibration.json" \
            --queries "${SELECTOR_QUERIES:-40}" --repeats 3 "${old_banks[@]}"
    fi
    if [[ "$phase" != selectors ]]; then
        if [[ ! -s "$run/rank_bank/queries.json" ]]; then
            "$py" -u -m experiments.run_dblp_followup bank --out "$run/rank_bank" \
                --queries "${RANK_QUERIES:-60}" "${old_banks[@]}"
        fi
        rank_dir="$run/paper"
        milestones=(40 80 120)
        resume=()
        if [[ -s "$rank_dir/model.pt" ]]; then
            resume=(--resume)
        elif [[ -d "$rank_dir" ]]; then
            previous=$(mktemp -d "$run/paper_interrupted_XXXXXXXX")
            mv "$rank_dir" "$previous/paper"
            printf 'Saved interrupted training directory: %s/paper\n' "$previous"
        fi
        if [[ ! -s "$rank_dir/model_epoch0120.pt" ]]; then
            "$py" -u -m train.train_neugn --graph dblp_proxy15 --run "$rank_dir" --device cuda:0 \
                --input-variant paper --layers 4 --min-size 5 --max-size 32 --max-len 1024 --seed 19 \
                --epochs 120 --batch "${RANK_BATCH:-512}" --workers "${RANK_WORKERS:-2}" \
                --save-every 10 --keep-epochs "${milestones[@]}" \
                --exclude-query-bank "$run/rank_bank/queries.json" "${resume[@]}"
        fi
        if [[ ! -s "$run/rankers/step_only/paired.json" ]]; then
            "$py" -u -m experiments.run_dblp_followup rankers \
                --out "$run/rankers" --query-bank "$run/rank_bank/queries.json" \
                --legacy "$legacy" --paper "$rank_dir/model_epoch0120.pt" --repeats 3
        fi
    fi
    printf 'Completed %s: %s\n' "$phase" "$run"
) 2>&1 | tee -a "$run/run.log"
