#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

: "${GPU:?Set GPU to the physical GPU index}"
phase=${1:-all}
case "$phase" in
    all|train|eval) ;;
    *) printf 'Usage: %s [all|train|eval]\n' "$0" >&2; exit 2 ;;
esac
py=${PYTHON:-.venv-gpu/bin/python}
root=${RUN_ROOT:-/raid/ovasqq/neugn-runs}
base_repo=${BASE_REPO:-"$PWD"}
hamster=${LEGACY_HAMSTER:-"$root/hamster_gpu_selector_3A2nS8J3/neugn/model.pt"}
wikics=${LEGACY_WIKICS:-"$root/wikics_gpu_selector_sO7LSPmF/neugn/model.pt"}
if [[ ! -s "$hamster" && -z ${LEGACY_HAMSTER:-} ]]; then
    hamster="$base_repo/checkpoints/hamster/paper/model.pt"
fi
if [[ ! -s "$wikics" && -z ${LEGACY_WIKICS:-} ]]; then
    wikics="$base_repo/checkpoints/wikics/paper1000_seed0/model.pt"
fi
for checkpoint in "$hamster" "$wikics"; do
    if [[ ! -s "$checkpoint" ]]; then
        printf 'Missing legacy checkpoint: %s\nSet LEGACY_HAMSTER or LEGACY_WIKICS to its path.\n' "$checkpoint" >&2
        exit 2
    fi
done
if [[ "$phase" == eval ]]; then
    : "${RUN_DIR:?Set RUN_DIR to the completed training run}"
fi
if [[ -n ${RUN_DIR:-} ]]; then
    mkdir -p "$RUN_DIR"
    run=$(cd "$RUN_DIR" && pwd)
else
    mkdir -p "$root"
    run=$(mktemp -d "$(cd "$root" && pwd)/neugn_small_graphs_XXXXXXXX")
fi
epochs=${RANK_EPOCHS:-1000}
printf -v final_epoch '%04d' "$epochs"
printf 'Run directory: %s\n' "$run"

(
    uuid=$(nvidia-smi -i "$GPU" --query-gpu=uuid --format=csv,noheader)
    export CUDA_VISIBLE_DEVICES="$uuid" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    git rev-parse HEAD
    "$py" -c 'import torch; print(torch.cuda.get_device_name(0), torch.ones(1, device="cuda:0"))'
    if [[ "$phase" != eval ]]; then
        for graph in hamster wikics; do
            if [[ "$graph" == hamster ]]; then
                legacy="$hamster"; layers=2
            else
                legacy="$wikics"; layers=4
            fi
            model="$run/$graph/paper"
            bank="$run/$graph/bank"
            if [[ ! -s "$bank/queries.json" ]]; then
                "$py" -u -m experiments.benchmark_neugn_small_graphs bank --graph "$graph" \
                    --legacy "$legacy" --out "$bank" --queries "${QUERIES_PER_GROUP:-60}"
            fi
            if [[ -s "$model/model_epoch$final_epoch.pt" ]]; then
                continue
            fi
            resume=()
            if [[ -s "$model/model.pt" ]]; then
                resume=(--resume)
            elif [[ -d "$model" ]]; then
                incomplete=$(mktemp -d "$run/$graph/incomplete_XXXXXXXX")
                mv "$model" "$incomplete/paper"
            fi
            "$py" -u -m train.train_neugn --graph "$graph" --run "$model" --device cuda:0 \
                --input-variant paper --layers "$layers" --min-size 5 --max-size 19 --max-len 512 \
                --d 256 --heads 8 --ffn 1024 --lr 0.0005 --gamma 0.999 --seed 19 \
                --epochs "$epochs" --batch "${RANK_BATCH:-128}" --workers "${RANK_WORKERS:-4}" \
                --save-every 10 --keep-epochs "$epochs" --exclude-query-bank "$bank/queries.json" \
                "${resume[@]}"
        done
    fi
    if [[ "$phase" != train ]]; then
        evaluation=$(mktemp -d "$run/eval_XXXXXXXX")
        for graph in hamster wikics; do
            if [[ "$graph" == hamster ]]; then legacy="$hamster"; else legacy="$wikics"; fi
            "$py" -u -m experiments.benchmark_neugn_small_graphs eval --graph "$graph" \
                --legacy "$legacy" --paper "$run/$graph/paper/model_epoch$final_epoch.pt" \
                --bank "$run/$graph/bank/queries.json" --out "$evaluation/$graph" --repeats 3
        done
        cat "$evaluation/hamster/report.md" "$evaluation/wikics/report.md" > "$evaluation/report.md"
        printf 'Tables: %s/report.md\n' "$evaluation"
    fi
    printf 'Completed %s: %s\n' "$phase" "$run"
) 2>&1 | tee -a "$run/run.log"
