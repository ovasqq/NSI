#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ ${1:-} == --worker ]]; then
    out=$2
    gpu=$3
    wait_for_gpu=$4
    py=$5
    shift 5
    set +e
    (
        set -e
        if [[ "$gpu" == cpu ]]; then
            export CUDA_VISIBLE_DEVICES=""
            device=cpu
        else
            device=cuda:0
            while :; do
                pids=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader)
                if ! grep -Eq '^[[:space:]]*[0-9]+' <<< "$pids"; then
                    break
                fi
                if [[ "$wait_for_gpu" != 1 ]]; then
                    printf 'GPU %s is occupied. Use WAIT_FOR_GPU=1 to queue this run.\n' "$gpu" >&2
                    exit 1
                fi
                printf '%s  Waiting for GPU %s\n' "$(date -Is)" "$gpu"
                sleep 60
            done
            export CUDA_VISIBLE_DEVICES
            CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
        fi
        export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
        git rev-parse HEAD
        if [[ "$device" == cuda:0 ]]; then
            "$py" -c 'import torch; print(torch.cuda.get_device_name(0), torch.ones(1, device="cuda:0"))'
        fi
        "$py" -u -m experiments.dblp_proof_fragments --device "$device" --out "$out/results" "$@"
    ) 2>&1 | tee "$out/run.log"
    status=$?
    printf '%s\n' "$status" > "$out/exit_code"
    printf 'Exit code: %s\nResults: %s/results\n' "$status" "$out" | tee -a "$out/run.log"
    exec bash -i
fi

gpu=${GPU:-0}
graph=${GRAPH:-dblp_proxy15}
graph_args=(--graph "$graph")
wait_for_gpu=${WAIT_FOR_GPU:-0}
root=${RUN_ROOT:-/raid/ovasqq/neugn-runs}
py=${PYTHON:-"$HOME/subgraph_isomorphism-git/.venv-gpu/bin/python"}
case "$graph" in
    dblp_proxy15)
        dataset=data/raw/com-dblp.ungraph.txt.gz
        prefix=dblp
        ;;
    wikics)
        dataset=data/raw/wikics.json
        prefix=wikics
        checkpoint=${WIKICS_CHECKPOINT:-"$HOME/subgraph_isomorphism-git/checkpoints/wikics/paper1000_seed0/model.pt"}
        [[ -s "$checkpoint" ]] || { printf 'Missing WikiCS checkpoint: %s\n' "$checkpoint" >&2; exit 1; }
        graph_args+=(--neugn "$checkpoint")
        ;;
    *)
        printf 'GRAPH must be dblp_proxy15 or wikics\n' >&2
        exit 2
        ;;
esac
session=${SESSION:-"$prefix-proof-fragments"}
[[ -x "$py" ]] || { printf 'Missing Python: %s\n' "$py" >&2; exit 1; }
[[ -s "$dataset" ]] || { printf 'Missing data: %s\n' "$dataset" >&2; exit 1; }
if tmux has-session -t "=$session" 2>/dev/null; then
    printf 'tmux session already exists: %s\n' "$session" >&2
    exit 1
fi

out=$(mktemp -d "$root/${prefix}_proof_fragments_XXXXXXXX")
tmux new-session -d -s "$session" -c "$PWD" bash "$PWD/experiments/launch_dblp_proof_fragments.sh" \
    --worker "$out" "$gpu" "$wait_for_gpu" "$py" "${graph_args[@]}" "$@"
printf 'Session: %s\nLog: %s/run.log\n' "$session" "$out"
