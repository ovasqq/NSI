#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ ${1:-} == --worker ]]; then
    out=$2
    gpu=$3
    py=$4
    train_session=$5
    set +e
    (
        set -e
        root=$(dirname "$out")
        latest_checkpoint() {
            local found= checkpoint
            for checkpoint in "$root"/dblp_paper_to_1000_*/model.pt; do
                if [[ -s "$checkpoint" && ( -z "$found" || "$checkpoint" -nt "$found" ) ]]; then
                    found=$checkpoint
                fi
            done
            [[ -n "$found" ]] || return 1
            printf '%s\n' "$found"
        }
        if ! checkpoint=$(latest_checkpoint); then
            printf 'No saved DBLP Paper checkpoint under %s/dblp_paper_to_1000_*/model.pt\n' "$root" >&2
            exit 1
        fi

        # Only interrupt the requested training job, in the named tmux session.
        if tmux has-session -t "=$train_session" 2>/dev/null; then
            train_panes=$(tmux list-panes -s -t "=$train_session" -F '#{pane_id} #{pane_tty}')
            while read -r pane tty; do
                processes=$(ps -t "${tty#/dev/}" -o args= 2>/dev/null || true)
                if [[ "$processes" == *'-m train.train_neugn --graph dblp_proxy15 --input-variant paper'* ]]; then
                    printf 'Interrupting DBLP Paper training in %s (%s)\n' "$train_session" "$pane"
                    tmux send-keys -t "$pane" C-c
                fi
            done <<< "$train_panes"
        fi

        while :; do
            pids=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader)
            if ! grep -Eq '^[[:space:]]*[0-9]+' <<< "$pids"; then
                break
            fi
            printf '%s Waiting for GPU %s to become idle. Compute PIDs: %s\n' \
                "$(date -Is)" "$gpu" "$(paste -sd, <<< "$pids")"
            sleep 30
        done

        # Re-read the latest saved checkpoint after the writer has exited.
        checkpoint=$(latest_checkpoint)
        CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
        export CUDA_VISIBLE_DEVICES OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
        git rev-parse HEAD
        nvidia-smi -i "$gpu"
        "$py" -u -m experiments.benchmark_dblp_paper_vs_dfs \
            --checkpoint "$checkpoint" --out "$out" --device cuda:0
    ) 2>&1 | tee "$out/run.log"
    status=$?
    printf '%s\n' "$status" > "$out/exit_code"
    printf 'Exit code: %s\nResults: %s\n' "$status" "$out" | tee -a "$out/run.log"
    exec bash -i
fi

repo=${SERVER_REPO:-"$HOME/subgraph_isomorphism-git"}
checkout=$PWD
py=${PYTHON:-"$repo/.venv-gpu/bin/python"}
gpu=${GPU:-0}
root=${RUN_ROOT:-/raid/ovasqq/neugn-runs}
train_session=${TRAIN_SESSION:-dblp-neugn-paper-1000}
session=${SESSION:-dblp-paper-vs-dfs-24-32}

[[ -x "$py" && -f "$checkout/experiments/benchmark_dblp_night.py" &&
    -s "$checkout/data/raw/com-dblp.ungraph.txt.gz" ]] || {
    printf 'Check Python, benchmark checkout, and the DBLP archive: %s\n' "$checkout" >&2
    exit 1
}
if tmux has-session -t "=$session" 2>/dev/null; then
    printf 'tmux session already exists: %s\n' "$session" >&2
    exit 1
fi
out=$(mktemp -d "$root/dblp_paper_vs_dfs_XXXXXXXX")
launcher="$checkout/experiments/launch_dblp_paper_vs_dfs.sh"
tmux new-session -d -s "$session" -c "$checkout" bash "$launcher" \
    --worker "$out" "$gpu" "$py" "$train_session"
printf 'Session: %s\nLog: %s/run.log\n' "$session" "$out"
