#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

base=${DEXTER_REPO:-"$HOME/subgraph_isomorphism-git"}
python=${PYTHON:-"$base/.venv-gpu/bin/python"}
runs=${RUNS:-/raid/ovasqq/neugn-runs}
raw=${RAW_DIR:-"$base/data/raw"}
device=${DEVICE:-cuda:0}
gpu=${GPU:-0}
graph_selector=${GRAPH_SELECTOR_RUN:-0}
stages=("$@")
if (( ${#stages[@]} == 0 )); then
    stages=(wikics dblp classic)
fi
for stage in "${stages[@]}"; do
    case "$stage" in wikics|dblp|classic) ;; *) printf 'Unknown stage: %s\n' "$stage" >&2; exit 2 ;; esac
done
out=${OUT:-"$runs/check-policy-matrix-$(date +%Y%m%d-%H%M%S)"}
mkdir -p "$out"
out=$(realpath "$out")
exec 8>"$out/.run.lock"
flock -n 8 || { printf 'Run already active: %s\n' "$out" >&2; exit 1; }

wiki_checkpoint=${WIKICS_CHECKPOINT:-"$base/checkpoints/wikics/paper1000_seed0/model.pt"}
dblp_checkpoint=${DBLP_CHECKPOINT:-}
for stage in "${stages[@]}"; do
    case "$stage" in
        wikics)
            [[ -s "$wiki_checkpoint" ]] || { printf 'Missing WikiCS checkpoint: %s\n' "$wiki_checkpoint" >&2; exit 2; }
            ;;
        dblp)
            if [[ -z "$dblp_checkpoint" && -f "$out/dblp-checkpoint.txt" ]]; then
                dblp_checkpoint=$(<"$out/dblp-checkpoint.txt")
            fi
            if [[ -z "$dblp_checkpoint" && "$graph_selector" == 1 &&
                  -f "${PRIOR_RUN:?}/dblp-checkpoint.txt" ]]; then
                dblp_checkpoint=$(<"$PRIOR_RUN/dblp-checkpoint.txt")
            fi
            if [[ -z "$dblp_checkpoint" ]]; then
                for candidate in "$runs"/dblp_paper_to_1000_*/model.pt; do
                    if [[ -s "$candidate" && ( -z "$dblp_checkpoint" || "$candidate" -nt "$dblp_checkpoint" ) ]]; then
                        dblp_checkpoint=$candidate
                    fi
                done
            fi
            [[ -s "$dblp_checkpoint" ]] || { printf 'Set DBLP_CHECKPOINT to the frozen DBLP weights\n' >&2; exit 2; }
            [[ -s "$raw/com-dblp.ungraph.txt.gz" ]] || { printf 'Missing SNAP archive: %s\n' "$raw/com-dblp.ungraph.txt.gz" >&2; exit 2; }
            ;;
    esac
done

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
case "$device" in
    cuda:0)
        uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
        [[ "$uuid" == GPU-* ]] || { printf 'Invalid GPU: %s\n' "$gpu" >&2; exit 2; }
        export CUDA_VISIBLE_DEVICES=$uuid CUDA_PRESELECTED=1
        "$python" -c 'import torch; print(torch.cuda.get_device_name(0), (torch.ones(1, device="cuda:0")+1).item())'
        ;;
    cpu) "$python" -c 'import torch, numpy, networkx; print(torch.__version__)';;
    *) printf 'DEVICE must be cpu or cuda:0\n' >&2; exit 2;;
esac

commit=$(git rev-parse HEAD)
if [[ -f "$out/git-commit.txt" ]]; then
    previous_commit=$(<"$out/git-commit.txt")
    if [[ "$previous_commit" != "$commit" ]]; then
        # The published revisions use the same trial keys and test protocol.
        if [[ "$previous_commit" != 7e77a1703eca46a80eb12cf46fd75752b33ef14b &&
              "$previous_commit" != c8394e919471969ae124ddf0b41b2c27fbb91655 &&
              "$previous_commit" != 75c1cd60d37fdc72840aa9de82308932a061c5af ]] ||
           [[ $(git rev-parse "$commit^") != 75c1cd60d37fdc72840aa9de82308932a061c5af ]]; then
            printf 'Resume with the same Git commit: %s\n' "$out" >&2
            exit 2
        fi
        printf '%s %s -> %s (compatible experiment resume)\n' "$(date -Is)" "$previous_commit" "$commit" |
            tee -a "$out/git-upgrades.log" "$out/run.log"
    fi
fi
printf '%s\n' "$commit" > "$out/git-commit.txt"
printf 'Run directory: %s\n' "$out" | tee -a "$out/run.log"

for stage in "${stages[@]}"; do
    printf 'Starting %s at %s\n' "$stage" "$(date -Is)" | tee -a "$out/run.log"
    case "$stage" in
        wikics|dblp)
            graph=$stage
            checkpoint=$wiki_checkpoint
            if [[ "$stage" == dblp ]]; then
                graph=dblp_proxy15
                checkpoint=$dblp_checkpoint
                # Pin automatic selection on first use, then reuse it on resume.
                if [[ ! -f "$out/dblp-checkpoint.txt" ]]; then
                    printf '%s\n' "$(realpath "$checkpoint")" > "$out/dblp-checkpoint.txt"
                fi
            fi
            exclusions=()
            exclude_dir="$out/exclusions/$stage"
            if [[ -d "$exclude_dir" ]]; then
                for bank in "$exclude_dir"/*.json; do
                    [[ ! -f "$bank" ]] || exclusions+=(--exclude-bank "$bank")
                done
            fi
            module=experiments.benchmark_check_policy_matrix
            train_queries=${TRAIN_QUERIES:-24}
            validation_queries=${VALIDATION_QUERIES:-16}
            test_queries=${TEST_QUERIES:-60}
            validation_options=(--validation-repeats "${VALIDATION_REPEATS:-2}")
            if [[ "$graph_selector" == 1 ]]; then
                module=experiments.benchmark_graph_check_selector
                train_queries=${TRAIN_QUERIES:-80}
                validation_queries=${VALIDATION_QUERIES:-20}
                if [[ "$stage" == wikics ]]; then
                    test_queries=${TEST_QUERIES:-30}
                fi
                validation_options=()
                for split in train validation test; do
                    old_bank="$PRIOR_RUN/$stage/$split.json"
                    if [[ -f "$old_bank" ]]; then
                        exclusions+=(--exclude-bank "$old_bank")
                    fi
                done
            fi
            "$python" -m "$module" \
                --graph "$graph" --checkpoint "$(realpath "$checkpoint")" --raw-dir "$raw" \
                --out "$out/$stage" --device "$device" \
                --train-queries "$train_queries" --validation-queries "$validation_queries" \
                --test-queries "$test_queries" --seconds "${LABELED_SECONDS:-2}" \
                --repeats "${TEST_REPEATS:-3}" "${validation_options[@]}" \
                "${exclusions[@]}" 2>&1 | tee -a "$out/$stage.log"
            ;;
        classic)
            classic_options=(--policy-matrix)
            if [[ "$graph_selector" == 1 ]]; then
                classic_options+=(--action-portfolio)
            fi
            PROFILE=full PYTHON="$python" RUNS="$runs" DEVICE="$device" GPU="$gpu" \
                OUT="$out/classic" SCREEN_PER_FAMILY="${SCREEN_PER_FAMILY:-32}" \
                SCREEN_SECONDS="${SCREEN_SECONDS:-1}" SCREEN_REPEATS="${SCREEN_REPEATS:-3}" \
                LONG_PER_FAMILY="${LONG_PER_FAMILY:-4}" LONG_SECONDS="${LONG_SECONDS:-20}" \
                LONG_REPEATS="${LONG_REPEATS:-2}" TRAIN_SECONDS="${CLASSIC_TRAIN_SECONDS:-1}" \
                bash experiments/launch_pathlad_five.sh "${classic_options[@]}" 2>&1 | tee -a "$out/classic.log"
            ;;
    esac
    printf 'Finished %s at %s\n' "$stage" "$(date -Is)" | tee -a "$out/run.log"
done

"$python" -m experiments.check_policy_export "$out"
