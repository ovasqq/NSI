#!/usr/bin/env bash
set -euo pipefail
profile=${PROFILE:-quick}
case "$profile" in
    quick)
        if [[ -z ${PATHLAD_FIVE_DEADLINE:-} ]]; then
            export PATHLAD_FIVE_DEADLINE=$(($(date +%s) + 900))
            exec timeout --kill-after=5s 895s bash "${BASH_SOURCE[0]}" "$@"
        fi
        screen_seconds=0.5 long_seconds=20 train_seconds=0.15
        screen_per_family=8 long_per_family=1
        ;;
    full)
        screen_seconds=1 long_seconds=900 train_seconds=1
        screen_per_family=0 long_per_family=16
        ;;
    *)
        printf 'Expected PROFILE=quick or PROFILE=full\n' >&2
        exit 2
        ;;
esac
cd "$(dirname "${BASH_SOURCE[0]}")/.."
repo=$(pwd -P)
python=${PYTHON:-"$repo/.venv-gpu/bin/python"}
runs=${RUNS:-/raid/ovasqq/neugn-runs}
gpu=${GPU:-0}
device=${DEVICE:-cuda:0}
out=${OUT:-"$runs/pathlad-five-$(date +%Y%m%d-%H%M%S)"}
cache=${CLASSIC_CACHE:-"$runs/pathlad-classic-inputs"}
revision=11288e8aaf7b6be611a1b715384e95cf86d977a0

mkdir -p "$out" "$cache"
out=$(realpath "$out")
cache=$(realpath "$cache")
exec 8>"$out/.run.lock"
if ! flock -n 8; then
    printf 'Run directory already in use: %s\n' "$out" >&2
    exit 1
fi
printf 'Preparing %s benchmark | OUT=%s\n' "$profile" "$out" | tee -a "$out/run.log"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
uuid=cpu
if [[ "$device" == cuda:0 ]]; then
    if [[ ${CUDA_PRESELECTED:-0} == 1 ]]; then
        uuid=$CUDA_VISIBLE_DEVICES
    else
        uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
        if [[ "$uuid" != GPU-* ]]; then
            printf 'Cannot resolve physical GPU %s\n' "$gpu" >&2
            exit 1
        fi
        export CUDA_VISIBLE_DEVICES="$uuid"
    fi
    "$python" -c 'import torch; print(torch.cuda.get_device_name(0), (torch.ones(1, device="cuda:0")+1).item())'
elif [[ "$device" != cpu ]]; then
    printf 'DEVICE must be cpu or cuda:0\n' >&2
    exit 2
fi
ulimit -s 102400

# Keep source and data pinned while allowing reuse across resumed runs.
exec 9>"$cache/.cache.lock"
flock 9
if [[ ! -e "$cache/source/.git" ]]; then
    clone_tmp=$(mktemp -d "$cache/source.XXXXXX")
    trap 'rm -rf -- "$clone_tmp"' EXIT
    git clone https://github.com/yiyuanwang1988/PathLAD-Plus.git "$clone_tmp"
    mv "$clone_tmp" "$cache/source"
    trap - EXIT
fi
if [[ $(git -C "$cache/source" rev-parse HEAD) != "$revision" ]]; then
    git -C "$cache/source" checkout --detach "$revision"
fi
src="$cache/source"
archive="$src/Benchmark/benchmark-classical.tar.xz"
printf '%s  %s\n' 799e0d1a370537079e3a9320922f6708e24ab162ead331c6c6e6ae1093ec7492 "$archive" | sha256sum -c -
if [[ ! -f "$cache/classic.ready" ]]; then
    tar xJf "$archive" -C "$cache"
    touch "$cache/classic.ready"
fi
data="$cache/benchmark-classical"
flock -u 9

mkdir -p "$out/bin"
# The original source has two target-side arrays for 6,500 vertices.
# Enlarge only these arrays to cover the 6,671-vertex Classic target.
"$python" - "$src/PathLAD+/main.c" "$out/bin/pathlad.c" <<'PY'
from pathlib import Path
import sys
source, output = map(Path, sys.argv[1:])
text = source.read_text()
for old, new in [('int sol[1500][6500];', 'int sol[1500][6671];'),
                 ('int Sum[6500];', 'int Sum[6671];')]:
    if text.count(old) != 1:
        raise SystemExit(f'Unexpected PathLAD+ source for {old}')
    text = text.replace(old, new)
output.write_text(text)
PY
g++ -std=c++17 -O3 -Wall -Wextra -pedantic cpp/adaptive_dfs.cpp -o "$out/bin/adaptive_dfs"
gcc -std=c99 -O3 -include time.h -I "$src/PathLAD+" "$out/bin/pathlad.c" -o "$out/bin/pathlad"
printf 'OUT=%s\nGPU=%s\n' "$out" "$uuid"
git rev-parse HEAD > "$out/git-commit.txt"
if [[ "$device" == cuda:0 ]]; then
    nvidia-smi -i "$uuid" -q > "$out/gpu-at-start.txt"
fi
budget_args=()
if [[ "$profile" == quick ]]; then
    seconds_left=$((PATHLAD_FIVE_DEADLINE - $(date +%s) - 20))
    if (( seconds_left <= 0 )); then
        printf 'Startup used the available benchmark budget\n' | tee -a "$out/run.log"
    else
        budget_args=(--budget-seconds "$seconds_left")
    fi
fi
status=0
if [[ "$profile" == full || ${#budget_args[@]} -gt 0 ]]; then
    "$python" -m experiments.benchmark_pathlad_five \
        --data "$data" --instances "$src/Benchmark/15396.sh" \
        --binary "$out/bin/adaptive_dfs" --pathlad "$out/bin/pathlad" --out "$out" --device "$device" \
        --screen-seconds "${SCREEN_SECONDS:-$screen_seconds}" \
        --long-seconds "${LONG_SECONDS:-$long_seconds}" \
        --train-seconds "${TRAIN_SECONDS:-$train_seconds}" \
        --screen-per-family "${SCREEN_PER_FAMILY:-$screen_per_family}" \
        --long-per-family "${LONG_PER_FAMILY:-$long_per_family}" \
        --screen-repeats "${SCREEN_REPEATS:-1}" --long-repeats "${LONG_REPEATS:-1}" \
        "${budget_args[@]}" "$@" 2>&1 | tee -a "$out/run.log" || status=$?
fi

reports=()
for name in manifest.json bank.json model.txt calibration.json training.jsonl portfolio_training.jsonl portfolio_calibration.json local_model.txt summary.json paired.json records.jsonl \
            runs.sqlite progress.json git-commit.txt gpu-at-start.txt run.log; do
    if [[ -f "$out/$name" ]]; then
        reports+=("$name")
    fi
done
tar czf "$out-reports.tar.gz" -C "$out" "${reports[@]}"
printf 'Reports %s-reports.tar.gz\n' "$out"
exit "$status"
