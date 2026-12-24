#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-$HOME/subgraph_isomorphism-git/.venv-gpu/bin/python}"
OUT_BASE="${OUT_BASE:-/raid/ovasqq/neugn-runs}"
TAG="${TAG:-wikics_single_mapping_long_$(date +%Y%m%d_%H%M%S)}"
RESUME="${RESUME:-0}"
: "${GPU:?Set GPU to a physical GPU index after checking nvidia-smi}"
case "$TAG" in (""|*[!a-zA-Z0-9._-]*|.|..) echo "Invalid TAG" >&2; exit 2;; esac
test -x "$PYTHON"
test -s data/raw/wikics.json

export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i "$GPU" --query-gpu=uuid --format=csv,noheader)"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
RUN="$OUT_BASE/$TAG"
mkdir -p "$OUT_BASE"
revision="$(git rev-parse HEAD)"
flags=()
if [[ "$RESUME" == 1 ]]; then
  test "$(cat "$RUN/commit.txt")" = "$revision"
  flags+=(--resume)
else
  mkdir "$RUN"
  printf '%s\n' "$revision" > "$RUN/commit.txt"
fi
(
  date -Is
  "$PYTHON" -c 'import torch; print(torch.cuda.get_device_name(0), torch.ones(1, device="cuda:0").item())'
  "$PYTHON" -u -m experiments.benchmark_single_mapping_long --device cuda:0 --out "$RUN/results" "${flags[@]}" "$@"
  date -Is
) 2>&1 | tee -a "$RUN/run.log"
files=(commit.txt run.log results/settings.json results/summary.json
       results/records.jsonl.gz results/reference-bank.jsonl.gz results/vectors.json
       results/start-data.json results/step-data.json results/start-epochs.jsonl results/step-epochs.jsonl)
if [[ -s "$RUN/results/online-epochs.jsonl.gz" ]]; then
  files+=(results/online-epochs.jsonl.gz)
fi
tar -czf "$RUN/analysis.tar.gz" -C "$RUN" "${files[@]}"
printf 'Analysis archive: %s\n' "$RUN/analysis.tar.gz"
