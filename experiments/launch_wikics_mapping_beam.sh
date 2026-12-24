#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-$HOME/subgraph_isomorphism-git/.venv-gpu/bin/python}"
OUT_BASE="${OUT_BASE:-/raid/ovasqq/neugn-runs}"
TAG="${TAG:-wikics_mapping_beam_$(date +%Y%m%d_%H%M%S)}"
: "${GPU:?Set GPU to a physical GPU index after checking nvidia-smi}"
case "$TAG" in (""|*[!a-zA-Z0-9._-]*|.|..) echo "Invalid TAG" >&2; exit 2;; esac
test -x "$PYTHON"
test -s data/raw/wikics.json

export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i "$GPU" --query-gpu=uuid --format=csv,noheader)"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
RUN="$OUT_BASE/$TAG"
mkdir -p "$OUT_BASE"
mkdir "$RUN"
(
  git rev-parse HEAD | tee "$RUN/commit.txt"
  "$PYTHON" -c 'import torch; x = torch.ones(1, device="cuda:0"); print(torch.cuda.get_device_name(0), (x+1).item())'
  "$PYTHON" -u -m experiments.benchmark_mapping_beam --device cuda:0 --out "$RUN/results" "$@"
) 2>&1 | tee "$RUN/run.log"
