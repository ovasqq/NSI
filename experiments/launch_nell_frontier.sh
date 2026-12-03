#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
previous="${NELL_SOURCE:-/raid/ovasqq/neugn-runs/nell_planetoid_gpu_selector_sAIrIzGU}"
checkpoint="${CHECKPOINT:-$previous/neugn/model.pt}"
queries="${QUERY_DIR:-$previous/queries}"
py="${PYTHON:-$HOME/subgraph_isomorphism-git/.venv-gpu/bin/python}"
gpu="${GPU:-3}"
[[ -r "$checkpoint" && -d "$queries" && -x "$py" ]] || { echo "Check CHECKPOINT, QUERY_DIR and PYTHON" >&2; exit 1; }
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
export CUDA_VISIBLE_DEVICES="$uuid"
root="${RUN_ROOT:-/raid/ovasqq/neugn-runs}"
mkdir -p "$root"
extra=()
if [[ -n "${RESUME_RUN:-}" ]]; then
  run=$(cd "$RESUME_RUN" && pwd)
  extra+=(--resume)
else
  run=$(mktemp -d "$root/nell_frontier_XXXXXXXX")
fi
echo "Run $run"
(
  git rev-parse HEAD
  "$py" -c 'import torch; print(torch.cuda.get_device_name(0))'
  if [[ -z "${RESUME_RUN:-}" ]]; then
    "$py" -u -m queries.generate --graph nell_planetoid --sizes 16 24 32 --count 100 --seed 72041 --output-dir "$run/fresh"
  fi
  "$py" -u -m experiments.nell_frontier_run --checkpoint "$checkpoint" --query-dir "$queries" --fresh-dir "$run/fresh" --out "$run/results" --device cuda:0 "${extra[@]}" "$@"
) 2>&1 | tee -a "$run/run.log"
tar -czf "$run.reports.tar.gz" -C "$run" --exclude='*.pt' --exclude='*_labels.jsonl' results run.log
echo "Archive $run.reports.tar.gz"
