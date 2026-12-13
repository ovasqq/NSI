#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

source_run="${NELL_SOURCE:-/raid/ovasqq/neugn-runs/nell_planetoid_gpu_selector_sAIrIzGU}"
checkpoint="${CHECKPOINT:-$source_run/neugn/model.pt}"
mlp="${MLP_CHECKPOINT:-$source_run/results/structural_mlp.pt}"
python="${PYTHON:-$PWD/.venv-gpu/bin/python}"
root="${RUN_ROOT:-/raid/ovasqq/neugn-runs}"

for artifact in "$checkpoint" "$mlp"; do
  if [[ ! -r "$artifact" ]]; then
    printf 'Checkpoint not readable: %s\n' "$artifact" >&2
    exit 2
  fi
done
if [[ ! -x "$python" ]]; then
  printf 'Python not executable: %s\n' "$python" >&2
  exit 2
fi

uuid=$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)
export CUDA_VISIBLE_DEVICES="$uuid"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$root"
run=$(mktemp -d "$root/nell_proof_gate_XXXXXXXX")
printf 'Results %s\n' "$run"
(
  git rev-parse HEAD
  nvidia-smi -i 0 --query-gpu=index,name,uuid --format=csv,noheader
  "$python" -c 'import torch; print(torch.cuda.get_device_name(0))'
  "$python" -u -m experiments.proof_gate --graph nell_planetoid --device cuda:0 \
    --checkpoint "$checkpoint" --mlp-checkpoint "$mlp" --out "$run/results" "$@"
) 2>&1 | tee "$run/run.log"
