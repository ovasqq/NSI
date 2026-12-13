#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

python="${PYTHON:-$PWD/.venv-gpu/bin/python}"
root="${RUN_ROOT:-/raid/ovasqq/neugn-runs}"
wiki_checkpoint="${WIKICS_CHECKPOINT:-$PWD/checkpoints/wikics/paper1000_seed0/model.pt}"
nell_source="${NELL_SOURCE:-/raid/ovasqq/neugn-runs/nell_planetoid_gpu_selector_sAIrIzGU}"
nell_checkpoint="${NELL_CHECKPOINT:-$nell_source/neugn/model.pt}"
dry="${DRY_RUN:-0}"
graphs=()
case "${GRAPH:-all}" in
  all) graphs=(wikics nell_planetoid) ;;
  wikics|nell_planetoid) graphs=("$GRAPH") ;;
  *) printf 'GRAPH must be all, wikics or nell_planetoid\n' >&2; exit 2 ;;
esac

if [[ "$dry" != 1 ]]; then
  [[ -x "$python" ]] || { printf 'Python not executable: %s\n' "$python" >&2; exit 2; }
  for graph in "${graphs[@]}"; do
    checkpoint="$wiki_checkpoint"
    if [[ "$graph" == nell_planetoid ]]; then checkpoint="$nell_checkpoint"; fi
    [[ -r "$checkpoint" ]] || { printf 'Checkpoint not readable: %s\n' "$checkpoint" >&2; exit 2; }
  done
  uuid=$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)
  [[ -n "$uuid" ]] || { printf 'No UUID for physical GPU 0\n' >&2; exit 2; }
  export CUDA_VISIBLE_DEVICES="$uuid"
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  "$python" -c 'import torch; print(torch.cuda.get_device_name(0))'
  mkdir -p "$root"
  run=$(mktemp -d "$root/proof_gate_suite_XXXXXXXX")
  printf 'Results %s\n' "$run"
  git rev-parse HEAD > "$run/commit.txt"
  printf '%s\n' "$uuid" > "$run/gpu-uuid.txt"
else
  run="$root/proof_gate_suite_DRY_RUN"
fi

run_stage() {
  local name="$1" module="$2"
  shift 2
  local cmd=("$python" -u -m "$module" --graph "$graph" --device cuda:0
             --checkpoint "$checkpoint" --rankers neugn --out "$run/$name" "$@")
  printf '%q ' "${cmd[@]}"
  printf '\n'
  if [[ "$dry" != 1 ]]; then
    "${cmd[@]}" 2>&1 | tee "$run/$name.log"
  fi
}

for graph in "${graphs[@]}"; do
  checkpoint="$wiki_checkpoint"
  if [[ "$graph" == nell_planetoid ]]; then checkpoint="$nell_checkpoint"; fi
  cut_modes=(base event paced_classic paced watched replay backjump
             forced_chain forced_backjump screened suffix)
  if [[ "$graph" == nell_planetoid ]]; then cut_modes+=(parity); fi

  run_stage "${graph}_timing" experiments.proof_gate \
    --fit-rankers neugn --families forced pair portfolio \
    --modes always strong paced backtracked topology learned_yield learned_gain topology_gain \
    --sizes 16 24 32 --train-queries 12 --validation-queries 8 --queries 12 \
    --repeats 3 --samples 48 --trace-steps 4000 --trace-seconds .4 \
    --seconds 1 --budget 20000 --seed 58943

  run_stage "${graph}_cuts_sat" experiments.proof_selector \
    --modes "${cut_modes[@]}" --sizes 16 24 32 --train-queries 20 --queries 12 \
    --repeats 3 --seconds 1 --budget 20000 --seed 58943

  run_stage "${graph}_extra_edges" experiments.proof_selector \
    --extra-edges 3 --modes "${cut_modes[@]}" --sizes 16 24 --train-queries 0 --queries 12 \
    --repeats 2 --seconds 1 --budget 20000 --seed 73531

  if [[ "$graph" == nell_planetoid ]]; then
    run_stage nell_odd_cycle experiments.proof_selector \
      --odd-cycle-edge --modes base event replay backjump forced_chain forced_backjump parity \
      --sizes 12 20 --densities sparse --train-queries 0 --queries 18 \
      --repeats 2 --seconds 1 --budget 20000 --seed 83107
  fi
done
