#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

: "${GRAPH:?Set GRAPH to hamster, lastfm, wikics, nell_planetoid or dblp_proxy15}"
case "$GRAPH" in hamster|lastfm|wikics|nell_planetoid|dblp_proxy15) ;; *) printf 'Unsupported pilot graph: %s\n' "$GRAPH" >&2; exit 2 ;; esac
if [[ -n "${CHECKPOINT:-}" && -n "${NEUGN_EPOCHS:-}" ]]; then
  printf 'Choose either CHECKPOINT or NEUGN_EPOCHS.\n' >&2
  exit 2
fi

py="${PYTHON:-.venv-gpu/bin/python}"
device="${DEVICE:-cuda:0}"
if [[ "$device" != cpu ]]; then : "${GPU:?Set GPU to the physical index of a free GPU}"; fi
root="${RUN_ROOT:-/raid/ovasqq/neugn-runs}"
if [[ "$root" != /* ]]; then root="$PWD/$root"; fi
if [[ -n "${RUN_DIR:-}" ]]; then
  out=$(cd "$RUN_DIR" && pwd)
  [[ -f "$out/graph.txt" && "$(cat "$out/graph.txt")" == "$GRAPH" ]] || {
    printf 'RUN_DIR must be a previous run for graph %s\n' "$GRAPH" >&2; exit 2;
  }
else
  mkdir -p "$root"
  out=$(mktemp -d "$root/${GRAPH}_gpu_selector_XXXXXXXX")
  printf '%s\n' "$GRAPH" > "$out/graph.txt"
fi
results="$out/results"
if [[ -e "$results" ]]; then results=$(mktemp -d "$out/results_retry_XXXXXXXX"); fi
printf 'Results %s\n' "$out"

(
  git rev-parse HEAD
  git status --short --untracked-files=no
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  if [[ "$device" != cpu ]]; then
    uuid=$(nvidia-smi -i "$GPU" --query-gpu=uuid --format=csv,noheader)
    export CUDA_VISIBLE_DEVICES="$uuid"
  fi
  "$py" -c 'import sys, torch; d=sys.argv[1]; print(torch.ones(1, device=d).device); print(torch.cuda.get_device_name(0) if d.startswith("cuda") else d)' "$device"
  checkpoint="${CHECKPOINT:-$out/neugn/model.pt}"
  if [[ -z "${CHECKPOINT:-}" ]]; then
    train_args=(--epochs "${NEUGN_EPOCHS:-1000}")
    if [[ -f "$checkpoint" ]]; then train_args+=(--resume); fi
    if [[ -n "${NEUGN_STEPS_PER_EPOCH:-}" ]]; then
      train_args+=(--steps-per-epoch "$NEUGN_STEPS_PER_EPOCH")
    fi
    "$py" -u -m train.train_neugn --graph "$GRAPH" --run "$out/neugn" --device "$device" \
      --workers "${NEUGN_WORKERS:-4}" --seed "${NEUGN_SEED:-19}" \
      "${train_args[@]}"
  fi
  query_dir="${QUERY_DIR:-$out/queries}"
  read -r -a sizes <<< "${QUERY_SIZES:-16 24 32}"
  if [[ -z "${QUERY_DIR:-}" && ! -d "$query_dir" ]]; then
    pending=$(mktemp -d "$out/queries_pending_XXXXXXXX")
    "$py" -u -m queries.generate --graph "$GRAPH" --sizes "${sizes[@]}" \
      --count "${QUERY_COUNT:-160}" --seed "${QUERY_SEED:-9183}" --output-dir "$pending"
    mv "$pending" "$query_dir"
  fi
  "$py" -u -m experiments.gpu_selector --graph "$GRAPH" --device "$device" --sizes "${sizes[@]}" \
    --checkpoint "$checkpoint" --query-dir "$query_dir" --out "$results" "$@"
) 2>&1 | tee -a "$out/run.log"

# Keep the final NeuGN checkpoint in the run directory, outside the reports archive.
files=("${results##*/}" run.log graph.txt)
if [[ -d "$out/queries" ]]; then files+=(queries); fi
if [[ -f "$out/neugn/log.jsonl" ]]; then files+=(neugn/log.jsonl neugn/config.json); fi
archive="$out.tar.gz"
if [[ "$results" != "$out/results" ]]; then archive="$out.${results##*/}.tar.gz"; fi
tar -czf "$archive.partial" -C "$out" "${files[@]}"
mv "$archive.partial" "$archive"
printf 'Archive %s\n' "$archive"
