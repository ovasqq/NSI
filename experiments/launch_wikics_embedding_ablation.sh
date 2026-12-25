#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
out_base="${OUT_BASE:-/raid/ovasqq/neugn-runs}"
bank="${BANK_FROM:-$out_base/wikics_single_mapping_32_e1000/results}"
tag="${TAG:-wikics_embedding_ablation_$(date +%Y%m%d_%H%M%S)}"
embedding_lr="${EMBEDDING_LR:-0.0001}"
: "${GPU:?Set GPU to the physical GPU index}"

case "$tag" in
  ''|.|..|*[!a-zA-Z0-9._-]*) echo "Invalid TAG" >&2; exit 2 ;;
esac
for file in settings.json start-data.pt step-data.pt; do
  test -s "$bank/$file" || { echo "Missing fixed-bank artifact: $bank/$file" >&2; exit 1; }
done

run_variant() {
  local variant=$1
  shift
  local run_tag="${tag}_$variant"
  local resume=0
  if [[ -e "$out_base/$run_tag" && "${RESUME:-0}" == 1 ]]; then
    test "$(cat "$out_base/$run_tag/commit.txt")" = "$(git rev-parse HEAD)"
    if [[ -s "$out_base/$run_tag/analysis.tar.gz" ]]; then
      printf 'Already complete: %s\n' "$out_base/$run_tag"
      return
    fi
    resume=1
  fi
  OUT_BASE="$out_base" TAG="$run_tag" RESUME="$resume" bash experiments/launch_wikics_single_mapping_long.sh \
    --bank-from "$bank" --epochs 250 --milestones 50 150 250 "$@"
}

for width in 128 256; do
  run_variant "frozen$width" "$@" --vector-width "$width"
  run_variant "tuned$width" "$@" --vector-width "$width" \
    --vectors-from "$out_base/${tag}_frozen$width/results" --embedding-lr "$embedding_lr"
done
