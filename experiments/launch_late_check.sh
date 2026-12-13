#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${GPU:?Set GPU to the physical index of a free GPU}"
py="${PYTHON:-.venv-gpu/bin/python}"
root="${RUN_ROOT:-/raid/ovasqq/neugn-runs}"
source_run="${SOURCE_RUN:-$root/wikics_deep_ac3_20261118_140911}"
checkpoint="${CHECKPOINT:-checkpoints/wikics/paper1000_seed0/model.pt}"
experiment="${EXPERIMENT:-late_check_pilot}"
module="$experiment"
case "$experiment" in
  late_check_pilot) label=late_check ;;
  joint_search) label=joint_search ;;
  triple_search) label=triple_search ;;
  selector_finetune) label=selector_finetune; module=triple_search ;;
  *) printf 'Unknown experiment: %s\n' "$experiment" >&2; exit 2 ;;
esac
out=$(mktemp -d "$root/wikics_${label}_XXXXXXXX")
printf 'Results %s\n' "$out"
(
  git rev-parse HEAD
  uuid=$(nvidia-smi -i "$GPU" --query-gpu=uuid --format=csv,noheader)
  export CUDA_VISIBLE_DEVICES="$uuid" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  "$py" - "$checkpoint" "$source_run/protocol.json" <<'PY'
import json
import sys
from pathlib import Path
import torch
from models.pruning_controller import checkpoint_digest
checkpoint = checkpoint_digest(Path(sys.argv[1]))
if checkpoint != json.loads(Path(sys.argv[2]).read_text())["checkpoint_digest"]:
    raise SystemExit("Checkpoint differs from source protocol")
print(torch.cuda.get_device_name(0), torch.ones(1, device="cuda:0").item(), flush=True)
PY
  if [[ "$experiment" == selector_finetune ]]; then
    imitation_run="${IMITATION_RUN:-auto}"
    if [[ "$imitation_run" == auto ]]; then
      imitation_run=$("$py" - "$root" "$checkpoint" "$source_run/queries" <<'PY'
import json
import sys
from pathlib import Path

root, checkpoint, queries = map(Path, sys.argv[1:])
expected = dict(graph="wikics", sizes=[24, 32], train_queries=60, validation_queries=20,
                test_offset=90, queries=20, seed=19, structural_ranker=False)
matches = []
for report in root.glob("wikics_triple_search_*/results/results.json"):
    if not (report.parent / "pointer_imitation.pt").is_file():
        continue
    try:
        params = json.loads(report.read_text())["params"]
        same_files = (Path(params["checkpoint"]).resolve() == checkpoint.resolve()
                      and Path(params["query_dir"]).resolve() == queries.resolve())
    except (ValueError, TypeError, KeyError):
        continue
    if (same_files and all(params.get(k) == v for k, v in expected.items())
            and params.get("epochs", 0) >= 200):
        matches.append(report)
if matches:
    print(max(matches, key=lambda path: path.stat().st_mtime).parent)
PY
)
    fi
    warm=()
    if [[ -n "$imitation_run" && "$imitation_run" != none ]]; then
      if [[ -d "$imitation_run/results" ]]; then
        imitation_run="$imitation_run/results"
      fi
      warm=(--warm-start-imitation "$imitation_run")
    else
      printf 'No imitation run selected. Training both selectors from scratch\n'
    fi
    set -- --sizes 24 32 --train-queries 60 --validation-queries 20 --test-offset 90 \
      --queries 20 --samples 4 --selectors attention --variable-subsets \
      --epochs 200 --reward-epochs 10 --reward-states 1024 --repeats 2 \
      "${warm[@]}" "$@"
  fi
  "$py" -u -m "experiments.$module" --graph wikics --device cuda:0 \
    --checkpoint "$checkpoint" --query-dir "$source_run/queries" --out "$out/results" "$@"
) 2>&1 | tee "$out/run.log"
tar -czf "$out.tar.gz.partial" -C "$out" results run.log
mv "$out.tar.gz.partial" "$out.tar.gz"
printf 'Archive %s.tar.gz\n' "$out"
