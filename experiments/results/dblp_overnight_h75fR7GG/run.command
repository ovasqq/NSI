#!/bin/bash
set -euo pipefail
root="$(cd "$(dirname "$0")" && pwd)"
cd "$root/../../.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec /usr/bin/caffeinate -i /bin/bash -c '
  set -euo pipefail
  for size in 32 16 24; do
    printf "Starting size %s\n" "$size"
    .venv/bin/python -u -m queries.generate --graph dblp_proxy15 --sizes "$size" \
      --count 132 --seed 19 --output-dir "$1/queries"
    .venv/bin/python -u -m experiments.dblp_throughput --sizes "$size" \
      --query-dir "$1/queries" --out "$1/size$size" --include-setup
  done
  printf "All DBLP runs finished.\n"
' _ "$root" 2>&1 | tee "$root/run.log"
