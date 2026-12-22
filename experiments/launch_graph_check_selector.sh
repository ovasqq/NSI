#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

runs=${RUNS:-/raid/ovasqq/neugn-runs}
export GRAPH_SELECTOR_RUN=1
export GPU=${GPU:-0}
export PRIOR_RUN=${PRIOR_RUN:-"$runs/check-policy-matrix-01"}
export OUT=${OUT:-"$runs/graph-check-selector-01"}
export LONG_PER_FAMILY=${LONG_PER_FAMILY:-0}
if (( $# == 0 )); then
    set -- dblp wikics classic
fi
exec bash experiments/launch_check_policy_matrix.sh "$@"
