"""Paired summaries shared by the labeled-graph and Classic runs."""

from collections import Counter, defaultdict
from statistics import median

import numpy as np

SOLVED = {"sat", "unsat"}


def charged(row):
    return min(row["seconds"], row["deadline"]) if row["outcome"] in SOLVED else row["deadline"]


def paired_report(rows, contrasts, *, bootstrap=2000, seed=714):
    """Compare complete pairs and resample queries, keeping repeats together."""
    by_mode = defaultdict(dict)
    for row in rows:
        key = (str(row["query"]), row["repeat"])
        if key in by_mode[row["mode"]]:
            raise ValueError(f"Duplicate trial: {row['mode']} {key}")
        by_mode[row["mode"]][key] = row

    modes = {}
    for mode, records in by_mode.items():
        trials = list(records.values())
        costs = [charged(row) for row in trials]
        modes[mode] = dict(
            trials=len(trials), outcomes=dict(Counter(row["outcome"] for row in trials)),
            mean_capped_ms=1000 * np.mean(costs), p95_capped_ms=1000 * np.quantile(costs, .95),
            counter_trials=sum("checks" in row for row in trials),
            **{k: sum(row.get(k, 0) for row in trials) for k in
               ("steps", "probes", "gate_calls", "checks", "cuts", "gate_seconds",
                "decision_seconds", "check_seconds", "rank_calls", "rank_seconds",
                "local_calls", "local_cuts", "full_calls", "full_cuts")},
        )

    pairs = {}
    for mode, control in contrasts:
        active, base = by_mode.get(mode, {}), by_mode.get(control, {})
        deltas = defaultdict(list)
        gained = lost = 0
        fms = []
        for key in sorted(active.keys() & base.keys()):
            a, b = active[key], base[key]
            if a["deadline"] != b["deadline"]:
                raise ValueError(f"Mismatched deadlines: {key}")
            sa, sb = a["outcome"] in SOLVED, b["outcome"] in SOLVED
            if sa and sb and a["outcome"] != b["outcome"]:
                raise ValueError(f"Conflicting exact verdicts: {key}")
            gained += sa and not sb
            lost += sb and not sa
            deltas[key[0]].append(1000 * (charged(b) - charged(a)))
            if a["outcome"] == b["outcome"] == "sat" and b.get("fms") and a.get("fms"):
                fms.append(a["fms"] / b["fms"])
        means = np.asarray([np.mean(v) for v in deltas.values()])
        ci = None
        if bootstrap and len(means) > 1:
            rng = np.random.default_rng(seed)
            estimates = [means[rng.integers(len(means), size=len(means))].mean() for _ in range(bootstrap)]
            ci = np.quantile(estimates, [.025, .975]).tolist()
        pairs[f"{mode}_vs_{control}"] = dict(
            queries=len(means), matched_trials=sum(map(len, deltas.values())),
            gained=gained, lost=lost, mean_ms_saved=float(means.mean()) if len(means) else None,
            ci95_ms_saved=ci, median_fms_ratio=median(fms) if fms else None,
        )
    return dict(modes=modes, paired=pairs)
