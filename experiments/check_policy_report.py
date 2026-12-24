"""Paired summaries shared by the labeled-graph and Classic runs."""

from collections import Counter, defaultdict
from statistics import median

import numpy as np

SOLVED = {"sat", "unsat"}


def charged(row):
    return min(row["seconds"], row["deadline"]) if row["outcome"] in SOLVED else row["deadline"]


def proof_step_report(rows, budget):
    """Report first-match steps and exact UNSAT steps in separate cohorts."""
    by_cohort = defaultdict(list)
    for row in rows:
        by_cohort["all"].append(row)
        by_cohort[row["group"].rsplit("/", 1)[-1]].append(row)

    checkpoints = sorted({min(budget, n) for n in (64, 256, 1024, budget)})

    def summarize(cohort):
        by_mode = defaultdict(dict)
        for row in cohort:
            key = (row["query"], row["repeat"])
            records = by_mode[row["mode"]]
            if key in records:
                raise ValueError(f"Duplicate trial: {row['mode']} {key}")
            records[key] = row

        modes = {}
        pairs = {}
        baseline = by_mode.get("off", {})
        for mode, records in sorted(by_mode.items()):
            trials = list(records.values())
            found = [r["fms"] for r in trials if r["outcome"] == "sat"]
            proved = [r["steps"] for r in trials if r["outcome"] == "unsat"]
            unresolved = [r for r in trials if r["outcome"] not in SOLVED]
            coverage = {
                str(k): dict(found_by_k=sum(f <= k for f in found),
                             censored_before_k=sum(r["steps"] < k for r in unresolved))
                for k in checkpoints
            }
            modes[mode] = dict(trials=len(trials), found=len(found), proved_unsat=len(proved),
                               unresolved=len(unresolved), median_fms_found=median(found) if found else None,
                               median_steps_to_unsat=median(proved) if proved else None, coverage=coverage)
            if mode == "off":
                continue
            common = [(r, baseline[key]) for key, r in records.items() if key in baseline]
            fms = [(r["fms"], b["fms"]) for r, b in common if r["outcome"] == b["outcome"] == "sat"]
            unsat = [(r["steps"], b["steps"]) for r, b in common if r["outcome"] == b["outcome"] == "unsat"]
            pairs[mode] = dict(matched_trials=len(common), both_sat=len(fms),
                               fms_sum=sum(a for a, _ in fms), baseline_fms_sum=sum(b for _, b in fms),
                               lower_fms=sum(a < b for a, b in fms), equal_fms=sum(a == b for a, b in fms),
                               higher_fms=sum(a > b for a, b in fms),
                               gained_sat=sum(r["outcome"] == "sat" and b["outcome"] != "sat" for r, b in common),
                               lost_sat=sum(r["outcome"] != "sat" and b["outcome"] == "sat" for r, b in common),
                               both_unsat=len(unsat), unsat_steps_sum=sum(a for a, _ in unsat),
                               baseline_unsat_steps_sum=sum(b for _, b in unsat))
        return dict(modes=modes, paired_vs_off=pairs)

    return dict(step_budget=budget, cohorts={name: summarize(cohort) for name, cohort in by_cohort.items()})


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
