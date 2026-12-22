"""Export the main comparison tables from a check-policy matrix run."""

import argparse
import csv
import json
from pathlib import Path


def cohorts(root):
    for graph in ("wikics", "dblp"):
        path = root / graph / "summary.json"
        if path.is_file():
            report = json.loads(path.read_text())
            yield graph, "all", report["all"]
            for key, section in report["by_size_density"].items():
                yield graph, key, section
    path = root / "classic" / "paired.json"
    if path.is_file():
        for phase, groups in json.loads(path.read_text()).items():
            for name, section in groups.items():
                yield "classic", f"{phase}/{name}", section


def write_csv(path, records, fields):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    methods, pairs = [], []
    for graph, cohort, section in cohorts(args.run):
        for mode, row in section["modes"].items():
            outcomes = row["outcomes"]
            methods.append(dict(graph=graph, cohort=cohort, mode=mode, **row,
                                sat=outcomes.get("sat", 0), unsat=outcomes.get("unsat", 0),
                                timeout=outcomes.get("timeout", 0), step_limit=outcomes.get("step_limit", 0)))
        for contrast, row in section["paired"].items():
            low, high = row["ci95_ms_saved"] or (None, None)
            pairs.append(dict(graph=graph, cohort=cohort, contrast=contrast, **row, ci95_lo=low, ci95_hi=high))
    write_csv(args.run / "methods.csv", methods, (
        "graph", "cohort", "mode", "trials", "sat", "unsat", "timeout", "step_limit", "mean_capped_ms",
        "p95_capped_ms", "counter_trials", "steps", "probes", "gate_calls", "checks", "cuts",
        "gate_seconds", "decision_seconds", "check_seconds", "rank_calls", "rank_seconds",
        "local_calls", "local_cuts", "full_calls", "full_cuts",
    ))
    write_csv(args.run / "paired.csv", pairs, (
        "graph", "cohort", "contrast", "queries", "matched_trials", "gained", "lost",
        "mean_ms_saved", "ci95_lo", "ci95_hi", "median_fms_ratio",
    ))


if __name__ == "__main__":
    main()
