"""Held-out checkpoint comparisons and teacher-forced head diagnostics."""

from collections import Counter, defaultdict
from random import Random
from statistics import median
from time import perf_counter

from experiments.benchmark_embedding_repair import space_for
from experiments.check_policy_report import paired_report
from experiments.single_mapping_audit import Start, annotate, construct, trial
from experiments.single_mapping_long_data import available_images, varied_states
from search.embedding_repair import Repair, RepairProblem
from search.single_mapping import MappingSpace, heuristic, move, proposals, search


def component_rows(cases, nlf, args, starts, steps):
    rng = Random(args.test_seed)
    for case in cases:
        problem = RepairProblem(space_for(case, nlf))
        space = MappingSpace(problem)
        for repeat in range(args.repeats):
            root = construct(space, args, None, choose_pivots=True)
            jobs = []
            for tag, policy in steps.items():
                for label, pivots in (("off", ()), ("pivots", root.pivots)):
                    jobs.append((f"step/{label}", tag, root, pivots, policy))
            for tag, scorer in starts.items():
                initial = root if scorer is None else construct(space, args, scorer)
                jobs.append(("start", tag, initial, (), None))
            for tag in ("best", "last"):
                initial = construct(space, args, starts[tag], choose_pivots=True)
                jobs.append(("joint", tag, initial, initial.pivots, steps[tag]))
            jobs.append(("joint", "heur", root, root.pivots, None))
            rng.shuffle(jobs)
            for cohort, tag, initial, pivots, policy in jobs:
                row, _ = trial(problem, initial, pivots, policy, args.seconds, args.steps, args.beam,
                               release=bool(pivots), charge_pivots=cohort in ("joint", "step/pivots"))
                yield row | dict(cohort=cohort, mode=tag, query=case.key, group=case.group, repeat=repeat)


def controlled_rows(cases, nlf, args, steps):
    for case, problem, f, broken, pivots, inverse, requested, copy in varied_states(cases, nlf, args, 1,
                                                                                   args.test_seed+23):
        reference = set(inverse)
        correct_vertices = {u for u, _ in reference}
        u, v = inverse[0]
        available = available_images(problem, f, pivots)
        initial = Start(Repair(f, 0), 0., pivots)
        cohort = f"controlled/{requested}/{'pivots' if pivots else 'off'}"
        for tag, policy in steps.items():
            row, _ = trial(problem, initial, pivots, policy, args.seconds, args.steps, args.beam)
            suggested = proposals(problem, f, broken, pivots, policy, 2, 2)
            if policy is None:
                forced = heuristic(problem, f, broken, {u: available[u]}, 1, 2)
            else:
                forced = policy.ranked(problem, f, broken, pivots, available, 1, 2, vertex=u)
            first = suggested[0] if suggested else None
            first_steps = None
            continued = "no_action"
            if first:
                next_state = move(problem, f, first, pivots)
                follow = search(problem, next_state, pivots, perf_counter()+args.audit_seconds, args.audit_steps-1,
                                width=args.teacher_beam, top=(4, 3))
                continued = "sat" if follow.mapping is not None else "unresolved"
                first_steps = follow.steps + 1 if follow.mapping is not None else None
                if follow.mapping is not None and not problem.valid(follow.mapping):
                    raise AssertionError("Invalid first-move audit witness")
            yield row | dict(cohort=cohort, mode=tag, query=case.key, group=case.group, repeat=copy,
                             actual_edits=len(inverse), vertex_hit=any(x in correct_vertices for x, _ in suggested),
                             forced_image_hit=(u, v) in forced, inverse_hit=any(a in reference for a in suggested),
                             first_hits_inverse=first in reference, first_continuation=continued,
                             first_continuation_fms=first_steps, oracle_action=(u, v), proposals=suggested)


def summarize(rows, known):
    annotate(rows, known)
    cohorts = defaultdict(list)
    for row in rows:
        cohorts[row["cohort"]].append(row)
    output = {}
    for name, cohort in sorted(cohorts.items()):
        modes = sorted({r["mode"] for r in cohort})
        report = paired_report(cohort, [(m, "heur") for m in modes if m != "heur" and "heur" in modes])
        base = {(r["query"], r["repeat"]): r for r in cohort if r["mode"] == "heur"}
        for mode, stats in report["modes"].items():
            own = [r for r in cohort if r["mode"] == mode]
            found = [r["fms"] for r in own if r["fms"] is not None]
            common = [(r["fms"], b["fms"]) for r in own if r["fms"] is not None
                      and (b := base.get((r["query"], r["repeat"]))) and b["fms"] is not None]
            distances = [r["start_distance"] for r in own if r["start_distance"] is not None]
            stats.update(median_fms=median(found) if found else None, common_sat=len(common),
                         paired_fms=sum(a for a, _ in common), heuristic_fms=sum(b for _, b in common),
                         median_start_distance=median(distances) if distances else None)
            if name.startswith("step/"):
                repair = [r for r in own if r["start_violations"]]
                common_repair = [(r["fms"], b["fms"]) for r in repair if r["fms"] is not None
                                 and (b := base.get((r["query"], r["repeat"]))) and b["fms"] is not None]
                stats.update(repair_trials=len(repair), repaired=sum(r["fms"] is not None for r in repair),
                             common_repaired=len(common_repair),
                             median_repair_fms_delta=median(a - b for a, b in common_repair)
                             if common_repair else None)
            if name.startswith("controlled/"):
                stats["actual_edits"] = dict(Counter(r["actual_edits"] for r in own))
                for key in ("vertex_hit", "forced_image_hit", "inverse_hit", "first_hits_inverse"):
                    stats[key] = sum(r[key] for r in own)
                stats["first_continuation_sat"] = sum(r["first_continuation"] == "sat" for r in own)
        output[name] = report
    return output
