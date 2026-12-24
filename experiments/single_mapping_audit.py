"""Paired component controls and bounded audits for single-image search."""

from collections import defaultdict
from dataclasses import dataclass
from random import Random
from statistics import median
from time import perf_counter

from experiments.check_policy_report import paired_report, proof_step_report
from search.embedding_repair import Repair
from search.single_mapping import corrupted_start, move, proposals, search


@dataclass(frozen=True)
class Start:
    repair: Repair
    seconds: float
    pivots: tuple
    pivot_seconds: float = 0.


def construct(space, args, scorer, *, fixed=None, choose_pivots=False):
    started = perf_counter()
    # Reserve the same inference time for either policy sharing this start below.
    initial = space.initial(started + args.seconds, args.steps, fixed, scorer)
    elapsed = perf_counter() - started
    pivot_start = perf_counter()
    pivots = space.pivots(initial.mapping, args.pivots) if choose_pivots and initial.mapping else tuple(fixed or ())
    return Start(initial, elapsed, pivots, perf_counter() - pivot_start if choose_pivots else 0.)


def trial(problem, initial, pivots, policy, seconds, budget, width, *, release=False,
          charge_start=True, charge_pivots=False, previous_seen=()):
    overhead = (initial.seconds if charge_start else 0.) + (initial.pivot_seconds if charge_pivots else 0.)
    started = perf_counter()
    deadline = started + seconds - overhead
    steps = initial.repair.steps if charge_start else 0
    run = None
    mapping = initial.repair.mapping
    if mapping is not None and steps <= budget and perf_counter() < deadline:
        run = search(problem, mapping, pivots, deadline, budget - steps, policy=policy, width=width,
                     release=release, previous_seen=previous_seen)
        steps += run.steps
        if run.mapping is not None:
            if not problem.valid(run.mapping):
                raise AssertionError("Invalid result from single-image search")
            if any(run.mapping[u] != mapping[u] for u in pivots if u not in run.released):
                raise AssertionError("Search changed an unreleased pivot")
    found = run.mapping if run is not None else None
    elapsed = perf_counter() - started + overhead
    if elapsed >= seconds:
        outcome = "timeout"
    elif found is not None:
        outcome = "sat"
    elif steps >= budget:
        outcome = "step_limit"
    elif mapping is None:
        outcome = "missing_start"
    else:
        outcome = "exhausted"
    row = dict(outcome=outcome, seconds=elapsed, deadline=seconds, budget=budget, steps=steps,
               fms=steps if outcome == "sat" else None, start_steps=initial.repair.steps if charge_start else 0,
               start_seconds=overhead, expanded=run.expanded if run else 0, start=mapping,
               proposal_seconds=run.proposal_seconds if run else 0.,
               start_violations=len(problem.violations(mapping)) if mapping is not None else None,
               witness=found if outcome == "sat" else None, pivots=pivots, released=run.released if run else (),
               last=run.last_mapping if run else mapping)
    return row, run


def component_trials(case, space, args, start_score, step_policy, repeat, rng, *, diagnostic):
    problem = space.problem
    starts = {name: construct(space, args, scorer, choose_pivots=True)
              for name, scorer in (("greedy", None), ("learned", start_score))}
    jobs = []

    def add(cohort, mode, initial, pivots, policy, **kwargs):
        jobs.append((cohort, mode, initial, pivots, policy, kwargs))

    for name, initial in starts.items():
        for step, policy in (("heur", None), ("net", step_policy)):
            add("natural", f"{name}-{step}-off", initial, (), policy)
            add("natural", f"{name}-{step}-struct", initial, initial.pivots, policy, release=True,
                charge_pivots=True)
    if diagnostic:
        for name, initial in starts.items():
            add("start_only", name, initial, (), None, charge_start=False, width=args.teacher_beam)
        trained = starts["learned"]
        for step, policy in (("heur", None), ("net", step_policy)):
            add("equal_steps", f"{step}-off", trained, (), policy, seconds=args.audit_seconds)
        if trained.repair.mapping is not None and trained.pivots:
            started = perf_counter()
            mapping = trained.repair.mapping
            sampled = trained.pivots
            for _ in range(24):
                candidate = tuple(sorted(rng.sample(range(len(mapping)), len(trained.pivots))))
                if not space.pivot_conflict({u: mapping[u] for u in candidate}):
                    sampled = candidate
                    break
            random_start = Start(trained.repair, trained.seconds, sampled, perf_counter() - started)
            for step, policy in (("heur", None), ("net", step_policy)):
                add("pivot_selection", f"{step}-struct", trained, trained.pivots, policy, release=True,
                    charge_pivots=True)
                add("pivot_selection", f"{step}-random", random_start, sampled, policy, release=True,
                    charge_pivots=True)
        if case.origin:
            if not problem.valid(case.origin):
                raise AssertionError("Invalid oracle witness")
            for name, initial in starts.items():
                pivots = initial.pivots if initial.repair.mapping is not None else tuple(space.order[:args.pivots])
                if not pivots:
                    continue
                fixed = {u: case.origin[u] for u in pivots}
                oracle = construct(space, args, start_score if name == "learned" else None, fixed=fixed)
                if oracle.repair.mapping is not None and any(oracle.repair.mapping[u] != v for u, v in fixed.items()):
                    raise AssertionError("Initializer violated an oracle pivot")
                for step, policy in (("heur", None), ("net", step_policy)):
                    add("oracle", f"{name}-{step}-fixed", oracle, pivots, policy)
                    add("oracle", f"{name}-{step}-free", oracle, (), policy)
            pivots = tuple(space.order[:args.pivots])
            fixed = {u: case.origin[u] for u in pivots}
            for name, scorer in (("greedy", None), ("learned", start_score)):
                oracle = construct(space, args, scorer, fixed=fixed)
                add("start_only_oracle", name, oracle, pivots, None, charge_start=False, width=args.teacher_beam)
            for edits in (2, 4, 6):
                mapping, reverse = corrupted_start(problem, case.origin, pivots, edits, rng)
                check = mapping
                for action in reverse:
                    check = move(problem, check, action, pivots)
                if check != case.origin or len(reverse) != sum(v != w for v, w in zip(mapping, case.origin)):
                    raise AssertionError("Invalid controlled corruption")
                if not reverse or not problem.violations(mapping):
                    continue
                controlled = Start(Repair(mapping, 0), 0., pivots)
                for step, policy in (("heur", None), ("net", step_policy)):
                    add(f"controlled_{edits}", f"{step}-fixed", controlled, pivots, policy)
                    add(f"controlled_{edits}", f"{step}-free", controlled, (), policy)
    rng.shuffle(jobs)
    stalled = None
    for cohort, mode, initial, pivots, policy, settings in jobs:
        seconds = settings.pop("seconds", args.seconds)
        width = settings.pop("width", args.beam)
        row, run = trial(problem, initial, pivots, policy, seconds, args.steps, width, **settings)
        row["pivot_conflict_exact"] = bool(pivots and initial.repair.mapping is not None and
                                           space.pivot_conflict({u: initial.repair.mapping[u] for u in pivots}))
        if cohort == "natural" and mode == "learned-net-struct" and run is not None:
            stalled = run.stalled
        yield row | dict(cohort=cohort, mode=mode, query=case.key, group=case.group, repeat=repeat,
                         articulations=len(space.articulations))
    if diagnostic and repeat == 0:
        yield from release_audit(case, space, args, step_policy, stalled)
        yield from first_move_audit(case, space, args, step_policy, starts["learned"])


def release_audit(case, space, args, step_policy, stalled):
    if stalled is None or not stalled[1]:
        return
    mapping, pivots, seen = stalled
    initial = Start(Repair(mapping, 0), 0., pivots)
    masks = {"keep": pivots, "release-all": ()}
    masks.update({f"release-{u}": tuple(v for v in pivots if u != v) for u in pivots})
    for mode, mask in masks.items():
        row, _ = trial(space.problem, initial, mask, step_policy, args.audit_seconds,
                       args.audit_steps, args.beam, previous_seen=seen)
        yield row | dict(cohort="pivot_release", mode=mode, query=case.key, group=case.group, repeat=0,
                         articulations=len(space.articulations))


def first_move_audit(case, space, args, step_policy, start):
    problem, mapping = space.problem, start.repair.mapping
    if mapping is None or not (broken := problem.violations(mapping)):
        return
    for mode, policy in (("heur", None), ("net", step_policy)):
        started = perf_counter()
        actions = proposals(problem, mapping, broken, (), policy, 2, 2)
        elapsed = perf_counter() - started
        for rank, action in enumerate(actions, 1):
            moved = move(problem, mapping, action)
            initial = Start(Repair(moved, 1), elapsed, ())
            row, _ = trial(problem, initial, (), None, args.audit_seconds, args.audit_steps, args.teacher_beam)
            yield row | dict(cohort=f"first_move_{rank}", mode=mode, query=case.key, group=case.group, repeat=0,
                             action=action, parent=mapping, articulations=len(space.articulations))


def distance(mapping, references):
    if mapping is None or not references:
        return None
    return min(sum(u != v for u, v in zip(mapping, witness)) for witness in references)


def annotate(rows, references):
    for row in rows:
        if row["witness"] is not None:
            references[row["query"]].add(tuple(row["witness"]))
    for row in rows:
        known = references[row["query"]]
        row["reference_count"] = len(known)
        row["start_distance"] = distance(row["start"], known)
        row["last_distance"] = distance(row["last"], known)
        if row["start_distance"] is not None:
            row["start_distance_fraction"] = row["start_distance"] / len(row["start"])
        if row.get("parent") is not None:
            row["parent_distance"] = distance(row["parent"], known)
        row["pivot_compatible_observed"] = (
            any(all(w[u] == row["start"][u] for u in row["pivots"]) for w in known)
            if row["start"] is not None and known and row["pivots"] else None)
        if row.get("pivot_conflict_exact") and row["pivot_compatible_observed"]:
            raise AssertionError("Pivot domain proof conflicts with a verified embedding")


def contrasts_for(modes):
    pairs = set()
    for mode in modes:
        if mode.endswith(("-struct", "-fixed", "-free", "-off")) and "net" in mode:
            pairs.add((mode, mode.replace("net", "heur")))
        if mode.endswith(("-struct", "-fixed")):
            pairs.add((mode, mode.rsplit("-", 1)[0] + ("-off" if mode.endswith("-struct") else "-free")))
        if mode.startswith("learned"):
            pairs.add((mode, mode.replace("learned", "greedy")))
        if mode.startswith("release-"):
            pairs.add((mode, "keep"))
        if mode.endswith("-random"):
            pairs.add((mode, mode.replace("-random", "-struct")))
            if mode.startswith("net-"):
                pairs.add((mode, mode.replace("net-", "heur-", 1)))
    pairs.add(("net", "heur"))
    return sorted((a, b) for a, b in pairs if a in modes and b in modes)


def reports(rows):
    cohorts = defaultdict(list)
    for row in rows:
        cohorts[row["cohort"]].append(row)
    output = {}
    for cohort, data in sorted(cohorts.items()):
        by_mode = defaultdict(dict)
        for row in data:
            by_mode[row["mode"]][(row["query"], row["repeat"])] = row
        contrasts = contrasts_for(by_mode)
        report = paired_report(data, contrasts)
        for mode, metrics in report["modes"].items():
            subset = list(by_mode[mode].values())
            distances = [r["start_distance"] for r in subset if r["start_distance"] is not None]
            ratios = [r["start_distance_fraction"] for r in subset if r["start_distance"] is not None]
            metrics.update(median_start_distance=median(distances) if distances else None,
                           median_start_distance_fraction=median(ratios) if ratios else None,
                           measured_distances=len(distances), released=sum(len(r["released"]) for r in subset),
                           proposal_seconds=sum(r["proposal_seconds"] for r in subset),
                           expanded=sum(r["expanded"] for r in subset),
                           observed_compatible_pivots=sum(r["pivot_compatible_observed"] is True for r in subset),
                           pivot_domain_conflicts=sum(r.get("pivot_conflict_exact", False) for r in subset),
                           unique_sat=len({r["query"] for r in subset if r["outcome"] == "sat"}),
                           articulation_sat=sum(r["outcome"] == "sat" and r["articulations"] > 0 for r in subset))
        for mode, control in contrasts:
            active, base = by_mode[mode], by_mode[control]
            pairs = [(r["fms"], base[k]["fms"]) for k, r in active.items()
                     if k in base and r["fms"] is not None and base[k]["fms"] is not None]
            report["paired"][f"{mode}_vs_{control}"].update(
                common_sat=len(pairs), total_fms=sum(a for a, _ in pairs), baseline_fms=sum(b for _, b in pairs),
                lower_fms=sum(a < b for a, b in pairs), equal_fms=sum(a == b for a, b in pairs),
                higher_fms=sum(a > b for a, b in pairs))
        budgets = {r["budget"] for r in data}
        if len(budgets) != 1:
            raise AssertionError("Cohort has inconsistent assignment budgets")
        report["fms"] = proof_step_report(data, budgets.pop())
        output[cohort] = report
    best_groups = defaultdict(list)
    for row in rows:
        if row["cohort"].startswith("first_move_"):
            best_groups[row["query"], row["mode"]].append(row)
    hindsight = defaultdict(list)
    for (_, mode), choices in best_groups.items():
        successes = [row["fms"] for row in choices if row["fms"] is not None]
        hindsight[mode].append((len(choices), min(successes, default=None)))
    if hindsight:
        output["first_move_best_of_k_offline"] = {
            mode: dict(starts=len(pairs), proposals=sum(n for n, _ in pairs),
                       starts_with_success=sum(fms is not None for _, fms in pairs),
                       median_best_fms=median(found) if (found := [fms for _, fms in pairs if fms is not None]) else None)
            for mode, pairs in hindsight.items()
        }
    return output
