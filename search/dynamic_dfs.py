"""Dynamic minimum-domain DFS with optional exact pruning and profiling."""

from collections import Counter
from time import perf_counter

from search.pruning import ResidualPruner


def dynamic_search(space, args, propagate, *, count_matches=False, first_match_seconds=None,
                   policy=None, observe=None, profile=False, rank_events=None):
    started = perf_counter()
    deadline = None if args.seconds is None else started + args.seconds
    first_deadline = None if first_match_seconds is None else started + first_match_seconds
    pruner = ResidualPruner(space, "forward")
    steps = 0
    matches = 0
    first_match_step = None
    first_match_seconds = None
    mapping = [-1] * space.q.n
    outcome = "unsat"
    stats = Counter()

    def visit(domains, depth=0):
        nonlocal steps, outcome, matches, first_match_step, first_match_seconds
        if profile:
            rank_start = perf_counter()
        vertex = min(domains, key=lambda u: (
            len(domains[u]), -len(space.q.adj_set[u] & domains.keys()), u))
        neighbors = space.q.adj_set[vertex] & (domains.keys() - {vertex})
        candidates = list(domains[vertex])
        if len(candidates) > 1 and neighbors:
            def priority(image):
                supports = [len(domains[u] & space.g.adj_set[image]) for u in neighbors]
                return (-min(supports), -sum(supports), image)

            candidates.sort(key=priority)
        else:
            candidates.sort()
        if profile:
            elapsed = perf_counter() - rank_start
            stats["rank_calls"] += 1
            stats["rank_seconds"] += elapsed
            if rank_events is not None:
                rank_events.append(dict(depth=depth, vertex=vertex, candidates=len(candidates), seconds=elapsed))
        for image in candidates:
            active_deadline = first_deadline if first_deadline is not None and not matches else deadline
            if active_deadline is not None and perf_counter() >= active_deadline:
                outcome = "timeout"
                return True
            if args.budget is not None and steps >= args.budget:
                outcome = "step_limit"
                return True
            steps += 1
            mapping[vertex] = image
            if len(domains) == 1:
                matches += 1
                if matches == 1:
                    first_match_step = steps
                    first_match_seconds = perf_counter() - started
                if not count_matches:
                    outcome = "sat"
                    return True
                continue
            if profile:
                state_start = perf_counter()
            child = pruner.extend_domains(domains, vertex, image)
            viable = child is not None and (not propagate or pruner.check_arcs(child))
            if profile:
                stats["state_seconds"] += perf_counter() - state_start
                stats["cut_empty"] += child is None
            if viable and policy is not None and len(child) >= policy.min_size:
                if policy(space, child, None, stats):
                    stats["closed_immediate"] += 1
                    viable = False
            if viable:
                finish = None if observe is None or len(child) < 2 else observe(child, depth + 1, steps)
                stopped = visit(child, depth + 1)
                if finish is not None:
                    finish(steps, not stopped)
                if stopped:
                    return True
            mapping[vertex] = -1
        return False

    domains = dict(enumerate(space.cand_set))
    if all(domains.values()) and (not propagate or pruner.check_arcs(domains)):
        visit(domains)
    seconds = perf_counter() - started
    if outcome == "unsat" and args.seconds is not None and seconds >= args.seconds:
        outcome = "timeout"
    if profile:
        stats["direct_cuts"] = stats["cut_empty"] + stats["closed_immediate"]
    return dict(seconds=seconds, solved=matches > 0, outcome="sat" if matches else outcome,
                timed_out=outcome == "timeout", steps=steps, num_matches=matches,
                fms=first_match_step, first_match_seconds=first_match_seconds,
                embedding=mapping if matches and not count_matches else None, **stats)
