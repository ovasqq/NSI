"""Dynamic minimum-domain DFS with optional exact pruning and profiling."""

from collections import Counter, deque
from time import perf_counter

from search.pruning import ResidualPruner


AC3_MIN_REMAINING = 4


def dynamic_search(space, args, propagate, *, count_matches=False, first_match_seconds=None,
                   policy=None, observe=None, profile=False, rank_events=None, observe_parent=False,
                   ac3_mode=None, predict_ac3=None, deferred_limit=64, candidate_rng=None,
                   observe_mapping=False):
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
    pending = deque() if ac3_mode == "defer" else None
    queued_values = 0
    # Sets are immutable and shared with live states. Charge their full size
    # conservatively so that saved branches cannot retain unbounded memory.
    deferred_value_limit = 65536
    replaying = False

    def limit_reached():
        nonlocal outcome
        active_deadline = first_deadline if first_deadline is not None and not matches else deadline
        if active_deadline is not None and perf_counter() >= active_deadline:
            outcome = "timeout"
            return True
        if args.budget is not None and steps >= args.budget:
            outcome = "step_limit"
            return True
        return False

    def checked_ac3(domains):
        tick = perf_counter()
        viable = pruner.check_arcs(domains)
        stats["check_ac3"] += 1
        stats["seconds_ac3"] += perf_counter() - tick
        if not viable:
            stats["cut_ac3"] += 1
        return viable

    def visit(domains, depth=0):
        nonlocal steps, outcome, matches, first_match_step, first_match_seconds, queued_values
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
        if candidate_rng is not None and len(candidates) > 1:
            candidate_rng.shuffle(candidates)
        if profile:
            elapsed = perf_counter() - rank_start
            stats["rank_calls"] += 1
            stats["rank_seconds"] += elapsed
            if rank_events is not None:
                rank_events.append(dict(depth=depth, vertex=vertex, candidates=len(candidates), seconds=elapsed))
        for image in candidates:
            if limit_reached():
                return True
            steps += 1
            mapping[vertex] = image
            if len(domains) == 1:
                matches += 1
                if matches == 1:
                    first_match_step = steps
                    first_match_seconds = perf_counter() - started
                    if replaying:
                        stats["defer_first_match"] = 1
                if not count_matches:
                    outcome = "sat"
                    return True
                mapping[vertex] = -1
                continue
            if profile:
                state_start = perf_counter()
            child = pruner.extend_domains(domains, vertex, image)
            viable = child is not None and (not propagate or pruner.check_arcs(child))
            if profile:
                stats["state_seconds"] += perf_counter() - state_start
                stats["cut_empty"] += child is None
            if viable and ac3_mode is not None and not replaying and len(child) >= AC3_MIN_REMAINING:
                predicted = False
                if predict_ac3 is not None:
                    tick = perf_counter()
                    predicted = predict_ac3(space, child, domains)
                    stats["ac3_prediction_calls"] += 1
                    stats["ac3_prediction_seconds"] += perf_counter() - tick
                    stats["ac3_predicted_conflicts"] += predicted
                if ac3_mode == "exact" or (ac3_mode == "selective" and predicted):
                    viable = checked_ac3(child)
                elif ac3_mode == "defer" and predicted:
                    tick = perf_counter()
                    values = sum(map(len, child.values()))
                    if len(pending) < deferred_limit and queued_values + values <= deferred_value_limit:
                        pending.append((child, tuple(mapping), depth + 1, values))
                        queued_values += values
                        stats["defer_saved"] += 1
                        stats["defer_peak_branches"] = max(stats["defer_peak_branches"], len(pending))
                        stats["defer_peak_values"] = max(stats["defer_peak_values"], queued_values)
                        viable = False
                    else:
                        stats["defer_overflow"] += 1
                    stats["defer_enqueue_seconds"] += perf_counter() - tick
            if viable and policy is not None and len(child) >= policy.min_size:
                check = getattr(policy, "check_transition", None)
                conflict = (policy(space, child, None, stats) if check is None
                            else check(space, child, None, stats, domains))
                if conflict:
                    stats["closed_immediate"] += 1
                    viable = False
            if viable:
                finish = None
                if observe is not None and len(child) >= 2:
                    if observe_mapping:
                        finish = observe(child, depth + 1, steps, domains, mapping)
                    elif observe_parent:
                        finish = observe(child, depth + 1, steps, domains)
                    else:
                        finish = observe(child, depth + 1, steps)
                stopped = visit(child, depth + 1)
                if finish is not None:
                    finish(steps, not stopped)
                if stopped:
                    return True
            mapping[vertex] = -1
        return False

    domains = dict(enumerate(space.cand_set))
    if all(domains.values()) and (not propagate or pruner.check_arcs(domains)):
        stopped = visit(domains)
        if pending:
            replaying = True
            while pending and not stopped and not limit_reached():
                tick = perf_counter()
                child, prefix_mapping, depth, values = pending.popleft()
                queued_values -= values
                stats["defer_resumed"] += 1
                mapping[:] = prefix_mapping
                stats["defer_restore_seconds"] += perf_counter() - tick
                if checked_ac3(child):
                    stopped = visit(child, depth)
                else:
                    stats["defer_verified_cuts"] += 1
            stats["defer_remaining"] = len(pending)
    seconds = perf_counter() - started
    if outcome == "unsat" and args.seconds is not None and seconds >= args.seconds:
        outcome = "timeout"
    if profile:
        stats["direct_cuts"] = stats["cut_empty"] + stats["closed_immediate"] + stats["cut_ac3"]
    return dict(seconds=seconds, solved=matches > 0, outcome="sat" if matches else outcome,
                timed_out=outcome == "timeout", steps=steps, num_matches=matches,
                fms=first_match_step, first_match_seconds=first_match_seconds,
                embedding=mapping if matches and not count_matches else None, **stats)
