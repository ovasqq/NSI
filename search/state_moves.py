"""Generate concrete neighbors of an injective, possibly imperfect mapping."""

from collections import Counter
from time import perf_counter


def neighbors(problem, mapping, broken, seen, deadline, budget, limit, scope_steps, *, exact_blocks=True):
    """Return proposed mappings and the cost of generating the whole list."""
    proposals = {}
    steps = 0
    if not broken or budget <= 0:
        return [], 0

    def add(candidate):
        if candidate not in seen:
            if candidate not in proposals:
                proposals[candidate] = problem.violations(candidate)
            return not proposals[candidate]
        return False

    # Reserve at most two slots for a coordinated exact change.
    hot = Counter(u for edge in broken for u in edge)
    ranked = sorted(hot, key=lambda u: (-hot[u], len(problem.domains[u]), u))
    used = set(mapping)
    coordinate_limit = max(1, limit - 2)
    replacements = []
    for u in ranked[:4]:
        if steps >= budget or len(proposals) >= coordinate_limit or perf_counter() >= deadline:
            break
        votes = Counter()
        available = problem.domains[u] - used
        for v in problem.neighbors[u]:
            votes.update(available & problem.target[mapping[v]])
        images = sorted(votes, key=lambda v: (-votes[v], -problem.degree[v], v))[:2]
        for image in images:
            if steps >= budget or len(proposals) >= coordinate_limit or perf_counter() >= deadline:
                break
            candidate = (*mapping[:u], image, *mapping[u + 1:])
            steps += 1
            if add(candidate):
                return list(proposals.items()), steps
            if not exact_blocks:
                replacements.append((u, image))
        # Try a swap with one other conflicting vertex if both domains allow it.
        if steps + 2 <= budget and len(proposals) < coordinate_limit and perf_counter() < deadline:
            partner = next((v for v in ranked if u < v and mapping[v] in problem.domains[u]
                            and mapping[u] in problem.domains[v]), None)
            if partner is not None:
                candidate = list(mapping)
                candidate[u], candidate[partner] = mapping[partner], mapping[u]
                steps += 2
                if add(tuple(candidate)):
                    return list(proposals.items()), steps

    if not exact_blocks:
        # Combine two concrete replacements into one move without a local solver.
        for i, (u, image) in enumerate(replacements):
            for v, other in replacements[i + 1:]:
                if steps + 2 > budget or len(proposals) >= limit or perf_counter() >= deadline:
                    return list(proposals.items()), steps
                if v not in problem.neighbors[u] or image == other:
                    continue
                candidate = list(mapping)
                candidate[u], candidate[v] = image, other
                steps += 2
                if add(tuple(candidate)):
                    return list(proposals.items()), steps
        return list(proposals.items()), steps

    for scope in problem.proposals(broken)[:2]:
        if steps >= budget or len(proposals) >= limit or perf_counter() >= deadline:
            break
        result = problem.repair(mapping, scope, deadline, min(scope_steps, budget - steps))
        steps += result.steps
        if result.mapping is not None and add(result.mapping):
            break
    return list(proposals.items()), steps
