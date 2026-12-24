"""Bounded search over full mappings with single-image transitions."""

from collections import Counter
from dataclasses import dataclass
from heapq import nlargest
from time import perf_counter

import networkx as nx

from search.embedding_repair import Repair


@dataclass(frozen=True)
class MappingRun:
    mapping: tuple | None
    steps: int
    expanded: int
    released: tuple
    path: tuple
    stalled: tuple | None
    proposal_seconds: float = 0.
    last_mapping: tuple | None = None


class MappingSpace:
    def __init__(self, problem):
        self.problem = problem
        graph = problem.space.q.to_networkx()
        self.articulations = frozenset(nx.articulation_points(graph))
        size = {}
        for u in self.articulations:
            parts = sorted(map(len, nx.connected_components(nx.subgraph_view(graph, filter_node=lambda v: v != u))))
            size[u] = sum(parts[:-1])
        self.order = sorted(range(graph.number_of_nodes()), key=lambda u: (
            -size.get(u, 0), len(problem.domains[u]), -len(problem.neighbors[u]), u))

    def pivot_conflict(self, fixed):
        problem = self.problem
        used = set(fixed.values())
        if len(used) != len(fixed):
            return True
        for u, domain in enumerate(problem.domains):
            neighbors = [problem.target[fixed[v]] for v in problem.neighbors[u] if v in fixed]
            if u in fixed:
                if fixed[u] not in domain or any(fixed[u] not in row for row in neighbors):
                    return True
            elif not domain.intersection(*neighbors) - used:
                return True
        return False

    def pivots(self, mapping, count):
        fixed = {}
        for u in self.order:
            if len(fixed) == count:
                break
            proposal = fixed | {u: mapping[u]}
            if not self.pivot_conflict(proposal):
                fixed = proposal
        return tuple(fixed)

    def initial(self, deadline, budget, fixed=None, score=None):
        problem = self.problem
        fixed = fixed or {}
        if not fixed and score is None:
            return problem.initial(deadline, budget)
        if len(fixed) > budget or self.pivot_conflict(fixed):
            return Repair(None, 0)
        mapping = [-1] * len(problem.domains)
        for u, v in fixed.items():
            mapping[u] = v
        used = set(fixed.values())
        ranks = score(problem, fixed) if score is not None else None
        for u in sorted(range(len(mapping)), key=lambda i: (len(problem.domains[i]), -len(problem.neighbors[i]), i)):
            if mapping[u] >= 0:
                continue
            if perf_counter() >= deadline or len(used) >= budget:
                return Repair(None, len(used))
            boundaries = [problem.target[fixed[v]] for v in problem.neighbors[u] if v in fixed]
            available = problem.domains[u].intersection(*boundaries) - used
            if not available:
                return Repair(None, len(used))
            votes = support(problem, mapping, u, available)
            if ranks is None:
                v = max(votes or available, key=lambda x: (votes[x], problem.degree[x], -x))
            else:
                v = max(available, key=lambda x: (ranks[u, x], votes[x], -x))
            mapping[u] = v
            used.add(v)
        return Repair(tuple(mapping), len(used))


def support(problem, mapping, u, available):
    votes = Counter()
    for w in problem.neighbors[u]:
        if mapping[w] >= 0:
            votes.update(problem.target[mapping[w]] & available)
    return votes


def heuristic(problem, mapping, broken, available, vertex_limit, image_limit):
    hits = Counter(u for edge in broken for u in edge)
    vertices = sorted(available, key=lambda u: (-hits[u], len(available[u]), u))[:vertex_limit]
    actions = []
    for u in vertices:
        votes = support(problem, mapping, u, available[u])
        for v in nlargest(image_limit, available[u], key=lambda x: (votes[x], problem.degree[x], -x)):
            actions.append((len(broken) + len(problem.neighbors[u]) - hits[u] - votes[v], u, v))
    return [(u, v) for _, u, v in sorted(actions)]


def proposals(problem, mapping, broken, pivots, policy, vertex_limit, image_limit):
    used = set(mapping)
    available = {u: free for u in range(len(mapping)) if u not in pivots
                 and (free := problem.domains[u] - used)}
    if not available:
        return []
    if policy is None:
        return heuristic(problem, mapping, broken, available, vertex_limit, image_limit)
    return policy(problem, mapping, broken, pivots, available, vertex_limit, image_limit)


def move(problem, mapping, action, pivots=()):
    u, v = action
    if u in pivots or v in mapping or v not in problem.domains[u]:
        raise AssertionError("Policy proposed an inadmissible single-image move")
    return (*mapping[:u], v, *mapping[u + 1:])


def corrupted_start(problem, witness, pivots, edits, rng):
    mapping = list(witness)
    candidates = [u for u in range(len(witness)) if u not in pivots]
    rng.shuffle(candidates)
    occupied = set(witness)
    changes = []
    for u in candidates:
        if len(changes) >= edits:
            break
        available = problem.domains[u] - occupied
        if available:
            v = rng.choice(sorted(available))
            mapping[u] = v
            occupied.add(v)
            changes.append((u, witness[u]))
    return tuple(mapping), tuple(reversed(changes))


def search(problem, initial, pivots, deadline, budget, *, policy=None, width=2, top=(2, 2),
           release=False, trace=False, previous_seen=()):
    pivots = frozenset(pivots)
    steps = expanded = 0
    released = []
    proposal_seconds = 0.
    if not problem.violations(initial):
        return MappingRun(initial, 0, 0, (), (), None, last_mapping=initial)
    frontier = [(initial, problem.violations(initial), ())]
    seen = {initial, *previous_seen}
    stalled = None
    best = len(frontier[0][1])
    dry = 0
    while frontier and steps < budget and perf_counter() < deadline:
        descendants = []
        for mapping, broken, path in frontier:
            if steps >= budget or perf_counter() >= deadline:
                break
            proposed = perf_counter()
            extra = proposals(problem, mapping, broken, pivots, policy, *top)
            proposal_seconds += perf_counter() - proposed
            expanded += 1
            for rank, action in enumerate(extra):
                if steps >= budget or perf_counter() >= deadline:
                    break
                steps += 1
                candidate = move(problem, mapping, action, pivots)
                if candidate in seen:
                    continue
                seen.add(candidate)
                defects = problem.violations(candidate)
                next_path = (*path, (mapping, action)) if trace else ()
                if not defects:
                    return MappingRun(candidate, steps, expanded, tuple(released), next_path, stalled,
                                      proposal_seconds, candidate)
                priority = len(defects) if policy is None else rank
                descendants.append((priority, len(defects), candidate, defects, next_path))
        current_best = min((row[1] for row in descendants), default=best)
        dry = dry + 1 if current_best >= best else 0
        best = min(best, current_best)
        if not descendants or dry >= 4:
            anchor = min(frontier, key=lambda item: len(item[1]))
            if stalled is None:
                newly_seen = {row[2] for row in descendants}
                stalled = (anchor[0], tuple(sorted(pivots)), frozenset(seen - newly_seen))
            if release and pivots:
                counts = Counter(u for edge in anchor[1] for u in edge)
                u = max(pivots, key=lambda x: (counts[x], x))
                pivots = pivots - {u}
                released.append(u)
                frontier = [anchor]
                # Earlier duplicate filtering used a stricter set of fixed assignments.
                seen = {anchor[0]}
                dry, best = 0, len(anchor[1])
                continue
        frontier = [item[2:] for item in sorted(descendants, key=lambda row: row[:2])[:width]]
    if stalled is None and frontier:
        anchor = min(frontier, key=lambda item: len(item[1]))
        stalled = (anchor[0], tuple(sorted(pivots)), frozenset(seen))
    last = min(frontier, key=lambda item: len(item[1]))[0] if frontier else (stalled[0] if stalled else initial)
    return MappingRun(None, steps, expanded, tuple(released), (), stalled, proposal_seconds, last)
