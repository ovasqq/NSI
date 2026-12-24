"""Bounded exact repair of a subset of a trial subgraph embedding."""

from collections import Counter
from dataclasses import dataclass
from time import perf_counter

from search.pruning import ResidualPruner


@dataclass(frozen=True, slots=True)
class Repair:
    mapping: tuple[int, ...] | None
    steps: int


class RepairProblem:
    def __init__(self, space):
        self.space = space
        self.edges = tuple(space.q.edges())
        self.neighbors = space.q.adj_set
        self.target = space.g.adj_set
        self.degree = space.g.degree.tolist()
        self.domains = space.cand_set
        self.pruner = ResidualPruner(space, "forward")

    def violations(self, mapping):
        return tuple((u, v) for u, v in self.edges if mapping[v] not in self.target[mapping[u]])

    def valid(self, mapping):
        return (len(mapping) == len(self.domains) and len(set(mapping)) == len(mapping)
                and all(v in self.domains[u] for u, v in enumerate(mapping)) and not self.violations(mapping))

    def initial(self, deadline, budget):
        """Construct a reproducible NLF-compatible injective starting assignment."""
        n = len(self.domains)
        if not all(self.domains):
            return Repair(None, 0)
        mapping = [-1] * n
        used = set()
        for u in sorted(range(n), key=lambda u: (len(self.domains[u]), -len(self.neighbors[u]), u)):
            if perf_counter() >= deadline or len(used) >= budget:
                return Repair(None, len(used))
            available = self.domains[u] - used
            if not available:
                return Repair(None, len(used))
            votes = Counter()
            for v in self.neighbors[u]:
                if mapping[v] >= 0:
                    votes.update(self.target[mapping[v]] & available)
            image = max(votes or available, key=lambda v: (votes[v], self.degree[v], -v))
            mapping[u] = image
            used.add(image)
        return Repair(tuple(mapping), len(used))

    def proposals(self, broken, single=False):
        hits = Counter(u for edge in broken for u in edge)
        hot = sorted(hits, key=lambda u: (-hits[u], len(self.domains[u]), u))
        if single:
            return [(u,) for u in hot[:12]]
        scopes = {}

        def add(vertices):
            scope = tuple(sorted(vertices))
            if len(scope) >= 2:
                scopes.setdefault(scope, None)

        # The first proposal is a bounded greedy cover of the broken edges.
        cover, left = set(), set(broken)
        while left and len(cover) < 5:
            counts = Counter(u for edge in left for u in edge)
            u = min(counts, key=lambda u: (-counts[u], len(self.domains[u]), u))
            cover.add(u)
            left = {edge for edge in left if u not in edge}
        add(cover)
        for edge in sorted(broken, key=lambda e: (-sum(hits[u] for u in e), e))[:4]:
            add(edge)
            scope = set(edge)
            border = set().union(*(self.neighbors[u] for u in scope)) - scope
            for v in sorted(border, key=lambda v: (-hits[v], len(self.domains[v]), v))[:3]:
                scope.add(v)
                if len(scope) in (3, 5):
                    add(scope)
        if len(cover) == 1:
            u, = cover
            border = sorted(self.neighbors[u], key=lambda v: (-hits[v], len(self.domains[v]), v))
            for v in border[:3]:
                add((u, v))
        return list(scopes)[:14]

    def local_domains(self, mapping, scope):
        selected = frozenset(scope)
        used = {v for u, v in enumerate(mapping) if u not in selected}
        return {u: self.domains[u].intersection(*(self.target[mapping[v]] for v in self.neighbors[u]
                                                  if v not in selected)) - used for u in scope}

    def repair(self, mapping, scope, deadline, budget, image_order=None):
        """Keep the outside fixed and satisfy every edge incident to the scope."""
        domains = self.local_domains(mapping, scope)
        if not all(domains.values()):
            return Repair(None, 0)

        steps = 0
        result = list(mapping)

        def visit(active):
            nonlocal steps
            if not active:
                return True
            if perf_counter() >= deadline or steps >= budget:
                return False
            u = min(active, key=lambda v: (len(active[v]), -len(self.neighbors[v] & active.keys()), v))
            candidates = sorted(active[u], key=lambda v: (v != mapping[u], -self.degree[v], v))
            if image_order is not None and len(candidates) > 1:
                candidates = image_order(u, candidates)
            for v in candidates:
                if perf_counter() >= deadline or steps >= budget:
                    return False
                steps += 1
                child = self.pruner.extend_domains(active, u, v)
                if child is not None:
                    result[u] = v
                    if visit(child):
                        return True
            return False

        return Repair(tuple(result) if visit(domains) else None, steps)
