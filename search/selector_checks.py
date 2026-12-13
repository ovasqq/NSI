"""Proof-only CPU reference and GPU checks from a partial mapping."""

from itertools import islice
from math import prod
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from search.batched_arcs import sparse_adjacency
from search.joint_checks import run_check
from search.pruning import ResidualPruner, check_fragment


def check_local_arcs(space, probe):
    """Four revisions prompted by domains reduced since the parent frame."""
    domains = probe.domains
    shrunk = {u for u in domains if len(domains[u]) < len(probe.parent_domains[u])}
    if not shrunk:
        return 'skip', None
    order = sorted(domains, key=lambda u: (len(domains[u]), u))
    arcs = ((u, v) for u in order for v in sorted(space.q.adj_set[u] & shrunk))
    updated = domains.copy()
    ran = False
    for u, v in islice(arcs, 4):
        ran = True
        support = updated[v]
        updated[u] = frozenset(image for image in updated[u] if not space.g.adj_set[image].isdisjoint(support))
        if not updated[u]:
            return 'unsat', 'arc'
    return ('open' if ran else 'skip'), None


class CPUChecks:
    def __init__(self, space, fragment_budget, fragment_check='enumerate'):
        self.space = space
        self.pruner = ResidualPruner(space, 'forward')
        self.fragment_budget = fragment_budget
        self.fragment_check = fragment_check

    def __call__(self, probe, action):
        # A delayed proof applies to the saved ancestor. Leave open frames unchanged.
        if action == 'FULL' or self.fragment_check == 'propagate':
            domains = probe.domains if action == 'FULL' else {u: probe.domains[u] for u in action}
            frame = SimpleNamespace(domains=domains, matching=None)
            reason = run_check(self.pruner, frame, 'both', propagate=False)
            return ('unsat', reason) if reason is not None else ('open', None)
        verdict = check_fragment(self.space, probe.domains, action, self.fragment_budget)
        if verdict is False:
            return 'unsat', 'fragment'
        return ('unknown', None) if verdict is None else ('open', None)


class DeviceGraph:
    def __init__(self, graph, device):
        self.n = graph.n
        self.device = torch.device(device)
        adjacency = sparse_adjacency(graph)
        self.offsets = adjacency.crow_indices().tolist()
        self.adjacency = adjacency.to(self.device)
        keys = np.concatenate([row + u * self.n for u, row in enumerate(graph.adj)])
        self.edge_keys = torch.as_tensor(np.append(keys, self.n**2), device=self.device)

    def has_edge(self, source, target):
        keys = source * self.n + target
        return self.edge_keys[torch.searchsorted(self.edge_keys, keys)] == keys

    def neighbors(self, vertex):
        return self.adjacency.col_indices()[self.offsets[vertex]:self.offsets[vertex+1]]


class DeviceChecks:
    def __init__(self, space, graph, query, fragment_budget, arc_rounds=16, fragment_check='enumerate'):
        self.space, self.graph, self.query = space, graph, query
        self.candidates = [torch.tensor(c, device=graph.device) for c in space.cand]
        self.fragment_budget, self.arc_rounds = fragment_budget, arc_rounds
        self.fragment_check = fragment_check

    def domains(self, probe, vertices):
        g = self.graph
        mapping = probe.mapping
        used = torch.tensor([v for v in mapping if v >= 0], dtype=torch.long, device=g.device)
        result = []
        for u in vertices:
            candidates = self.candidates[u]
            if not len(candidates):
                result.append(candidates)
                continue
            anchors = [mapping[w] for w in sorted(self.space.q.adj_set[u]) if mapping[w] >= 0]
            shortest = min(anchors, key=lambda v: self.space.g.degree[v], default=None)
            if shortest is not None and self.space.g.degree[shortest] < len(candidates):
                seed = g.neighbors(shortest)
                positions = torch.searchsorted(candidates, seed).clamp_max(len(candidates)-1)
                allowed = (candidates[positions] == seed) & ~torch.isin(seed, used)
                anchors.remove(shortest)
            else:
                seed = candidates
                allowed = ~torch.isin(seed, used)
            for image in anchors:
                allowed &= g.has_edge(seed, image)
            result.append(seed[allowed])
        return result

    def full(self, domains, vertices):
        g = self.graph
        membership = torch.zeros((len(vertices), g.n), dtype=torch.bool, device=g.device)
        for i, column in enumerate(domains):
            membership[i, column] = True
        ids = list(vertices)
        edges = self.query.adjacency[ids][:, ids]
        stable = False
        for _ in range(self.arc_rounds):
            supported = torch.sparse.mm(g.adjacency, membership.T.contiguous().float()).T > 0
            reduced = membership & ((edges @ (~supported).float()) == 0)
            if not bool(reduced.any(-1).all()):
                return 'unsat', 'arc'
            if torch.equal(reduced, membership):
                stable = True
                break
            membership = reduced
        columns = membership.any(0).nonzero().flatten()
        if columns.numel() < len(vertices) or not has_cover(membership[:, columns]):
            return 'unsat', 'matching'
        return ('open', None) if stable else ('unknown', None)

    def __call__(self, probe, action):
        vertices = tuple(probe.domains) if action == 'FULL' else action
        domains = self.domains(probe, vertices)
        if any(len(d) == 0 for d in domains):
            return 'unsat', 'empty_domain'
        if action == 'FULL' or self.fragment_check == 'propagate':
            return self.full(domains, vertices)
        if prod(map(len, domains)) > self.fragment_budget:
            return 'unknown', None
        choices = torch.cartesian_prod(*domains)
        ordered = choices.sort(-1).values
        valid = (ordered[:, 1:] != ordered[:, :-1]).all(-1)
        for i, u in enumerate(vertices):
            for j, w in enumerate(vertices[:i]):
                if w in self.space.q.adj_set[u]:
                    valid &= self.graph.has_edge(choices[:, i], choices[:, j])
        return ('open', None) if bool(valid.any()) else ('unsat', 'fragment')


def has_cover(allowed):
    """Exact augmenting paths. Only control decisions cross the device boundary."""
    rows, columns = allowed.shape
    device = allowed.device
    owner = torch.full((columns,), -1, dtype=torch.long, device=device)
    assigned = [-1] * rows
    for root in range(rows):
        free = allowed[root] & (owner < 0)
        if bool(free.any()):
            column = int(free.to(torch.uint8).argmax())
            owner[column] = root
            assigned[root] = column
            continue
        active = torch.zeros(rows, dtype=torch.bool, device=device)
        active[root] = True
        seen_rows = active.clone()
        seen_columns = torch.zeros(columns, dtype=torch.bool, device=device)
        parent = torch.full_like(owner, -1)
        while bool(active.any()):
            reach, predecessor = (allowed & active[:, None]).to(torch.uint8).max(dim=0)
            new = reach.bool() & ~seen_columns
            parent = torch.where(new, predecessor, parent)
            free = new & (owner < 0)
            if bool(free.any()):
                column = int(free.to(torch.uint8).argmax())
                while column >= 0:
                    row = int(parent[column])
                    owner[column] = row
                    assigned[row], column = column, assigned[row]
                break
            active = torch.zeros_like(active)
            active[owner[new]] = True
            active &= ~seen_rows
            seen_rows |= active
            seen_columns |= new
        else:
            return False
    return True
