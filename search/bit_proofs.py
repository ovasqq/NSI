"""Bounded exact checks that consume the bitset DFS domains directly."""

from collections import deque
from itertools import combinations

from search.bit_domains import bit_positions


CHECKS = ('hall', 'chain', 'triangle', 'star')


class BitProofCache:
    """Reuse a verified conflict only on a subset of its recorded domains."""

    def __init__(self, limit=8):
        self.entries = deque(maxlen=limit)

    def add(self, state, scope):
        bounds = tuple((u, state.domains[u]) for u in scope)
        if sum(row.bit_count() for _, row in bounds) <= 96:
            active = sum(1 << u for u in scope)
            self.entries.append((active, bounds, scope))

    def conflict(self, state):
        for active, bounds, scope in reversed(self.entries):
            if active & state.active == active and all(not state.domains[u] & ~row for u, row in bounds):
                return scope
        return None


class BitChecks:
    def __init__(self, space, index):
        self.labels = space.q.labels.tolist()
        self.query_rows = tuple(sum(1 << v for v in row) for row in space.q.adj_set)
        self.index = index

    def __call__(self, kind, state):
        check = {'hall': self.hall, 'chain': self.chain, 'triangle': self.triangle, 'star': self.star}[kind]
        return check(state)

    def hall(self, state):
        groups = {}
        for u in bit_positions(state.active):
            width = state.domains[u].bit_count()
            if width < 8:
                groups.setdefault(self.labels[u], []).append((width, u))
        for group in groups.values():
            members = sorted(group)[:8]
            while len(members) >= 2 and members[-1][0] >= len(members):
                members.pop()
            if len(members) < 2:
                continue
            union = 0
            for _, u in members:
                union |= state.domains[u]
            if union.bit_count() < len(members):
                return tuple(u for _, u in members)
            owner = {}
            seen = set()

            def augment(u):
                for v in bit_positions(state.domains[u]):
                    if v in seen:
                        continue
                    seen.add(v)
                    if v not in owner or augment(owner[v]):
                        owner[v] = u
                        return True
                return False

            for _, u in members:
                seen.clear()
                if not augment(u):
                    return tuple(u for _, u in members)
        return None

    def chain(self, state):
        remaining = list(bit_positions(state.active))
        domains = list(state.domains)
        pending = [u for u in remaining if domains[u].bit_count() == 1]
        labels, index = self.labels, self.index
        for offset, u in enumerate(pending):
            if offset == 6:
                break
            label = labels[u]
            image_bit = domains[u]
            image = index.images[label][image_bit.bit_length() - 1]
            for v in remaining:
                if v == u:
                    continue
                row = domains[v]
                if self.query_rows[u] & (1 << v):
                    revised = row & index.neighbors(image, labels[v])
                elif label == labels[v]:
                    revised = row & ~image_bit
                else:
                    continue
                if not revised:
                    return tuple(remaining)
                if revised != row:
                    domains[v] = revised
                    if revised.bit_count() == 1:
                        pending.append(v)
        return None

    def triangle(self, state):
        domains = state.domains
        selected = None
        best = 129
        u = state.vertex
        if domains[u].bit_count() > 16:
            return None
        neighbors = [v for v in bit_positions(self.query_rows[u] & state.active) if domains[v].bit_count() <= 16]
        for v, w in combinations(neighbors[:10], 2):
            if self.query_rows[v] & (1 << w):
                scope = sorted((u, v, w), key=lambda x: domains[x].bit_count())
                a, b, _ = scope
                cost = domains[a].bit_count() * domains[b].bit_count()
                if cost < best:
                    selected, best = scope, cost
        if selected is None:
            return None
        a, b, c = selected
        labels, index = self.labels, self.index
        for pos in bit_positions(domains[a]):
            image = index.images[labels[a]][pos]
            left = domains[b] & index.neighbors(image, labels[b])
            right = domains[c] & index.neighbors(image, labels[c])
            for other in bit_positions(left):
                if right & index.neighbors(index.images[labels[b]][other], labels[c]):
                    return None
        return tuple(selected)

    def star(self, state):
        pivot = state.vertex
        domain = state.domains[pivot]
        if domain.bit_count() > 4:
            return None
        neighbors = sorted(bit_positions(self.query_rows[pivot] & state.active),
                           key=lambda u: (state.domains[u].bit_count(), u))[:6]
        if not neighbors:
            return None
        labels, index = self.labels, self.index
        for position in bit_positions(domain):
            image = index.images[labels[pivot]][position]
            union, count = {}, {}
            for u in neighbors:
                label = labels[u]
                support = state.domains[u] & index.neighbors(image, label)
                union[label] = union.get(label, 0) | support
                count[label] = count.get(label, 0) + 1
                if not support or union[label].bit_count() < count[label]:
                    break
            else:
                return None
        return (pivot, *neighbors)
