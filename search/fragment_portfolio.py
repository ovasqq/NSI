"""Propose small residual proof scopes and verify them with exact checks."""

from dataclasses import dataclass
from itertools import combinations, islice
from math import log1p

from search.pruning import ResidualPruner, check_fragment, hall_conflict
from search.residual_proofs import forest_conflict


FAMILIES = ('hall', 'forest', 'arcs', 'fragment', 'split', 'full')
FAMILY_WEIGHT = dict(zip(FAMILIES, (2., 1., 2., 4., 3., 1.)))
FEATURE_COUNT = len(FAMILIES) + 13
GATE_FEATURE_COUNT = 11
POINTER_FEATURE_COUNT = 8


@dataclass(frozen=True, slots=True)
class Action:
    family: str
    vertices: tuple[int, ...]
    work: int
    pivot: int | None = None


def remaining_domains(probe, suffix):
    if not suffix or probe.frontier_vertex is None:
        return probe.domains
    vertex = probe.frontier_vertex
    if len(probe.frontier) == len(probe.domains[vertex]):
        return probe.domains
    return probe.domains | {vertex: frozenset(probe.frontier)}


def gate_features(space, probe, domains):
    widths = [len(row) for row in domains.values()]
    narrow_groups = {}
    for u, width in zip(domains, widths):
        if width <= 4:
            label = space.q.labels[u]
            narrow_groups[label] = narrow_groups.get(label, 0) + 1
    frontier_fraction = len(probe.frontier) / len(probe.domains[probe.frontier_vertex])
    n = len(widths)
    return [log1p(space.q.n), n / space.q.n, log1p(min(widths)), log1p(sum(widths) / n),
            sum(w == 1 for w in widths) / n, sum(w <= 4 for w in widths) / n,
            log1p(max(narrow_groups.values(), default=0)), frontier_fraction,
            log1p(probe.branch_returns), log1p(probe.branch_steps), log1p(probe.step)]


def direct_hall(space, domains):
    by_label = {}
    for u, row in domains.items():
        if len(row) < 8:
            by_label.setdefault(space.q.labels[u], []).append(u)
    for group in by_label.values():
        group = sorted(group, key=lambda u: (len(domains[u]), u))[:8]
        while len(group) >= 2 and len(domains[group[-1]]) >= len(group):
            group.pop()
        if len(group) >= 2:
            witness = hall_conflict({u: domains[u] for u in group})
            if witness is not None:
                return witness[0]
    return None


def pointer_features(space, domains, probe, fixed):
    """Build one row per live variable without proposing any fragments."""
    query = space.q
    n = len(domains)
    labels = {}
    for u in domains:
        label = query.labels[u]
        labels[label] = labels.get(label, 0) + 1
    vertices, nodes, ids = [], [], []
    for u, row in domains.items():
        width = len(row)
        vertices.append(u)
        nodes.append((log1p(width), len(query.adj_set[u] & domains.keys()) / n,
                      len(query.adj_set[u]) / query.n, width / len(probe.parent_domains[u]),
                      labels[query.labels[u]] / n, float(u == probe.frontier_vertex),
                      float(width == 1), float(width <= 4)))
        if fixed:
            picked = list(islice(row, 4))
            ids.append(picked + [-1] * (4 - len(picked)))
        else:
            ids.append([-1] * 4)
    return vertices, nodes, ids


def menu(space, domains, probe):
    """Generate a bounded set of motifs, bottlenecks and verifier choices."""
    widths = {u: len(row) for u, row in domains.items()}
    narrow = sorted(domains, key=lambda u: (widths[u], u))
    q = space.q
    neighbors = {u: q.adj_set[u] & domains.keys() for u in narrow}
    by_label = {}
    for u in narrow:
        if widths[u] <= 8:
            by_label.setdefault(q.labels[u], []).append(u)

    actions = {}

    def add(family, vertices, pivot=None):
        scope = tuple(sorted(vertices))
        size = len(scope)
        if size < 2:
            return
        edges = sum(len(neighbors[u] & set(scope)) for u in scope)
        values = sum(widths[u] for u in scope)
        work = values * max(1, edges)
        if family == 'hall':
            work = values * size
        elif family == 'fragment':
            work = 1
            for u in scope:
                work = min(2048, work * widths[u])
        elif family == 'split':
            work *= widths[pivot]
        if family == 'full' or (max(widths[u] for u in scope) <= 48 and work <= 8192):
            actions[family, scope, pivot] = Action(family, scope, work, pivot)

    def connected(scope, count):
        scope = set(scope)
        while len(scope) < count:
            border = set().union(*(neighbors[u] for u in scope)) - scope
            if not border:
                break
            chosen = min(border, key=lambda u: (widths[u], -len(neighbors[u] & scope), u))
            if widths[chosen] > 48:
                break
            scope.add(chosen)
        return scope

    for members in list(by_label.values())[:4]:
        group = members[:8]
        if len(group) >= 2 and widths[group[0]] < len(group):
            add('hall', group)
    seed = narrow[0]
    changed = min(narrow[:8], key=lambda u: widths[u] / len(probe.parent_domains[u]))
    pivots = tuple(dict.fromkeys((seed, changed, *narrow[:2])))
    for pivot in pivots:
        tight = connected((pivot,), 6)
        add('arcs', tight)
        add('fragment', connected((pivot,), 4))
        if widths[pivot] <= 4:
            add('split', tight, pivot)
    add('forest', connected((seed,), 8))

    triangles = set()
    for u in narrow[:4]:
        near = sorted(neighbors[u], key=lambda v: (widths[v], v))[:6]
        for v, w in combinations(near, 2):
            if w in neighbors[v]:
                triangles.add(tuple(sorted((u, v, w))))
    for tri in sorted(triangles, key=lambda s: (sum(widths[v] for v in s), s))[:2]:
        add('fragment', tri)
        add('fragment', connected(tri, 5))

    if sum(widths.values()) <= 768 and max(widths.values()) <= 192:
        add('full', narrow)
    return list(actions.values())


def priority(action):
    return log1p(action.work) / FAMILY_WEIGHT[action.family], action.work, action.family, action.vertices


def verify_action(space, pruner, domains, action, budget):
    """Return a verified conflict scope, an open check, or an exhausted budget."""
    scoped = {u: domains[u] for u in action.vertices}
    kind = action.family
    if kind == 'fragment':
        verdict = check_fragment(space, scoped, action.vertices, budget)
        if verdict is None:
            return 'unknown', None
        conflict = not verdict
    elif kind == 'hall':
        witness = hall_conflict(scoped)
        return ('proof', witness[0]) if witness is not None else ('open', None)
    elif kind == 'forest':
        conflict = forest_conflict(space, scoped)
    elif kind == 'split':
        pivot = action.pivot
        for image in scoped[pivot]:
            child = pruner.extend_domains(scoped, pivot, image)
            if child is not None and pruner.check_arcs(child) and hall_conflict(child) is None:
                return 'open', None
        conflict = True
    else:
        conflict = not pruner.check_arcs(scoped)
        if kind == 'full' and not conflict:
            witness = hall_conflict(scoped)
            conflict = witness is not None
            # AC-3 changed domains using constraints across the action's full scope.
    return ('proof', action.vertices) if conflict else ('open', None)


def action_features(space, domains, probe, action):
    scope = action.vertices
    widths = [len(domains[u]) for u in scope]
    pairs = list(combinations(scope, 2))
    edge_count = sum(v in space.q.adj_set[u] for u, v in pairs)
    overlap = sum(len(domains[u] & domains[v]) / min(len(domains[u]), len(domains[v])) for u, v in pairs)
    contraction = sum(len(domains[u]) / len(probe.parent_domains[u]) for u in scope) / len(scope)
    return [*(float(action.family == family) for family in FAMILIES), len(scope), len(domains) / space.q.n,
            log1p(min(widths)), log1p(max(widths)), log1p(sum(widths)), log1p(action.work),
            sum(w == 1 for w in widths) / len(widths), edge_count / len(pairs), overlap / len(pairs),
            contraction, log1p(probe.branch_returns), log1p(probe.branch_steps),
            float(probe.frontier_vertex in scope)]


def target_ids(domains, scope, limit=24):
    """Pool a fixed-width view of graph vertices present in a fragment."""
    values = set()
    for u in scope:
        ordered = sorted(domains[u])
        stride = max(1, (len(ordered) + 3) // 4)
        values.update(ordered[::stride][:4])
    values = sorted(values)
    if len(values) > limit:
        values = [values[i * len(values) // limit] for i in range(limit)]
    return values + [-1] * (limit - len(values))
