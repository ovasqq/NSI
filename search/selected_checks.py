"""Select bounded residual checks for ordered first-match DFS."""

from collections import Counter, OrderedDict, deque
from dataclasses import dataclass
from itertools import combinations
from math import sqrt
from time import perf_counter

from search.pruning import Domains, matching_with_reuse


def bipartition(graph) -> tuple[tuple[int, ...], int] | None:
    """Return a two-coloring and component count, or detect an odd cycle."""
    colors = [-1] * graph.n
    components = 0
    for root in range(graph.n):
        if colors[root] != -1:
            continue
        components += 1
        colors[root] = 0
        queue = deque([root])
        while queue:
            u = queue.popleft()
            opposite = 1 ^ colors[u]
            for v in graph.adj_set[u]:
                if colors[v] == -1:
                    colors[v] = opposite
                    queue.append(v)
                elif colors[v] != opposite:
                    return None
    return tuple(colors), components


@dataclass(frozen=True, slots=True)
class ParityCheck:
    query_colors: tuple[int, ...]
    target_colors: tuple[int, ...]
    orientations: int

    def allows(self, vertex: int, image: int) -> bool:
        return bool(self.orientations and
                    self.orientations & (1 << (self.query_colors[vertex] ^ self.target_colors[image])))


class ParityIndex:
    """Find necessary orientations of a connected query in a bipartite target."""

    def __init__(self, graph):
        target = bipartition(graph)
        self.colors = target[0] if target is not None else None
        self.side = None
        if self.colors is not None:
            self.side = tuple(frozenset(v for v, c in enumerate(self.colors) if c == side)
                              for side in (0, 1))

    def check(self, space) -> ParityCheck | None:
        if self.colors is None:
            return None
        query = bipartition(space.q)
        if query is None:
            return ParityCheck((), self.colors, 0)
        query_colors, components = query
        if components != 1:
            return None
        # For a connected query each edge fixes the relative orientation of its ends.
        mask = 3
        for u, values in enumerate(space.cand_set):
            color = query_colors[u]
            if mask & 1 and values.isdisjoint(self.side[color]):
                mask &= ~1
            if mask & 2 and values.isdisjoint(self.side[1 ^ color]):
                mask &= ~2
            if not mask:
                break
        return ParityCheck(query_colors, self.colors, mask)


@dataclass(frozen=True, slots=True)
class Check:
    family: str
    vertices: tuple[int, ...]
    work: int


@dataclass(frozen=True, slots=True)
class Refutation:
    vertices: tuple[int, ...]
    domains: tuple[frozenset[int], ...]

    def applies(self, domains: Domains) -> bool:
        return all(u in domains and (domains[u] is bound or domains[u].issubset(bound))
                   for u, bound in zip(self.vertices, self.domains, strict=True))


def estimate_work(family: str, vertices: tuple[int, ...], widths: dict[int, int]) -> int:
    if family == "hall":
        return len(vertices) * sum(widths[u] for u in vertices)
    if family == "edge":
        u, v = vertices
        return widths[u] * (1 + widths[v])
    u, v, *spokes = vertices
    return widths[u] * (1 + widths[v] * (1 + (len(spokes) + 2) * sum(widths[w] for w in spokes)))


def support(space, domains: Domains, check: Check) -> tuple[int, ...] | None:
    """Return one support for the relaxation, or prove it impossible by exhaustion.

    The first two vertices in a pair check are its endpoints. Each remaining
    vertex is adjacent to both in Q. Edges among the remaining vertices are
    relaxed, so failure still rules out the full embedding.
    """
    vertices = check.vertices
    if check.family == "hall":
        matching, _ = matching_with_reuse({u: domains[u] for u in vertices}, None)
        return None if matching is None else tuple(matching[u] for u in vertices)

    u, v, *spokes = vertices
    adjacency = space.g.adj_set
    edge = v in space.q.adj_set[u]
    for a in domains[u]:
        right = domains[v] & adjacency[a] if edge else domains[v]
        for b in right:
            if a == b:
                continue
            if not spokes:
                return a, b
            local = {}
            for w in spokes:
                images = domains[w] & adjacency[a] & adjacency[b]
                if not images:
                    break
                # G is loopless, so the intersection already excludes a and b.
                local[w] = images
            else:
                matching, _ = matching_with_reuse(local, None)
                if matching is not None:
                    return (a, b, *(matching[w] for w in spokes))
    return None


def proposals(space, domains: Domains, changed: list[int], work_limit: int,
              *, pair_checks: bool = True, pair_only: bool = False) -> list[Check]:
    """Propose checks touching one of two recently tightened narrow domains."""
    widths = {u: len(d) for u, d in domains.items()}
    ordered = sorted(widths, key=lambda u: (widths[u], u))
    q = space.q
    present = domains.keys()
    found = {}

    def add(family, vertices, work):
        if work <= work_limit:
            found[family, vertices] = Check(family, vertices, work)

    def edge(a, b):
        vertices = tuple(sorted((a, b)))
        add("edge", vertices, estimate_work("edge", vertices, widths))

    def pair(a, b, pivot):
        u, v = sorted((a, b))
        common = q.adj_set[u] & q.adj_set[v] & present
        n = min(4, len(common))
        if n < 2 and (n == 0 or v not in q.adj_set[u]):
            return
        spokes = sorted(common, key=lambda w: (w != pivot, widths[w], w))[:n]
        # A smaller subcheck can fit when all four spokes would be too wide.
        for count in range(n, 1 if v not in q.adj_set[u] else 0, -1):
            chosen = (u, v, *sorted(spokes[:count]))
            work = estimate_work("pair", chosen, widths)
            if work <= work_limit:
                add("pair", chosen, work)
                break

    for pivot in changed[:2]:
        neighbors = sorted(q.adj_set[pivot] & present, key=lambda u: (widths[u], u))
        if not pair_only:
            for n in neighbors[:3]:
                edge(pivot, n)
            # If a Hall set of size k exists, every constituent domain has size < k.
            # Restrict attention to a small same-label group around the changed vertex.
            label = q.labels[pivot]
            group = [u for u in ordered if widths[u] < 8 and q.labels[u] == label][:8]
            for n in range(len(group), 1, -1):
                if pivot in group[:n] and widths[group[n - 1]] < n:
                    vertices = tuple(sorted(group[:n]))
                    add("hall", vertices, estimate_work("hall", vertices, widths))
                    break
        if pair_checks:
            for other in ordered[:6]:
                if other != pivot:
                    pair(pivot, other, pivot)
            for a, b in combinations(neighbors[:4], 2):
                pair(a, b, pivot)
    return list(found.values())


def priority(check: Check) -> tuple:
    """Prefer tighter and stronger relaxations under a simple work estimate."""
    weight = {"edge": 1, "hall": 3, "pair": 2 + len(check.vertices)}[check.family]
    return sqrt(check.work) / weight, check.work, check.family, check.vertices


def forced_refutation(space, domains: Domains, pivot: int, work_limit: int,
                       *, follow: bool = False) -> Refutation | None:
    """Look ahead from a singleton, optionally following one forced implication."""
    image, = domains[pivot]
    forced = [(pivot, image)]
    q_adj = space.q.adj_set
    g_adj = space.g.adj_set
    for u, i in forced:
        implied = None
        derive = follow and len(forced) == 1
        for v, values in domains.items():
            if v == pivot or v == u:
                continue
            work_limit -= 1
            if work_limit < 0:
                return None
            if v in q_adj[u]:
                neighbors = g_adj[i]
                cost = min(len(values), len(neighbors))
                if cost > work_limit:
                    continue
                work_limit -= cost
                if derive and implied is None and 1 < len(values) <= 8:
                    supported = values & neighbors
                    dead = not supported
                    if len(supported) == 1:
                        implied = v, next(iter(supported))
                else:
                    dead = values.isdisjoint(neighbors)
            else:
                dead = len(values) == 1 and i in values
                if derive and implied is None and len(values) == 2 and i in values:
                    implied = v, next(j for j in values if j != i)
            if dead:
                scope = (pivot, v) if u == pivot else (pivot, u, v)
                return Refutation(scope, tuple(domains[w] for w in scope))
        if implied is not None:
            forced.append(implied)
    return None


def lift_forced_refutation(space, parent: Domains, proof: Refutation,
                           work_limit: int) -> Refutation | None:
    """Refute a wider domain by covering every possible image of its pivot."""
    pivot = proof.vertices[0]
    images = parent[pivot]
    if not 2 <= len(images) <= 3:
        return None
    scoped = parent.copy()
    examined = set()
    per_image = work_limit // len(images)
    for image in images:
        scoped[pivot] = frozenset((image,))
        reason = proof if proof.applies(scoped) else forced_refutation(
            space, scoped, pivot, per_image, follow=True
        )
        if reason is None:
            return None
        examined.update(reason.vertices)
    scope = (pivot, *sorted(examined - {pivot}))
    return Refutation(scope, tuple(parent[u] for u in scope))


class SupportCache:
    """Per-query LRU of one positive witness and one negative domain box per check."""

    def __init__(self, limit=64, replay_limit=0):
        self.limit = limit
        self.replay_limit = replay_limit
        self.entries = OrderedDict()
        self.recent_conflicts = OrderedDict()

    def lookup(self, check: Check, domains: Domains) -> bool | Refutation | None:
        key = check.family, check.vertices
        entry = self.entries.get(key)
        if entry is None:
            return None
        self.entries.move_to_end(key)
        witness, refutation = entry
        if witness is not None and all(
            image in domains[u] for u, image in zip(check.vertices, witness, strict=True)
        ):
            return True
        if refutation is not None and refutation.applies(domains):
            return refutation
        return None

    def save(self, check: Check, result: tuple[int, ...] | Refutation):
        key = check.family, check.vertices
        witness, refutation = self.entries.get(key, (None, None))
        if isinstance(result, Refutation):
            if sum(map(len, result.domains)) > 256:
                return
            refutation = result
            if self.replay_limit:
                self.recent_conflicts[key] = refutation
                self.recent_conflicts.move_to_end(key)
                if len(self.recent_conflicts) > self.replay_limit:
                    self.recent_conflicts.popitem(last=False)
        else:
            witness = result
        self.entries[key] = witness, refutation
        self.entries.move_to_end(key)
        if len(self.entries) > self.limit:
            self.entries.popitem(last=False)

    def recent(self, domains: Domains, parent: Domains, work_limit: int):
        """Try a few previous refutations, or nominate one nearby scope to recheck."""
        retry = None
        for (family, vertices), refutation in reversed(self.recent_conflicts.items()):
            if any(u not in domains for u in vertices):
                continue
            if refutation.applies(domains):
                return refutation, None
            if retry is None and any(len(domains[u]) < len(parent[u]) for u in vertices):
                work = estimate_work(family, vertices, {u: len(domains[u]) for u in vertices})
                if work <= work_limit:
                    retry = Check(family, vertices, work)
        return None, retry


class ProofSelector:
    """Gate proposals by DFS progress, domain changes, and optional time credit."""

    def __init__(self, space, *, grace=None, spacing=1, fraction=None, work_limit=4096,
                 pair_checks=True, watch=False, replay=False, backjump=False,
                 forced_steps=0, screen=False, sibling_delay=0):
        if spacing < 1 or work_limit < 1 or grace is not None and grace < 0:
            raise ValueError("invalid proof selector work budget")
        if fraction is not None and not 0 < fraction < 1:
            raise ValueError("proof selector fraction must be in (0, 1)")
        if forced_steps not in (0, 1, 2):
            raise ValueError("forced lookahead supports zero, one, or two assignments")
        if sibling_delay < 0:
            raise ValueError("sibling delay must be nonnegative")
        self.space = space
        self.next_step = (space.q.n if grace is None else grace) + 1
        self.spacing = spacing
        self.fraction = fraction
        self.work_limit = work_limit
        self.pair_checks = pair_checks
        self.cache = SupportCache(replay_limit=4 if replay else 0) if watch or replay else None
        self.replay = replay
        self.backjump = backjump
        self.forced_steps = forced_steps
        self.screen = screen
        self.sibling_delay = sibling_delay
        self.stats = Counter()

    def check_suffix(self, parent: Domains, vertex: int, candidates: tuple[int, ...],
                     cursor: int, step: int, started: float) -> Refutation | None:
        """Check the disjunction of the frame's remaining alternatives."""
        tick = perf_counter()
        domains = parent.copy()
        domains[vertex] = frozenset(candidates[cursor:])
        self.stats["proof_selector_seconds"] += perf_counter() - tick
        self.stats["proof_suffix_calls"] += 1
        proof = self.check(domains, parent, step, started)
        if proof is not None:
            self.stats["proof_suffix_cuts"] += 1
            self.stats["proof_suffix_images"] += len(candidates) - cursor
        return proof

    def check(self, domains: Domains, parent: Domains, step: int, started: float) -> Refutation | None:
        if step < self.next_step or len(domains) < 2:
            return None
        self.next_step = step + self.spacing
        tick = perf_counter()
        stats = self.stats
        spent = stats["proof_selector_seconds"]
        if self.fraction is not None and spent > self.fraction * (tick - started):
            stats["proof_budget_skips"] += 1
            stats["proof_selector_seconds"] += perf_counter() - tick
            return None
        stats["proof_gate_calls"] += 1
        proof = self._select(domains, parent)
        stats["proof_selector_seconds"] += perf_counter() - tick
        return proof

    def _select(self, domains: Domains, parent: Domains) -> Refutation | None:
        stats = self.stats
        if self.replay and self.cache.recent_conflicts:
            proof, retry = self.cache.recent(domains, parent, self.work_limit)
            if proof is not None:
                stats["proof_conflict_hits"] += 1
                stats["proof_replay_hits"] += 1
                stats["proof_cuts"] += 1
                return proof
            # Leave one in four rounds for fresh proposals even while a scope is active.
            if (retry is not None and stats["proof_gate_calls"] % 4
                    and (not self.screen or self._strong_delta(retry.vertices, domains, parent))):
                stats["proof_rechecks"] += 1
                return self._verify(retry, domains, parent)
        if self.forced_steps:
            pivot = next((u for u, values in domains.items()
                          if len(values) == 1 and len(parent[u]) > 1), None)
            if pivot is not None:
                proof = self._forced(domains, pivot)
                if proof is not None:
                    return proof
            if not self.screen:
                return None
        changed = [u for u, values in domains.items() if len(values) < len(parent[u])]
        if not changed:
            stats["proof_no_delta"] += 1
            return None
        if self.screen and not self._strong_delta(changed, domains, parent):
            stats["proof_screen_skips"] += 1
            return None
        changed.sort(key=lambda u: (len(domains[u]), len(domains[u]) - len(parent[u]), u))
        tick = perf_counter()
        checks = proposals(self.space, domains, changed, self.work_limit, pair_checks=self.pair_checks)
        selected = min(checks, key=priority, default=None)
        stats["proof_proposal_seconds"] += perf_counter() - tick
        if selected is None:
            stats["proof_no_proposal"] += 1
            return None
        return self._verify(selected, domains, parent)

    @staticmethod
    def _strong_delta(vertices, domains: Domains, parent: Domains) -> bool:
        for u in vertices:
            width, old_width = len(domains[u]), len(parent[u])
            if width < old_width and (width <= 2 or (width <= 12 and 2 * width <= old_width)):
                return True
        return False

    def _forced(self, domains: Domains, pivot: int) -> Refutation | None:
        tick = perf_counter()
        proof = forced_refutation(self.space, domains, pivot, min(self.work_limit, 128),
                                  follow=self.forced_steps == 2)
        self.stats["proof_check_seconds"] += perf_counter() - tick
        self.stats["proof_calls"] += 1
        self.stats["proof_calls_forced"] += 1
        if proof is not None:
            self.stats["proof_cuts"] += 1
            self.stats["proof_cuts_forced"] += 1
            self.stats["proof_forced_chain_cuts"] += int(len(proof.vertices) == 3)
        return proof

    def lift_forced(self, parent: Domains, proof: Refutation) -> Refutation:
        if not 2 <= len(parent[proof.vertices[0]]) <= 3:
            return proof
        tick = perf_counter()
        lifted = lift_forced_refutation(self.space, parent, proof, min(self.work_limit, 256))
        self.stats["proof_check_seconds"] += perf_counter() - tick
        self.stats["proof_forced_lift_calls"] += 1
        if lifted is not None:
            self.stats["proof_forced_lift_cuts"] += 1
            return lifted
        return proof

    def _verify(self, check: Check, domains: Domains, parent: Domains) -> Refutation | None:
        stats = self.stats
        cache = self.cache
        cached = None if cache is None else cache.lookup(check, domains)
        if cached is True:
            stats["proof_support_hits"] += 1
            return None
        if cached is not None:
            stats["proof_conflict_hits"] += 1
            stats["proof_cuts"] += 1
            return cached
        if self.backjump:
            widths = {u: len(parent[u]) for u in check.vertices}
            parent_work = estimate_work(check.family, check.vertices, widths)
            if check.work < parent_work <= min(2 * check.work, self.work_limit - check.work):
                # Aim at the wider scope only when both checks fit the work limit.
                # A surviving parent support can also discharge the child check.
                prior = None if cache is None else cache.lookup(check, parent)
                if prior is None:
                    stats["proof_widened_calls"] += 1
                    result = self._run(check, parent)
                    if isinstance(result, Refutation):
                        stats["proof_widened_cuts"] += 1
                        return result
                    if all(v in domains[u] for u, v in zip(check.vertices, result, strict=True)):
                        return None
        result = self._run(check, domains)
        return result if isinstance(result, Refutation) else None

    def _run(self, check: Check, domains: Domains) -> tuple[int, ...] | Refutation:
        stats = self.stats
        tick = perf_counter()
        result = support(self.space, domains, check)
        seconds = perf_counter() - tick
        stats["proof_check_seconds"] += seconds
        stats["proof_calls"] += 1
        stats[f"proof_calls_{check.family}"] += 1
        if result is None:
            stats["proof_cuts"] += 1
            stats[f"proof_cuts_{check.family}"] += 1
            result = Refutation(check.vertices, tuple(domains[u] for u in check.vertices))
        if self.cache is not None:
            self.cache.save(check, result)
        return result
