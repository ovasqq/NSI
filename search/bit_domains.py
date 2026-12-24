"""Experimental exact DFS over label-local integer bitsets."""

from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache
from sys import getsizeof
from time import perf_counter
from types import SimpleNamespace


def bit_positions(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


def pack_positions(positions):
    if not positions:
        return 0
    payload = bytearray(max(positions) // 8 + 1)
    for position in positions:
        payload[position // 8] |= 1 << (position % 8)
    return int.from_bytes(payload, "little")


class LabelBitsets:
    """Shared target index with a bounded, lazily populated adjacency cache."""

    def __init__(self, graph, cache_bytes=32 * 1024**2):
        self.graph = graph
        self.labels = graph.labels.tolist()
        self.images = {label: values.tolist() for label, values in graph.by_label.items()}
        self.positions = [0] * graph.n
        for images in self.images.values():
            for position, image in enumerate(images):
                self.positions[image] = position
        # CPython integers have 30-bit digits. Include room for keys and cache entries.
        max_label_size = max(map(len, self.images.values()), default=0)
        entry_bytes = 256 + 4 * ((max_label_size + 29) // 30)
        self.neighbors = lru_cache(maxsize=min(65536, cache_bytes // entry_bytes))(self._neighbors)
        self.degrees = graph.degree.tolist()

    def _neighbors(self, image, label):
        return pack_positions([
            self.positions[v] for v in self.graph.adj_set[image] if self.labels[v] == label
        ])


def lazy_support_order(candidates, degrees, priority):
    """Try the highest-degree image before scoring the remaining candidates."""
    first = min(candidates, key=lambda item: (-degrees[item[0]], item[0]))
    yield first
    if len(candidates) == 2:
        other = candidates[1] if candidates[0] == first else candidates[0]
        yield other
    else:
        yield from sorted((item for item in candidates if item != first), key=priority)


@dataclass(frozen=True, slots=True)
class BitDecision:
    """Snapshot before choosing an image for a symbolic DFS variable."""

    vertex: int
    active: int
    adjacent: int
    domains: tuple[int, ...]
    prefix: tuple[int, ...]
    candidates: tuple[int, ...]
    steps: int


@dataclass(frozen=True, slots=True)
class BitSuffix:
    """A DFS frame after completed failures, with only its live images."""

    vertex: int
    active: int
    domains: tuple[int, ...]
    prefix: tuple[int, ...]
    steps: int
    work: int
    tried: int


def bit_search(space, index, args, *, backjump=False, degree_order=False, lazy_order=False, memoize=False,
               guide=None, forced_branch=None, suffix=None, proof_policy=None, reorder=None):
    """Find one embedding or exhaust the exact forward-checking search.

    With backjumping, each domain records the assignments that removed values.
    A failed subtree can skip sibling candidates if its conflict excludes the
    current variable. A timeout never returns a conflict to its parent.

    A guide can promote one valid image or try a bounded, exact probe. A forced
    replay accepts a snapshot from the same search space and visits one branch.
    A proof policy may refute a scope after failed siblings. A suffix replay
    begins at that frame and fixes its first variable to the original pivot.
    A reorder hook can permute the already valid images for a variable.
    """
    started = perf_counter()
    deadline = None if args.seconds is None else started + args.seconds
    query = space.q
    labels = query.labels.tolist()
    vertices = range(query.n)
    variable_bits = [1 << u for u in vertices]
    neighbors = [sum(variable_bits[v] for v in row) for row in query.adj_set]
    graph_neighbors = index.neighbors
    positions = index.positions
    if forced_branch is not None and suffix is not None:
        raise ValueError('Choose either a single branch or a suffix to replay')
    if suffix is not None:
        root = list(suffix.domains)
        mapping = list(suffix.prefix)
        active_root = suffix.active
        forced = suffix.vertex, None, 0
    elif forced_branch is None:
        root = [pack_positions([positions[v] for v in row]) for row in space.cand_set]
        mapping = [-1] * query.n
        active_root = (1 << query.n) - 1
        forced = None
    else:
        decision, image = forced_branch
        if image not in decision.candidates:
            raise ValueError('A forced branch must use an existing candidate')
        root = list(decision.domains)
        mapping = list(decision.prefix)
        active_root = decision.active
        forced = decision.vertex, image, 1 << positions[image]
    memo = OrderedDict() if memoize else None
    # Domains only shrink. Charge a full root-sized state even when masks are shared.
    memo_capacity = 0
    if memoize:
        state_bytes = 256 + sum(8 + getsizeof(mask) for mask in root)
        memo_capacity = min(4096, 8 * 1024**2 // state_bytes)
    steps = jumps = skipped = memo_hits = 0
    all_variables = (1 << query.n) - 1
    outcome = "unsat"
    reorder_depth = getattr(reorder, "max_depth", None)

    def guided_probe(decision, image):
        nonlocal steps
        probe_seconds = guide.probe_seconds
        probe_steps = guide.probe_steps
        if deadline is not None:
            probe_seconds = min(probe_seconds, deadline - perf_counter())
        if args.budget is not None:
            probe_steps = min(probe_steps, args.budget - steps)
        if probe_steps <= 0 or probe_seconds <= 0:
            return None
        limits = SimpleNamespace(seconds=probe_seconds, budget=probe_steps)
        probe = bit_search(space, index, limits, backjump=backjump, degree_order=degree_order,
                           forced_branch=(decision, image))
        steps += probe['steps']
        guide.record_probe(probe)
        return probe['embedding']

    def visit(active, domains, causes, forced=None):
        nonlocal steps, jumps, skipped, memo_hits, outcome
        remaining = list(bit_positions(active))
        if memo_capacity:
            key = active, tuple(domains[u] for u in remaining)
            if key in memo:
                memo_hits += 1
                memo.move_to_end(key)
                # The proof is independent of the old prefix. In the new prefix,
                # every assigned variable is a conservative explanation.
                return all_variables ^ active if backjump else 0
        if forced is None:
            vertex = min(remaining, key=lambda u: (domains[u].bit_count(), -(neighbors[u] & active).bit_count(), u))
        else:
            vertex = forced[0]
        variable_bit = variable_bits[vertex]
        adjacent = neighbors[vertex] & active
        label = labels[vertex]
        images = index.images[label]
        if forced is None or forced[1] is None:
            candidates = [(images[position], 1 << position) for position in bit_positions(domains[vertex])]
        else:
            candidates = [(forced[1], forced[2])]
        ordered = candidates
        if len(candidates) > 1 and adjacent:
            if degree_order:
                candidates.sort(key=lambda item: (-index.degrees[item[0]], item[0]))
            else:
                support_domains = [(labels[u], domains[u]) for u in bit_positions(adjacent)]

                def priority(item):
                    image = item[0]
                    supports = [(domain & graph_neighbors(image, label)).bit_count()
                                for label, domain in support_domains]
                    return -min(supports), -sum(supports), image

                if lazy_order:
                    ordered = lazy_support_order(candidates, index.degrees, priority)
                else:
                    candidates.sort(key=priority)

            if guide is not None and guide.eligible(steps, len(remaining), len(candidates)):
                decision = BitDecision(vertex, active, adjacent, tuple(domains),
                                       tuple(-1 if active & bit else v for bit, v in zip(variable_bits, mapping)),
                                       tuple(image for image, _ in candidates), steps)
                preferred = guide.choose(decision)
                if preferred is not None and preferred != candidates[0][0]:
                    offset = next((i for i, (image, _) in enumerate(candidates) if image == preferred), None)
                    if offset is None:
                        raise ValueError('A guide must choose an existing candidate')
                    if getattr(guide, 'probe_steps', 0):
                        embedding = guided_probe(decision, preferred)
                        if embedding is not None:
                            mapping[:] = embedding
                            outcome = 'sat'
                            return None
                    else:
                        ordered = [candidates[offset], *candidates[:offset], *candidates[offset + 1:]]

        if (reorder is not None and len(candidates) > 1
                and (reorder_depth is None or query.n - len(remaining) < reorder_depth)):
            positions_by_image = dict(candidates)
            prefix = [-1 if active & bit else v for bit, v in zip(variable_bits, mapping)]
            ranked = reorder(query.n - len(remaining), vertex, prefix, list(positions_by_image))
            if len(ranked) != len(candidates) or set(ranked) != positions_by_image.keys():
                raise ValueError("A reorder hook must permute the local candidates")
            ordered = [(v, positions_by_image[v]) for v in ranked]

        failures = causes[vertex] if backjump else 0
        remaining.remove(vertex)
        entered = steps
        untried = domains[vertex] if forced is None or forced[1] is None else forced[2]
        attempted_proof = False
        for offset, (image, image_bit) in enumerate(ordered):
            if deadline is not None and perf_counter() >= deadline:
                outcome = "timeout"
                return None
            if args.budget is not None and steps >= args.budget:
                outcome = "step_limit"
                return None
            steps += 1
            mapping[vertex] = image
            if not remaining:
                outcome = "sat"
                return None
            child = domains.copy()
            child_causes = causes.copy() if backjump else None
            for u in remaining:
                narrowed = domains[u]
                other_label = labels[u]
                if adjacent & variable_bits[u]:
                    narrowed &= graph_neighbors(image, other_label)
                elif label == other_label:
                    narrowed &= ~image_bit
                if not narrowed:
                    conflict = (causes[u] | variable_bit) if backjump else 0
                    break
                if narrowed != domains[u]:
                    child[u] = narrowed
                    if backjump:
                        child_causes[u] |= variable_bit
            else:
                conflict = visit(active ^ variable_bit, child, child_causes)
                if conflict is None:
                    return None
            if backjump:
                if not conflict & variable_bit:
                    siblings = len(candidates) - offset - 1
                    jumps += siblings > 0
                    skipped += siblings
                    return conflict
                failures |= conflict ^ variable_bit
            if proof_policy is not None and not attempted_proof:
                untried &= ~image_bit
                if untried and proof_policy.eligible(steps, steps - entered, active.bit_count(), untried.bit_count()):
                    attempted_proof = True
                    narrowed = domains.copy()
                    narrowed[vertex] = untried
                    prefix = tuple(-1 if active & bit else v for bit, v in zip(variable_bits, mapping))
                    snapshot = BitSuffix(vertex, active, tuple(narrowed), prefix, steps, steps - entered, offset + 1)
                    scope = proof_policy.check(snapshot)
                    if scope is not None:
                        if backjump:
                            # Prior candidates were ruled out with `failures`. The new
                            # certificate explains the remaining candidates only.
                            for u in scope:
                                failures |= causes[u]
                        return failures
        if memo_capacity:
            memo[key] = None
            if len(memo) > memo_capacity:
                memo.popitem(last=False)
        return failures

    if not query.n:
        outcome = "sat"
    elif all(root if forced is None else (root[u] for u in bit_positions(active_root))):
        visit(active_root, root, [0] * query.n if backjump else None, forced)
    seconds = perf_counter() - started
    if outcome == "unsat" and args.seconds is not None and seconds >= args.seconds:
        outcome = "timeout"
    return dict(outcome=outcome, seconds=seconds, steps=steps, fms=steps if outcome == "sat" else None,
                embedding=mapping if outcome == "sat" else None, jumps=jumps, skipped_siblings=skipped,
                memo_hits=memo_hits)


def restart_search(space, index, args):
    """Try degree ordering briefly, then restart with exact support ordering."""
    started = perf_counter()
    probe_budget = max(128, 2 * space.q.n)
    if args.budget is not None:
        probe_budget = min(probe_budget, args.budget)
    probe_limits = SimpleNamespace(seconds=args.seconds, budget=probe_budget)
    first = bit_search(space, index, probe_limits, degree_order=True)
    if first["outcome"] != "step_limit" or first["steps"] == args.budget:
        return dict(first, seconds=perf_counter() - started, restarts=0)

    remaining_seconds = None if args.seconds is None else max(0., args.seconds - (perf_counter() - started))
    remaining_steps = None if args.budget is None else args.budget - first["steps"]
    if remaining_seconds == 0:
        return dict(first, outcome="timeout", seconds=perf_counter() - started, restarts=0)
    fallback = bit_search(space, index, SimpleNamespace(seconds=remaining_seconds, budget=remaining_steps))
    steps = first["steps"] + fallback["steps"]
    return dict(fallback, steps=steps, fms=steps if fallback["outcome"] == "sat" else None,
                seconds=perf_counter() - started, restarts=1)
