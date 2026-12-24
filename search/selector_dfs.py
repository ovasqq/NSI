"""Dynamic DFS with one delayed check per active frame and exact cursor replay."""

from collections import deque
from dataclasses import dataclass, replace
from time import perf_counter

from search.dynamic_dfs import ordered_candidates
from search.pruning import Domains, ResidualPruner


@dataclass(slots=True)
class Frame:
    domains: Domains
    vertex: int
    candidates: list[int]
    incoming: tuple[int, int] | None = None
    cursor: int = 0
    entry_step: int = 0
    entry_returns: int = 0
    active: bool = True
    rank_context: tuple[float, ...] = ()


@dataclass(slots=True)
class Probe:
    depth: int
    step: int
    branch_steps: int
    branch_returns: int
    mapping: tuple[int, ...]
    domains: Domains
    continuation: tuple[Frame, ...]
    parent_domains: Domains
    probe_delay: int
    rank_context: tuple[float, ...] = ()
    frontier_vertex: int | None = None
    frontier: tuple[int, ...] = ()


def search(space, *, seconds, step_limit, delay=128, depths=(10, 24), policy=None, continuation=None,
           max_probes=32, keep_continuations=True, probe_delays=None, probe_filter=None,
           reorder=None, prefix=None, fixed_order=False, rank_fixed_candidates=False,
           rank_features=None, completion=None, probe_at=None, include_frontier=False):
    """A true policy verdict must prove UNSAT for the selected ancestor frame.

    A continuation begins at the current cursor, without repeating earlier work in its root frame.
    Domains and candidate orders are immutable while a frame is active.
    A probe_filter can sample eligible frames before taking their snapshots.
    probe_at can restrict requests to particular depths within the interval.
    The optional frontier includes untried images and the image of any live child.
    With fixed_order, frames follow space.order. Candidate IDs set the default
    order; rank_fixed_candidates uses the dynamic support heuristic for those frames.
    """
    started = perf_counter()
    deadline = started + seconds
    if completion is not None and (policy is not None or continuation is not None):
        raise ValueError('completion proposals require a fresh search without a proof policy')
    pruner = ResidualPruner(space, 'forward')
    stack = []
    delays = probe_delays or (delay,)
    remaining = {d: max_probes//len(delays) + (i < max_probes % len(delays)) for i, d in enumerate(delays)}
    pending = {d: deque() for d in delays if remaining[d]} if policy is not None or completion is not None else {}
    mapping = list(prefix) if prefix is not None else [-1] * space.q.n
    steps = returns = calls = 0
    outcome = 'unsat'
    embedding = None

    def push(domains, incoming=None):
        depth = space.q.n - len(domains)
        if fixed_order:
            vertex = space.order[depth]
            if rank_fixed_candidates:
                _, candidates = ordered_candidates(space, domains, vertex=vertex)
            else:
                candidates = sorted(domains[vertex])
        else:
            vertex, candidates = ordered_candidates(space, domains)
        rank_context = ()
        if reorder is not None and len(candidates) > 1:
            candidates = reorder(depth, vertex, mapping, candidates)
            if rank_features is not None:
                rank_context = rank_features(depth)
        frame = Frame(domains, vertex, candidates, incoming, entry_step=steps,
                      entry_returns=returns, rank_context=rank_context)
        stack.append(frame)
        if (pending and depths[0] <= depth <= depths[1] and len(domains) >= 2
                and (probe_at is None or depth in probe_at)):
            for queue in pending.values():
                queue.append((depth, frame))

    def truncate(keep):
        nonlocal returns
        while len(stack) > keep:
            frame = stack.pop()
            frame.active = False
            if frame.incoming is not None:
                mapping[frame.incoming[0]] = -1
                returns += 1

    if continuation is not None:
        stack = [replace(frame) for frame in continuation]
        if reorder is not None:
            if prefix is None:
                raise ValueError('A reordered continuation needs its ancestor prefix')
            for frame in stack:
                if frame.incoming is not None:
                    u, image = frame.incoming
                    mapping[u] = image
    else:
        domains = dict(enumerate(space.cand_set))
        if all(domains.values()):
            push(domains)

    while stack:
        frame = stack[-1]
        if frame.cursor == len(frame.candidates):
            truncate(len(stack) - 1)
            continue
        if perf_counter() >= deadline:
            outcome = 'timeout'
            break
        if steps >= step_limit:
            outcome = 'step_limit'
            break
        if pending:
            due = None
            for d, queue in pending.items():
                while queue and not queue[0][1].active:
                    queue.popleft()
                if queue:
                    ready = queue[0][1].entry_step + d
                    if ready <= steps and (due is None or ready < due[0]):
                        due = ready, d
            if due is not None:
                _, d = due
                depth, ancestor = pending[d].popleft()
                calls += 1
                remaining[d] -= 1
                if not remaining[d]:
                    del pending[d]
                if probe_filter is not None and not probe_filter(d, depth):
                    continue
                prefix = [-1] * space.q.n
                for item in stack[1:depth+1]:
                    u, image = item.incoming
                    prefix[u] = image
                frontier = ()
                if include_frontier:
                    cursor = ancestor.cursor - int(len(stack) > depth + 1)
                    frontier = tuple(ancestor.candidates[cursor:])
                probe = Probe(depth, steps, steps - ancestor.entry_step, returns - ancestor.entry_returns,
                              tuple(prefix), ancestor.domains,
                              tuple(replace(item) for item in stack[depth:]) if keep_continuations else (),
                              stack[depth-1].domains if depth else ancestor.domains, d,
                              ancestor.rank_context, ancestor.vertex if include_frontier else None, frontier)
                if completion is not None:
                    witness = completion(probe, deadline)
                    if witness is not None:
                        from search.completion import verify_completion

                        if not verify_completion(space, probe.mapping, probe.domains, witness):
                            raise AssertionError('completion hook returned an invalid embedding')
                        if perf_counter() < deadline:
                            outcome, embedding = 'sat', witness
                            break
                elif policy(probe):
                    truncate(depth)
                continue
        image = frame.candidates[frame.cursor]
        frame.cursor += 1
        steps += 1
        if len(frame.domains) == 1:
            outcome = 'sat'
            if continuation is None:
                mapping[frame.vertex] = image
                embedding = mapping
            break
        domains = pruner.extend_domains(frame.domains, frame.vertex, image)
        if domains is not None:
            mapping[frame.vertex] = image
            push(domains, (frame.vertex, image))
    elapsed = perf_counter() - started
    return dict(outcome=outcome, steps=steps, seconds=elapsed, embedding=embedding, trigger_calls=calls,
                fms=steps if outcome == 'sat' else None)
