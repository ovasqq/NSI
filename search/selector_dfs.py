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


def search(space, *, seconds, step_limit, delay=128, depths=(10, 24), policy=None, continuation=None,
           max_probes=32, keep_continuations=True):
    """A true policy verdict must prove UNSAT for the selected ancestor frame.

    A continuation begins at the current cursor, without repeating earlier work in its root frame.
    Domains and candidate orders are immutable while a frame is active.
    """
    started = perf_counter()
    deadline = started + seconds
    pruner = ResidualPruner(space, 'forward')
    stack = []
    pending = deque()
    mapping = [-1] * space.q.n
    steps = returns = calls = 0
    outcome = 'unsat'
    embedding = None

    def push(domains, incoming=None):
        vertex, candidates = ordered_candidates(space, domains)
        frame = Frame(domains, vertex, candidates, incoming, entry_step=steps, entry_returns=returns)
        depth = len(stack)
        stack.append(frame)
        if policy is not None and calls < max_probes and depths[0] <= depth <= depths[1] and len(domains) >= 2:
            pending.append((depth, frame))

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
            while pending and not pending[0][1].active:
                pending.popleft()
            if pending and steps - pending[0][1].entry_step >= delay:
                depth, ancestor = pending.popleft()
                calls += 1
                if calls == max_probes:
                    pending.clear()
                prefix = [-1] * space.q.n
                for item in stack[1:depth+1]:
                    u, image = item.incoming
                    prefix[u] = image
                probe = Probe(depth, steps, steps - ancestor.entry_step, returns - ancestor.entry_returns,
                              tuple(prefix), ancestor.domains,
                              tuple(replace(item) for item in stack[depth:]) if keep_continuations else (),
                              stack[depth-1].domains if depth else ancestor.domains)
                if policy(probe):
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
