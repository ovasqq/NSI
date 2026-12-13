"""Explicit first-match DFS frontier. Frames are immutable across audit forks."""
from collections import Counter, deque
from dataclasses import dataclass, replace
from math import log1p
from time import perf_counter

import numpy as np

from models.hook import NeuGNReorder
from models.joint_dfs import StateFeatures
from search.pruning import ResidualPruner


@dataclass(frozen=True)
class Node:
    domains: dict
    mapping: tuple
    depth: int
    parent: dict | None = None
    resumed: bool = False
    discrepancy: int = 0
    active_band: int = 0


@dataclass(frozen=True)
class Frame:
    node: Node
    vertex: int
    images: tuple
    cursor: int = 0
    opened_step: int | None = None


class Kernel:
    def __init__(self, space, ranker, teacher, graph_model, data, device):
        self.space, self.ranker, self.model = space, ranker, graph_model
        self.pruner = ResidualPruner(space, "forward")
        self.root = Node(dict(enumerate(space.cand_set)), (-1,) * space.q.n, 0)
        self.hook = (NeuGNReorder(teacher, space.q, 11, device, domain_only=True)
                     if ranker == "neugn" else None)
        self.rep = StateFeatures(space, data) if ranker == "mlp" else None

    def order(self, node):
        d, q = node.domains, self.space.q
        if self.ranker == "dynamic":
            u = min(d, key=lambda u: (len(d[u]), -len(q.adj_set[u] & d.keys()), u))
        else:
            u = self.space.order[node.depth]
        images = sorted(d[u])
        if self.ranker == "dynamic":
            neighbors = q.adj_set[u] & d.keys()
            if neighbors and len(images) > 1:
                def key(i):
                    widths = [len(d[v] & self.space.g.adj_set[i]) for v in neighbors]
                    return -min(widths), -sum(widths), i
                images.sort(key=key)
        elif self.hook is not None and node.depth <= 10:
            images = self.hook(node.depth, u, list(node.mapping), images)
        elif self.rep is not None:
            frame = self.rep.frame(d)
            assigned = [i for i in node.mapping if i >= 0]
            if assigned:
                frame.mapped = self.rep.data[assigned].sum(axis=0)
            hidden = self.model.encode(self.rep.encode(node.depth, frame, graph=True))
            scores = self.model.scores(hidden, self.rep.candidate_features(node.depth, frame, images, graph=True))
            images = [images[i] for i in np.argsort(-scores, kind="stable")]
        return Frame(node, u, tuple(images))

    def child(self, frame, index):
        n, u, i = frame.node, frame.vertex, frame.images[index]
        d = self.pruner.extend_domains(n.domains, u, i)
        if d is None:
            return None
        m = list(n.mapping)
        m[u] = i
        return Node(d, tuple(m), n.depth + 1, n.domains, n.resumed,
                    n.discrepancy + int(index > 0), n.active_band)


def explore(kernel, mode, policy, stack, pending, steps, seconds, *, capture=None,
            force=None, train_observe=None, proof_selector=None, parity=None,
            branch_observer=None):
    """A point is ('decision', child) or ('order', ranked frame); resume exactly there."""
    start = perf_counter()
    stats = Counter()
    outcome, mapping = "unsat", None
    sibling_delay = proof_selector.sibling_delay if proof_selector is not None else 0
    while stack or pending:
        if branch_observer is not None and stack and stack[-1][0] == "branch_end":
            _, finish = stack.pop()
            finish(stats["steps"], stats["rank_seconds"] + stats["extend_seconds"], True)
            continue
        elapsed = perf_counter() - start
        if elapsed >= seconds or stats["steps"] >= steps:
            outcome = "timeout" if elapsed >= seconds else "step_limit"
            break
        if not stack:
            pos = min(range(len(pending)), key=lambda j: pending[j].discrepancy) if mode == "lds" else 0
            node = pending[pos]
            del pending[pos]
            stats["resumed"] += 1
            if mode == "legacy_defer":
                copied = node.domains.copy()
                tick = perf_counter()
                ok = kernel.pruner.check_arcs(copied)
                stats["replay_ac3_seconds"] += perf_counter() - tick
                if not ok:
                    stats["replay_ac3_cuts"] += 1
                    continue
                node = replace(node, domains=copied)
            stack.append(("expand", replace(node, resumed=True, active_band=node.discrepancy)))
        kind, value = stack.pop()
        if kind == "expand":
            if not all(value.domains.values()):
                continue
            if not value.domains:
                outcome, mapping = "sat", value.mapping
                stats["first_on_replay"] = int(value.resumed)
                break
            if parity is not None and value.depth == 0 and not parity.orientations:
                stats["proof_parity_root_cuts"] += 1
                continue
            tick = perf_counter()
            frame = kernel.order(value)
            stats["rank_seconds"] += perf_counter() - tick
            stats["rank_calls"] += 1
            if parity is not None and value.depth == 0 and parity.orientations != 3:
                images = tuple(i for i in frame.images if parity.allows(frame.vertex, i))
                stats["proof_parity_root_images"] += len(frame.images) - len(images)
                if not images:
                    continue
                frame = replace(frame, images=images)
            stack.append(("order", frame))
            continue
        if kind == "next":
            i = value.cursor
            opened = value.opened_step
            if sibling_delay:
                step = stats["steps"]
                if i == 0:
                    opened = step
                elif (opened is not None and step - opened >= sibling_delay
                      and step >= proof_selector.next_step and len(value.images) - i <= 16):
                    opened = None
                    proof = proof_selector.check_suffix(value.node.domains, value.vertex,
                                                       value.images, i, step, start)
                    if proof is not None:
                        continue
            if i + 1 < len(value.images):
                stack.append(("next", replace(value, cursor=i + 1, opened_step=opened)))
            stats["steps"] += 1
            tick = perf_counter()
            child = kernel.child(value, i)
            stats["extend_seconds"] += perf_counter() - tick
            if child is not None:
                if not child.domains:
                    outcome, mapping = "sat", child.mapping
                    stats["first_on_replay"] = int(child.resumed)
                    break
                stack.append(("decision", child))
            continue
        node = value.node if kind == "order" else value
        if kind == "decision" and branch_observer is not None:
            finish = branch_observer(node, stats["steps"], stats["rank_seconds"] + stats["extend_seconds"])
            if finish is not None:
                stack.append(("branch_end", finish))
        if (kind == "decision" and proof_selector is not None and not sibling_delay
                and stats["steps"] >= proof_selector.next_step):
            proof = proof_selector.check(node.domains, node.parent, stats["steps"], start)
            if proof is not None:
                if proof_selector.backjump:
                    tick = perf_counter()
                    if (proof_selector.forced_steps and stack and stack[-1][0] == "next"
                            and stack[-1][1].node.domains is node.parent):
                        proof = proof_selector.lift_forced(node.parent, proof)
                    # Each "next" frame is the unexplored suffix of an ancestor.
                    # The first failed containment makes all older scopes too wide.
                    while stack and stack[-1][0] == "next" and proof.applies(stack[-1][1].node.domains):
                        stack.pop()
                        proof_selector.stats["proof_backjump_frames"] += 1
                    cost = perf_counter() - tick
                    proof_selector.stats["proof_backjump_seconds"] += cost
                    proof_selector.stats["proof_selector_seconds"] += cost
                continue
        if train_observe and node.depth <= 10:
            train_observe(kind, value)
        eligible = (policy is not None and policy.eligible(mode, kind, value))
        if eligible:
            cached_structure = getattr(policy, "structure", None) is not None
            before = perf_counter()
            budget = (steps - stats["steps"], seconds - (before - start))
            policy.remaining_steps, policy.remaining_seconds = budget
            action, updated, info = policy.decide(kernel, mode, kind, value, force)
            stats["steps"] += info.get("probe_steps", 0)
            stats["probe_steps"] += info.get("probe_steps", 0)
            force = None
            if action == "defer" and (len(pending) >= 64 or
                    sum(sum(map(len, x.domains.values())) for x in pending) +
                    sum(map(len, node.domains.values())) > 65536):
                action = "overflow"
            cost = perf_counter() - before
            stats["selector_seconds"] += cost
            stats["selector_calls"] += 1
            stats[action] += 1
            for key in ("checker_seconds", "feature_seconds", "inference_seconds", "gate_seconds"):
                stats[key] += info.get(key, 0.)
            stats["checker_calls"] += int("checker_seconds" in info)
            stats["inference_calls"] += int("inference_seconds" in info)
            stats["gate_calls"] += int("gate_seconds" in info)
            if capture:
                info["had_cached_structure"] = cached_structure
                paused = perf_counter()
                capture(kind, value, stack, pending, budget, action, cost, info)
                start += perf_counter()-paused
        else:
            action, updated = "continue", value
        if action == "probe_sat":
            mapping, outcome = info["probe_mapping"], "sat"
            stats["first_on_replay"] = int(node.resumed)
            break
        if action == "defer":
            pending.append(node)
        elif action != "cut":
            stack.append(("next" if kind == "order" else "expand", updated))
    duration = perf_counter() - start
    if branch_observer is not None:
        for kind, value in stack:
            if kind == "branch_end":
                value(stats["steps"], stats["rank_seconds"] + stats["extend_seconds"], False)
    if duration > seconds and outcome in ("sat", "unsat"):
        outcome, mapping = "timeout", None
    if proof_selector is not None:
        stats.update(proof_selector.stats)
    return dict(outcome=outcome, seconds=duration, mapping=mapping, pending=len(pending), **stats)


def probe(kernel, child, steps, seconds):
    if child is None:
        return dict(outcome="unsat", seconds=0., steps=0)
    return explore(kernel, "base", None, [("expand", child)], deque(), steps, seconds)


def image_features(kernel, frame, i):
    d, u = frame.node.domains, frame.vertex
    ns = kernel.space.q.adj_set[u] & d.keys()
    adj = kernel.space.g.adj_set[frame.images[i]]
    widths = [len(d[v] & adj) for v in ns]
    return [log1p(len(frame.images)), log1p(i), log1p(len(adj)), len(ns),
            log1p(min(widths, default=0)), log1p(sum(widths)),
            widths.count(0), widths.count(1), frame.node.depth / kernel.space.q.n]
