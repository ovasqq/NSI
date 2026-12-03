"""Proof selection and reversible scheduling policies for the NELL frontier."""
from dataclasses import replace
from hashlib import blake2b
from math import log1p
from time import perf_counter

import numpy as np
import torch

from experiments.gpu_selector import transition_features, verify
from experiments.nell_ac3_predict import state_features
from experiments.nell_ac3_transformer import query_structure, vertex_encoding
from experiments.nell_frontier import image_features, probe


MODES = ("base", "star_rule", "star_net", "hall_rule", "hall_net", "arc_rule", "arc_net",
         "exact_ac3", "legacy_defer", "branch_strict", "branch_wide", "ac3_strict",
         "ac3_wide", "gated_branch", "event_branch", "random_defer", "pair", "horizon", "short_probe", "lds")


def unit_noise(seed, mapping):
    data = str((seed, mapping)).encode()
    return int.from_bytes(blake2b(data, digest_size=8).digest(), "little") / 2**64


def revised(kernel, domains, u, v):
    support = domains[v]
    adj = kernel.space.g.adj_set
    return frozenset(i for i in domains[u] if not adj[i].isdisjoint(support))


def choices(kernel, node, family, checker):
    d, q = node.domains, kernel.space.q
    options, rows = [], []
    narrow = sorted(d, key=lambda u: (len(d[u]), u))
    for u in narrow:
        ns = sorted(q.adj_set[u] & d.keys())
        drop = len(node.parent[u]) - len(d[u])
        if family == "arc":
            for v in ns:
                if len(d[v]) < len(node.parent[v]):
                    options.append((u, v))
                    rows.append([log1p(len(d[u])), log1p(len(d[v])), log1p(len(node.parent[v])-len(d[v])),
                                 len(ns), node.depth / q.n])
            continue
        if family == "star" and (len(ns) < 3 or
                checker.work("injective_star", [len(d[u]), *[len(d[v]) for v in ns]]) > checker.budget):
            continue
        options.append((u, *ns) if family == "star" else u)
        rows.append([log1p(len(d[u])), log1p(drop), len(ns), log1p(sum(len(d[v]) for v in ns)),
                     sum(not d[u].isdisjoint(d[v]) for v in narrow if v != u), node.depth / q.n])
    return options, rows


def hall_witness(d):
    """Failed augmenting search visits a Hall-deficient set of left vertices."""
    owner = {}
    for root in sorted(d, key=lambda u: len(d[u])):
        seen, right = set(), set()
        def augment(u):
            seen.add(u)
            for i in d[u]:
                if i in right:
                    continue
                right.add(i)
                if i not in owner or augment(owner[i]):
                    owner[i] = u
                    return True
            return False
        if not augment(root):
            return seen
    return set()


def hall_order(d):
    remaining = set(d)
    union, order = set(), []
    while remaining:
        u = min(remaining, key=lambda v: (len(d[v] - union), len(d[v]), v))
        remaining.remove(u)
        union.update(d[u])
        order.append(u)
        if len(union) < len(order):
            break
    return order


class Policy:
    def __init__(self, kernel, checker, nets, transformer, cuts, device, seed):
        self.checker, self.nets, self.transformer = checker, nets, transformer
        self.cuts, self.device, self.seed = cuts, device, seed
        self.kernel = kernel
        self.structure = None

    def scores(self, key, rows, info):
        start = perf_counter()
        x = torch.as_tensor(rows, dtype=torch.float32, device=self.device)
        out = self.nets[key](x).detach().cpu().numpy()
        info["inference_seconds"] = info.get("inference_seconds", 0.) + perf_counter()-start
        return out

    def branch_score(self, node, info):
        start = perf_counter()
        space = self.kernel.space
        if self.structure is None:
            self.encode = vertex_encoding(space)
            self.structure = tuple(torch.as_tensor(x, device=self.device)[None] for x in query_structure(space.q, space.q.n))
        labels, rel, valid = self.structure
        tokens = self.encode(node.domains, node.parent, node.mapping)["tokens"]
        state = state_features(space, node.domains, node.parent)
        t, s = [torch.tensor(x, dtype=torch.float32, device=self.device)[None] for x in (tokens, state)]
        info["feature_seconds"] = perf_counter()-start
        start = perf_counter()
        scores = self.transformer(t, labels, rel.long(), valid, s)[0].detach().cpu().tolist()
        info["inference_seconds"] = info.get("inference_seconds", 0.) + perf_counter()-start
        return scores

    def eligible(self, mode, kind, value):
        if kind == "order":
            return mode == "pair" and len(value.images) > 1 and value.node.depth < 10
        if mode in ("pair", "base"):
            return False
        if mode == "lds":
            return value.depth <= 10
        if mode == "exact_ac3":
            return len(value.domains) >= 4
        return value.depth <= 10 and (not value.resumed or mode.startswith(("arc_", "hall_", "star_")))

    def decide(self, kernel, mode, kind, value, force):
        info = {}
        if force == "bypass":
            return "skip", value, info
        if kind == "order":
            count = min(len(value.images), 32)
            tick = perf_counter()
            rows = [image_features(kernel, value, i) for i in range(count)]
            info["feature_seconds"] = perf_counter()-tick
            scores = self.scores("pair", rows, info)[:, 0]
            order = np.argsort(-scores, kind="stable")
            images = tuple(value.images[i] for i in order) + value.images[count:]
            info.update(base_first=value.images[0], selected_first=images[0], alternatives=len(images))
            return "reorder" if images != value.images else "keep_order", replace(value, images=images), info
        node, d = value, value.domains
        if mode.startswith(("star_", "hall_", "arc_")):
            family, method = mode.split("_")
            tick = perf_counter()
            triggered = any(len(d[u]) < len(node.parent[u]) for u in d)
            if not triggered and force != "call":
                return "skip", node, info
            options, rows = choices(kernel, node, family, self.checker)
            info["feature_seconds"] = perf_counter()-tick
            if not options:
                return "no_candidate", node, info
            if method == "net":
                order = np.argsort(-self.scores(family, rows, info)[:, 0], kind="stable")
                options = [options[i] for i in order]
            elif family == "star":
                # Encourage competition among leaves for the same available images.
                def priority(star):
                    leaves = [d[u] for u in star[1:]]
                    return (len(set().union(*leaves)) / sum(map(len, leaves)), len(d[star[0]]), star[0])
                options.sort(key=priority)
            tick = perf_counter()
            if family == "star":
                center = options[0]
                info["fragment"] = center
                cut = verify(self.checker, "injective_star", [(kernel.space, d, center)])[0] is False
            elif family == "hall":
                order = hall_order(d) if method == "rule" else options
                union = set()
                cut = False
                for k, u in enumerate(order, 1):
                    union.update(d[u])
                    if len(union) < k:
                        info["fragment"] = order[:k]
                        cut = True
                        break
            else:
                updated = d.copy()
                cut = False
                info["arcs"] = options[:4]
                for u, v in options[:4]:
                    updated[u] = revised(kernel, updated, u, v)
                    if not updated[u]:
                        cut = True
                        break
                node = replace(node, domains=updated)
            info["checker_seconds"] = perf_counter()-tick
            return "cut" if cut else "checked", node, info
        if mode == "exact_ac3":
            copy = d.copy()
            tick = perf_counter()
            viable = kernel.pruner.check_arcs(copy)
            info["checker_seconds"] = perf_counter()-tick
            return "checked" if viable else "cut", replace(node, domains=copy), info
        if force == "defer":
            return "defer", node, info
        if mode == "lds":
            defer = node.discrepancy > node.active_band
        elif mode == "random_defer":
            defer = unit_noise(self.seed, node.mapping) < self.cuts["rate"].get(str(node.depth), 0.)
        elif mode == "short_probe":
            p = probe(kernel, node, min(32,self.remaining_steps), min(.005,self.remaining_seconds))
            info["probe_outcome"] = p["outcome"]
            info["probe_steps"] = p.get("steps", 0)
            if p["outcome"] == "sat":
                info["probe_mapping"] = p["mapping"]
                return "probe_sat", node, info
            if p["outcome"] == "unsat":
                return "cut", node, info
            defer = True
        elif mode in ("legacy_defer", "horizon"):
            x = transition_features(kernel.space, d, node.parent)
            key = "legacy" if mode == "legacy_defer" else mode
            score = self.scores(key, [x], info)[0]
            info["score"] = float(score[0 if key == "legacy" else 1])
            defer = info["score"] >= self.cuts[key] if key == "legacy" else info["score"] <= self.cuts[key]
        else:
            if mode in ("event_branch", "gated_branch"):
                tick = perf_counter()
                x = transition_features(kernel.space, d, node.parent)
                call = x[7] >= log1p(4) if mode == "event_branch" else self.scores("gate", [x], info)[0, 0] >= self.cuts["gate"]
                info["gate_seconds"] = perf_counter()-tick
                if not call and force != "call":
                    return "gate_skip", node, info
            ac3 = mode.startswith("ac3_")
            target = "ac3_conflict" if ac3 else "branch_unsat"
            score = self.branch_score(node, info)[0 if ac3 else 1]
            info["score"] = score
            cutoff = self.cuts[target]["strict" if (mode.endswith("strict") or mode in ("gated_branch","event_branch")) else "wide"]
            defer = score >= cutoff
        return "defer" if defer else "continue", node, info
