"""Call a fixed residual check using a rule or a small learned gate."""

from collections import Counter
from time import perf_counter

from search.selected_checks import Refutation, forced_refutation, priority, proposals, support

FAMILIES = ("forced", "pair", "portfolio")
RULES = ("always", "strong", "paced", "backtracked", "topology")
LEARNED = ("learned_yield", "learned_gain")
HYBRID = "topology_gain"
GATE_FEATURES = ("remaining", "depth", "prior_attempts", "changed", "min_changed_width",
                 "max_shrink", "singleton_domains", "total_width")


def opportunity(family, domains, parent):
    if family == "forced":
        return next((u for u, values in domains.items()
                     if len(values) == 1 and len(parent[u]) > 1), None)
    changed = [u for u, values in domains.items() if len(values) < len(parent[u])]
    return changed or None


def gate_features(domains, parent, depth, step):
    n_changed = max_shrink = singleton = total = 0
    min_width = None
    for u, values in domains.items():
        width = len(values)
        total += width
        singleton += width == 1
        shrink = len(parent[u]) - width
        if shrink:
            n_changed += 1
            max_shrink = max(max_shrink, shrink)
            min_width = width if min_width is None else min(min_width, width)
    return len(domains), depth, step - depth, n_changed, min_width or 0, max_shrink, singleton, total


def strong_event(family, domains, parent, task):
    return family == "forced" or any(
        len(domains[u]) <= 2 or (len(domains[u]) <= 12 and 2 * len(domains[u]) <= len(parent[u]))
        for u in task
    )


def fixed_check(space, family, domains, parent, task, work_limit):
    """Use the same proposal and verifier for every caller of a family."""
    if family == "forced":
        return forced_refutation(space, domains, task, min(128, work_limit), follow=True), "forced"
    changed = sorted(task, key=lambda u: (len(domains[u]), len(domains[u]) - len(parent[u]), u))
    checks = proposals(space, domains, changed, work_limit, pair_only=(family == "pair"))
    selected = min(checks, key=priority, default=None)
    if selected is None:
        return None, None
    if support(space, domains, selected) is not None:
        return None, selected.family
    vertices = selected.vertices
    return Refutation(vertices, tuple(domains[u] for u in vertices)), selected.family


def score_model(model, features):
    result = model["bias"]
    for column, threshold, left, right in model["stumps"]:
        result += left if features[column] <= threshold else right
    return result


class PairTopology:
    """Cheap necessary trigger for the pair action on the residual query."""

    def __init__(self, query):
        self.adj = tuple(sum(1 << v for v in neighbors) for neighbors in query.adj_set)
        self.available = {}

    def allows(self, domains, changed):
        vertices = tuple(domains)
        available = self.available.get(vertices)
        if available is None:
            residual = sum(1 << u for u in vertices)
            available = 0
            for i, u in enumerate(vertices):
                neighbors = self.adj[u] & residual
                for v in vertices[i + 1:]:
                    shared = neighbors & self.adj[v]
                    if shared and ((neighbors & (1 << v)) or shared.bit_count() >= 2):
                        available |= shared | (1 << u) | (1 << v)
                if available == residual:
                    break
            if len(self.available) == 64:
                self.available.clear()
            self.available[vertices] = available
        return any(available & (1 << u) for u in changed)


class CheckTiming:
    """Gate the same exact check without propagating or reordering survivors."""

    sibling_delay = 0
    backjump = False

    def __init__(self, space, family, mode, *, spacing, fraction, work_limit, model=None):
        self.space = space
        self.family = family
        self.mode = mode
        self.spacing = spacing
        self.fraction = fraction
        self.work_limit = work_limit
        self.model = model
        self.topology = PairTopology(space.q) if mode in ("topology", HYBRID) else None
        self.next_step = 1 if mode == "backtracked" else space.q.n + 1
        self.stats = Counter()
        self.columns = frozenset()
        if mode in (*LEARNED, HYBRID):
            lower = model["bias"] + sum(min(left, right) for _, _, left, right in model["stumps"])
            upper = model["bias"] + sum(max(left, right) for _, _, left, right in model["stumps"])
            if model["threshold"] > upper:
                self.next_step = float("inf")
                self.stats["proof_gate_static_off"] = 1
            elif model["threshold"] <= lower:
                self.mode = "topology" if self.topology is not None else "always"
                self.stats["proof_gate_static_on"] = 1
            self.columns = frozenset(column for column, *_ in model["stumps"])

    def check(self, domains, parent, step, started):
        if step < self.next_step or len(domains) < 2:
            return None
        if self.mode == "backtracked" and step <= self.space.q.n - len(domains):
            return None
        tick = perf_counter()
        self.next_step = step + (self.spacing if self.mode == "paced" else 1)
        stats = self.stats
        if self.mode == "paced" and stats["proof_selector_seconds"] > self.fraction * (tick - started):
            stats["proof_budget_skips"] += 1
            stats["proof_selector_seconds"] += perf_counter() - tick
            return None
        task = opportunity(self.family, domains, parent)
        proof = None
        if task is not None:
            stats["proof_gate_opportunities"] += 1
            if self._call(domains, parent, task, step):
                check_start = perf_counter()
                proof, family = fixed_check(self.space, self.family, domains, parent, task, self.work_limit)
                stats["proof_check_seconds"] += perf_counter() - check_start
                stats["proof_dispatches"] += 1
                if family is not None:
                    stats["proof_calls"] += 1
                    stats[f"proof_calls_{family}"] += 1
                if proof is not None:
                    stats["proof_cuts"] += 1
                    stats[f"proof_cuts_{family}"] += 1
            else:
                stats["proof_gate_skips"] += 1
        stats["proof_selector_seconds"] += perf_counter() - tick
        return proof

    def _call(self, domains, parent, task, step):
        if self.topology is not None and not self.topology.allows(domains, task):
            return False
        if self.mode in (*LEARNED, HYBRID):
            tick = perf_counter()
            depth = self.space.q.n - len(domains)
            if self.family != "forced" and self.columns.isdisjoint((6, 7)):
                # The changed vertices are already known from the opportunity scan.
                width = min(len(domains[u]) for u in task) if 4 in self.columns else 0
                shrink = max(len(parent[u]) - len(domains[u]) for u in task) if 5 in self.columns else 0
                x = len(domains), depth, step - depth, len(task), width, shrink, 0, 0
            else:
                x = gate_features(domains, parent, depth, step)
            call = score_model(self.model, x) >= self.model["threshold"]
            self.stats["proof_gate_inference_seconds"] += perf_counter() - tick
            self.stats["proof_gate_inferences"] += 1
            return call
        if self.mode == "strong":
            return strong_event(self.family, domains, parent, task)
        return True
