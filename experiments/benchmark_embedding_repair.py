"""Paired CPU comparison of exact DFS and bounded embedding repair on WikiCS."""

import argparse
from collections import Counter
from dataclasses import dataclass
from hashlib import file_digest
from itertools import combinations
import json
from pathlib import Path
from platform import python_version
from random import Random
from statistics import median
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

from data.loaders import load
from experiments.benchmark_branch_guide import store_rows
from experiments.benchmark_cpu_search import fingerprint
from experiments.check_policy_report import paired_report, proof_step_report
from models.embedding_repair import RepairTransformer, pretrain_vectors
from models.hook import NeuGNReorder
from queries.random_walk import generate_query_set
from search.bit_domains import LabelBitsets, bit_search
from search.embedding_repair import RepairProblem
from search.enumerate import SearchSpace
from search.graph import Graph
from search.nlf_index import NLFIndex
from train.train_neugn import load_model


MODES = ("adaptive", "adaptive-support", "neugn", "greedy-hint", "single", "block", "transformer",
         "transformer-rank")
SPLITS = ("train", "validation", "test")


@dataclass(frozen=True, slots=True)
class Case:
    query: Graph
    origin: tuple[int, ...]
    key: str
    group: str


def banks(graph, args):
    seen = set()
    for split_id, split in enumerate(SPLITS):
        case_seed = args.test_seed if split == "test" and args.test_seed is not None else args.seed
        for size in args.sizes:
            count = getattr(args, split)
            edit_count = args.edited if split == "test" else getattr(args, "edited_" + split, 0)
            seed = case_seed * 100003 + split_id * 1009 + size
            pool = generate_query_set(graph, size, "dense", count + max(args.edited, edit_count) + 16, seed,
                                      max_attempts=30000)
            chosen = []
            for row in pool:
                key = fingerprint(row.graph)
                if key not in seen:
                    seen.add(key)
                    chosen.append(row)
            if len(chosen) < count + edit_count:
                raise ValueError(f"Insufficient queries for {split}/{size}")
            for query in chosen[:count]:
                yield split, Case(query.graph, tuple(query.origin), fingerprint(query.graph), f"{size}/walk")
            if edit_count:
                rng = Random(seed)
                edits = 0
                for query in chosen[count:]:
                    if edits == edit_count:
                        break
                    edges = set(query.graph.edges())
                    missing = [e for e in combinations(range(size), 2) if e not in edges]
                    if len(missing) < args.added_edges:
                        continue
                    edges.update(rng.sample(missing, args.added_edges))
                    edited = Graph.from_edges(size, sorted(edges), query.graph.labels)
                    key = fingerprint(edited)
                    if key not in seen:
                        seen.add(key)
                        yield split, Case(edited, (), key, f"{size}/edited")
                        edits += 1
                if edits != edit_count:
                    raise ValueError(f"Insufficient distinct edited queries for size {size}")


def space_for(case, index):
    return SearchSpace(case.query, index.graph, index.filter(case.query), range(case.query.n))


def perturb(problem, origin, rng):
    mapping = list(origin)
    used = set(origin)
    size = rng.randint(2, 4)
    scope = [rng.randrange(len(mapping))]
    while len(scope) < size:
        border = sorted(set().union(*(problem.neighbors[u] for u in scope)) - set(scope))
        if not border:
            break
        scope.append(rng.choice(border))
    for u in scope:
        old = mapping[u]
        options = problem.domains[u] - used
        if options:
            near = options & problem.target[old]
            mapping[u] = rng.choice(sorted(near or options))
            used.remove(old)
            used.add(mapping[u])
    return tuple(mapping)


def state_features(problem, mapping, broken, proposals):
    q = problem.space.q
    n = q.n
    hits = Counter(u for edge in broken for u in edge)
    scalars = [((len(problem.neighbors[u]) + 1) ** .5 / 4, hits[u] / max(1, len(problem.neighbors[u])),
                np.log1p(len(problem.domains[u])) / 8, np.log1p(problem.degree[mapping[u]]) / 8)
               for u in range(n)]
    relations = np.zeros((n + 1, n + 1), dtype=np.int64)
    np.fill_diagonal(relations, 1)
    relations[0, :] = relations[:, 0] = 4
    defects = set(broken)
    for u, v in problem.edges:
        relations[u + 1, v + 1] = relations[v + 1, u + 1] = 3 if (u, v) in defects else 2
    stats = []
    for scope in proposals:
        chosen = set(scope)
        stats.append((len(scope) / 5, sum(u in chosen or v in chosen for u, v in broken) / len(broken),
                      sum(u in chosen and v in chosen for u, v in broken) / len(broken)))
    return dict(images=mapping, labels=q.labels, scalars=scalars, relations=relations, groups=proposals, stats=stats)


def teacher(problem, mapping, effort=192):
    broken = problem.violations(mapping)
    if not broken:
        return None, mapping
    groups = problem.proposals(broken)
    weights, best, best_scope, best_score = [], None, (), 0.
    for scope in groups:
        result = problem.repair(mapping, scope, perf_counter() + .018, effort)
        if result.mapping is None:
            weights.append(0.)
            continue
        remaining = len(problem.violations(result.mapping))
        gain = len(broken) - remaining
        weight = max(0, gain) ** 1.5 / (1 + result.steps / 32) * (2 if remaining == 0 else 1)
        weights.append(weight)
        if weight > best_score:
            best, best_scope, best_score = result.mapping, scope, weight
    if best is None:
        return None, mapping
    result = state_features(problem, mapping, broken, groups)
    domains = problem.local_domains(mapping, best_scope)
    images = []
    for u in best_scope:
        candidates = sorted(domains[u], key=lambda v: (v != mapping[u], -problem.degree[v], v))[:32]
        if best[u] not in candidates:
            candidates.append(best[u])
        images.append((u, candidates, candidates.index(best[u])))
    result.update(weights=weights, teacher_scope=best_scope, teacher_images=images)
    return result, best


def collect(cases, index, seed):
    rng = Random(seed)
    rows, counts = [], Counter()
    for case in cases:
        problem = RepairProblem(space_for(case, index))
        start = problem.initial(perf_counter() + .08, case.query.n).mapping
        states = [("corrupt", perturb(problem, case.origin, rng)),
                  ("corrupt", perturb(problem, case.origin, rng))]
        if start is not None:
            states.append(("greedy", start))
        for source, mapping in states:
            counts[f"{source}_states"] += 1
            row, improved = teacher(problem, mapping)
            if row is not None:
                counts[f"{source}_positive"] += 1
                rows.append(row)
                if source == "greedy" and problem.violations(improved):
                    counts["greedy_continuations"] += 1
                    followup, _ = teacher(problem, improved)
                    if followup is not None:
                        rows.append(followup)
                        counts["greedy_continuation_positive"] += 1
    return rows, dict(counts)


def pack(rows, training=False, *, scalar_features=4):
    b = len(rows)
    n = max(len(row["images"]) for row in rows)
    k = max(len(row["groups"]) for row in rows)
    ids = np.zeros((b, n), dtype=np.int64)
    labels = np.zeros_like(ids)
    scalars = np.zeros((b, n, scalar_features), dtype=np.float32)
    relations = np.zeros((b, n + 1, n + 1), dtype=np.int64)
    keep = np.zeros((b, n + 1), dtype=bool)
    scopes = np.full((b, k, 5), -1, dtype=np.int64)
    stats = np.zeros((b, k, 3), dtype=np.float32)
    weights = np.zeros((b, k), dtype=np.float32)
    teacher_scope = np.full((b, 5), -1, dtype=np.int64)
    target_vertices = np.full((b, 5), -1, dtype=np.int64)
    candidates = np.full((b, 5, 33), -1, dtype=np.int64)
    answers = np.full((b, 5), -100, dtype=np.int64)
    for i, row in enumerate(rows):
        m = len(row["images"])
        count = len(row["groups"])
        ids[i, :m], labels[i, :m], scalars[i, :m] = row["images"], row["labels"], row["scalars"]
        relations[i, :m+1, :m+1] = row["relations"]
        keep[i, :m+1] = True
        if count:
            stats[i, :count] = row["stats"]
        for j, scope in enumerate(row["groups"]):
            scopes[i, j, :len(scope)] = scope
        if training:
            weights[i, :count] = row["weights"]
            teacher_scope[i, :len(row["teacher_scope"])] = row["teacher_scope"]
            for j, (u, pool, answer) in enumerate(row["teacher_images"]):
                target_vertices[i, j], candidates[i, j, :len(pool)], answers[i, j] = u, pool, answer
    arrays = (ids, labels, scalars, relations, keep, scopes, stats)
    if training:
        arrays += (weights, teacher_scope, target_vertices, candidates, answers)
    return tuple(torch.from_numpy(a) for a in arrays)


def fit(train_rows, val_rows, vectors, num_labels, epochs, seed):
    if not train_rows or not val_rows:
        raise ValueError("Need successful exact teaching examples in both splits")
    torch.manual_seed(seed)
    rng = Random(seed)
    model = RepairTransformer(num_labels)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0015, weight_decay=.005)
    val_batches = [pack(val_rows[i:i+24], True) for i in range(0, len(val_rows), 24)]

    def evaluate(batch):
        ids, labels, scalars, relations, keep, groups, stats, weights, scope, targets, candidates, answers = batch
        nodes, query = model.encode(vectors, ids, labels, scalars, relations, keep)
        scores = model.scope_scores(nodes, query, groups, stats)
        target = weights / weights.sum(1, keepdim=True)
        scope_loss = -(scores.log_softmax(1) * target).sum(1).mean()
        image_scores = model.candidate_scores(vectors, nodes, scope, targets, candidates)
        image_loss = F.cross_entropy(image_scores.flatten(0, 1), answers.flatten())
        best = weights.gather(1, scores.argmax(1, keepdim=True))
        agreement = (best / weights.amax(1, keepdim=True)).mean()
        return scope_loss + .35 * image_loss, agreement

    best, weights, trace = float("inf"), None, []
    for epoch in range(epochs):
        rng.shuffle(train_rows)
        model.train()
        for offset in range(0, len(train_rows), 24):
            loss, _ = evaluate(pack(train_rows[offset:offset+24], True))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            metrics = [evaluate(batch) for batch in val_batches]
        loss = float(np.mean([a.item() for a, _ in metrics]))
        agreement = float(np.mean([b.item() for _, b in metrics]))
        trace.append(dict(epoch=epoch+1, validation_loss=loss, teacher_utility_ratio=agreement))
        if loss < best:
            best = loss
            weights = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(weights)
    return model.eval(), trace


class NeuralMoves:
    def __init__(self, model, vectors):
        self.model, self.vectors = model, vectors
        self.keys = model.image_key(vectors).detach().numpy()

    @torch.inference_mode()
    def order_scopes(self, problem, mapping, broken, proposals):
        data = state_features(problem, mapping, broken, proposals)
        ids, labels, scalars, relations, keep, groups, stats = pack([data])
        nodes, query = self.model.encode(self.vectors, ids, labels, scalars, relations, keep)
        scores = self.model.scope_scores(nodes, query, groups, stats)[0]
        order = torch.argsort(-scores, stable=True).tolist()
        return [proposals[i] for i in order], nodes

    @torch.inference_mode()
    def order_images(self, nodes, scope):
        chosen = torch.tensor([scope], dtype=torch.long)
        context = self.model.candidate_context(nodes, chosen, torch.arange(nodes.shape[1])[None])[0].numpy()

        def order(u, candidates):
            head, tail = candidates[:64], candidates[64:]
            scores = self.keys[head] @ context[u]
            return [head[i] for i in np.argsort(-scores, kind="stable")] + tail

        return order


class Hint:
    def __init__(self, embedding):
        self.embedding = embedding

    def __call__(self, _depth, u, _prefix, candidates):
        preferred = self.embedding[u]
        if preferred in candidates:
            return [preferred, *(v for v in candidates if v != preferred)]
        return candidates


def attempt_repair(space, mode, deadline, args, learned):
    problem = RepairProblem(space)
    stats = Counter(repair_calls=0, repair_steps=0, accepted_moves=0, model_calls=0)
    start = problem.initial(deadline, args.steps)
    stats["initial_steps"] = start.steps
    mapping = start.mapping
    if mapping is None:
        return None, False, stats
    broken = problem.violations(mapping)
    stats["initial_violations"] = len(broken)
    rounds = 0 if mode == "greedy-hint" else args.rounds
    total_budget = min(args.steps - start.steps, args.repair_steps)
    for _ in range(rounds):
        if not broken or perf_counter() >= deadline or stats["repair_steps"] >= total_budget:
            break
        proposals = problem.proposals(broken, single=mode == "single")
        if not proposals:
            break
        nodes = None
        if mode.startswith("transformer"):
            proposals, nodes = learned.order_scopes(problem, mapping, broken, proposals)
            stats["model_calls"] += 1
        for scope in proposals:
            budget = min(args.scope_steps, total_budget - stats["repair_steps"])
            if budget <= 0 or perf_counter() >= deadline:
                break
            rank = learned.order_images(nodes, scope) if mode == "transformer-rank" else None
            result = problem.repair(mapping, scope, deadline, budget, rank)
            stats["repair_calls"] += 1
            stats["repair_steps"] += result.steps
            if result.mapping is not None:
                defects = problem.violations(result.mapping)
                if len(defects) < len(broken):
                    mapping, broken = result.mapping, defects
                    stats["accepted_moves"] += 1
                    break
        else:
            break
        if not broken:
            break
    stats["remaining_violations"] = len(broken)
    return mapping, not broken, stats


def trial(space, index, mode, args, learned, neugn, value_policy=None):
    started = perf_counter()
    deadline = started + args.seconds
    repair_seconds = 0.
    stats, order = {}, None
    repair_solved = False
    uses_value_moves = mode in ("value-heuristic", "value-net")
    if uses_value_moves or mode in ("greedy-hint", "single", "block", "transformer", "transformer-rank"):
        repair_deadline = min(deadline, started + args.repair_ms / 1000)
        if uses_value_moves:
            mapping, repair_solved, stats = value_policy.attempt(space, mode, repair_deadline, args)
        else:
            mapping, repair_solved, stats = attempt_repair(space, mode, repair_deadline, args, learned)
        repair_seconds = perf_counter() - started
        if repair_solved:
            result = dict(outcome="sat", embedding=mapping, steps=0, fms=0)
        elif mapping is not None:
            order = Hint(mapping)
    if mode == "neugn":
        order = NeuGNReorder(neugn, space.q, max_depth=args.neugn_depth, domain_only=True)
    if not repair_solved:
        left = deadline - perf_counter()
        work = args.steps - stats.get("initial_steps", 0) - stats.get("repair_steps", 0)
        if left <= 0 or work <= 0:
            result = dict(outcome="timeout" if left <= 0 else "step_limit", embedding=None, steps=0, fms=None)
        else:
            limits = SimpleNamespace(seconds=left, budget=work)
            result = bit_search(space, index, limits, backjump=True,
                                degree_order=not uses_value_moves and mode != "adaptive-support",
                                reorder=order)
    elapsed = perf_counter() - started
    embedding = result.pop("embedding")
    if result["outcome"] == "sat" and not RepairProblem(space).valid(embedding):
        raise AssertionError("Invalid exact embedding")
    if elapsed > args.seconds and result["outcome"] in ("sat", "unsat"):
        result.update(outcome="timeout", fms=None)
    work = result["steps"] + stats.get("initial_steps", 0) + stats.get("repair_steps", 0)
    fms = work if result["outcome"] == "sat" else None
    return (result | stats | dict(seconds=elapsed, dfs_steps=result["steps"], steps=work, fms=fms,
                                  repair_seconds=repair_seconds, repair_solved=repair_solved,
                                  neugn_calls=order.calls if mode == "neugn" else 0,
                                  neugn_seconds=order.seconds if mode == "neugn" else 0.))


def benchmark(cases, nlf, args, learned, neugn, value_policy=None):
    rng = Random(args.seed)
    indices = {mode: LabelBitsets(nlf.graph) for mode in args.modes}
    for query_number, case in enumerate(cases, 1):
        space = space_for(case, nlf)
        for repeat in range(args.repeats):
            modes = list(args.modes)
            rng.shuffle(modes)
            outcomes = set()
            for mode in modes:
                result = trial(space, indices[mode], mode, args, learned, neugn, value_policy)
                outcomes.add(result["outcome"])
                if case.origin and result["outcome"] == "unsat":
                    raise AssertionError("The query origin is a known witness")
                yield (dict(query=case.key, group=case.group, repeat=repeat, mode=mode, deadline=args.seconds)
                       | result)
            if {"sat", "unsat"} <= outcomes:
                raise AssertionError("Exact solvers disagreed")
        if getattr(args, "show_progress", False) and (query_number % 12 == 0 or query_number == len(cases)):
            print(f"Benchmarked {query_number}/{len(cases)} queries", flush=True)


def audit_scopes(cases, index, args, learned):
    """Probe every proposed first move with the same exact local budget."""
    for case in cases:
        problem = RepairProblem(space_for(case, index))
        mapping = problem.initial(perf_counter() + .25, case.query.n).mapping
        if mapping is None:
            yield dict(query=case.key, group=case.group, start=False)
            continue
        broken = problem.violations(mapping)
        proposals = problem.proposals(broken) if broken else []
        ranked = learned.order_scopes(problem, mapping, broken, proposals)[0] if proposals else []
        gains = {}
        empty_boundary = 0
        for proposal in proposals:
            if not all(problem.local_domains(mapping, proposal).values()):
                empty_boundary += 1
                gains[proposal] = 0
                continue
            result = problem.repair(mapping, proposal, perf_counter() + .1, args.scope_steps)
            gains[proposal] = len(broken) - len(problem.violations(result.mapping)) if result.mapping else 0
        yield dict(query=case.key, group=case.group, start=True, initial_violations=len(broken),
                   proposals=len(proposals), empty_boundary=empty_boundary, max_gain=max(gains.values(), default=0),
                   heuristic_top_gain=gains[proposals[0]] if proposals else 0,
                   transformer_top_gain=gains[ranked[0]] if ranked else 0)


def run(args):
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    graph = load("wikics")
    digest = fingerprint(graph)
    index = NLFIndex(graph)
    cases = {name: [] for name in SPLITS}
    for split, case in banks(graph, args):
        cases[split].append(case)
    vocab = int(graph.labels.max()) + 1
    settings = dict(**vars(args), graph="wikics", target_fingerprint=digest, target_vertices=graph.n,
                    target_edges=graph.m, python=python_version(), torch=torch.__version__, threads=1,
                    counts={s: dict(Counter(c.group for c in bank)) for s, bank in cases.items()})
    (args.out / "settings.json").write_text(json.dumps(settings, default=str, indent=2) + "\n")
    queries = [dict(query=c.key, group=c.group, labels=c.query.labels.tolist(), edges=list(c.query.edges()))
               for c in cases["test"]]
    encoded = ",\n".join("  " + json.dumps(query, separators=(",", ":")) for query in queries)
    (args.out / "test-queries.json").write_text("[\n" + encoded + "\n]\n")
    if args.repair_checkpoint:
        checkpoint = torch.load(args.repair_checkpoint, map_location="cpu", weights_only=True)
        if checkpoint["graph"] != digest:
            raise ValueError("Repair weights belong to a different target graph")
        vectors = checkpoint["vectors"]
        model = RepairTransformer(vocab)
        model.load_state_dict(checkpoint["model"])
        model.eval()
        with args.repair_checkpoint.open("rb") as stream:
            settings["repair_checkpoint_sha256"] = file_digest(stream, "sha256").hexdigest()
    else:
        started = perf_counter()
        vectors, pretrain = pretrain_vectors(graph, args.pretrain_steps, args.seed)
        vector_seconds = perf_counter() - started
        started = perf_counter()
        train_rows, train_info = collect(cases["train"], index, args.seed)
        val_rows, val_info = collect(cases["validation"], index, args.seed + 1)
        teacher_seconds = perf_counter() - started
        print(f"Teacher data {len(train_rows)} training and {len(val_rows)} validation states", flush=True)
        started = perf_counter()
        model, trace = fit(train_rows, val_rows, vectors, vocab, args.epochs, args.seed)
        training = dict(graph_vector_seconds=vector_seconds, teacher_seconds=teacher_seconds,
                        transformer_seconds=perf_counter()-started, pretraining_loss=pretrain,
                        train=train_info, validation=val_info, trace=trace)
        (args.out / "training.json").write_text(json.dumps(training, indent=2) + "\n")
        torch.save(dict(model=model.state_dict(), vectors=vectors, graph=digest), args.out / "repair.pt")
        print(f"Saved repaired-mapping model to {args.out / 'repair.pt'}", flush=True)
    if args.train_only:
        return
    learned = NeuralMoves(model, vectors)
    neugn = None
    if "neugn" in args.modes:
        neugn = load_model(args.neugn_checkpoint, "cpu").eval()
        if (neugn.cfg.num_g, neugn.cfg.num_labels) != (graph.n, vocab):
            raise ValueError("NeuGN vocabulary differs from WikiCS")
        with args.neugn_checkpoint.open("rb") as stream:
            digest = file_digest(stream, "sha256").hexdigest()
        settings["neugn"] = dict(config=neugn.cfg.to_dict(), checkpoint_sha256=digest)
    (args.out / "settings.json").write_text(json.dumps(settings, default=str, indent=2) + "\n")
    rows = list(benchmark(cases["test"], index, args, learned, neugn))
    store_rows(args.out / "records.jsonl.gz", rows)
    pairs = [(m, "adaptive") for m in args.modes if m != "adaptive"]
    pairs += [(m, "block") for m in ("transformer", "transformer-rank") if m in args.modes and "block" in args.modes]
    summary = paired_report(rows, pairs)
    for mode, metrics in summary["modes"].items():
        selected = [r for r in rows if r["mode"] == mode]
        metrics["median_ms"] = 1000 * median(r["seconds"] for r in selected)
        for key in ("repair_seconds", "repair_solved", "initial_steps", "repair_steps", "dfs_steps", "repair_calls",
                    "accepted_moves", "model_calls", "neugn_calls", "neugn_seconds"):
            metrics[key] = sum(r.get(key, 0) for r in selected)
    fms_rows = [dict(r, mode="off" if r["mode"] == "adaptive" else r["mode"]) for r in rows]
    (args.out / "fms.json").write_text(json.dumps(proof_step_report(fms_rows, args.steps), indent=2) + "\n")
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if args.audit_scopes:
        store_rows(args.out / "scope-audit.jsonl.gz", audit_scopes(cases["test"], index, args, learned))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--repair-checkpoint", type=Path)
    parser.add_argument("--neugn-checkpoint", type=Path)
    parser.add_argument("--train-only", action="store_true")
    parser.add_argument("--audit-scopes", action="store_true")
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    parser.add_argument("--sizes", nargs="+", type=int, default=(24, 32, 40))
    parser.add_argument("--seconds", type=float, default=.25)
    parser.add_argument("--repair-ms", type=float, default=20.)
    for name, default in dict(train=36, validation=10, test=14, edited=6, added_edges=2, seed=27321,
                              test_seed=None, epochs=24,
                              pretrain_steps=80, repeats=2, steps=30000, rounds=5, repair_steps=900,
                              scope_steps=144, neugn_depth=10).items():
        parser.add_argument(f"--{name.replace('_', '-')}", type=int, default=default)
    args = parser.parse_args()
    if min(args.train, args.validation, args.test, args.epochs, args.pretrain_steps, args.repeats, args.steps, args.added_edges,
           args.rounds, args.repair_steps, args.scope_steps, args.seconds, args.repair_ms) <= 0:
        parser.error("Use positive counts and budgets")
    if args.edited < 0 or min(args.sizes) < 3 or args.neugn_depth < 0 or args.seed < 0:
        parser.error("Use nonnegative edit counts, seed and ranking depth, with query sizes of at least three")
    if "adaptive" not in args.modes or len(set(args.modes)) != len(args.modes):
        parser.error("Choose distinct modes including adaptive")
    if not args.train_only and "neugn" in args.modes and not args.neugn_checkpoint:
        parser.error("Provide --neugn-checkpoint for the NeuGN control")
    run(args)


if __name__ == "__main__":
    main()
