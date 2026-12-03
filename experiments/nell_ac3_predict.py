"""Train separate AC-3 and branch-infeasibility classifiers on NELL."""

import argparse
import json
from collections import Counter
from itertools import islice
from math import isfinite, log1p
from pathlib import Path
from random import Random
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch
from tqdm import tqdm

from data.loaders import load
from experiments.gpu_selector import (dump, fit_model, mlp_scores, query_id, split_queries,
                                      transition_features)
from experiments.joint_search import indexed_space
from search.dynamic_dfs import dynamic_search
from search.enumerate import SearchSpace
from search.nlf_index import NLFIndex
from search.pruning import ResidualPruner


FEATURES = (
    "remaining_fraction", "log_query_size", "log_min_width", "log_max_width",
    "log_mean_width", "singleton_fraction", "log_removed", "log_largest_drop",
    "shrunk_fraction", "new_singleton_fraction", "residual_edges",
    "max_residual_degree", "log_min_edge_width_product", "log_edge_width_sum",
    "query_density", "log_assigned_vertex_initial_width", "assigned_vertex_degree",
    "log_mean_sampled_target_degree", "sampled_edge_support", "sampled_zero_support_fraction",
    "residual_vertices",
)
VIEWS = {
    "residual": (*range(2, 6), *range(10, 14), *range(17, 21)),
    "context": tuple(range(len(FEATURES))),
}
TARGETS = ("ac3_conflict", "branch_unsat")


def state_features(space, domains, parent):
    widths = {u: len(d) for u, d in domains.items()}
    adjacency = space.q.adj_set
    edges = [(u, v) for u in domains for v in adjacency[u] & widths.keys() if u < v]
    products = [widths[u] * widths[v] for u, v in edges]
    sample = {u: tuple(islice(domain, 4)) for u, domain in domains.items()}
    data_degree = [int(space.g.degree[v]) for images in sample.values() for v in images]
    # Bound adjacency probes. These are features only, never used as proofs.
    ordered = sorted(edges, key=lambda edge: (widths[edge[0]] * widths[edge[1]], edge))[:8]
    supports = [sum(b in space.g.adj_set[a] for a in sample[u] for b in sample[v]) /
                (len(sample[u]) * len(sample[v])) for u, v in ordered]
    assigned, = parent.keys() - domains.keys()
    features = transition_features(space, domains, parent)
    return [*features, len(edges), max(len(adjacency[u] & widths.keys()) for u in widths),
            log1p(min(products, default=0)), log1p(sum(products)),
            2 * space.q.m / (space.q.n * (space.q.n - 1)),
            log1p(len(space.cand_set[assigned])), int(space.q.degree[assigned]),
            log1p(sum(data_degree) / len(data_degree)), sum(supports) / max(1, len(supports)),
            supports.count(0.) / max(1, len(supports)), len(domains)]


def label_branch(space, pruner, domains, budget):
    reduced = domains.copy()
    start = perf_counter()
    consistent = pruner.check_arcs(reduced)
    arc_seconds = perf_counter() - start
    base = dict(ac3_conflict=not consistent, ac3_seconds=arc_seconds)
    if not consistent:
        return dict(**base, branch_unsat=True, branch_outcome="ac3_conflict",
                    residual_steps=0, residual_seconds=0.)
    vertices = sorted(reduced)
    residual = SearchSpace(
        space.q.induced_subgraph(vertices), space.g,
        [np.fromiter(reduced[u], dtype=np.int64, count=len(reduced[u])) for u in vertices],
        list(range(len(vertices))),
    )
    result = dynamic_search(residual, budget, False)
    outcome = result["outcome"]
    label = True if outcome == "unsat" else False if outcome == "sat" else None
    return dict(**base, branch_unsat=label, branch_outcome=outcome,
                residual_steps=result["steps"], residual_seconds=result["seconds"])


def collect(items, split, index, args):
    rng = Random(args.seed)
    exploration_rng = Random(args.seed + 1)
    search_budget = SimpleNamespace(seconds=args.trace_seconds, budget=args.trace_steps)
    branch_budget = SimpleNamespace(seconds=args.branch_seconds, budget=args.branch_steps)
    with (args.out / f"{split}_labels.jsonl").open("w", buffering=1) as out:
        for item in tqdm(items, desc=f"Label {split}"):
            space = indexed_space(item[-1].graph, index)
            pruner = ResidualPruner(space, "forward")
            encode = None
            if args.model == "transformer":
                from experiments.nell_ac3_transformer import vertex_encoding

                encode = vertex_encoding(space)
            traces = ("ranked", "shuffled") if split == "train" else ("ranked",)
            for trace in traces:
                pools, seen = {}, Counter()

                def observe(domains, depth, step, parent, mapping=None):
                    if depth > args.max_depth:
                        return
                    seen[depth] += 1
                    pool = pools.setdefault(depth, [])
                    k = len(pool) if len(pool) < args.samples_per_depth else rng.randrange(seen[depth])
                    if k < args.samples_per_depth:
                        tick = perf_counter()
                        inputs = state_features(space, domains, parent)
                        graph_inputs = encode(domains, parent, mapping) if encode else {}
                        row = (step, domains, inputs, perf_counter() - tick, graph_inputs)
                        if k == len(pool):
                            pool.append(row)
                        else:
                            pool[k] = row

                # Training explores more siblings. Validation and test stop at the first match.
                dynamic_search(space, search_budget, False, count_matches=split == "train",
                               observe=observe, observe_parent=True,
                               observe_mapping=encode is not None,
                               candidate_rng=exploration_rng if trace == "shuffled" else None)
                for depth, pool in sorted(pools.items()):
                    for step, domains, inputs, feature_seconds, graph_inputs in sorted(
                            pool, key=lambda row: row[0]):
                        verdict = label_branch(space, pruner, domains, branch_budget)
                        print(json.dumps(dict(query=query_id(item), depth=depth, step=step, trace=trace,
                                              features=inputs, feature_seconds=feature_seconds,
                                              **graph_inputs, **verdict)), file=out)


def train_models(rows, target, view, args, log):
    from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier

    columns = VIEWS[view]
    train = [(r["query"], [r["features"][i] for i in columns], float(r[target]))
             for r in rows if r[target] is not None]
    if len({row[2] for row in train}) < 2:
        return {}
    _, features, labels = zip(*train)
    x, y = np.asarray(features, dtype=np.float32), np.asarray(labels, dtype=np.int64)
    counts = np.bincount(y, minlength=2)
    sample_weights = len(y) / (2 * counts[y])
    models = {
        "forest": ExtraTreesClassifier(n_estimators=32, max_depth=5, min_samples_leaf=4,
                                       n_jobs=args.workers, random_state=args.seed),
        "boosting": HistGradientBoostingClassifier(max_iter=60, max_leaf_nodes=15,
                                                   min_samples_leaf=8, random_state=args.seed),
    }
    for model in models.values():
        model.fit(x, y, sample_weight=sample_weights)
    models["mlp"] = fit_model(train, [], args, "nell", f"{target}_{view}", log, binary=True)
    return models


def scores(model, rows, view):
    matrix = np.asarray([r["features"] for r in rows], dtype=np.float32)[:, VIEWS[view]]
    return mlp_scores(model, matrix) if isinstance(model, tuple) else model.predict_proba(matrix)[:, 1]


def threshold_stats(rows, target, accepted):
    selected = [r for r, flag in zip(rows, accepted, strict=True) if flag]
    positives = sum(r[target] is True for r in selected)
    known_negatives = sum(r[target] is False for r in selected)
    unknown = len(selected) - positives - known_negatives
    ac3_open = [r for r in selected if not r["ac3_conflict"]]
    extra_proofs = sum(r["branch_unsat"] is True for r in ac3_open)
    return dict(predicted=len(selected), positive=positives, negative=known_negatives, unknown=unknown,
                precision_lower=positives / len(selected) if selected else None,
                recall=positives / max(1, sum(r[target] is True for r in rows)),
                ac3_open=len(ac3_open), ac3_open_unsat=extra_proofs,
                ac3_open_unknown=sum(r["branch_unsat"] is None for r in ac3_open),
                ac3_open_unsat_precision_lower=extra_proofs / len(ac3_open) if ac3_open else None,
                has_solution=sum(r["branch_unsat"] is False for r in selected))


def select_thresholds(rows, target, values, min_predictions):
    order = np.argsort(-values, kind="stable")
    sorted_scores = values[order]
    hits = np.cumsum([rows[i][target] is True for i in order])
    ends = np.flatnonzero(np.r_[sorted_scores[:-1] != sorted_scores[1:], True])
    thresholds = {}
    for precision in (.90, .95, .99, 1.):
        eligible = [i for i in ends if i + 1 >= min_predictions and hits[i] / (i + 1) >= precision]
        thresholds[str(precision)] = float(sorted_scores[eligible[-1]]) if eligible else None
    return thresholds


def evaluate(train, validation, test, args):
    import joblib
    from sklearn.metrics import average_precision_score

    results = {}
    with ((args.out / "training.jsonl").open("w", buffering=1) as log,
          (args.out / "test_scores.jsonl").open("w", buffering=1) as score_log):
        for target in TARGETS:
            for view in VIEWS:
                for name, model in train_models(train, target, view, args, log).items():
                    key = f"{target}_{view}_{name}"
                    val_scores, test_scores = scores(model, validation, view), scores(model, test, view)
                    cutoffs = select_thresholds(validation, target, val_scores, args.min_predictions)
                    for rate in (.01, .05, .10):
                        cutoffs[f"top_{rate:g}"] = float(np.quantile(val_scores, 1 - rate))
                    result = {}
                    for level, cutoff in cutoffs.items():
                        validation_mask = val_scores >= cutoff if cutoff is not None else np.zeros(len(validation), bool)
                        test_mask = test_scores >= cutoff if cutoff is not None else np.zeros(len(test), bool)
                        result[level] = dict(threshold=cutoff,
                                             validation=threshold_stats(validation, target, validation_mask),
                                             test=threshold_stats(test, target, test_mask))
                    observed = [i for i, r in enumerate(test) if r[target] is not None]
                    labels = [test[i][target] for i in observed]
                    ap = float(average_precision_score(labels, test_scores[observed])) if any(labels) else None
                    single_state_us = []
                    for state in Random(args.seed).sample(test, min(len(test), 128)):
                        tick = perf_counter()
                        scores(model, [state], view)
                        single_state_us.append(1e6 * (perf_counter() - tick))
                    results[key] = dict(test_ap_known=ap, thresholds=result,
                                        scoring_p50_us=float(np.median(single_state_us)),
                                        scoring_p95_us=float(np.quantile(single_state_us, .95)))
                    joblib.dump(model, args.out / f"{key}.joblib")
                    for record, score in zip(test, test_scores, strict=True):
                        print(json.dumps(dict(model=key, query=record["query"], depth=record["depth"],
                                              step=record["step"], score=float(score))), file=score_log)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph", choices=("nell_planetoid",), default="nell_planetoid")
    parser.add_argument("--model", choices=("light", "transformer"), default="light")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--transformer-epochs", type=int, default=30)
    parser.add_argument("--transformer-batch", type=int, default=128)
    parser.add_argument("--query-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sizes", type=int, nargs="+", default=(16, 24, 32))
    for key, default in dict(train_queries=60, validation_queries=12, queries=60, max_depth=10,
                             samples_per_depth=8, trace_steps=3000, branch_steps=5000,
                             selector_epochs=30, min_predictions=10, workers=1, seed=19).items():
        parser.add_argument("--" + key.replace("_", "-"), type=int, default=default)
    parser.add_argument("--trace-seconds", type=float, default=1.)
    parser.add_argument("--branch-seconds", type=float, default=.05)
    args = parser.parse_args()
    if any(getattr(args, key) < 1 for key in ("train_queries", "validation_queries", "queries",
            "max_depth", "samples_per_depth", "trace_steps", "branch_steps", "selector_epochs",
            "min_predictions", "workers", "transformer_epochs", "transformer_batch")) or not all(
            isfinite(seconds) and seconds > 0 for seconds in (args.trace_seconds, args.branch_seconds)):
        parser.error("Counts and budgets must be positive")
    if args.model == "transformer" and args.max_depth > 10:
        parser.error("Transformer states are limited to depth 10")
    if args.model == "transformer" and args.device.startswith("cuda"):
        torch.empty(1, device=args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        parser.error("--out must be empty")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    sets = split_queries(args)
    index = NLFIndex(load(args.graph))
    dump(args.out / "manifest.json", dict(params=vars(args), features=FEATURES, views=VIEWS,
                                         splits={k: [query_id(i) for i in v] for k, v in sets.items()}))
    for split, items in sets.items():
        collect(items, split, index, args)
    if args.model == "transformer":
        from experiments.nell_ac3_transformer import train_transformer

        train_transformer(sets, int(index.graph.labels.max()) + 1, args)
        print(args.out / "summary.json", flush=True)
        return
    labels = {k: [json.loads(line) for line in (args.out / f"{k}_labels.jsonl").open()] for k in sets}
    if any(not rows for rows in labels.values()):
        raise ValueError("A split contains no sampled states")
    counts = {k: dict(Counter(row["branch_outcome"] for row in rows)) for k, rows in labels.items()}
    timings = {key: {phase: float(np.median([r[phase] for r in rows]))
                     for phase in ("feature_seconds", "ac3_seconds", "residual_seconds")}
               for key, rows in labels.items()}
    dump(args.out / "summary.json", dict(counts=counts, median_seconds=timings,
                                        models=evaluate(**labels, args=args)))
    print(args.out / "summary.json", flush=True)


if __name__ == "__main__":
    main()
