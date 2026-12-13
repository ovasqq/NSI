"""Compare when to call a fixed exact check before the first embedding."""

import argparse
from collections import Counter, defaultdict, deque
from copy import copy
import json
from pathlib import Path
from random import Random
from statistics import median
from time import perf_counter

import numpy as np
import torch

from data.loaders import load
from experiments.gpu_selector import dump, indexed_space, query_id, vertex_features
from experiments.nell_frontier import Kernel, explore
from experiments.proof_selector import RANKERS, emit, is_embedding, query_pool, summarize
from experiments.residual_policy import fit_cost_ensemble
from models.joint_dfs import Inference, JointModel
from models.pruning_controller import checkpoint_digest
from search.check_gates import (FAMILIES, GATE_FEATURES, HYBRID, LEARNED, RULES, CheckTiming, fixed_check,
                                gate_features, opportunity, score_model, strong_event)
from search.nlf_index import NLFIndex
from train.train_neugn import load_model


def collect(space, kernel, args, key, ranker):
    """Label sampled baseline decisions after the search, outside the timed branches."""
    rng = Random(f"{args.seed}/{key}/{ranker}")
    pool = []
    seen = 0

    def observe(node, step, search_work):
        nonlocal seen
        if step <= space.q.n or len(node.domains) < 2:
            return None
        seen += 1
        i = len(pool) if len(pool) < args.samples else rng.randrange(seen)
        if i >= args.samples:
            return None
        row = dict(node=node, step=step)
        if i == len(pool):
            pool.append(row)
        else:
            pool[i] = row

        def finish(end_step, end_work, complete):
            row.update(saved_steps=end_step - step, saved_us=1e6 * (end_work - search_work),
                       censored=not complete)
        return finish

    result = explore(kernel, "base", None, [("expand", kernel.root)], deque(), args.trace_steps,
                     args.trace_seconds, branch_observer=observe)
    for row in pool:
        node = row.pop("node")
        d, parent = node.domains, node.parent
        x = gate_features(d, parent, node.depth, row.pop("step"))
        for family in args.families:
            task = opportunity(family, d, parent)
            if task is None:
                continue
            costs = []
            for _ in range(3):
                tick = perf_counter()
                proof, selected = fixed_check(space, family, d, parent, task, args.check_work)
                costs.append(1e6 * (perf_counter() - tick))
            cut = proof is not None
            if cut and row["censored"] and result["outcome"] == "sat":
                raise AssertionError(f"Check rejected an ancestor of the first embedding on {key}/{ranker}")
            yield dict(**row, features=x, query=key, ranker=ranker, family=family, selected=selected,
                       strong=strong_event(family, d, parent, task), cut=cut, cost_us=median(costs))


def payoff(row, cap):
    return (min(row["saved_us"], cap) if row["cut"] else 0.) - row["cost_us"]


def fit_one(rows, validation, mode, cap):
    x = np.asarray([r["features"] for r in rows])
    y = np.asarray([float(r["cut"]) if mode == "learned_yield" else payoff(r, cap) for r in rows])
    bias, stumps = fit_cost_ensemble(x, np.column_stack((np.zeros(len(y)), -y)),
                                    rounds=8, min_leaf=20, learning_rate=.35)
    model = dict(bias=-bias[0], stumps=[(c, t, -l[0], -r[0]) for c, t, l, r in stumps])
    values = np.asarray([score_model(model, r["features"]) for r in validation])
    rewards = np.asarray([payoff(r, cap) for r in validation])
    counts = Counter((r["query"], r["ranker"]) for r in validation)
    weights = np.asarray([1 / counts[r["query"], r["ranker"]] for r in validation])
    never = model["bias"] + sum(max(l, r) for _, _, l, r in model["stumps"]) + 1.
    thresholds = [*np.quantile(values, np.linspace(0., 1., 21)), never]
    model["threshold"] = float(max(thresholds, key=lambda t: (
        (rewards[values >= t] * weights[values >= t]).sum(), t)))
    return model


def train_models(train, validation, families):
    models = {}
    for family in families:
        fit = [r for r in train if r["family"] == family]
        val = [r for r in validation if r["family"] == family]
        savings = [r["saved_us"] for r in fit if r["cut"]]
        if not fit or not val:
            raise ValueError(f"No fit or validation opportunities for {family}")
        cap = float(np.quantile(savings, .95)) if savings else 0.
        models[family] = dict(cap_us=cap, **{m: fit_one(fit, val, m, cap) for m in LEARNED})
    return models


def average_precision(rows, target, scores):
    known = [i for i, row in enumerate(rows) if row[target] is not None]
    ranked = sorted(known, key=lambda i: scores[i], reverse=True)
    positives = sum(rows[i][target] is True for i in ranked)
    if not positives:
        return None
    hits, last_hits, result = 0, 0, 0.
    for j, i in enumerate(ranked):
        hits += rows[i][target] is True
        if j + 1 == len(ranked) or scores[i] != scores[ranked[j + 1]]:
            result += (hits - last_hits) * hits / (j + 1)
            last_hits = hits
    return result / positives


def trace_metrics(rows, models):
    groups = defaultdict(list)
    for r in rows:
        groups[r["family"], r["ranker"]].append(r)
    out = {}
    for (family, ranker), samples in groups.items():
        config = models[family]
        values = np.asarray([payoff(r, config["cap_us"]) for r in samples])
        selected = dict(always=list(range(len(samples))), strong=[i for i, r in enumerate(samples) if r["strong"]])
        precision = {}
        for mode in LEARNED:
            scores = [score_model(config[mode], r["features"]) for r in samples]
            precision[mode] = average_precision(samples, "cut", scores)
            selected[mode] = [i for i, score in enumerate(scores) if score >= config[mode]["threshold"]]
            selected[f"{mode}_at_strong_rate"] = sorted(
                range(len(samples)), key=scores.__getitem__, reverse=True
            )[:len(selected["strong"])]
        out[f"{family}/{ranker}"] = dict(
            samples=len(samples), cuts=sum(r["cut"] for r in samples),
            censored_cuts=sum(r["cut"] and r["censored"] for r in samples),
            no_proposal=sum(r["selected"] is None for r in samples),
            average_precision=precision, policies={
                name: dict(calls=len(ids), cuts=sum(samples[i]["cut"] for i in ids),
                           sum_capped_payoff_us=float(values[ids].sum()))
                for name, ids in selected.items()
            },
        )
    return out


def online_summary(rows, seconds):
    """A miss pays the full time budget even when it hit the step limit sooner."""
    result = summarize(rows)
    groups = defaultdict(dict)
    for r in rows:
        time = min(seconds, r["seconds"]) if r["outcome"] == "sat" else seconds
        groups[r["ranker"], r["mode"]][r["query"], r["repeat"]] = time
    for (ranker, mode), times in groups.items():
        reference = groups[ranker, "base"]
        gains = defaultdict(list)
        for key, time in times.items():
            gains[key[0]].append(1e3 * (reference[key] - time))
        values = np.asarray([np.mean(repeats) for repeats in gains.values()])
        rng = np.random.default_rng(190)
        ci = np.quantile(rng.choice(values, size=(1000, len(values))).mean(axis=1), [.025, .975])
        result[f"wall/{ranker}/{mode}"].update(
            restricted_mean_ms=float(1e3 * np.mean(list(times.values()))),
            restricted_base_mean_ms=float(1e3 * np.mean(list(reference.values()))),
            restricted_query_mean_gain_ms=float(values.mean()),
            restricted_bootstrap95_query_mean_gain_ms=ci.tolist(),
        )
    return result


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--graph", default="wikics")
    ap.add_argument("--nell-files", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--models", type=Path, help="Evaluate previously trained gates and frozen thresholds")
    ap.add_argument("--transfer-models", type=Path, help="Compare a second set of frozen gates on the same test queries")
    ap.add_argument("--checkpoint", type=Path)
    ap.add_argument("--mlp-checkpoint", type=Path)
    ap.add_argument("--device", default="cpu", help="Device for the frozen NeuGN ranker")
    ap.add_argument("--rankers", nargs="+", choices=RANKERS, default=("dfs", "neugn", "mlp"))
    ap.add_argument("--fit-rankers", nargs="+", choices=RANKERS, default=("dfs", "neugn"))
    ap.add_argument("--families", nargs="+", choices=FAMILIES, default=FAMILIES)
    ap.add_argument("--modes", nargs="+", choices=(*RULES, *LEARNED, HYBRID), default=(*RULES, *LEARNED, HYBRID))
    ap.add_argument("--sizes", nargs="+", type=int, default=(16, 24, 32))
    ap.add_argument("--densities", nargs="+", choices=("dense", "sparse"), default=("dense", "sparse"))
    ap.add_argument("--trace-seconds", type=float, default=.22)
    ap.add_argument("--seconds", type=float, default=.4)
    ap.add_argument("--fraction", type=float, default=.1)
    for name, default in dict(train_queries=12, validation_queries=6, queries=12,
                              repeats=2, budget=12000, trace_steps=2500, samples=40,
                              spacing=4, check_work=4096, seed=96637).items():
        ap.add_argument("--" + name.replace("_", "-"), type=int, default=default)
    args = ap.parse_args()
    used = set(args.rankers) | (set(args.fit_rankers) if args.models is None else set())
    if "neugn" in used and args.checkpoint is None:
        ap.error("NeuGN requires --checkpoint")
    if "mlp" in used and args.mlp_checkpoint is None:
        ap.error("MLP requires --mlp-checkpoint")
    if args.nell_files is not None and args.graph != "nell_planetoid":
        ap.error("--nell-files requires --graph nell_planetoid")
    if (min(args.sizes) < 2 or min(args.queries, args.repeats, args.budget, args.trace_steps, args.samples,
                                  args.spacing, args.check_work) < 1 or args.seed < 0
            or not 0 < args.fraction < 1 or min(args.seconds, args.trace_seconds) <= 0
            or min(args.train_queries, args.validation_queries) < 0
            or (args.models is None and min(args.train_queries, args.validation_queries) < 1)):
        ap.error("Invalid split sizes or resource limits")
    if any(len(values) != len(set(values)) for values in (args.rankers, args.fit_rankers, args.families, args.modes,
                                                         args.sizes, args.densities)):
        ap.error("Rankers, families, sizes and densities cannot contain duplicates")
    return args


def main():
    args = parser()
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        raise ValueError("--out must be empty")
    torch.set_num_threads(1)
    if args.nell_files is not None:
        from data.nell import load_nell_planetoid_files

        graph = load_nell_planetoid_files(args.nell_files)
    else:
        graph = load(args.graph)
    holders = copy(args)
    holders.query_dir = None
    reserve = args.train_queries + args.validation_queries
    holders.train_queries = reserve
    training, test = query_pool(graph, holders)
    fit, validation = [], []
    for i, item in enumerate(training):
        (fit if i % reserve < args.train_queries else validation).append(item)
    index = NLFIndex(graph)
    teacher = mlp = data = None
    used = set(args.rankers) | (set(args.fit_rankers) if args.models is None else set())
    if "neugn" in used:
        teacher = load_model(args.checkpoint, args.device).eval().requires_grad_(False)
        if (teacher.cfg.num_g, teacher.cfg.num_labels) != (graph.n, int(graph.labels.max()) + 1):
            raise ValueError("Checkpoint graph vocabulary mismatch")
    if "mlp" in used:
        weights = torch.load(args.mlp_checkpoint, weights_only=True, map_location="cpu")
        model = JointModel(weights["state.weight"].shape[1], weights["rank.weight"].shape[0], 1)
        model.load_state_dict(weights)
        mlp, data = Inference.from_model(model), vertex_features(graph)

    def label(items, rankers, filename):
        rows = []
        with (args.out / filename).open("w", buffering=1) as stream:
            for item in items:
                space = indexed_space(item[-1].graph, index)
                for ranker in rankers:
                    kernel = Kernel(space, ranker, teacher, mlp, data, args.device)
                    for row in collect(space, kernel, args, query_id(item), ranker):
                        rows.append(row)
                        emit(stream, row)
        print(f"{filename}: {len(rows)} check opportunities", flush=True)
        return rows

    dump(args.out / "manifest.json", dict(
        params=vars(args), fit=[query_id(i) for i in fit],
        validation=[query_id(i) for i in validation], test=[query_id(i) for i in test],
        feature_names=GATE_FEATURES, graph=dict(vertices=graph.n, edges=graph.m),
        weights={str(p): checkpoint_digest(p) for p in (args.models, args.transfer_models, args.checkpoint,
                                                        args.mlp_checkpoint) if p},
    ))
    with torch.inference_mode():
        if args.models is None:
            train = label(fit, args.fit_rankers, "train.jsonl")
            val = label(validation, args.fit_rankers, "validation.jsonl")
            models = train_models(train, val, args.families)
        else:
            models = json.loads(args.models.read_text())
        dump(args.out / "models.json", models)
        held = label(test, args.rankers, "test.jsonl")
        dump(args.out / "offline.json", trace_metrics(held, models))
        transfer = json.loads(args.transfer_models.read_text()) if args.transfer_models else None
        if transfer is not None:
            dump(args.out / "offline_transfer.json", trace_metrics(held, transfer))
        arms = [(r, f, mode) for r in args.rankers for f in args.families for mode in args.modes
                if (f, mode) != ("forced", "strong") and (f == "pair" or mode not in ("topology", HYBRID))]
        if transfer is not None:
            arms.extend((r, f, mode + "_transfer") for r in args.rankers for f in args.families
                        for mode in LEARNED if mode in args.modes)
        arms.extend((r, None, "base") for r in args.rankers)
        rows = []
        with (args.out / "records.jsonl").open("w", buffering=1) as stream:
            for item in test:
                space = indexed_space(item[-1].graph, index)
                known_sat = is_embedding(space, item[-1].origin)
                for rep in range(args.repeats):
                    order = arms.copy()
                    Random(f"{args.seed}/{query_id(item)}/{rep}").shuffle(order)
                    for ranker, family, mode in order:
                        started = perf_counter()
                        kernel = Kernel(space, ranker, teacher, mlp, data, args.device)
                        gate_mode = mode.removesuffix("_transfer")
                        source = transfer if mode.endswith("_transfer") else models
                        model_name = "learned_gain" if gate_mode == HYBRID else gate_mode
                        selector = CheckTiming(
                            space, family, gate_mode, spacing=args.spacing, fraction=args.fraction,
                            work_limit=args.check_work, model=source[family].get(model_name),
                        ) if family is not None else None
                        setup = perf_counter() - started
                        row = explore(kernel, mode, None, [("expand", kernel.root)], deque(), args.budget,
                                      max(0., args.seconds - setup), proof_selector=selector)
                        row["seconds"] += setup
                        if row["outcome"] == "unsat" and known_sat:
                            raise AssertionError(f"Incorrect UNSAT for planted query {query_id(item)}")
                        if row["outcome"] == "sat" and not is_embedding(space, row["mapping"]):
                            raise AssertionError(f"Invalid first mapping for {query_id(item)}")
                        row.update(query=query_id(item), query_size=space.q.n, ranker=ranker, repeat=rep,
                                   family=family, mode=f"{family}.{mode}" if family else mode,
                                   budget_type="wall", setup_seconds=setup)
                        rows.append(row)
                        emit(stream, row)
    dump(args.out / "summary.json", online_summary(rows, args.seconds))
    print(args.out / "summary.json", flush=True)


if __name__ == "__main__":
    main()
