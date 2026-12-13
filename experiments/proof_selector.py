"""Paired first-match benchmark of residual proof selectors and frozen rankers."""

import argparse
from collections import Counter, defaultdict, deque
from dataclasses import replace
import json
from itertools import combinations
from pathlib import Path
from random import Random
from statistics import median
from time import perf_counter

import numpy as np
import torch

from data.loaders import load
from experiments.deep_pruning import fingerprint
from experiments.gpu_selector import dump, indexed_space, query_id, train_ranker, vertex_features
from experiments.nell_frontier import Kernel, explore
from models.joint_dfs import Inference, JointModel
from models.pruning_controller import checkpoint_digest
from queries.random_walk import Query, sample_query
from queries.storage import load_query_set
from search.graph import Graph
from search.nlf_index import NLFIndex
from search.selected_checks import ParityIndex, ProofSelector, bipartition
from train.train_neugn import load_model

DEFAULT_MODES = ("base", "exact_ac3", "event", "paced_classic", "paced", "watched", "replay", "backjump")
MODES = (*DEFAULT_MODES, "forced", "forced_chain", "forced_backjump", "screened", "suffix", "parity")
RANKERS = ("dfs", "dynamic", "neugn", "mlp")


def emit(file, row):
    file.write(json.dumps(row, separators=(",", ":")) + "\n")


class ExactAC3:
    @staticmethod
    def eligible(mode, kind, node):
        return kind == "decision" and len(node.domains) >= 4

    @staticmethod
    def decide(kernel, mode, kind, node, force):
        domains = node.domains.copy()
        start = perf_counter()
        viable = kernel.pruner.check_arcs(domains)
        return ("checked" if viable else "cut"), replace(node, domains=domains), {
            "checker_seconds": perf_counter() - start,
        }


def query_pool(graph, args):
    train, test = [], []
    seen = set()
    for size in args.sizes:
        for density in args.densities:
            count = args.train_queries + args.queries
            if args.query_dir:
                path = args.query_dir / f"size{size}_{density}.json"
                pool, meta = load_query_set(path)
                if meta.get("graph") != args.graph:
                    raise ValueError(f"{path} does not belong to {args.graph}")
            else:
                rng = np.random.default_rng([args.seed, size, int(density == "dense")])
                pool = (sample_query(graph, size, rng) for _ in range(200_000))
            group = []
            for i, query in enumerate(pool):
                if query is None or (not args.query_dir and query.density != density):
                    continue
                key = fingerprint(query)
                if key in seen:
                    continue
                seen.add(key)
                group.append((size, density, i, query))
                if len(group) == count:
                    break
            if len(group) != count:
                raise ValueError(f"Need {count} distinct queries for {size}/{density}, got {len(group)}")
            train.extend(group[:args.train_queries])
            test.extend(group[args.train_queries:])
    return train, test


def add_query_edges(items, index, seed, train=(), count=1, *, odd_cycle=False):
    """Add edges while keeping all initial NLF domains nonempty."""
    modified, added = [], {}
    seen = {fingerprint(item[-1]) for item in train}
    for item in items:
        q = item[-1].graph
        edges = set(q.edges())
        additions = []
        candidates = [edge for edge in combinations(range(q.n), 2) if edge not in edges]
        if odd_cycle:
            colored = bipartition(q)
            if colored is None or colored[1] != 1:
                raise ValueError("Odd-cycle fixtures require connected bipartite input queries")
            colors, _ = colored
            candidates = [(u, v) for u, v in candidates if colors[u] == colors[v]]
        Random(f"{seed}/{query_id(item)}").shuffle(candidates)
        for edge in candidates:
            harder = Graph.from_edges(q.n, [*edges, edge], q.labels)
            query = Query(harder, [])
            key = fingerprint(query)
            if key in seen or any(len(domain) == 0 for domain in index.filter(harder)):
                continue
            additions.append(edge)
            edges.add(edge)
            if len(additions) < count:
                continue
            # An absent edge of the planted subgraph does not determine satisfiability.
            seen.add(key)
            modified.append((*item[:-1], query))
            added[query_id(item)] = additions
            break
    if not modified:
        raise ValueError("No added-edge queries passed NLF")
    return modified, added


def is_embedding(space, mapping):
    if mapping is None or len(mapping) != space.q.n or len(set(mapping)) != space.q.n:
        return False
    return (all(0 <= v < space.g.n and space.q.labels[u] == space.g.labels[v]
                for u, v in enumerate(mapping))
            and all(space.g.has_edge(mapping[u], mapping[v]) for u, v in space.q.edges()))


def trial(space, mode, ranker, teacher, mlp, features, args, seconds, *, parity_index=None):
    tick = perf_counter()
    parity = parity_index.check(space) if mode == "parity" and parity_index is not None else None
    if parity is not None and not parity.orientations:
        duration = perf_counter() - tick
        return dict(outcome="unsat" if duration < seconds else "timeout", seconds=duration,
                    mapping=None, pending=0, setup_seconds=duration,
                    proof_parity_root_cuts=1, neugn_calls=0)
    kernel = Kernel(space, ranker, teacher, mlp, features, args.device)
    policy = selector = None
    if mode == "exact_ac3":
        policy = ExactAC3()
    elif mode not in ("base", "parity"):
        paced = mode != "event"
        selector = ProofSelector(
            space, grace=args.grace, spacing=args.spacing if paced else 1,
            fraction=args.fraction if paced else None, work_limit=args.check_work,
            pair_checks=mode != "paced_classic", watch=mode == "watched",
            replay=mode in ("replay", "backjump", "screened", "suffix"),
            backjump=mode in ("backjump", "forced_backjump"),
            forced_steps={"forced": 1, "forced_chain": 2, "forced_backjump": 2,
                          "screened": 2, "suffix": 2}.get(mode, 0),
            screen=mode in ("screened", "suffix"),
            sibling_delay=args.sibling_delay if mode == "suffix" else 0,
        )
    setup = perf_counter() - tick
    row = explore(kernel, mode, policy, [("expand", kernel.root)], deque(), args.budget,
                  max(0., seconds - setup), proof_selector=selector, parity=parity)
    row["seconds"] += setup
    row["setup_seconds"] = setup
    row["neugn_calls"] = kernel.hook.calls if kernel.hook is not None else 0
    return row


def summarize(rows):
    table = defaultdict(dict)
    decisions = {}
    for r in rows:
        if r["outcome"] in ("sat", "unsat"):
            previous = decisions.setdefault(r["query"], r["outcome"])
            if previous != r["outcome"]:
                raise AssertionError(f"Conflicting exact outcomes for query {r['query']}")
        table[r["budget_type"], r["ranker"], r["mode"]][r["query"], r["repeat"]] = r
    result = {}
    for (budget, ranker, mode), series in table.items():
        baseline = table[budget, ranker, "base"]
        common = [(r, baseline[key]) for key, r in series.items()
                  if r["outcome"] == baseline[key]["outcome"] == "sat"]
        unsat = [(r, baseline[key]) for key, r in series.items()
                 if r["outcome"] == baseline[key]["outcome"] == "unsat"]
        if mode != "exact_ac3" and any(r["mapping"] != b["mapping"] for r, b in common):
            raise AssertionError(f"First embedding changed under {ranker}/{mode}/{budget}")
        gains = defaultdict(list)
        for r, b in common:
            gains[r["query"]].append(1e3 * (b["seconds"] - r["seconds"]))
        rng = np.random.default_rng(19)
        vals = np.array([np.mean(values) for values in gains.values()])
        interval = (np.quantile([rng.choice(vals, len(vals)).mean() for _ in range(500)],
                                [.025, .975]).tolist() if len(vals) else None)
        out = Counter(r["outcome"] for r in series.values())
        work = Counter()
        for r in series.values():
            work.update({k: v for k, v in r.items() if k.startswith("proof_") or k in (
                "checker_calls", "checker_seconds", "rank_calls", "rank_seconds", "neugn_calls")})
        result[f"{budget}/{ranker}/{mode}"] = dict(
            outcomes=dict(out), common_sat_trials=len(common), common_sat_queries=len(gains),
            common_sat_with_baseline_backtracking=sum(b["steps"] > b["query_size"] for _, b in common),
            gained_sat=sorted({key[0] for key, r in series.items()
                               if r["outcome"] == "sat" and baseline[key]["outcome"] != "sat"}),
            lost_sat=sorted({key[0] for key, r in series.items()
                             if r["outcome"] != "sat" and baseline[key]["outcome"] == "sat"}),
            common_sat_base_steps=sum(b.get("steps", 0) for _, b in common),
            common_sat_steps=sum(r.get("steps", 0) for r, _ in common),
            common_sat_base_seconds=sum(b["seconds"] for _, b in common),
            common_sat_seconds=sum(r["seconds"] for r, _ in common),
            common_sat_median_gain_ms=median(map(median, gains.values())) if gains else None,
            common_sat_bootstrap95_query_mean_gain_ms=interval,
            common_unsat_trials=len(unsat),
            common_unsat_base_steps=sum(b.get("steps", 0) for _, b in unsat),
            common_unsat_steps=sum(r.get("steps", 0) for r, _ in unsat),
            common_unsat_base_seconds=sum(b["seconds"] for _, b in unsat),
            common_unsat_seconds=sum(r["seconds"] for r, _ in unsat),
            total_seconds=sum(r["seconds"] for r in series.values()), **work,
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph", default="wikics")
    parser.add_argument("--nell-files", type=Path, help="Use local Planetoid members for nell_planetoid")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--query-dir", type=Path)
    perturbation = parser.add_mutually_exclusive_group()
    perturbation.add_argument("--add-query-edge", action="store_const", const=1, dest="extra_edges",
                              help="Add an absent edge to test queries that still pass initial NLF")
    perturbation.add_argument("--extra-edges", type=int, help="Number of added query edges")
    perturbation.add_argument("--odd-cycle-edge", action="store_true",
                              help="Construct known negatives against a bipartite target")
    parser.set_defaults(extra_edges=0)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--mlp-checkpoint", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--rankers", nargs="+", choices=RANKERS, default=("dfs", "dynamic"))
    parser.add_argument("--modes", nargs="+", choices=MODES, default=DEFAULT_MODES)
    parser.add_argument("--sizes", nargs="+", type=int, default=(16, 24, 32))
    parser.add_argument("--densities", nargs="+", choices=("dense", "sparse"), default=("dense", "sparse"))
    parser.add_argument("--seconds", type=float, default=0.5)
    parser.add_argument("--step-seconds", type=float, help="Optional safety timeout for equal-step trials")
    parser.add_argument("--fraction", type=float, default=0.1)
    parser.add_argument("--grace", type=int, help="DFS steps before checking. Default is |Q|.")
    for key, default in dict(train_queries=30, queries=20, repeats=3, budget=15000,
                             check_work=4096, spacing=4, sibling_delay=16, rank_epochs=6, seed=19).items():
        parser.add_argument("--" + key.replace("_", "-"), type=int, default=default)
    args = parser.parse_args()
    if "base" not in args.modes:
        parser.error("--modes must include base for paired comparisons")
    if args.nell_files is not None and args.graph != "nell_planetoid":
        parser.error("--nell-files requires --graph nell_planetoid")
    if "neugn" in args.rankers and args.checkpoint is None:
        parser.error("NeuGN requires --checkpoint")
    if "mlp" in args.rankers and args.mlp_checkpoint is None and args.train_queries < 1:
        parser.error("MLP needs positive --train-queries or --mlp-checkpoint")
    if (min(args.sizes) < 2 or min(args.queries, args.repeats, args.budget, args.check_work,
                                  args.spacing, args.sibling_delay, args.rank_epochs) < 1
            or args.train_queries < 0 or args.extra_edges < 0 or args.seed < 0 or not 0 < args.fraction < 1
            or args.seconds <= 0 or args.step_seconds is not None and args.step_seconds <= 0
            or args.grace is not None and args.grace < 0):
        parser.error("Invalid query sizes, counts or budgets")
    if any(len(items) != len(set(items)) for items in (args.rankers, args.modes, args.sizes, args.densities)):
        parser.error("Rankers, modes, sizes and densities cannot contain duplicates")
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        parser.error("--out must be empty")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    nell_hashes = None
    if args.nell_files is not None:
        from data.nell import GRAPH_FILES, load_nell_planetoid_files

        nell_hashes = {name: checkpoint_digest(args.nell_files / name) for name in GRAPH_FILES}
        graph = load_nell_planetoid_files(args.nell_files)
    else:
        graph = load(args.graph)
    index = NLFIndex(graph)
    tick = perf_counter()
    parity_index = ParityIndex(graph) if "parity" in args.modes or args.odd_cycle_edge else None
    parity_setup_seconds = perf_counter() - tick if parity_index is not None else None
    if args.odd_cycle_edge and parity_index.colors is None:
        parser.error("--odd-cycle-edge requires a bipartite target")
    train, test = query_pool(graph, args)
    added_edges = None
    if args.extra_edges or args.odd_cycle_edge:
        test, added_edges = add_query_edges(test, index, args.seed, train, args.extra_edges or 1,
                                            odd_cycle=args.odd_cycle_edge)
    teacher = mlp = features = None
    if "neugn" in args.rankers:
        teacher = load_model(args.checkpoint, args.device).eval().requires_grad_(False)
        if (teacher.cfg.num_g, teacher.cfg.num_labels) != (graph.n, int(graph.labels.max()) + 1):
            raise ValueError("Checkpoint graph vocabulary mismatch")
    if "mlp" in args.rankers:
        features = vertex_features(graph)
        if args.mlp_checkpoint:
            weights = torch.load(args.mlp_checkpoint, weights_only=True, map_location="cpu")
            model = JointModel(weights["state.weight"].shape[1], weights["rank.weight"].shape[0], 1)
            model.load_state_dict(weights)
            mlp = Inference.from_model(model)
        else:
            args.negatives, args.train_device = 4, args.device
            mlp = train_ranker(train, index, features, args)
    dump(args.out / "manifest.json", dict(
        params=vars(args), graph=dict(vertices=graph.n, edges=graph.m),
        parity_setup_seconds=parity_setup_seconds,
        nell_member_sha256=nell_hashes,
        checkpoint_sha256=checkpoint_digest(args.checkpoint) if args.checkpoint else None,
        mlp_sha256=checkpoint_digest(args.mlp_checkpoint) if args.mlp_checkpoint else None,
        query_files={p.name: checkpoint_digest(p) for p in (
            args.query_dir / f"size{size}_{density}.json"
            for size in args.sizes for density in args.densities
        )} if args.query_dir else None,
        train=[query_id(q) for q in train], test=[query_id(q) for q in test], added_edges=added_edges,
    ))
    records = []
    budgets = [("wall", args.seconds)]
    if args.step_seconds is not None:
        budgets.append(("steps", args.step_seconds))
    with torch.inference_mode(), (args.out / "records.jsonl").open("w", buffering=1) as stream:
        for item in test:
            query = item[-1]
            space = indexed_space(query.graph, index)
            known_sat = is_embedding(space, query.origin)
            for rep in range(args.repeats):
                order = [(ranker, mode, budget, seconds) for ranker in args.rankers
                         for mode in args.modes for budget, seconds in budgets]
                Random(str((args.seed, query_id(item), rep))).shuffle(order)
                for ranker, mode, budget, seconds in order:
                    row = trial(space, mode, ranker, teacher, mlp, features, args, seconds,
                                parity_index=parity_index)
                    if row["outcome"] == "sat" and not is_embedding(space, row["mapping"]):
                        raise AssertionError(f"Invalid embedding on {query_id(item)}/{ranker}/{mode}")
                    if row["outcome"] == "sat" and args.odd_cycle_edge:
                        raise AssertionError(f"SAT for odd-cycle query {query_id(item)} in bipartite graph")
                    if row["outcome"] == "unsat" and known_sat:
                        raise AssertionError(f"Incorrect UNSAT on {query_id(item)}/{ranker}/{mode}")
                    row.update(query=query_id(item), repeat=rep, ranker=ranker, mode=mode,
                               budget_type=budget, known_sat=known_sat, query_size=space.q.n)
                    records.append(row)
                    emit(stream, row)
    dump(args.out / "summary.json", summarize(records))
    print(args.out / "summary.json")


if __name__ == "__main__":
    main()
