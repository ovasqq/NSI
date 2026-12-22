"""Evaluate graph-based choice of exact search checks on held-out requests."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from math import log1p, tanh
import os
from pathlib import Path
from random import Random
import sqlite3
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from data import loaders
from data.dblp import load_dblp_proxy15
from experiments.audit_dblp_full_depths import sample_probes
from experiments.benchmark_check_policy_matrix import Benchmark, RANKERS, banks, graph_digest, write_json
from experiments.benchmark_dblp_night import domain_features, fit, load_bank, load_ranker, score
from experiments.check_policy_report import charged, paired_report
from experiments.run_dblp_followup import checksum
from experiments.train_branch_selector import measure_check, verify_embedding
from models.graph_check_selector import GraphCheckSelector, predicted_gain, selector_loss
from models.hook import NeuGNReorder
from search.nlf_index import NLFIndex
from search.selector_checks import DeviceGraph
from search.selector_dfs import search

SIZES = {"wikics": (16, 24, 32), "dblp_proxy15": (48, 64)}
ACTIONS = ("local", "full")
THRESHOLDS = (0., .25, 1.)
TRAIN_AGES = (0, 64, 128, 256)
VARIANTS = ("off", "rule", "binary", "portfolio", "flat", "graph")


def local_plan(space, probe):
    domains = probe.domains
    narrow = sorted(domains, key=lambda u: (len(domains[u]), u))[:4]
    arcs = []
    for u in narrow:
        neighbors = space.q.adj_set[u] & domains.keys()
        if neighbors:
            v = min(neighbors, key=lambda w: (len(domains[w]), w))
            arcs.append((u, v))
    return arcs


def local_check(space, probe, arcs):
    """One sound revision per selected arc; domains in the DFS remain immutable."""
    reduced = {}
    for u, v in arcs:
        support = reduced.get(v, probe.domains[v])
        current = reduced.get(u, probe.domains[u])
        keep = frozenset(image for image in current
                         if not space.g.adj_set[image].isdisjoint(support))
        if not keep:
            return "unsat"
        reduced[u] = keep
    return "open"


def context_reader(hook):
    def read(depth):
        if depth >= hook.max_depth:
            return ()
        scores = hook.ranking_context.pop(depth)[1]
        return (1., tanh(float(scores[0]) / 8), tanh(float(scores[0] - scores[1]) / 4))
    return read


def ranker_hook(model, case, args, context=False):
    if model is None:
        return None, None
    hook = NeuGNReorder(model, case.query, args.rank_depth, args.device,
                        domain_only=True, capture_scores=context)
    return hook, context_reader(hook) if context else None


def graph_state(q, probe):
    nodes = np.zeros((q.n, 5), dtype=np.float32)
    domains = probe.domains
    for u, domain in domains.items():
        neighbors = q.adj_set[u] & domains.keys()
        overlap = 0.
        if len(domain) <= 32 and neighbors:
            v = min(neighbors, key=lambda w: (len(domains[w]), w))
            if len(domains[v]) <= 32:
                overlap = len(domain & domains[v]) / max(1, min(len(domain), len(domains[v])))
        nodes[u] = (log1p(len(domain)) / 12, len(neighbors) / q.n,
                    (q.degree[u] - len(neighbors)) / q.n,
                    1 - len(domain) / max(1, len(probe.parent_domains[u])), overlap)
    active = np.array([u in domains for u in range(q.n)])
    return nodes, active


def adjacency(q):
    adj = np.zeros((q.n, q.n), dtype=np.float32)
    for u, v in q.edges():
        adj[u, v] = adj[v, u] = 1
    return adj


def pack(rows, matrices, width, device):
    x = np.zeros((len(rows), width, 5), dtype=np.float32)
    e = np.zeros((len(rows), width, width), dtype=np.float32)
    a = np.zeros((len(rows), width), dtype=bool)
    for i, row in enumerate(rows):
        n = len(row["active"])
        x[i, :n], a[i, :n] = row["nodes"], row["active"]
        e[i, :n, :n] = matrices[row["query"]] * (a[i, :n, None] & a[i, None, :n])
    tensors = (x, e, a, np.asarray([row["summary"] for row in rows], dtype=np.float32),
               np.asarray([row["context"] for row in rows], dtype=np.float32))
    return tuple(torch.as_tensor(t, device=device) for t in tensors)


@dataclass
class GraphBenchmark(Benchmark):
    predictors: dict
    def trial(self, case, prepared, gates, thresholds, mode, config):
        name, rank, variant, delay, _ = mode
        space, query, checker, setup, check_setup = prepared
        stats = Counter()
        tick = perf_counter()
        hook, read_context = ranker_hook(self.model if rank == "neugn" else None, case, config,
                                         context=variant == "context")
        matrix = adjacency(space.q) if variant in ("graph", "context") else None
        overhead = setup + perf_counter() - tick + (check_setup if variant != "off" else 0.)
        predictor = self.predictors.get((rank, variant))

        def policy(probe):
            start = perf_counter()
            action = "skip"
            arcs = ()
            if variant == "rule":
                action = "full"
            elif variant == "binary":
                if gates.get(rank) is not None and score(gates[rank], domain_features(case.query.n, probe)) > thresholds[name]:
                    action = "full"
            elif variant == "portfolio":
                arcs = local_plan(space, probe)
                action = "local" if arcs and min(map(len, probe.domains.values())) <= 4 else "full"
            elif predictor is not None:
                arcs = local_plan(space, probe)
                summary = domain_features(case.query.n, probe)
                if matrix is None:
                    nodes = np.zeros((1, 5), dtype=np.float32)
                    active = np.ones(1, dtype=bool)
                    adj = np.zeros((1, 1), dtype=np.float32)
                else:
                    nodes, active = graph_state(space.q, probe)
                    adj = matrix * (active[:, None] & active[None, :])
                context = probe.rank_context or (0., 0., 0.)
                inputs = (nodes[None], adj[None], active[None],
                          np.asarray([summary], dtype=np.float32), np.asarray([context], dtype=np.float32))
                values = predicted_gain(predictor(*(torch.from_numpy(x) for x in inputs)))[0].tolist()
                if not arcs:
                    values[0] = -float("inf")
                best = max(range(len(ACTIONS)), key=values.__getitem__)
                if values[best] > thresholds[name]:
                    action = ACTIONS[best]
            stats["gate_calls"] += int(variant != "rule")
            stats["gate_seconds"] += perf_counter() - start
            if action == "skip":
                stats["skips"] += 1
                return False
            start = perf_counter()
            verdict = local_check(space, probe, arcs) if action == "local" else checker(probe, "FULL")[0]
            stats["check_seconds"] += perf_counter() - start
            stats[f"{action}_calls"] += 1
            stats[f"{action}_cuts"] += verdict == "unsat"
            stats["checks"] += 1
            stats["cuts"] += verdict == "unsat"
            return verdict == "unsat"

        with torch.inference_mode():
            result = search(space, seconds=max(0., config.seconds - overhead), step_limit=config.steps, delay=delay,
                            depths=(0, case.query.n-2), max_probes=config.steps + 1,
                            reorder=hook, rank_features=read_context,
                            keep_continuations=False, policy=None if variant == "off" else policy)
        if result["outcome"] == "unsat":
            raise AssertionError(f"Rejected a known-positive request: {case.key}")
        if result["embedding"] is not None:
            verify_embedding(space, result["embedding"])
        result["seconds"] += overhead
        return dict(query=case.key, mode=name, solved=result["outcome"] == "sat" and result["seconds"] <= config.seconds,
                    rank_calls=hook.calls if hook else 0, rank_seconds=hook.seconds if hook else 0., **result, **stats)

    @torch.inference_mode()
    def collect(self, cases, db):
        args = self.args
        for i, (case, entry) in enumerate(cases, 1):
            if db.execute("SELECT 1 FROM labels WHERE query=?", (case.key,)).fetchone():
                continue
            space, _, checker, _, _ = self.prepare(case)
            rows = []
            for rank in RANKERS:
                hook, read_context = ranker_hook(self.model if rank == "neugn" else None, case, args,
                                                 context=rank == "neugn")
                config = SimpleNamespace(steps=args.label_steps, depths=(0, case.query.n-2),
                                         delays=TRAIN_AGES, samples_per_depth=1, seconds=args.label_seconds)
                rng = Random(f"{args.seed}/{case.key}/{rank}")
                _, _, pools = sample_probes(space, config, rng, reorder=hook, rank_features=read_context)
                for age in TRAIN_AGES:
                    pool = [probe for (delay, _), bucket in pools.items() if delay == age for probe in bucket]
                    for probe in rng.sample(pool, min(args.samples, len(pool))):
                        arcs = local_plan(space, probe)
                        tick = perf_counter()
                        local = local_check(space, probe, arcs)
                        local_ms = 1000 * (perf_counter() - tick)
                        full, _, seconds = measure_check(checker, probe, "FULL")
                        proof = "unsat" in (local, full)
                        replay_ms, censored = 0., False
                        if proof:
                            replay = search(space, seconds=args.replay_seconds, step_limit=args.replay_steps,
                                            continuation=probe.continuation, reorder=hook, prefix=probe.mapping)
                            if replay["outcome"] == "sat":
                                raise AssertionError("Proof rejected a feasible continuation")
                            replay_ms = 1000 * replay["seconds"]
                            censored = replay["outcome"] != "unsat"
                        nodes, active = graph_state(space.q, probe)
                        outcomes = [[v == "unsat", ms, replay_ms if v == "unsat" else 0., censored and v == "unsat"]
                                    for v, ms in ((local, local_ms), (full, seconds * 1000))]
                        rows.append(dict(query=case.key, rank=rank, age=age, nodes=nodes.tolist(),
                                         active=active.tolist(), summary=domain_features(case.query.n, probe),
                                         context=probe.rank_context or (0., 0., 0.), outcomes=outcomes))
            db.execute("INSERT INTO labels VALUES (?, ?)", (case.key, json.dumps(rows, allow_nan=False)))
            db.commit()
            if i % 10 == 0 or i == len(cases):
                print(f"Training traces {i}/{len(cases)}", flush=True)
        return [row for (payload,) in db.execute("SELECT rows FROM labels ORDER BY query") for row in json.loads(payload)]


def fit_models(bench, labels, cases):
    args = bench.args
    matrices = {case.key: adjacency(case.query) for case, _ in cases}
    gates, counts = {}, {}
    for rank in RANKERS:
        rows = [row for row in labels if row["rank"] == rank]
        legacy = [
            dict(features=row["summary"], useful=bool(proof and replay > cost))
            for row in rows if row["age"] == 256
            for proof, cost, replay, _ in [row["outcomes"][1]]
        ]
        torch.manual_seed(args.seed)
        gates[rank] = fit(legacy) if legacy and 0 < sum(r["useful"] for r in legacy) < len(legacy) else None
        counts[rank] = dict(states=len(rows), binary_useful=sum(r["useful"] for r in legacy),
                            proofs={action: sum(r["outcomes"][j][0] for r in rows)
                                    for j, action in enumerate(ACTIONS)})
        if not rows or not any(counts[rank]["proofs"].values()):
            continue
        for variant in ("flat", "graph", "context") if rank == "neugn" else ("flat", "graph"):
            path = args.out / f"{rank}_{variant}.pt"
            torch.manual_seed(args.seed)
            net = GraphCheckSelector(graph=variant != "flat", context=variant == "context").to(args.device)
            if path.exists():
                net.load_state_dict(torch.load(path, weights_only=True, map_location=args.device))
            else:
                optimizer = torch.optim.AdamW(net.parameters(), lr=.002)
                rng = Random(args.seed)
                for _ in range(args.epochs):
                    rng.shuffle(rows)
                    for start in range(0, len(rows), 64):
                        batch = rows[start:start + 64]
                        x = pack(batch, matrices, max(len(r["active"]) for r in batch), args.device)
                        y = torch.tensor([r["outcomes"] for r in batch], dtype=torch.float32, device=args.device)
                        optimizer.zero_grad(set_to_none=True)
                        loss = selector_loss(net(*x), y)
                        loss.backward()
                        optimizer.step()
                tmp = path.with_suffix(".tmp")
                torch.save(net.state_dict(), tmp)
                tmp.replace(path)
            bench.predictors[rank, variant] = net.cpu().eval()
            print(f"Ready {rank}/{variant}: {len(rows)} labels", flush=True)
    return gates, counts


def calibrate(bench, labels, train, validation, db):
    args = bench.args
    gates, counts = fit_models(bench, labels, train)
    tuning, thresholds = [], {}
    for rank in RANKERS:
        for variant in (*VARIANTS, "context") if rank == "neugn" else VARIANTS:
            base = f"{rank}_{variant}"
            if variant == "binary" and gates[rank] is not None:
                scores = [score(gates[rank], r["summary"]) for r in labels if r["rank"] == rank and r["age"] == 256]
                grid = sorted(set(np.quantile(scores, [.25, .5, .75, .9]).tolist() + [0.]))
            else:
                grid = THRESHOLDS if (rank, variant) in bench.predictors else (0.,)
            for i, threshold in enumerate(grid):
                name = f"{base}_v{i}"
                tuning.append((name, rank, variant, 256, False))
                thresholds[name] = threshold
    # Persist weights and all threshold candidates before any wall-clock measurement.
    grid_path = args.out / "validation_grid.json"
    grid = dict(gates=gates, thresholds=thresholds, modes=tuning)
    if grid_path.exists() and json.loads(grid_path.read_text()) != json.loads(json.dumps(grid)):
        raise RuntimeError("Validation grid differs from the saved run")
    write_json(grid_path, grid)
    rows = bench.evaluate(validation, tuning, gates, thresholds, args.seconds, 1, "validation", db)
    groups = defaultdict(list)
    for row in rows:
        groups[row["mode"]].append(row)

    def total(mode):
        runs = groups[mode[0]]
        return (sum(charged(r) for r in runs), -sum(r["solved"] for r in runs), sum(r["checks"] for r in runs))

    modes, chosen = [], {}
    for rank in RANKERS:
        for variant in (*VARIANTS, "context") if rank == "neugn" else VARIANTS:
            name = f"{rank}_{variant}"
            mode = min((m for m in tuning if m[1:3] == (rank, variant)), key=total)
            modes.append((name, *mode[1:]))
            thresholds[name] = thresholds[mode[0]]
            chosen[name] = dict(candidate=mode[0], validation_cost=total(mode))
    write_json(args.out / "calibration.json", dict(modes=modes, thresholds=thresholds, gates=gates,
                                                    counts=counts, selected=chosen))
    return modes, gates, thresholds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph", choices=SIZES, required=True)
    for key in ("checkpoint", "out", "raw-dir"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--exclude-bank", type=Path, action="append", default=[])
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cuda:0")
    parser.add_argument("--sizes", nargs="+", type=int)
    parser.add_argument("--seconds", type=float, default=2.)
    parser.add_argument("--label-seconds", type=float, default=2.)
    parser.add_argument("--replay-seconds", type=float, default=.15)
    for key, value in dict(seed=961207, train_queries=80, validation_queries=20, test_queries=None,
                           samples=4, repeats=3, label_steps=10000, replay_steps=10000, steps=100000,
                           epochs=20, rank_depth=10, bootstrap=2000, fragment_budget=256, arc_rounds=16).items():
        parser.add_argument("--" + key.replace("_", "-"), type=int, default=value)
    args = parser.parse_args()
    args.sizes = tuple(args.sizes or SIZES[args.graph])
    if args.test_queries is None:
        args.test_queries = 60 if args.graph == "dblp_proxy15" else 30
    if (min(args.sizes) < 3 or max(args.sizes) > 64 or len(set(args.sizes)) != len(args.sizes)
        or any(not np.isfinite(v) or v <= 0 for k, v in vars(args).items()
               if isinstance(v, (int, float)) and k not in ("seed", "bootstrap"))
        or min(args.seed, args.bootstrap) < 0):
        parser.error("Invalid sizes, counts or limits")
    torch.set_num_threads(1)
    loaders.RAW_DIR = args.raw_dir
    graph = loaders.load_wikics() if args.graph == "wikics" else load_dblp_proxy15()
    model = load_ranker(args.checkpoint, graph, args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = args.out / "manifest.json"
    config = dict(config=vars(args), checkpoint_sha256=checksum(args.checkpoint), graph_sha256=graph_digest(graph),
                  exclusions={str(p): checksum(p) for p in args.exclude_bank},
                  gpu=torch.cuda.get_device_name() if args.device != "cpu" else None,
                  visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"), torch=torch.__version__)
    config = json.loads(json.dumps(config, default=str))
    previous = json.loads(manifest.read_text()) if manifest.exists() else None
    if previous and any(previous.get(k) != v for k, v in config.items()):
        raise RuntimeError("Resume requires the same configuration, device and checkpoint")
    config["banks"] = banks(graph, args, model.cfg.max_len)
    if previous and previous != config:
        raise RuntimeError("Banks changed since the previous run")
    write_json(manifest, config)
    device_graph = DeviceGraph(graph, args.device) if args.device != "cpu" else None
    bench = GraphBenchmark(args, NLFIndex(graph), device_graph, model, {})

    def cases(split):
        return list(zip(*load_bank(args.out / f"{split}.json"), strict=True))

    with sqlite3.connect(args.out / "trials.sqlite") as db:
        db.execute("CREATE TABLE IF NOT EXISTS labels (query TEXT PRIMARY KEY, rows TEXT)")
        db.execute("CREATE TABLE IF NOT EXISTS trials (split TEXT, query TEXT, repeat INTEGER, mode TEXT, row TEXT,"
                   " PRIMARY KEY (split,query,repeat,mode))")
        train = cases("train")
        labels = bench.collect(train, db)
        modes, gates, thresholds = calibrate(bench, labels, train, cases("validation"), db)
        rows = bench.evaluate(cases("test"), modes, gates, thresholds, args.seconds, args.repeats, "test", db)
    with (args.out / "records.jsonl").open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")
    contrasts = [(f"{rank}_{a}", f"{rank}_{b}") for rank in RANKERS for a, b in (
        ("rule", "off"), ("binary", "rule"), ("portfolio", "rule"), ("flat", "portfolio"),
        ("graph", "flat"), ("graph", "binary"), ("graph", "rule"), ("graph", "off"))]
    contrasts += [("neugn_context", "neugn_graph")]
    groups = defaultdict(list)
    for row in rows:
        groups[f'{row["size"]}_{row["density"]}'].append(row)
        groups[str(row["size"])].append(row)
    write_json(args.out / "summary.json", dict(all=paired_report(rows, contrasts, bootstrap=args.bootstrap),
               by_size_density={key: paired_report(group, contrasts, bootstrap=args.bootstrap)
                                for key, group in sorted(groups.items())}))


if __name__ == "__main__":
    main()
