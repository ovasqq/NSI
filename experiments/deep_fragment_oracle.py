"""Compare deep fragment choices under a fixed DFS step budget on validation queries."""

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch
from tqdm import tqdm

from data.loaders import load
from experiments.deep_pruning import load_splits, write_json
from experiments.fragment_pruning import search_space
from models.fragment import manual_fragment, proposals
from models.hook import NeuGNReorder
from models.pair_transformer import PairTransformer, encode_pairs
from models.pruning_controller import checkpoint_digest
from search.enumerate import enumerate_space
from search.pruning import ResidualPruner, check_fragment
from train.train_neugn import load_model


def evaluate(query, graph, backbone, pair, args, rng):
    space = search_space(query.graph, graph)
    hook = NeuGNReorder(backbone, space.q, args.depth, args.device)
    pruner = ResidualPruner(space, "forward")
    sample = []
    visits = 0

    # The observer fires after forward pruning. Label the reservoir after DFS,
    # so checking every option cannot inflate its measured continuation time.
    def observe(branch, mapping, used):
        nonlocal visits
        depth = branch.depth + 1
        if depth < args.depth or space.q.n - depth < 2:
            return
        visits += 1
        slot = visits - 1 if visits <= args.samples else int(rng.integers(visits))
        if slot >= args.samples:
            return
        item = dict(prefix=[mapping[u] for u in space.order[:depth]])
        if slot == len(sample):
            sample.append(item)
        else:
            sample[slot] = item
        start = perf_counter()

        def finish(complete):
            item.update(continuation_ms=(perf_counter() - start) * 1000, complete=complete)
        return finish

    def search(mode):
        def check(depth, mapping, used):
            domains = pruner.build_domains(depth, mapping, used)
            if domains is None:
                return True
            if depth < args.depth or len(domains) < 2:
                return False
            options = proposals(space, domains, args.proposals)
            if mode == "manual" and options:
                options = [manual_fragment(space, domains, options)]
            return any(check_fragment(space, domains, f, args.fragment_budget) is False
                       for f in options)

        start = perf_counter()
        baseline = mode == "forward"
        result = enumerate_space(space, hook, max_matches=1, max_steps=args.budget,
                                 pruning="forward" if baseline else "none",
                                 branch_check=None if baseline else check)
        return dict(steps=result.steps, solved=bool(result.num_matches),
                    seconds=perf_counter() - start)

    runs = {name: search(name) for name in rng.permutation(["forward", "manual", "oracle"])}
    ordered = [runs[k] for k in ("forward", "manual", "oracle")]
    for weaker, stronger in zip(ordered, ordered[1:]):
        if stronger["steps"] > weaker["steps"] or (weaker["solved"] and not stronger["solved"]):
            raise RuntimeError("stronger exact pruning violated fixed-order search monotonicity")

    traced = enumerate_space(space, hook, max_matches=1, max_steps=args.budget,
                             pruning="forward", branch_observer=observe)
    if traced.steps != runs["forward"]["steps"] or bool(traced.num_matches) != runs["forward"]["solved"]:
        raise RuntimeError("observer changed the baseline trace")
    latency = []
    for item in sample:
        mapping = [-1] * space.q.n
        prefix = item["prefix"]
        depth = len(prefix)
        for u, v in zip(space.order, prefix):
            mapping[u] = v
        domains = pruner.build_domains(depth, mapping, set(prefix))
        options = proposals(space, domains, args.proposals)
        item["options"] = len(options)
        if not options:
            continue
        hand = manual_fragment(space, domains, options)
        checks = []
        for index in rng.permutation(len(options)):
            option = options[index]
            times = []
            for _ in range(3):
                start = perf_counter()
                outcome = check_fragment(space, domains, option, args.fragment_budget)
                times.append((perf_counter() - start) * 1000)
            checks.append(dict(vertices=option, refuted=outcome is False, unknown=outcome is None,
                               ms=median(times)))
        item["checks"] = checks
        item["manual"] = hand
        if pair is not None and len(latency) < 3:
            def timed_call():
                start = perf_counter()
                row = encode_pairs(space, hook.qenc, mapping, domains, options, 8, 192,
                                   relations_on_device=pair.graph_edges is not None)
                with torch.inference_mode():
                    ranks, scores = pair(row)
                    ranks[row["local"]].cpu()
                    scores.cpu()
                return (perf_counter() - start) * 1000
            timed_call()
            latency.append(median(timed_call() for _ in range(3)))
    return dict(runs=runs, deep_visits=visits, sample=sample, latency_ms=latency)


def timed_replay(query, graph, backbone, args, expected, rng):
    """Price a clairvoyant policy on its own DFS tree, paying for each actual proof."""
    space = search_space(query.graph, graph)
    hook = NeuGNReorder(backbone, space.q, args.depth, args.device)
    pruner = ResidualPruner(space, "forward")
    plan = []
    edge_result = {}

    def run(mode):
        decisions = 0

        def check(depth, mapping, used):
            nonlocal decisions
            domains = pruner.build_domains(depth, mapping, used)
            if domains is None:
                return True
            if mode == "forward" or depth < args.depth or len(domains) < 2:
                return False
            index = decisions
            decisions += 1
            if mode == "replay":
                chosen = plan[index]
                if chosen and check_fragment(space, domains, chosen, args.fragment_budget) is not False:
                    raise RuntimeError("recorded witness no longer refutes the branch")
                return bool(chosen)
            options = proposals(space, domains, args.proposals)
            if mode == "edge":
                edges = (f for f in options if len(f) == 2)
                best = min(edges, default=(), key=lambda f: (
                    len(domains[f[0]]) * len(domains[f[1]]), f))
                return bool(best) and check_fragment(space, domains, best, args.fragment_budget) is False
            if mode == "manual":
                return bool(options) and check_fragment(
                    space, domains, manual_fragment(space, domains, options), args.fragment_budget
                ) is False
            # Replaying the first successful proof is a realizable choice.
            # Multiple successful proposals give the exact same cut.
            proof = next((f for f in options if
                          check_fragment(space, domains, f, args.fragment_budget) is False), ())
            plan.append(proof)
            return bool(proof)

        start = perf_counter()
        result = enumerate_space(space, hook, max_matches=1, max_steps=args.budget, branch_check=check)
        seconds = perf_counter() - start
        if mode == "edge":
            edge_result.update(steps=result.steps, solved=bool(result.num_matches), seconds=seconds)
            if not expected["oracle"]["steps"] <= result.steps <= expected["forward"]["steps"]:
                raise RuntimeError("single-edge policy outside fixed-order step bounds")
            return seconds
        ref = expected["oracle" if mode in ("prepare", "replay") else mode]
        if (result.steps, bool(result.num_matches)) != (ref["steps"], ref["solved"]):
            raise RuntimeError("timing run differs from the measured search tree")
        if mode == "replay" and decisions != len(plan):
            raise RuntimeError("incomplete oracle decision replay")
        return seconds

    run("prepare")
    run("edge")
    measurements = []
    for _ in range(3):
        measurements.append({m: run(m) for m in rng.permutation(["manual", "replay", "forward"])})
    return dict(decisions=len(plan), proofs=sum(map(bool, plan)), edge=edge_result, seconds=measurements)


def summarize(records):
    summary = Counter(queries=len(records))
    latencies = []
    for r in records:
        latencies.extend(r["latency_ms"])
        summary["visits"] += r["deep_visits"]
        for mode, run in r["runs"].items():
            summary[mode + "_steps"] += run["steps"]
            summary[mode + "_solved"] += int(run["solved"])
        summary["oracle_improved_steps_vs_manual"] += int(
            r["runs"]["oracle"]["steps"] < r["runs"]["manual"]["steps"])
        for item in r["sample"]:
            summary["sampled"] += 1
            if not item["options"]:
                continue
            summary["with_options"] += 1
            proofs = [c for c in item["checks"] if c["refuted"]]
            if not proofs:
                continue
            summary["refutable"] += 1
            summary["manual_refutable"] += int(any(c["vertices"] == item["manual"] for c in proofs))
            summary["censored_refutable"] += int(not item["complete"])
            gain = item["continuation_ms"] - min(c["ms"] for c in proofs)
            summary["positive_oracle"] += int(gain > 0)
    if latencies:
        summary["median_pair_ms"] = median(latencies)
    return dict(summary)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--graph", default="hamster")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--sizes", type=int, nargs="+", default=[16, 24, 32])
    p.add_argument("--pair-latency", action="store_true")
    p.add_argument("--timing-replay", action="store_true",
                   help="use a completed experiment to benchmark free selection plus exact proof")
    for key, default in dict(depth=10, budget=10000, samples=48, proposals=12,
                             fragment_budget=256, seed=0, train_queries=100,
                             validation_queries=20, test_queries=80).items():
        p.add_argument("--" + key.replace("_", "-"), type=int, default=default)
    args = p.parse_args()
    if min(args.budget, args.depth, args.samples, args.proposals, args.fragment_budget,
           args.validation_queries, *args.sizes) < 1:
        p.error("positive sizes, budgets, depth and sample counts required")
    if min(args.seed, args.train_queries, args.test_queries) < 0:
        p.error("seed and split counts must be nonnegative")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    graph = load(args.graph)
    backbone = load_model(args.checkpoint, args.device)
    if backbone.cfg.num_g != graph.n:
        p.error("graph and checkpoint vocabulary sizes differ")
    args.output.mkdir(parents=True, exist_ok=True)
    sets = load_splits(graph, args)
    pair = PairTransformer(backbone).eval().to(args.device) if args.pair_latency else None
    if pair is not None:
        pair.cache_graph(graph)
    config = dict(vars(args), checkpoint=str(args.checkpoint), output=str(args.output),
                  checkpoint_digest=checkpoint_digest(args.checkpoint), torch_version=str(torch.__version__))
    if args.timing_replay:
        saved = json.loads((args.output / "protocol.json").read_text())
        for key in ("graph", "checkpoint_digest", "depth", "budget", "sizes", "proposals",
                    "fragment_budget", "train_queries", "validation_queries", "test_queries", "device"):
            if saved[key] != config[key]:
                p.error(f"timing replay differs from original protocol in {key}")
        timings = {}
        for (size, density), split in sets.items():
            group = f"{size}_{density}"
            rows = json.loads((args.output / f"{group}.json").read_text())
            previous = {r["query"]: r["runs"] for r in rows}
            timings[group] = []
            for i, q in tqdm(split["validation"], desc=f"timing {group}"):
                rng = np.random.default_rng([args.seed, size, int(density == "dense"), i, 1])
                timings[group].append(dict(query=i, **timed_replay(q, graph, backbone, args,
                                                                   previous[i], rng)))
        write_json(args.output / "timing_replay.json", timings)
        return
    write_json(args.output / "protocol.json", config)
    all_rows = []
    groups = {}
    for (size, density), split in sets.items():
        rows = []
        for query_id, query in tqdm(split["validation"], desc=f"{size} {density}"):
            rng = np.random.default_rng([args.seed, size, int(density == "dense"), query_id])
            rows.append(dict(query=query_id, **evaluate(query, graph, backbone, pair, args, rng)))
        key = f"{size}_{density}"
        groups[key] = summarize(rows)
        write_json(args.output / f"{key}.json", rows)
        all_rows.extend(rows)
    write_json(args.output / "summary.json", dict(groups=groups, total=summarize(all_rows)))


if __name__ == "__main__":
    main()
