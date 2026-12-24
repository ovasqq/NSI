"""Paired first-embedding CPU pilots on fresh labeled queries or Classic."""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import platform
from random import Random
from statistics import median
import subprocess
from time import perf_counter
from types import SimpleNamespace

from data import loaders
from data.dblp import load_dblp_proxy15
from experiments.benchmark_pathlad_classic import UnsupportedGraph, classic_pairs, load_graph, verify
from queries.random_walk import generate_query_set
from queries.storage import load_query_set
from search.bit_domains import LabelBitsets, bit_search, restart_search
from search.dynamic_dfs import dynamic_search
from search.enumerate import SearchSpace
from search.nlf_index import NLFIndex


MODES = {"dfs": {}, "bits": {}, "bits-jump": {"backjump": True}, "bits-degree": {"degree_order": True},
         "bits-degree-jump": {"degree_order": True, "backjump": True}, "bits-restart": {},
         "bits-memo": {"memoize": True}, "bits-lazy": {"lazy_order": True}}


class Target:
    def __init__(self, graph, modes, loops=()):
        self.graph, self.loops = graph, loops
        self.nlf = NLFIndex(graph)
        self.indices = {}
        self.index_seconds = {}
        for mode in modes:
            if mode not in ("dfs", "cpp-dfs"):
                started = perf_counter()
                self.indices[mode] = LabelBitsets(graph)
                self.index_seconds[mode] = perf_counter() - started

    def space(self, query, loops):
        candidates = self.nlf.filter(query)
        for u in loops:
            row = candidates[u]
            candidates[u] = row[[v in self.loops for v in row]]
        return SearchSpace(query, self.graph, candidates, range(query.n))


def labeled_cases(args):
    graph = load_dblp_proxy15() if args.suite == "dblp_proxy15" else loaders.load(args.suite)
    target = Target(graph, args.modes)
    for size in args.sizes:
        for density_id, density in enumerate(args.densities):
            seed = args.seed * 1000003 + size * 10 + density_id
            if args.query_dir:
                path = args.query_dir / f"size{size}_{density}.json"
                bank, _ = load_query_set(path)
                queries = Random(seed).sample(bank, min(args.count, len(bank)))
            else:
                queries = generate_query_set(graph, size, density, args.count, seed, max_attempts=20000)
            if len(queries) != args.count:
                raise ValueError(f"Expected {args.count} queries for {size}/{density}, got {len(queries)}")
            for number, query in enumerate(queries):
                verify(query.graph, graph, (), (), query.origin)
                if any(query.graph.labels[u] != graph.labels[v] for u, v in enumerate(query.origin)):
                    raise ValueError(f"{size}/{density}/{number}: query origin has different labels")
                yield f"{size}/{density}", str(number), query.graph, (), target, True


def classic_cases(args):
    by_family = defaultdict(list)
    for family, pattern, target in classic_pairs(args.classic_instances, args.classic_data):
        by_family[family].append((pattern, target))
    if args.family and not set(args.family) <= by_family.keys():
        raise ValueError(f"Unknown Classic family. Available: {sorted(by_family)}")

    @lru_cache(maxsize=2)
    def target_data(path):
        graph, loops = load_graph(path)
        return Target(graph, args.modes, loops)

    rng = Random(args.seed)
    for family, cases in sorted(by_family.items()):
        if args.family and family not in args.family:
            continue
        rng.shuffle(cases)
        count = 0
        for pattern, target in cases:
            try:
                query, loops = load_graph(args.classic_data / pattern)
                data = target_data(args.classic_data / target)
            except UnsupportedGraph:
                continue
            yield family, f"{pattern}:{target}", query, loops, data, False
            count += 1
            if count == args.count:
                break


def fingerprint(query):
    content = json.dumps([query.labels.tolist(), list(query.edges())], separators=(",", ":"))
    return sha256(content.encode()).hexdigest()


def native_classic(args, pair):
    pattern, target = pair.split(":", 1)
    command = [str(args.classic_cpp.resolve()), "--query", str(args.classic_data / pattern),
               "--target", str(args.classic_data / target), "--policy", "base",
               "--seconds", str(args.seconds), "--steps", str(args.steps)]
    trial = subprocess.run(command, capture_output=True, text=True, check=True, timeout=args.seconds + 2.)
    return json.loads(trial.stdout)


def summarize(rows, modes):
    baseline = {(r["group"], r["query"], r["repeat"]): r for r in rows if r["mode"] == "dfs"}
    summaries = {}
    for mode in modes:
        subset = [r for r in rows if r["mode"] == mode]
        pairs = [(r, baseline[(r["group"], r["query"], r["repeat"])]) for r in subset]
        definitive = {"sat", "unsat"}
        common = [(r, b) for r, b in pairs if r["outcome"] in definitive and b["outcome"] in definitive]
        summaries[mode] = dict(
            outcomes=dict(Counter(r["outcome"] for r in subset)),
            seconds=sum(r["seconds"] for r in subset),
            index_seconds=sum(r["index_seconds"] for r in subset),
            median_ms=1000 * median(r["seconds"] for r in subset),
            steps=sum(r["steps"] for r in subset),
            shared_completed=len(common),
            shared_completed_seconds=sum(r["seconds"] for r, _ in common),
            shared_baseline_seconds=sum(b["seconds"] for _, b in common),
            new_completed=sum(r["outcome"] in definitive and b["outcome"] not in definitive for r, b in pairs),
            lost_completed=sum(r["outcome"] not in definitive and b["outcome"] in definitive for r, b in pairs),
            jumps=sum(r.get("jumps", 0) for r in subset),
            skipped_siblings=sum(r.get("skipped_siblings", 0) for r in subset),
            restarts=sum(r.get("restarts", 0) for r in subset),
            memo_hits=sum(r.get("memo_hits", 0) for r in subset),
        )
    return summaries


def run(args):
    cases = classic_cases(args) if args.suite == "classic" else labeled_cases(args)
    limits = SimpleNamespace(seconds=args.seconds, budget=args.steps)
    rng = Random(args.seed)
    rows = []
    settings = dict(**vars(args), python=platform.python_version(), platform=platform.platform())
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out / "records.jsonl").open("w", buffering=1) as stream:
        for group, name, query, loops, target, known_sat in cases:
            space = target.space(query, loops)
            digest = fingerprint(query)
            for repeat in range(args.repeats):
                modes = list(args.modes)
                rng.shuffle(modes)
                trials = {}
                for mode in modes:
                    if mode == "dfs":
                        result = dynamic_search(space, limits, False)
                    elif mode == "cpp-dfs":
                        result = native_classic(args, name)
                    elif mode == "bits-restart":
                        result = restart_search(space, target.indices[mode], limits)
                    else:
                        result = bit_search(space, target.indices[mode], limits, **MODES[mode])
                    embedding = result.pop("embedding")
                    if result["outcome"] == "sat":
                        verify(query, target.graph, loops, target.loops, embedding)
                        if any(v not in space.cand_set[u] for u, v in enumerate(embedding)):
                            raise AssertionError(f"{group}/{name}/{mode}: invalid labels or domain")
                    if known_sat and result["outcome"] == "unsat":
                        raise AssertionError(f"{group}/{name}/{mode}: false proof on generated query")
                    row = dict(group=group, query=name, digest=digest, repeat=repeat, mode=mode,
                               query_n=query.n, target_n=target.graph.n,
                               index_seconds=target.index_seconds.pop(mode, 0.), **result)
                    trials[mode] = row
                    rows.append(row)
                    stream.write(json.dumps(row) + "\n")
                if {r["outcome"] for r in trials.values()} >= {"sat", "unsat"}:
                    raise AssertionError(f"{group}/{name}: exact outcomes disagree")
                if "bits" in trials:
                    base, bits = trials["dfs"], trials["bits"]
                    if (base["outcome"] == bits["outcome"] != "timeout" and base["steps"] != bits["steps"]):
                        raise AssertionError(f"{group}/{name}: equal-order implementations took different steps")
    if not rows:
        raise ValueError("No supported queries selected")
    groups = defaultdict(list)
    for row in rows:
        groups[row["group"]].append(row)
    report = dict(settings=settings, overall=summarize(rows, args.modes),
                  groups={group: summarize(items, args.modes) for group, items in groups.items()})
    (args.out / "summary.json").write_text(json.dumps(report, indent=2, default=str) + "\n")
    print(json.dumps(report["overall"], indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=(*loaders.LOADERS, "dblp_proxy15", "classic"), default="wikics")
    parser.add_argument("--sizes", type=int, nargs="+", default=(16, 24, 32))
    parser.add_argument("--densities", choices=("dense", "sparse"), nargs="+", default=("dense", "sparse"))
    parser.add_argument("--query-dir", type=Path)
    parser.add_argument("--classic-data", type=Path)
    parser.add_argument("--classic-instances", type=Path)
    parser.add_argument("--classic-cpp", type=Path, help="Include the compiled native base solver on Classic.")
    parser.add_argument("--family", action="append")
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--seed", type=int, default=31029)
    parser.add_argument("--seconds", type=float, default=.25)
    parser.add_argument("--steps", type=int, default=100000)
    parser.add_argument("--modes", choices=MODES, nargs="+", default=tuple(MODES))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if min(args.seconds, args.steps, args.count, args.repeats, *args.sizes) <= 0 or args.seed < 0:
        parser.error("Expected positive budgets and counts and a nonnegative seed")
    if "dfs" not in args.modes or len(set(args.modes)) != len(args.modes):
        parser.error("Modes must include dfs and cannot be repeated")
    if args.suite == "classic" and not (args.classic_data and args.classic_instances):
        parser.error("Classic requires --classic-data and --classic-instances")
    if args.classic_cpp:
        if args.suite != "classic" or not args.classic_cpp.is_file():
            parser.error("--classic-cpp requires the Classic suite and a built binary")
        args.modes = (*args.modes, "cpp-dfs")
    run(args)


if __name__ == "__main__":
    main()
