"""Train and evaluate check policies crossed with frozen ranking on WikiCS or DBLP."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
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
from experiments.benchmark_dblp_night import (
    domain_features, fit, load_bank, load_ranker, rank_hook, score, timed,
)
from experiments.check_policy_report import charged, paired_report
from experiments.run_dblp_followup import checksum, prior_signatures
from experiments.run_dblp_night import bank
from experiments.train_branch_selector import measure_check, prepare, query_keys
from search.nlf_index import NLFIndex
from search.selector_checks import DeviceGraph
from search.selector_dfs import search

RANKERS = ("dfs", "neugn")
SIZES = {"wikics": (16, 24, 32), "dblp_proxy15": (24, 32, 48, 64)}


def write_json(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False, default=str) + "\n")
    tmp.replace(path)


def graph_digest(graph):
    digest = hashlib.sha256(graph.labels.astype("<i8").tobytes())
    for row in graph.adj:
        digest.update(np.asarray((len(row), *row), dtype="<i8").tobytes())
    return digest.hexdigest()


def banks(graph, args, max_len):
    seen = prior_signatures(args.exclude_bank)
    manifest = {}
    for offset, (split, count) in enumerate((
        ("test", args.test_queries), ("validation", args.validation_queries), ("train", args.train_queries),
    )):
        path = args.out / f"{split}.json"
        if not path.exists():
            staging = args.out / ".bank"
            staging.mkdir(exist_ok=True)
            bank(graph, staging, split, args.sizes, count, args.seed + offset, max_len, seen,
                 graph_name=args.graph)
            (staging / path.name).replace(path)
        else:
            _, entries = load_bank(path)
            for entry in entries:
                keys = query_keys(entry)
                if any(key in seen for key in keys):
                    raise ValueError(f"Overlapping query banks at {path}")
                seen.update(keys)
        manifest[split] = checksum(path)
    return manifest


@dataclass
class Benchmark:
    args: argparse.Namespace
    index: NLFIndex
    device_graph: DeviceGraph | None
    model: object

    def prepare(self, case):
        return prepare(case, self.index, self.args, torch.device(self.args.device),
                       self.device_graph, self.index.graph.num_labels)

    @torch.inference_mode()
    def labels(self, cases, stream):
        for i, case in enumerate(cases):
            space, _, checker, _, _ = self.prepare(case)
            for rank in RANKERS:
                model = self.model if rank == "neugn" else None
                hook = rank_hook(model, case, self.args) if model is not None else None
                config = SimpleNamespace(steps=self.args.label_steps, depths=(0, case.query.n - 2),
                                         delays=self.args.delays, samples_per_depth=1,
                                         seconds=self.args.label_seconds)
                rng = Random(f"{self.args.seed}/{case.key}/{rank}")
                _, _, pools = sample_probes(space, config, rng, reorder=hook)
                for delay in self.args.delays:
                    pool = [p for (age, _), rows in pools.items() if age == delay for p in rows]
                    for probe in rng.sample(pool, min(self.args.samples, len(pool))):
                        verdict, reason, cost = measure_check(checker, probe, "FULL")
                        saved = 0.
                        if verdict == "unsat":
                            replay = search(space, seconds=self.args.replay_seconds,
                                            step_limit=self.args.replay_steps, continuation=probe.continuation,
                                            reorder=hook, prefix=probe.mapping)
                            if replay["outcome"] == "sat":
                                raise AssertionError("FULL rejected a feasible continuation")
                            saved = replay["seconds"]
                        row = dict(query=case.key, ranker=rank, delay=delay, verdict=verdict,
                                   reason=reason, features=domain_features(case.query.n, probe),
                                   useful=saved > cost, gain_ms=1000 * (saved - cost))
                        stream.write(json.dumps(row) + "\n")
            if (i + 1) % 20 == 0:
                print(f"Training traces: {i + 1}/{len(cases)}", flush=True)

    def trial(self, case, prepared, gates, thresholds, mode, config):
        return timed(case, prepared, self.model, None, gates, thresholds, mode, config)

    def evaluate(self, cases, modes, gates, thresholds, seconds, repeats, split, db, *,
                 mode_order=None, progress=None):
        rows = []
        cached_count = 0
        requested = {mode[0] for mode in modes}
        mode_order = modes if mode_order is None else mode_order
        config = SimpleNamespace(**(vars(self.args) | {"seconds": seconds}))
        for i, (case, entry) in enumerate(cases):
            prepared = None
            for repeat in range(repeats):
                rng = Random(f"{self.args.seed}/{split}/{case.key}/{repeat}")
                for mode in rng.sample(mode_order, len(mode_order)):
                    name = mode[0]
                    if name not in requested:
                        continue
                    key = (split, case.key, repeat, name)
                    cached = db.execute("SELECT row FROM trials WHERE split=? AND query=? AND repeat=? AND mode=?", key).fetchone()
                    if cached:
                        cached_count += 1
                        rows.append(json.loads(cached[0]))
                        continue
                    if prepared is None:
                        prepared = self.prepare(case)
                    row = self.trial(case, prepared, gates, thresholds, mode, config)
                    if row["outcome"] == "sat" and not row["solved"]:
                        row["outcome"] = "timeout"
                    row.update(repeat=repeat, deadline=seconds, size=case.query.n, density=entry.density,
                               probes=row["trigger_calls"])
                    for metric in ("steps", "gate_calls", "checks", "cuts", "gate_seconds", "check_seconds"):
                        row.setdefault(metric, 0)
                    db.execute("INSERT INTO trials VALUES (?, ?, ?, ?, ?)", (*key, json.dumps(row)))
                    db.commit()
                    rows.append(row)
            if (i + 1) % 20 == 0 or i + 1 == len(cases):
                print(f"{progress or split}: {i + 1}/{len(cases)} queries "
                      f"({cached_count} reused, {len(rows) - cached_count} new trials)", flush=True)
        return rows


def ridge(rows):
    x = np.array([r["features"] for r in rows])
    y = np.clip([r["gain_ms"] for r in rows], -10, 10)
    center, scale = x.mean(axis=0), np.maximum(x.std(axis=0), 1e-6)
    z = (x - center) / scale
    weights = np.linalg.solve(z.T @ z + np.eye(z.shape[1]), z.T @ (y - y.mean())) / scale
    return float(y.mean() - center @ weights), weights.tolist()


def calibrate(benchmark, labels, cases, db):
    args = benchmark.args
    modes, gates, thresholds, options = [], {}, {}, {}
    # Preserve the original fit order, candidate names and thresholds so rows
    # written by the one-pass calibration refer to the same fitted policies.
    for rank in RANKERS:
        modes.append((rank + "_off", rank, "skip", 0, False))
        for delay in args.delays:
            modes.append((f"{rank}_rule{delay}", rank, "full", delay, False))
            subset = [r for r in labels if r["ranker"] == rank and r["delay"] == delay]
            if not any(row["useful"] for row in subset) or all(row["useful"] for row in subset):
                continue
            for family, gate in (("logistic", fit(subset)), ("gain", ridge(subset))):
                scores = [score(gate, r["features"]) for r in subset]
                for i, threshold in enumerate(sorted(set(np.quantile(scores, [.25, .5, .75, .9]).tolist() + [0.]))):
                    name = f"{rank}_{delay}_{family}_{i}"
                    modes.append((name, rank, "light_domains", delay, False))
                    thresholds[name], gates[name] = threshold, gate
                    options[name] = family
    grouped = defaultdict(list)

    def measure(subset, progress):
        if subset:
            for row in benchmark.evaluate(cases, subset, gates, thresholds, args.seconds,
                                          args.validation_repeats, "validation", db,
                                          mode_order=modes, progress=progress):
                grouped[row["mode"]].append(row)

    def cost(mode):
        runs = grouped[mode[0]]
        return (sum(charged(row) for row in runs), -sum(row["solved"] for row in runs),
                sum(row["checks"] for row in runs), mode[0])

    controls = [m for m in modes if m[2] != "light_domains"]
    measure(controls, "Validation 1/2 (heuristics)")
    rules = {rank: min((m for m in controls if m[1] == rank and m[2] == "full"), key=cost)
             for rank in RANKERS}
    learned_modes = [m for m in modes if m[2] == "light_domains" and m[3] == rules[m[1]][3]]
    measure(learned_modes, "Validation 2/2 (learned)")

    selected, report = [], {}
    for rank in RANKERS:
        plain = next(m for m in controls if m[0] == f"{rank}_off")
        rule = rules[rank]
        candidates = [m for m in learned_modes if m[1] == rank and any(r["checks"] for r in grouped[m[0]])]
        learned = min(candidates, key=cost, default=None)
        control = (f"{rank}_rule", *rule[1:])
        model = (f"{rank}_learned", rank, "light_domains", rule[3], False)
        if learned:
            name = learned[0]
            gates[model[0]], thresholds[model[0]] = gates[name], thresholds[name]
        else:
            # Keep the same candidate check opportunities and make a documented skip decision.
            gates[model[0]], thresholds[model[0]] = (-100., [0.] * 11), 1e20
        selected.extend((plain, control, model))
        report[rank] = dict(rule=rule[0], learned=learned[0] if learned else None,
                            model_family=options.get(learned[0]) if learned else None,
                            fallback=None if learned else "no_fitted_policy_fired_on_validation",
                            train_positives=sum(r["useful"] for r in labels if r["ranker"] == rank and r["delay"] == rule[3]))
    return dict(modes=selected, gates=gates, thresholds=thresholds, selected=report,
                validation={mode[0]: cost(mode) for mode in (*controls, *learned_modes)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph", required=True, choices=SIZES)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--raw-dir", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cuda:0")
    parser.add_argument("--sizes", type=int, nargs="+")
    parser.add_argument("--delays", type=int, nargs="+", default=(0, 16, 64, 128, 256))
    parser.add_argument("--exclude-bank", type=Path, action="append", default=[])
    parser.add_argument("--seconds", type=float, default=2.)
    parser.add_argument("--label-seconds", type=float, default=2.)
    parser.add_argument("--replay-seconds", type=float, default=.08)
    for key, value in dict(seed=731109, train_queries=24, validation_queries=16, test_queries=60,
                           steps=100000, label_steps=6000, replay_steps=4096, samples=3,
                           validation_repeats=2, repeats=3, rank_depth=10, fragment_budget=256,
                           arc_rounds=16, bootstrap=2000).items():
        parser.add_argument("--" + key.replace("_", "-"), type=int, default=value)
    args = parser.parse_args()
    args.sizes = tuple(args.sizes or SIZES[args.graph])
    args.delays = tuple(sorted(set(args.delays)))
    if (min(args.delays) < 0 or min(args.sizes) < 3 or len(set(args.sizes)) != len(args.sizes)
        or any(not np.isfinite(v) or v <= 0 for k, v in vars(args).items()
               if isinstance(v, (int, float)) and k not in ("seed", "bootstrap"))
        or args.seed < 0 or args.bootstrap < 0):
        parser.error("Invalid query sizes, delays, counts or limits")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    if args.raw_dir:
        loaders.RAW_DIR = args.raw_dir
    graph = loaders.load_wikics() if args.graph == "wikics" else load_dblp_proxy15()
    ranker = load_ranker(args.checkpoint, graph, args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    request = dict(config=vars(args), graph_sha256=graph_digest(graph),
                   vertices=graph.n, edges=graph.m, labels=graph.num_labels,
                   checkpoint_sha256=checksum(args.checkpoint),
                   exclusions={str(path): checksum(path) for path in args.exclude_bank},
                   torch=torch.__version__, gpu=torch.cuda.get_device_name() if args.device != "cpu" else None,
                   cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"))
    request = json.loads(json.dumps(request, default=str))
    request_path = args.out / "settings.json"
    if request_path.exists() and json.loads(request_path.read_text()) != request:
        raise ValueError("Resume requires matching graph, checkpoint and experiment settings")
    write_json(request_path, request)
    digests = banks(graph, args, ranker.cfg.max_len)
    manifest = args.out / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text())["bank_sha256"] != digests:
        raise ValueError("Query banks changed since the run started")
    write_json(manifest, {**request, "bank_sha256": digests})
    bench = Benchmark(args, NLFIndex(graph), DeviceGraph(graph, args.device) if args.device != "cpu" else None, ranker)

    def cases(split):
        return list(zip(*load_bank(args.out / f"{split}.json"), strict=True))

    label_path = args.out / "training.jsonl"
    if not label_path.exists():
        with label_path.with_suffix(".tmp").open("w") as stream:
            bench.labels([case for case, _ in cases("train")], stream)
        label_path.with_suffix(".tmp").replace(label_path)
    labels = [json.loads(line) for line in label_path.read_text().splitlines()]
    with sqlite3.connect(args.out / "trials.sqlite") as db:
        db.execute("CREATE TABLE IF NOT EXISTS trials (split TEXT, query TEXT, repeat INTEGER, mode TEXT, row TEXT,"
                   " PRIMARY KEY (split,query,repeat,mode))")
        path = args.out / "calibration.json"
        if path.exists():
            calibration = json.loads(path.read_text())
        else:
            calibration = calibrate(bench, labels, cases("validation"), db)
            write_json(path, calibration)
        rows = bench.evaluate(cases("test"), calibration["modes"], calibration["gates"], calibration["thresholds"],
                              args.seconds, args.repeats, "test", db)
    with (args.out / "records.jsonl").open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")
    contrasts = [(f"{rank}_{mode}", f"{rank}_{base}") for rank in RANKERS
                 for mode, base in (("rule", "off"), ("learned", "off"), ("learned", "rule"))]
    contrasts += [(f"neugn_{mode}", f"dfs_{mode}") for mode in ("off", "rule", "learned")]
    groups = defaultdict(list)
    for row in rows:
        groups[f'{row["size"]}_{row["density"]}'].append(row)
    write_json(args.out / "summary.json", dict(all=paired_report(rows, contrasts, bootstrap=args.bootstrap),
               by_size_density={key: paired_report(group, contrasts, bootstrap=args.bootstrap)
                                for key, group in sorted(groups.items())}))


if __name__ == "__main__":
    main()
