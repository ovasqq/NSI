"""Compare dynamic DFS and two frozen NeuGN rankers on Hamster or WikiCS."""

import argparse
from collections import defaultdict
import csv
from hashlib import file_digest
from math import inf, isfinite
from pathlib import Path
from random import Random
from statistics import median

import numpy as np
import torch

from data.loaders import load
from experiments.benchmark_dblp_neugn_size20 import run_trial
from experiments.benchmark_dblp_night import load_bank
from experiments.run_dblp_night import dump
from experiments.train_branch_selector import json_line, query_keys
from queries.euler import euler_sequence
from queries.random_walk import sample_query
from queries.storage import load_query_set, save_query_set
from search.nlf_index import NLFIndex
from train.dataset import component_sizes
from train.train_neugn import load_model

SIZES = (16, 24, 32)
MODES = ("dfs", "legacy", "paper")
CONTRASTS = (("legacy", "dfs"), ("paper", "dfs"), ("paper", "legacy"))


def make_bank(graph, out, graph_name, count, seed, max_len):
    entries, keys, seen = [], [], set()
    components = component_sizes(graph)
    for size in SIZES:
        starts = np.flatnonzero(components >= size)
        for sparse, density in enumerate(("dense", "sparse")):
            rng = np.random.default_rng([seed, size, sparse])
            accepted = 0
            for _ in range(200_000):
                query = sample_query(graph, size, rng, start=int(rng.choice(starts)))
                if query is None or query.density != density:
                    continue
                if 2*query.graph.m+1 > max_len and len(euler_sequence(query.graph)) > max_len:
                    continue
                signatures = query_keys(query)
                if any(key in seen for key in signatures):
                    continue
                seen.update(signatures)
                entries.append(query)
                keys.append(f"{size}_{density}_{accepted}")
                accepted += 1
                if accepted == count:
                    break
            if accepted != count:
                raise ValueError(f"Collected {accepted}/{count} queries for {size} {density}")
    save_query_set(out/"queries.json", entries, dict(keys=keys, graph=graph_name, seed=seed, max_len=max_len))
    print(f"{graph_name}: {len(entries)} queries", flush=True)


def checkpoint_info(path, graph_name, graph, variant):
    ck = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    cfg = ck["config"]
    saved = ck.get("args", {})
    if cfg.get("input_variant", "legacy") != variant:
        raise ValueError(f"{path} does not contain a {variant} checkpoint")
    if (cfg["num_g"], cfg["num_labels"]) != (graph.n, graph.num_labels):
        raise ValueError(f"{path} does not match the graph and label vocabulary")
    if saved.get("graph", graph_name) != graph_name:
        raise ValueError(f"{path} belongs to {saved['graph']}, expected {graph_name}")
    with path.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    return dict(path=path.resolve(), sha256=digest, epochs=ck["epoch"]+1,
                max_len=cfg["max_len"], train_sizes=[saved.get("min_size"), saved.get("max_size")])


def run_trials(cases, index, models, args, out, repeats, seconds):
    rng = Random(args.seed)
    rows = []
    with out.open("w", buffering=1) as stream:
        for repeat in range(repeats):
            for position, (case, entry) in enumerate(rng.sample(cases, len(cases)), 1):
                for mode in rng.sample(MODES, len(MODES)):
                    search_mode = "dynamic" if mode == "dfs" else "dynamic_neugn"
                    row = run_trial(case, index, models.get(mode), args, search_mode, seconds, args.steps)
                    row.update(mode=mode, size=case.query.n, density=entry.density,
                               query=case.key, repeat=repeat)
                    rows.append(row)
                    json_line(stream, row)
                if position % 20 == 0 or position == len(cases):
                    print(f"{out.stem}: repeat {repeat+1}/{repeats}, {position}/{len(cases)} queries", flush=True)
    return rows


def reports(rows, phase):
    groups = defaultdict(list)
    for row in rows:
        groups["all"].append(row)
        groups[f"{row['size']}_{row['density']}"].append(row)
    totals, paired = [], []
    for group, subset in groups.items():
        by_mode = {mode: [r for r in subset if r["mode"] == mode] for mode in MODES}
        lookup = {(r["mode"], r["query"], r["repeat"]): r for r in subset}
        for mode, trials in by_mode.items():
            solved = [r for r in trials if r["solved"]]
            totals.append(dict(phase=phase, group=group, mode=mode, trials=len(trials),
                solved=len(solved), total_s=sum(r["seconds"] for r in trials),
                median_solved_ms=1000*median(r["seconds"] for r in solved) if solved else None,
                median_fms=median(r["fms"] for r in solved) if solved else None,
                steps=sum(r["steps"] for r in trials),
                rank_s=sum(r["rank_seconds"] for r in trials), rank_calls=sum(r["rank_calls"] for r in trials)))
        for mode, control in CONTRASTS:
            pairs = [(r, lookup[control, r["query"], r["repeat"]]) for r in by_mode[mode]]
            common = [(r, b) for r, b in pairs if r["solved"] and b["solved"]]
            def ratio_delta(field):
                return 100*(sum(r[field] for r, _ in common)/sum(b[field] for _, b in common)-1) if common else None
            paired.append(dict(phase=phase, group=group, mode=mode, control=control,
                common=len(common), gained=sum(r["solved"] and not b["solved"] for r, b in pairs),
                lost=sum(b["solved"] and not r["solved"] for r, b in pairs),
                common_time_delta_pct=ratio_delta("seconds"), common_fms_delta_pct=ratio_delta("fms"),
                median_paired_ms=1000*median(r["seconds"]-b["seconds"] for r,b in common) if common else None,
                median_paired_fms_delta=median(r["fms"]-b["fms"] for r,b in common) if common else None))
    return totals, paired


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def markdown(path, graph, totals, pairs, repetitions):
    def number(value):
        if value is None:
            return "—"
        return f"{value:.2f}".rstrip("0").rstrip(".").replace(".", ",")
    lines = [f"## {graph}", "", "**Поиск первого вложения**", "",
             "| Фаза | Группа | Режим | Решено | Сумма, с | Медиана, мс | Медиана FMS | NeuGN, с |",
             "|---|---|---|---:|---:|---:|---:|---:|"]
    for row in totals:
        values = [number(row[k]) for k in ("total_s", "median_solved_ms", "median_fms", "rank_s")]
        lines.append(f"| {row['phase']} | {row['group']} | {row['mode']} | "
                     f"{row['solved']}/{row['trials']} | " + " | ".join(values) + " |")
    lines += ["", "**Парное сравнение**", "",
              "| Фаза | Группа | Сравнение | Новые | Потери | Общие | Δ времени, % | Δ FMS, % |",
              "|---|---|---|---:|---:|---:|---:|---:|"]
    for row in pairs:
        lines.append(f"| {row['phase']} | {row['group']} | {row['mode']} vs {row['control']} | "
                     f"{row['gained']} | {row['lost']} | {row['common']} | "
                     f"{number(row['common_time_delta_pct'])} | {number(row['common_fms_delta_pct'])} |")
    lines += ["", "**Время по повторам**", "",
              "| Повтор | Режим | Решено | Сумма, с |",
              "|---:|---|---:|---:|"]
    for row in repetitions:
        lines.append(f"| {row['repeat']} | {row['mode']} | {row['solved']}/{row['trials']} | "
                     f"{number(row['total_s'])} |")
    lines += ["", "Сумма времени включает весь тест. Медианы относятся к успешным запускам. "
              "FMS — попытки назначения до первого вложения. Дельты сравнивают суммы по одним и тем же "
              "успешным повторам. timed учитывает дедлайн, step_only использует только лимит шагов.", ""]
    path.write_text("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("phase", choices=("bank", "eval"))
    ap.add_argument("--graph", choices=("hamster", "wikics"), required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--legacy", type=Path, required=True)
    ap.add_argument("--paper", type=Path)
    ap.add_argument("--bank", type=Path)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--queries", type=int, default=60, help="Per query size and density")
    ap.add_argument("--seed", type=int, default=74312)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--seconds", type=float, default=1.)
    ap.add_argument("--steps", type=int, default=30_000)
    ap.add_argument("--rank-depth", type=int, default=10)
    args = ap.parse_args()
    if min(args.queries, args.repeats, args.steps, args.rank_depth) < 1 or not isfinite(args.seconds) or args.seconds <= 0:
        ap.error("counts and budgets must be positive")
    if args.phase == "eval" and (args.paper is None or args.bank is None):
        ap.error("eval requires --paper and --bank")
    torch.set_num_threads(1)
    graph = load(args.graph)
    info = dict(legacy=checkpoint_info(args.legacy, args.graph, graph, "legacy"))
    args.out.mkdir(parents=True, exist_ok=False)
    if args.phase == "bank":
        make_bank(graph, args.out, args.graph, args.queries, args.seed, info["legacy"]["max_len"])
        return
    info["paper"] = checkpoint_info(args.paper, args.graph, graph, "paper")
    entries, metadata = load_query_set(args.bank)
    if metadata.get("graph") != args.graph or metadata["max_len"] > min(i["max_len"] for i in info.values()):
        raise ValueError("query bank is incompatible with the graph or checkpoint walk lengths")
    cases, entries = load_bank(args.bank)
    with args.bank.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    dump(args.out/"manifest.json", dict(parameters=vars(args), checkpoints=info, bank_sha256=digest,
         vertices=graph.n, edges=graph.m, labels=graph.num_labels))
    index = NLFIndex(graph)
    models = {v: load_model(getattr(args, v), "cpu").to(args.device) for v in ("legacy", "paper")}
    for model in models.values():
        run_trial(cases[0], index, model, args, "dynamic_neugn", inf, 32)
    totals, pairs, repetitions = [], [], []
    for phase, repeats, seconds in (("timed", args.repeats, args.seconds), ("step_only", 1, inf)):
        rows = run_trials(list(zip(cases, entries, strict=True)), index, models, args,
                          args.out/f"{phase}_trials.jsonl", repeats, seconds)
        result, paired = reports(rows, phase)
        totals += result
        pairs += paired
        if phase == "timed":
            for repeat in range(repeats):
                for mode in MODES:
                    selected = [r for r in rows if r["repeat"] == repeat and r["mode"] == mode]
                    repetitions.append(dict(repeat=repeat+1, mode=mode, trials=len(selected),
                        solved=sum(r["solved"] for r in selected), total_s=sum(r["seconds"] for r in selected)))
    write_csv(args.out/"summary.csv", totals)
    write_csv(args.out/"paired.csv", pairs)
    write_csv(args.out/"timed_repeats.csv", repetitions)
    markdown(args.out/"report.md", args.graph, totals, pairs, repetitions)
    print(f"Completed {args.graph}: {args.out/'report.md'}", flush=True)


if __name__ == "__main__":
    main()
