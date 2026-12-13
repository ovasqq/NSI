"""Compare frozen NeuGN rankings on shared dynamic DFS states."""

import argparse
from collections import defaultdict
from hashlib import file_digest
import json
from math import inf
from pathlib import Path
from statistics import median

import torch

from data.loaders import load
from models.hook import NeuGNReorder
from queries.storage import load_query_set
from search.dynamic_dfs import ordered_candidates
from search.enumerate import SearchSpace
from search.nlf_index import NLFIndex
from search.pruning import ResidualPruner
from search.selector_dfs import Frame, search
from train.train_neugn import load_model


def sample_states(space, rank_depth, step_limit, max_states):
    states = []

    def observe(depth, vertex, mapping, candidates):
        if depth < rank_depth and len(states) < max_states:
            states.append((depth, vertex, mapping.copy(), candidates))
        return candidates

    search(space, seconds=inf, step_limit=step_limit, reorder=observe)
    return states


def replay_prefix(space, pruner, prefix, depth):
    domains = dict(enumerate(space.cand_set))
    for _ in range(depth):
        vertex, _ = ordered_candidates(space, domains)
        domains = pruner.extend_domains(domains, vertex, prefix[vertex])
        if domains is None:
            raise AssertionError("The sampled DFS prefix cannot be replayed")
    return domains


def summarize(rows):
    result = {}
    for mode in ("dfs", "legacy", "paper"):
        first = defaultdict(int)
        top_three = defaultdict(int)
        for row in rows:
            outcomes = [row["probes"][str(image)]["outcome"] for image in row["ranks"][mode]]
            first[outcomes[0]] += 1
            verdict = "unsat"
            if "sat" in outcomes:
                verdict = "sat"
            elif "step_limit" in outcomes:
                verdict = "step_limit"
            top_three[verdict] += 1
        result[mode] = dict(top1=dict(first), top3=dict(top_three))
    paired = defaultdict(int)
    paired_steps = []
    for row in rows:
        legacy, paper = (row["ranks"][mode][0] for mode in ("legacy", "paper"))
        if legacy == paper:
            paired["same_first_candidate"] += 1
            continue
        old, new = (row["probes"][str(image)] for image in (legacy, paper))
        paired[f'{old["outcome"]}_to_{new["outcome"]}'] += 1
        if old["outcome"] == new["outcome"] == "sat":
            paired_steps.append(new["steps"] - old["steps"])
    return dict(states=len(rows), modes=result, paired_first=dict(paired),
                median_step_delta_both_sat=median(paired_steps) if paired_steps else None)


def check_hash(path, expected):
    with path.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch for {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--states-per-query", type=int, default=24)
    parser.add_argument("--probe-steps", type=int, default=1024)
    args = parser.parse_args()
    if min(args.states_per_query, args.probe_steps) < 1:
        parser.error("state and step limits must be positive")
    torch.set_num_threads(1)

    manifest = json.loads(args.manifest.read_text())
    params = manifest["parameters"]
    bank = Path(params["bank"])
    check_hash(bank, manifest["bank_sha256"])
    queries, meta = load_query_set(bank)
    graph = load(params["graph"])
    index = NLFIndex(graph)
    models = {}
    for variant, info in manifest["checkpoints"].items():
        path = Path(info["path"])
        check_hash(path, info["sha256"])
        models[variant] = load_model(path, args.device)

    rows = []
    groups = defaultdict(list)
    for query_key, entry in zip(meta["keys"], queries, strict=True):
        q = entry.graph
        space = SearchSpace(q, graph, index.filter(q), list(range(q.n)))
        states = sample_states(space, params["rank_depth"], params["steps"], args.states_per_query)
        pruner = ResidualPruner(space, "forward")
        hooks = {name: NeuGNReorder(model, q, params["rank_depth"], args.device, domain_only=True)
                 for name, model in models.items()} if states else {}
        for depth, vertex, prefix, candidates in states:
            domains = replay_prefix(space, pruner, prefix, depth)
            if ordered_candidates(space, domains) != (vertex, candidates):
                raise AssertionError("Replayed domain differs from the sampled DFS domain")
            ranks = {"dfs": candidates[:3]}
            for name, hook in hooks.items():
                ranks[name] = hook(depth, vertex, prefix, candidates)[:3]
            probes = {}
            for image in sorted({image for top in ranks.values() for image in top}):
                frame = Frame(domains, vertex, [image])
                result = search(space, seconds=inf, step_limit=args.probe_steps,
                                continuation=(frame,), prefix=prefix)
                probes[str(image)] = {key: result[key] for key in ("outcome", "steps")}
            row = dict(query=query_key, depth=depth, domain_size=len(candidates), ranks=ranks,
                       probes=probes)
            rows.append(row)
            groups[f"{q.n}_{entry.density}"].append(row)

    report = dict(manifest=str(args.manifest), graph=params["graph"], queries=len(queries),
                  probe_steps=args.probe_steps, states_per_query=args.states_per_query,
                  summary=summarize(rows), by_group={key: summarize(items) for key, items in groups.items()},
                  states=rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
