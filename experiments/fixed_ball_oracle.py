"""Compare CPU DFS globally and in oracle-selected WikiCS balls."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from data.loaders import load
from experiments.nested_ball_oracle import bounded_distances
from search.enumerate import enumerate_matches
from search.filter import nlf_filter
from search.graph import Graph
from search.order import gql_order


def small_balls(g: Graph) -> dict[tuple[int, ...], tuple[int, int]]:
    """Enumerate distinct graph balls having between 16 and 32 vertices."""
    balls = {}
    for center in range(g.n):
        seen = frontier = {center}
        radius = 0
        while frontier and len(seen) <= 32:
            frontier = set().union(*(g.adj_set[v] for v in frontier)) - seen
            if not frontier:
                break
            radius += 1
            seen = seen | frontier
            if 16 <= len(seen) <= 32:
                balls.setdefault(tuple(sorted(seen)), (center, radius))
    return balls


def oracle_ball(g, q, ordered_balls, cand, order):
    need = Counter(q.labels.tolist())
    uncertain = 0
    for vertices, labels, center, radius in ordered_balls:
        if len(vertices) < q.n or not need <= labels:
            continue
        domains = [np.intersect1d(domain, vertices, assume_unique=True) for domain in cand]
        if not all(len(domain) for domain in domains):
            continue
        result = enumerate_matches(
            q, g, domains, order, max_matches=1, pruning="domains", max_steps=100_000,
        )
        if result.num_matches:
            return (center, radius), uncertain
        uncertain += not result.complete
    return None, uncertain


def measure(g, q, cand, order, ball):
    started = perf_counter()
    if ball is None:
        vertices = g.n
        domains = cand
    else:
        center, radius = ball
        mask = bounded_distances(g, center, radius) <= radius
        vertices = int(mask.sum())
        domains = [domain[mask[domain]] for domain in cand]
    preparation_seconds = perf_counter() - started
    started = perf_counter()
    result = enumerate_matches(
        q, g, domains, order, max_matches=1, max_steps=100_000, deadline=started + 0.5,
    )
    return dict(ball=ball, vertices=vertices, fms=result.first_match_step,
                steps=result.steps, dfs_seconds=perf_counter() - started,
                preparation_seconds=preparation_seconds)


def run_query(g, origin, index, *, ordered_balls=None, known_ball=None):
    q = g.induced_subgraph(origin)
    started = perf_counter()
    cand = nlf_filter(q, g)
    order = gql_order(q, cand)
    shared_seconds = perf_counter() - started
    modes = [("global", None)]
    if ordered_balls is not None:
        fixed = (origin[0], 16)
        assert (bounded_distances(g, fixed[0], 16)[origin] <= 16).all()
        modes.append(("radius16", fixed))
        started = perf_counter()
        known_ball, uncertain = oracle_ball(g, q, ordered_balls, cand, order)
        oracle_seconds = perf_counter() - started
    else:
        uncertain = 0
        oracle_seconds = 0.0
    if known_ball is not None:
        modes.append(("small", known_ball))
    offset = index % len(modes)
    runs = {name: measure(g, q, cand, order, ball)
            for name, ball in modes[offset:] + modes[:offset]}
    return dict(size=q.n, density="dense" if 2 * q.m >= 3 * q.n else "sparse",
                origin=origin, shared_seconds=shared_seconds, oracle_seconds=oracle_seconds,
                unresolved_balls=uncertain, **runs)


def summarize(rows):
    summaries = {}
    for mode in ("radius16", "small"):
        paired = [row for row in rows if mode in row]
        if not paired:
            continue
        comparison = {}
        for name in ("global", mode):
            runs = [row[name] for row in paired]
            comparison[name] = dict(
                solved=sum(run["fms"] is not None for run in runs),
                vertices=median(run["vertices"] for run in runs),
                dfs_seconds=sum(run["dfs_seconds"] for run in runs),
                preparation_seconds=sum(run["preparation_seconds"] for run in runs),
                total_seconds=sum(run["dfs_seconds"] + run["preparation_seconds"]
                                  + row["shared_seconds"] for run, row in zip(runs, paired)),
            )
        summaries[mode] = dict(queries=len(paired), **comparison)
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Prior WikiCS pilot records")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    g = load("wikics")
    g.neighbor_label_counts(0)
    balls = small_balls(g)
    ordered_balls = [
        (np.array(vertices), Counter(g.labels[list(vertices)].tolist()), center, radius)
        for vertices, (center, radius) in sorted(balls.items(), key=lambda item: len(item[0]))
    ]
    sixteens = [(list(vertices), ball) for vertices, ball in balls.items() if len(vertices) == 16]
    sample = np.random.default_rng(0).choice(len(sixteens), 20, replace=False)
    curated = [
        run_query(g, sixteens[i][0], index, known_ball=sixteens[i][1])
        for index, i in enumerate(sample)
    ]
    print("Known 16-vertex balls:", json.dumps(summarize(curated)), flush=True)
    prior = json.loads(args.input.read_text())["records"]
    original = []
    for index, row in enumerate(prior):
        original.append(run_query(g, row["origin"], index, ordered_balls=ordered_balls))
        if len(original) % 20 == 0:
            print(f"Original WikiCS queries: {len(original)}/{len(prior)}", flush=True)
    print("Original WikiCS queries:", json.dumps(summarize(original)), flush=True)
    args.output.write_text(json.dumps(dict(
        graph="wikics", source=str(args.input), ball_counts=dict(Counter(map(len, balls))),
        original_summary=summarize(original), curated_summary=summarize(curated),
        original=original, curated=curated,
    ), indent=2) + "\n")


if __name__ == "__main__":
    main()
