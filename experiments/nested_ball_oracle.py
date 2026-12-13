"""CPU pilot for first-match DFS in successively smaller data-graph balls.

    python -m experiments.nested_ball_oracle --output experiments/results/wikics_nested_ball_cpu.json

Known query origins guide centre selection. The same NLF domains and GQL order
are used in all modes, with domains masked for each local search.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from data.loaders import load
from queries.random_walk import Query, generate_query_set
from search.enumerate import enumerate_matches
from search.filter import nlf_filter
from search.graph import Graph
from search.order import gql_order


def bounded_distances(g: Graph, start: int, radius: int) -> np.ndarray:
    distances = np.full(g.n, radius + 1, dtype=np.int64)
    distances[start] = 0
    frontier = np.array([start])
    for depth in range(1, radius + 1):
        neighbours = np.concatenate([g.adj[u] for u in frontier])
        distances[neighbours[distances[neighbours] > depth]] = depth
        frontier = np.flatnonzero(distances == depth)
        if not frontier.size:
            break
    return distances


def witness_radii(g: Graph, origin: list[int], max_radius: int) -> np.ndarray:
    """At each centre, return the farthest witness distance, capped at R+1."""
    radii = np.zeros(g.n, dtype=np.int64)
    for vertex in origin:
        np.maximum(radii, bounded_distances(g, vertex, max_radius), out=radii)
    return radii


def choose_ball(g: Graph, radii: np.ndarray, radius: int, parent: np.ndarray,
                parent_center: int | None, shortlist: int) -> tuple[int, np.ndarray] | None:
    eligible = np.flatnonzero(parent & (radii <= radius))
    centers = eligible[np.argsort(g.degree[eligible], kind="stable")[:shortlist]].tolist()
    if parent_center is not None and radii[parent_center] <= radius and parent_center not in centers:
        centers.append(parent_center)

    best = None
    best_size = int(parent.sum())
    for center in centers:
        ball = bounded_distances(g, center, radius) <= radius
        size = int(ball.sum())
        if size < best_size and not np.any(ball & ~parent):
            best = center, ball
            best_size = size
    return best


def nested_chain(g: Graph, radii: np.ndarray, schedule: list[int],
                 shortlist: int) -> tuple[list[dict], np.ndarray]:
    parent = np.ones(g.n, dtype=bool)
    parent_center = None
    chain = []
    for radius in schedule:
        child = choose_ball(g, radii, radius, parent, parent_center, shortlist)
        if child is not None:
            parent_center, parent = child
            chain.append(dict(center=parent_center, radius=radius, vertices=int(parent.sum())))
    return chain, parent


def run_query(query: Query, g: Graph, args: argparse.Namespace, index: int) -> dict:
    q, origin = query.graph, query.origin
    started = perf_counter()
    cand = nlf_filter(q, g)
    order = gql_order(q, cand)
    shared_seconds = perf_counter() - started

    started = perf_counter()
    radii = witness_radii(g, origin, args.radii[0])
    witness_seconds = perf_counter() - started
    whole_graph = np.ones(g.n, dtype=bool)
    min_radius = int(radii.min())

    started = perf_counter()
    chain, final = nested_chain(g, radii, args.radii, args.shortlist)
    nested_seconds = perf_counter() - started
    started = perf_counter()
    if min_radius <= args.radii[0]:
        direct, direct_mask = nested_chain(g, radii, [min_radius], args.shortlist)
    else:
        direct, direct_mask = [], whole_graph
    direct_seconds = perf_counter() - started

    row = dict(size=q.n, density=query.density, index=index, origin=origin,
               minimum_witness_radius=min_radius if min_radius <= args.radii[0] else None,
               shared_seconds=shared_seconds,
               witness_seconds=witness_seconds)
    modes = [
        ("baseline", [], whole_graph, 0.0),
        ("nested", chain, final, nested_seconds),
        ("direct", direct, direct_mask, direct_seconds),
    ]
    # Rotate search order so each mode sometimes runs first.
    offset = index % len(modes)
    for name, balls, mask, selection_seconds in modes[offset:] + modes[:offset]:
        if not mask[origin].all():
            raise RuntimeError("restricted search lost the known witness")

        # Cost if an ideal predictor supplied the selected centers directly.
        started = perf_counter()
        replay = whole_graph
        for step in balls:
            ball = bounded_distances(g, step["center"], step["radius"]) <= step["radius"]
            if np.any(ball & ~replay) or ball.sum() >= replay.sum() or not ball[origin].all():
                raise RuntimeError("invalid nested-ball transition")
            replay = ball
        if not np.array_equal(replay, mask):
            raise RuntimeError("replay differs from the oracle search region")
        replay_seconds = perf_counter() - started if balls else 0.0

        started = perf_counter()
        domains = [domain[mask[domain]] for domain in cand] if balls else cand
        dfs_started = perf_counter()
        result = enumerate_matches(
            q, g, domains, order, max_matches=1, max_steps=args.steps,
            deadline=dfs_started + args.deadline, store_embeddings=True,
        )
        search_seconds = perf_counter() - started
        if result.embeddings:
            image = result.embeddings[0]
            if (len(set(image)) != q.n or not mask[list(image)].all()
                    or not np.array_equal(g.labels[list(image)], q.labels)
                    or any(not g.has_edge(image[u], image[v]) for u, v in q.edges())):
                raise RuntimeError("invalid embedding returned by DFS")
        elif result.complete:
            raise RuntimeError("DFS exhausted a region with a known witness")
        row[name] = dict(
            chain=balls, vertices=int(mask.sum()), candidates=sum(map(len, domains)),
            fms=result.first_match_step, steps=result.steps, timed_out=result.timed_out,
            search_seconds=search_seconds, replay_seconds=replay_seconds,
            selection_seconds=selection_seconds,
            ideal_seconds=shared_seconds + replay_seconds + search_seconds,
            oracle_seconds=shared_seconds + (witness_seconds if name != "baseline" else 0.0)
            + selection_seconds + search_seconds,
        )
    return row


def summarize(rows: list[dict]) -> dict:
    summary = {}
    for name in ("baseline", "nested", "direct"):
        runs = [row[name] for row in rows]
        fms = [run["fms"] for run in runs if run["fms"] is not None]
        summary[name] = dict(
            solved=len(fms),
            median_vertices=median(run["vertices"] for run in runs),
            median_candidates=median(run["candidates"] for run in runs),
            median_fms=median(fms) if fms else None,
            total_search_seconds=sum(run["search_seconds"] for run in runs),
            total_ideal_seconds=sum(run["ideal_seconds"] for run in runs),
            total_oracle_seconds=sum(run["oracle_seconds"] for run in runs),
        )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph", default="wikics")
    parser.add_argument("--sizes", type=int, nargs="+", default=[16, 24, 32])
    parser.add_argument("--count", type=int, default=10, help="Queries per size and density")
    parser.add_argument("--radii", type=int, nargs="+", default=[5, 4, 3, 2, 1])
    parser.add_argument("--shortlist", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=100_000)
    parser.add_argument("--deadline", type=float, default=0.5, help="DFS seconds per mode")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (min(args.radii) < 1 or args.radii != sorted(set(args.radii), reverse=True)
            or min(args.count, args.shortlist, args.steps, args.deadline) <= 0):
        parser.error("radii must be strictly decreasing and all limits positive")

    g = load(args.graph)
    # Build the graph's shared NLF cache before timing individual queries.
    g.neighbor_label_counts(0)
    records = []
    groups = {}
    for size in args.sizes:
        for density_index, density in enumerate(("dense", "sparse")):
            seed = args.seed + 2 * size + density_index
            queries = generate_query_set(g, size, density, args.count, seed)
            if len(queries) != args.count:
                raise RuntimeError(f"only {len(queries)} of {args.count} {size} {density} queries")
            group = [run_query(query, g, args, index) for index, query in enumerate(queries)]
            key = f"{size}_{density}"
            groups[key] = summarize(group)
            records.extend(group)
            print(key, json.dumps(groups[key]), flush=True)

    summary = summarize(records)
    args.output.write_text(json.dumps(dict(
        config={**vars(args), "output": str(args.output)}, vertices=g.n, edges=g.m,
        queries=len(records), summary=summary, groups=groups, records=records,
    ), indent=2) + "\n")
    print("overall", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
