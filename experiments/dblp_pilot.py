"""Paired CPU pilot on SNAP DBLP with uniform proxy labels and ID-order DFS."""
import argparse
import json
import random
from pathlib import Path
from types import SimpleNamespace


from data.dblp import DIGEST, URL, load_dblp_proxy15
from experiments.fragment_switch import run
from queries.random_walk import generate_query_set

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--count", type=int, default=8, help="queries per size")
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    graph = load_dblp_proxy15()
    config = SimpleNamespace(domain_strategy="incremental", depth=10, device="cpu",
                             proposals=12, fragment_budget=256, budget=5000, time_limit=30)
    graph.neighbor_label_counts(0)  # shared static index
    order = random.Random(19)
    rows = []
    for size in (16, 32):
        queries = generate_query_set(graph, size, None, args.count, size)
        assert len(queries) == args.count
        for i, query in enumerate(queries):
            modes = ["forward", "switch"]
            order.shuffle(modes)
            for mode in modes:
                result = run(query, graph, None, config, mode, 256)
                rows.append(dict(size=size, query=i, origin=query.origin,
                                 density=query.density, **result))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(source=URL, sha256=DIGEST, labels="uniform15 seed19",
                                          ranker="none", threshold=256, config=vars(config),
                                          results=rows), indent=2) + "\n")


if __name__ == "__main__":
    main()
