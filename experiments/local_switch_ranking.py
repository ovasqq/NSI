"""Local paired CPU benchmark on the first eight queries of four Hamster groups."""
import json
import random
from argparse import ArgumentParser, Namespace
from pathlib import Path
from statistics import median

import torch

from data.loaders import load
from experiments.fragment_switch import run
from queries.storage import load_query_set, query_set_path
from train.train_neugn import load_model


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    model = load_model(Path("checkpoints/hamster/paper/model.pt"), "cpu")
    graph = load("hamster")
    settings = Namespace(depth=10, device="cpu", budget=10000, time_limit=60,
                         proposals=12, fragment_budget=256)
    modes = {"switch": ("incremental", "full"), "domain": ("shared", "domain"),
             "support": ("shared", "domain-support"), "deep": ("shared", "domain-all")}
    rng = random.Random(42)
    records = []
    for size in (16, 32):
        for density in ("dense", "sparse"):
            queries, _ = load_query_set(query_set_path("hamster", size, density))
            for index, query in enumerate(queries[:8]):
                if not records:
                    for strategy, ranking in modes.values():
                        settings.domain_strategy, settings.ranking = strategy, ranking
                        run(query, graph, model, settings, "switch", 256)
                for repeat in range(3):
                    for name in rng.sample(list(modes), len(modes)):
                        settings.domain_strategy, settings.ranking = modes[name]
                        record = run(query, graph, model, settings, "switch", 256)
                        records.append(dict(record, variant=name, size=size, density=density,
                                            index=index, repeat=repeat))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(records, indent=2) + "\n")
    for name in modes:
        rows = [row for row in records if row["variant"] == name]
        first = rows[::3]
        elapsed = sum(median(row["seconds"] for row in rows[i:i+3]) for i in range(0, len(rows), 3))
        print(name, sum(r["solved"] for r in first), sum(r["steps"] for r in first),
              median(r["fms"] for r in first if r["solved"]), round(elapsed, 3))


if __name__ == "__main__":
    main()
