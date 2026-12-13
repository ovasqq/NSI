"""Evaluate the OLD (NLF) inductive model on arbitrary graphs (ablation).

Same protocol as experiments.fms, but uses models/old_nlf (the pre-refactor
architecture with the neighbour-label histogram).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from data.loaders import load
from experiments.fms import RESULTS_DIR, run_query, summarize
from old_nlf.hook import InductiveReorder
from old_nlf.load import load_old
from queries.storage import load_query_set, query_set_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", default="small_hamster")
    ap.add_argument("--size", type=int, default=8)
    ap.add_argument("--density", default="dense")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--max-depth", type=int, default=3)
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--budget", type=int, default=1_000_000)
    ap.add_argument("--k", type=int, default=1)
    ap.add_argument("--tag", default="old_nlf")
    args = ap.parse_args()

    g = load(args.graph)
    qpath = query_set_path(args.graph, args.size, args.density)
    queries, _ = load_query_set(qpath)
    queries = queries[: args.limit]
    model = load_old(Path(args.checkpoint), g)
    factory = lambda q, g, cand, order: InductiveReorder(model, q, args.max_depth, cand=cand)

    records = []
    for i, q in enumerate(queries):
        r = run_query(q.graph, g, factory, k=args.k, budget=args.budget)
        records.append(dict(query=i, **r))
    summary = summarize(records, args.k, args.budget)
    tag = f"{args.graph}_size{args.size}_{args.density}_{args.tag}"
    out = RESULTS_DIR / f"{tag}.json"
    out.write_text(json.dumps(dict(config=vars(args), summary=summary, records=records), indent=1))
    print(f"{tag}: solved {summary['solved']}/{summary['queries']}, "
          f"median FMS {summary['median_fms']}")


if __name__ == "__main__":
    main()
