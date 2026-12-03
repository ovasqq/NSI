"""Counterfactual replay and paired reporting for NELL selector decisions."""
import json
from collections import Counter, defaultdict, deque
from random import Random
from types import SimpleNamespace

import numpy as np

from experiments.nell_ac3_predict import label_branch
from experiments.nell_frontier import explore, probe


def emit(file, row):
    file.write(json.dumps(row, separators=(",", ":"))+"\n")


def audit(kernel, policy, mode, meta, steps, seconds, args, events, samples):
    rng = Random(str((args.seed, meta)))
    pools, counts = defaultdict(list), Counter()
    def capture(kind, value, stack, pending, budget, action, cost, info):
        node = value.node if kind == "order" else value
        group = (kind, action)
        counts[group] += 1
        row = dict(**meta, kind=kind, action=action, event=counts[group], depth=node.depth,
                   mapping=node.mapping, remaining_steps=budget[0], remaining_seconds=budget[1],
                   min_width=min(map(len, node.domains.values())), queue=len(pending),
                   sibling_candidates=sum(len(f.images)-f.cursor for t, f in stack if t == "next"),
                   largest_drop=max((len(node.parent[u])-len(d) for u,d in node.domains.items()), default=0)
                   if node.parent else 0, decision_seconds=cost, **info)
        emit(events, row)
        if action in ("overflow", "no_candidate"):
            return
        slots = args.audit_samples * (4 if action in ("defer", "cut") else 1)
        pool = pools[group]
        i = len(pool) if len(pool) < slots else rng.randrange(counts[group])
        if i < slots:
            sample = (row, list(stack) + [(kind, value)], deque(pending), node)
            if i == len(pool):
                pool.append(sample)
            else:
                pool[i] = sample
    explore(kernel, mode, policy, [("expand", kernel.root)], deque(), steps, seconds, capture=capture)
    for group, pool in pools.items():
        for row, stack, pending, node in pool:
            if row["action"] in ("skip", "gate_skip"):
                alt = "call"
            elif row["action"] == "continue" and row["kind"] == "decision":
                alt = "defer"
            else:
                alt = "bypass"
            structure = policy.structure
            def replay(force):
                policy.structure = structure if row["had_cached_structure"] else None
                return explore(kernel, mode, policy, list(stack), deque(pending), row["remaining_steps"],
                               row["remaining_seconds"], force=force)
            # Alternate arm order to avoid a systematic warm-cache advantage.
            if rng.randrange(2):
                actual, other = replay(None), replay(alt)
            else:
                other, actual = replay(alt), replay(None)
            policy.structure = structure
            truth = label_branch(kernel.space, kernel.pruner, node.domains,
                                 SimpleNamespace(seconds=args.label_seconds, budget=5000))
            if row["kind"] == "order":
                frame = stack[-1][1]
                children = {}
                for image in {row["base_first"],row["selected_first"]}:
                    child = kernel.child(frame,frame.images.index(image))
                    children[image] = probe(kernel,child,5000,args.label_seconds)
                row["first_child_probes"] = children
            done = ("sat", "unsat")
            gain = other["seconds"]-actual["seconds"] if actual["outcome"] in done and other["outcome"] in done else None
            effect = ("gained_solution" if actual["outcome"] == "sat" and other["outcome"] not in done
                      else "lost_solution" if other["outcome"] == "sat" and actual["outcome"] not in done
                      else "unknown" if gain is None else "tie" if abs(gain) <= args.noise_ms/1000
                      else "helped" if gain > 0 else "hurt")
            emit(samples, dict(**row, population=counts[group], sampled=len(pool),
                               inclusion=len(pool)/counts[group], alternate=alt, observed=actual,
                               counterfactual=other, truth=truth, gain_seconds=gain, effect=effect))


def summary(records, path):
    stats = defaultdict(dict)
    for r in records:
        stats[r["ranker"], r["mode"], r["split"], r["budget_type"]][r["query"], r["repeat"]] = r
    rng = np.random.default_rng(19)
    result = {}
    for (ranker, mode, split, budget), series in stats.items():
        base = stats[ranker, "base", split, budget]
        def aggregate(keys):
            won, lost, common = [], [], []
            deltas = defaultdict(list)
            for key in keys:
                a,b = series[key], base[key]
                sat, ref = a["outcome"] == "sat", b["outcome"] == "sat"
                if sat and ref:
                    common.append(b["seconds"]-a["seconds"])
                if sat and not ref:
                    won.append(key)
                if ref and not sat:
                    lost.append(key)
                deltas[key[0]].append(b["seconds"]-a["seconds"])
            vals = np.array([np.mean(x) for x in deltas.values()])
            means = [rng.choice(vals, size=len(vals)).mean() for _ in range(300)]
            return dict(trials=len(keys), queries=len(deltas), solved=sum(series[k]["outcome"]=="sat" for k in keys),
                        gained=won, lost=lost, seconds=sum(series[k]["seconds"] for k in keys),
                        p95_ms=1000*float(np.quantile([series[k]["seconds"] for k in keys],.95)),
                        common_median_gain_ms=1000*float(np.median(common)) if common else None,
                        mean_query_gain_ms=1000*vals.mean(), bootstrap95_mean_gain_ms=(1000*np.quantile(means,[.025,.975])).tolist())
        keys = list(series)
        groups = defaultdict(list)
        for k in keys:
            groups[k[0].rsplit("_",1)[0]].append(k)
        result["/".join((split,budget,ranker,mode))] = dict(all=aggregate(keys), groups={g:aggregate(v) for g,v in groups.items()})
    path.write_text(json.dumps(result, indent=1))


def summarize_audit(path, dest):
    import gzip
    groups = defaultdict(list)
    def lines():
        for shard in sorted(path.glob("*.samples.gz")):
            with gzip.open(shard,"rt") as stream:
                yield from stream
    for line in lines():
        row = json.loads(line)
        for cut in ("all", f"depth_{row['depth']}", row["query"].rsplit("_",1)[0],
                    "singleton" if row["min_width"] == 1 else "wider",
                    "large_drop" if row["largest_drop"] >= 4 else "small_drop"):
            groups[row["split"],row["ranker"],row["mode"],row["action"],cut].append(
                (row["query"],row["inclusion"],row["truth"]["branch_outcome"],row["effect"],row["gain_seconds"]))
    result = {}
    for group, items in groups.items():
        effects, truth = Counter(), Counter()
        values = []
        queries_by_truth = defaultdict(set)
        queries_by_effect = defaultdict(set)
        for q,prob,label,effect,gain in items:
            queries_by_truth[label].add(q)
            queries_by_effect[effect].add(q)
            effects[effect] += 1/prob
            truth[label] += 1/prob
            if gain is not None:
                values.append((gain*1000,1/prob))
        quantiles = {}
        if values:
            v,w = np.array(sorted(values)).T
            quantiles = dict(zip(("p50_gain_ms","p90_gain_ms"),np.interp([.5,.9],np.cumsum(w)/sum(w),v)))
        result["/".join(group)] = dict(sampled=len(items),observed_queries=len({r[0] for r in items}),
                                      weighted_effects=effects,weighted_truth=truth,
                                      sampled_queries_by_truth={k:len(v) for k,v in queries_by_truth.items()},
                                      sampled_queries_by_effect={k:len(v) for k,v in queries_by_effect.items()},**quantiles)
    dest.write_text(json.dumps(result,indent=1))
