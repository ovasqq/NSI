"""Ranker-specific labels collected from bounded DFS probes, grouped by query."""
import gzip
import json
from collections import Counter, defaultdict, deque
from random import Random
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.gpu_selector import dump, query_id, transition_features, verify
from experiments.nell_ac3_predict import label_branch, state_features
from experiments.nell_ac3_transformer import vertex_encoding, train_transformer, BranchTransformer
from experiments.nell_frontier import explore, image_features, probe
from experiments.nell_frontier_policy import choices, hall_witness, revised


def collect_examples(items, split, make, checker, args):
    rows = defaultdict(list)
    rng = Random(args.seed)
    with ((args.out / f"{split}_labels.jsonl").open("w") as log,
          gzip.open(args.out / f"{split}_probe_labels.jsonl.gz", "wt", compresslevel=1) as probes):
        for item in items:
            key = query_id(item)
            kernel = make(item)
            pools, seen = defaultdict(list), Counter()
            def sample(kind, value):
                node = value.node if kind == "order" else value
                if kind == "order" and (len(value.images) < 2 or node.depth >= 10):
                    return
                group = (kind, node.depth)
                seen[group] += 1
                slot = rng.randrange(seen[group])
                if len(pools[group]) < args.samples:
                    pools[group].append(value)
                elif slot < args.samples:
                    pools[group][slot] = value
            # Multiple bounded traversals: first-match trace plus alternative starting children.
            explore(kernel, "base", None, [("expand", kernel.root)], deque(), 3000, 1., train_observe=sample)
            if split == "train" and all(kernel.root.domains.values()):
                frame = kernel.order(kernel.root)
                for i in rng.sample(range(len(frame.images)), min(4, len(frame.images))):
                    child = kernel.child(frame, i)
                    if child is not None and child.domains:
                        sample("decision", child)
                        explore(kernel, "base", None, [("expand", child)], deque(), 1000, .1, train_observe=sample)
            encode = vertex_encoding(kernel.space)
            for (kind, depth), values in pools.items():
                for value in values:
                    if kind == "order":
                        if split == "test":
                            continue
                        indices = [0, *rng.sample(range(1, min(32, len(value.images))),
                                                  min(3, len(value.images)-1))]
                        observations = []
                        for i in indices:
                            child = kernel.child(value, i)
                            p = probe(kernel, child, 512, .05)
                            observations.append((image_features(kernel, value, i), p))
                        print(json.dumps(dict(query=key, depth=depth, kind="siblings", mapping=value.node.mapping,
                                              vertex=value.vertex, probes=[dict(image=value.images[i], **p)
                                                  for i,(_,p) in zip(indices,observations)])), file=probes)
                        for x, a in observations:
                            for y, b in observations:
                                if a["outcome"] == "sat" and (b["outcome"] == "unsat" or
                                        a.get("steps", 0) < b.get("steps", 0)):
                                    rows["pair"].append((x, y))
                        continue
                    n, d = value, value.domains
                    cheap = transition_features(kernel.space, d, n.parent)
                    tick = perf_counter()
                    inputs = state_features(kernel.space, d, n.parent)
                    tokens = encode(d, n.parent, n.mapping)
                    feat_s = perf_counter()-tick
                    verdict = label_branch(kernel.space, kernel.pruner, d, SimpleNamespace(budget=5000, seconds=.05))
                    row = dict(query=key, depth=depth, mapping=n.mapping, features=inputs,
                               feature_seconds=feat_s, **tokens, **verdict)
                    print(json.dumps(row), file=log)
                    if split == "test":
                        continue
                    rows["legacy"].append((cheap, [float(verdict["ac3_conflict"])]))
                    p = probe(kernel, n, 512, .05)
                    labels = []
                    for horizon in (32, 128, 512):
                        if p["outcome"] == "sat":
                            labels.append(float(p.get("steps", 0) <= horizon))
                        elif p["outcome"] == "unsat" or p.get("steps", 0) >= horizon:
                            labels.append(0.)
                        else:
                            labels.append(-1.)
                    rows["horizon"].append((cheap, labels))
                    fragments = []
                    for family in ("arc", "hall", "star"):
                        options, feats = choices(kernel, n, family, checker)
                        witness = hall_witness(d) if family == "hall" else None
                        for option, x in zip(options, feats):
                            if family == "arc":
                                u, v = option
                                new = revised(kernel, d, u, v)
                                label = 1. if not new else .5 * (1-len(new)/len(d[u]))
                            elif family == "hall":
                                label = float(option in witness)
                            else:
                                label = float(verify(checker, "injective_star", [(kernel.space, d, option)])[0] is False)
                            rows[family].append((x, [label]))
                            fragments.append((family, option, label))
                    print(json.dumps(dict(query=key, depth=depth, mapping=n.mapping, kind="child",
                                          probe=p, horizons=labels, fragments=fragments)),file=probes)
    return rows


WIDTHS = dict(star=(6, 1), hall=(6, 1), arc=(5, 1), pair=(9, 1), horizon=(10, 3),
              legacy=(10, 1), gate=(10, 1))


def fit(key, rows, validation, args):
    dims, out = WIDTHS[key]
    net = nn.Sequential(nn.Linear(dims, 32), nn.ReLU(), nn.Linear(32, out)).to(args.device)
    def pack(items):
        if not items:
            return None
        return tuple(torch.tensor(np.asarray(col), dtype=torch.float32, device=args.device)
                     for col in zip(*items))
    train, val = pack(rows), pack(validation)
    optimizer = torch.optim.AdamW(net.parameters(), lr=.002)
    def loss(x, y):
        if key == "pair":
            return F.softplus(net(y)-net(x)).mean()
        error = F.binary_cross_entropy_with_logits(net(x), y.clamp_min(0), reduction="none")
        return (error*(y >= 0)).sum() / (y >= 0).sum().clamp_min(1)
    path = args.out / (key + ".pt")
    if train is None:
        for p in net.parameters():
            nn.init.zeros_(p)
        torch.save(net.state_dict(), path)
        dump(args.out/(key+"_fallback.json"),dict(reason="no_training_examples",examples=0))
        print(f"{key}: zero examples; constant fallback", flush=True)
        return net.eval()
    best = float("inf")
    with (args.out / (key + "_epochs.jsonl")).open("w") as log:
        for epoch in range(args.epochs):
            tick = perf_counter()
            total = 0.
            for batch in torch.randperm(len(rows), device=args.device).split(256):
                error = loss(train[0][batch], train[1][batch])
                optimizer.zero_grad()
                error.backward()
                optimizer.step()
                total += float(error.detach())*len(batch)
            with torch.no_grad():
                metric = (sum(float(loss(x, y))*len(x) for x, y in
                              zip(val[0].split(512), val[1].split(512))) / len(validation)
                          if val else total/len(rows))
            if metric < best:
                best = metric
                torch.save(net.state_dict(), path)
            print(json.dumps(dict(epoch=epoch+1, examples=len(rows), validation_examples=len(validation),
                                  loss=total/len(rows), selection_loss=metric, seconds=perf_counter()-tick)), file=log)
    net.load_state_dict(torch.load(path, weights_only=True, map_location=args.device))
    return net.eval()


def train_all(sets, make, checker, labels, args):
    examples = {}
    for split, items in sets.items():
        print(f"{args.out.name}: labeling {split}", flush=True)
        r = collect_examples(items, split, make, checker, args)
        if split != "test":
            examples[split] = r
        del r
    train_transformer(sets, labels, args)
    ckpt = torch.load(args.out/"branch_transformer.pt", weights_only=True, map_location=args.device)
    transformer = BranchTransformer(**ckpt["config"]).to(args.device)
    transformer.load_state_dict(ckpt["model"])
    transformer.eval()
    report = json.loads((args.out/"summary.json").read_text())["results"]
    cuts = {t: {name: report[t]["thresholds"][level]["threshold"] for name, level in
                (("strict", "top_0.01"), ("wide", "top_0.05"))} for t in report}
    for target in report:
        strict = cuts[target]["strict"]
        precise = report[target]["thresholds"]["0.9"]["threshold"]
        if precise is not None and precise < strict:
            cuts[target]["wide"] = precise
    from experiments.nell_ac3_transformer import BranchData, predict, query_structure
    rates = defaultdict(list)
    for split in ("train", "validation"):
        structures = {query_id(it): query_structure(it[-1].graph, max(args.sizes)) for it in sets[split]}
        dataset = BranchData(args.out / f"{split}_labels.jsonl", structures)
        scores, _ = predict(transformer, dataset, args.device, 128, torch.ones(2, device=args.device))
        hits = scores[:, 1] >= cuts["branch_unsat"]["strict"]
        examples[split]["gate"] = [(x, [float(hit)]) for (x, _), hit in zip(examples[split]["legacy"], hits, strict=True)]
        if split == "validation":
            for row, hit in zip(dataset.rows, hits):
                rates[str(row["depth"])].append(float(hit))
    cuts["rate"] = {d: np.mean(v).item() for d, v in rates.items()}
    nets = {}
    for key in WIDTHS:
        nets[key] = fit(key, examples["train"][key], examples["validation"][key], args)
        if key in ("legacy", "gate", "horizon"):
            x = torch.tensor([r[0] for r in examples["validation"][key]], device=args.device)
            with torch.no_grad():
                score = nets[key](x)[:, 1 if key == "horizon" else 0].cpu().numpy()
            cuts[key] = float(np.quantile(score, dict(legacy=.98, gate=.75, horizon=.05)[key]))
    dump(args.out/"cutoffs.json", cuts)
    return nets, transformer, cuts
