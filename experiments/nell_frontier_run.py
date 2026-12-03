"""Train from scratch, measure first-match search, then audit isolated decisions."""
import argparse
from collections import deque
from copy import copy
import gzip
import json
from pathlib import Path
from random import Random
from time import perf_counter

import torch
from tqdm import tqdm

from data.loaders import load
from experiments.deep_pruning import fingerprint
from experiments.gpu_selector import (checkpoint_digest, dump, indexed_space, load_model, query_id,
                                      split_queries, train_ranker, vertex_features)
from experiments.nell_frontier import Kernel, explore
from experiments.nell_frontier_audit import audit, emit, summary, summarize_audit
from experiments.nell_frontier_policy import MODES, Policy
from experiments.nell_frontier_train import train_all, WIDTHS
from experiments.nell_ac3_transformer import BranchTransformer
from models.joint_dfs import JointModel, Inference
from queries.storage import load_query_set
from search.gpu_fragments import FragmentCheck
from search.nlf_index import NLFIndex


def fresh_queries(args, sets):
    seen = {fingerprint(item[-1]) for split in sets.values() for item in split}
    result = []
    for size in args.sizes:
        for density in ("dense", "sparse"):
            rows, meta = load_query_set(args.fresh_dir / f"size{size}_{density}.json")
            if meta.get("graph") != args.graph:
                raise ValueError("Fresh query graph mismatch")
            chunk = []
            for i, query in enumerate(rows):
                key = fingerprint(query)
                if key not in seen:
                    seen.add(key)
                    chunk.append((size,density,i,query))
                    if len(chunk) == args.queries:
                        break
            if len(chunk) != args.queries:
                raise ValueError("Too few distinct fresh queries")
            result.extend(chunk)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "out", "query-dir", "fresh-dir"):
        ap.add_argument("--"+name, type=Path, required=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--rankers", nargs="+", choices=("dynamic","neugn","mlp"), default=("dynamic","neugn","mlp"))
    ap.add_argument("--sizes", nargs="+", type=int, default=(16,24,32))
    ap.add_argument("--seconds", type=float, default=1.)
    ap.add_argument("--step-seconds", type=float, default=15., help="Safety timeout for equal-step trials")
    ap.add_argument("--noise-ms", type=float, default=.25)
    ap.add_argument("--label-seconds", type=float, default=.1)
    for k,v in dict(train_queries=60,validation_queries=12,queries=60,repeats=2,train_samples=2,
                    epochs=30,transformer_epochs=30,rank_epochs=6,budget=30000,
                    audit_samples=1,seed=19).items():
        ap.add_argument("--"+k.replace("_","-"), type=int, default=v)
    args = ap.parse_args()
    if min(args.train_queries,args.validation_queries,args.queries,args.repeats,args.train_samples,
           args.epochs,args.transformer_epochs,args.rank_epochs,args.budget,args.audit_samples,
           args.seconds,args.step_seconds,args.label_seconds) <= 0:
        ap.error("Counts and budgets must be positive")
    args.graph = "nell_planetoid"
    args.negatives, args.train_device, args.transformer_batch, args.min_predictions = 4,args.device,128,10
    args.samples = args.train_samples
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()) and not args.resume:
        ap.error("Choose a new, empty --out")
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    graph = load(args.graph)
    teacher = load_model(args.checkpoint,args.device).eval().requires_grad_(False)
    if teacher.cfg.num_g != graph.n or teacher.cfg.num_labels != int(graph.labels.max())+1:
        raise ValueError("Frozen checkpoint does not match NELL")
    data, index = vertex_features(graph), NLFIndex(graph)
    checker = FragmentCheck(graph,args.device,65536,32)
    sets = split_queries(args)
    tests = dict(original=sets["test"], fresh=fresh_queries(args,sets))
    manifest = dict(params={k:v for k,v in vars(args).items() if k != "resume"},modes=MODES,checkpoint_sha256=checkpoint_digest(args.checkpoint),
         query_files={str(p):checkpoint_digest(p) for d in (args.query_dir,args.fresh_dir) for p in d.glob("size*.json")},
         splits={k:[query_id(i) for i in items] for k,items in (sets | tests).items()})
    manifest_path = args.out/"manifest.json"
    if args.resume and json.loads(manifest_path.read_text()) != json.loads(json.dumps(manifest,default=str)):
        raise ValueError("Resume manifest differs from this invocation")
    if not args.resume:
        dump(manifest_path,manifest)
    rank_model = None
    if "mlp" in args.rankers:
        path = args.out/"structural_mlp.pt"
        if args.resume and path.exists():
            weights = torch.load(path,weights_only=True,map_location="cpu")
            graph_net = JointModel(weights["state.weight"].shape[1],weights["rank.weight"].shape[0],1)
            graph_net.load_state_dict(weights)
            rank_model = Inference.from_model(graph_net)
        else:
            rank_model = train_ranker(sets["train"],index,data,args)
    for ranker in args.rankers:
        ra = copy(args)
        ra.out = args.out/ranker
        ra.out.mkdir(exist_ok=True)
        if args.resume and (ra.out/"audit_summary.json").is_file() and (ra.out/"done").is_file():
            continue
        def make(item):
            return Kernel(indexed_space(item[-1].graph,index),ranker,teacher,rank_model,data,args.device)
        if args.resume and (ra.out/"trained").exists():
            ck = torch.load(ra.out/"branch_transformer.pt",weights_only=True,map_location=args.device)
            transformer = BranchTransformer(**ck["config"]).to(args.device)
            transformer.load_state_dict(ck["model"])
            transformer.eval()
            cuts = json.loads((ra.out/"cutoffs.json").read_text())
            nets = {}
            for name,(width,out) in WIDTHS.items():
                net = torch.nn.Sequential(torch.nn.Linear(width,32),torch.nn.ReLU(),torch.nn.Linear(32,out)).to(args.device)
                net.load_state_dict(torch.load(ra.out/(name+".pt"),weights_only=True,map_location=args.device))
                nets[name] = net.eval()
        else:
            torch.manual_seed(args.seed)
            nets, transformer, cuts = train_all(sets,make,checker,int(graph.labels.max())+1,ra)
            (ra.out/"trained").touch()
        def setup(item):
            k = make(item)
            return k, Policy(k,checker,nets,transformer,cuts,args.device,args.seed)
        rows = []
        shards = ra.out/"queries"
        shards.mkdir(exist_ok=True)
        with torch.inference_mode():
            for split, items in tests.items():
                for item in tqdm(items,desc=f"{ranker} online {split}"):
                    shard = shards/(split+"_"+query_id(item)+".json")
                    if args.resume and shard.exists():
                        rows.extend(json.loads(shard.read_text()))
                        continue
                    query_rows = []
                    for repeat in range(args.repeats):
                        modes = list(MODES)
                        Random(str((args.seed,query_id(item),repeat))).shuffle(modes)
                        for mode in modes:
                            for budget, seconds in (("wall",args.seconds),("steps",args.step_seconds)):
                                tick = perf_counter()
                                kernel, policy = setup(item)
                                setup_s = perf_counter()-tick
                                result = explore(kernel,mode,policy,[("expand",kernel.root)],deque(),args.budget,
                                                 max(0.,seconds-setup_s))
                                result["seconds"] += setup_s
                                row = dict(query=query_id(item),split=split,repeat=repeat,ranker=ranker,
                                           mode=mode,budget_type=budget,setup_seconds=setup_s,**result)
                                query_rows.append(row)
                    tmp = shard.with_suffix(".tmp")
                    dump(tmp,query_rows)
                    tmp.replace(shard)
                    rows.extend(query_rows)
        with (ra.out/"query_records.jsonl").open("w") as records:
            for row in rows:
                emit(records,row)
        summary(rows,ra.out/"online_summary.json")
        audit_dir = ra.out/"audit"
        audit_dir.mkdir(exist_ok=True)
        with torch.inference_mode():
            for split,items in tests.items():
                for item in tqdm(items,desc=f"{ranker} audit {split}"):
                    prefix = split+"_"+query_id(item)
                    epath, spath = [audit_dir/(prefix+"."+name+".gz") for name in ("events","samples")]
                    if args.resume and epath.exists() and spath.exists():
                        continue
                    with gzip.open(epath.with_suffix(".tmp"),"wt",compresslevel=1) as events, gzip.open(
                            spath.with_suffix(".tmp"),"wt",compresslevel=1) as samples:
                        for mode in MODES[1:]:
                            tick = perf_counter()
                            kernel, policy = setup(item)
                            meta = dict(query=query_id(item),ranker=ranker,mode=mode,split=split)
                            audit(kernel,policy,mode,meta,args.budget,max(0.,args.seconds-(perf_counter()-tick)),
                                  args,events,samples)
                    epath.with_suffix(".tmp").replace(epath)
                    spath.with_suffix(".tmp").replace(spath)
        summarize_audit(audit_dir,ra.out/"audit_summary.json")
        (ra.out/"done").touch()
    dump(args.out/"complete.json",dict(rankers=args.rankers,modes=MODES))
    print(args.out/"complete.json",flush=True)


if __name__ == "__main__":
    main()
