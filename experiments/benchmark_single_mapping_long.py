"""Train WikiCS size-32 policies for a long schedule and audit both move heads."""

import argparse
from collections import defaultdict
from hashlib import file_digest
import json
from pathlib import Path
from random import Random
from statistics import median
from time import perf_counter

import torch
import networkx as nx

from data.loaders import load
from experiments.benchmark_embedding_repair import banks, fingerprint, store_rows
from experiments.benchmark_state_value import write_json
from experiments.single_mapping_long_data import wide_step_data
from experiments.single_mapping_long_eval import component_rows, controlled_rows, summarize
from experiments.single_mapping_long_fit import (
    atomic_save, fit_stage, load_policy, load_tensor, make_banks, model_for,
)
from experiments.single_mapping_online_data import OnlineQueries, query_hash
from models.embedding_repair import pretrain_vectors
from models.single_mapping import StartPolicy, StepPolicy
from search.nlf_index import NLFIndex


def file_sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def run(args):
    torch.set_num_threads(1)
    graph = load("wikics")
    graph_id = fingerprint(graph)
    vocab = int(graph.labels.max()) + 1
    nlf = NLFIndex(graph)
    splits = {name: [] for name in ("train", "validation", "test")}
    args.sizes = (32,)
    for split, case in banks(graph, args):
        splits[split].append(case)
    split_ids = {split: [case.key for case in cases] for split, cases in splits.items()}
    all_ids = [qid for ids in split_ids.values() for qid in ids]
    if len(all_ids) != len(set(all_ids)):
        raise AssertionError("Overlapping query splits")
    milestones = sorted({args.epochs, *(n for n in args.milestones if n <= args.epochs)})
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
                if k not in ("resume", "out") and v is not None}
    settings.update(graph_id=graph_id, split_ids=split_ids, milestones=milestones)
    if args.online:
        heldout = {name: sorted({query_hash(case.query) for case in splits[name]})
                   for name in ("validation", "test")}
        settings["heldout_wl"] = heldout
        settings["networkx"] = nx.__version__
    settings = json.loads(json.dumps(settings))
    vector_source = args.vectors_from
    if args.bank_from:
        source = json.loads((args.bank_from / "settings.json").read_text())
        bank_keys = ("graph_id", "split_ids", "seed", "distances", "pivots", "copies",
                     "teacher_steps", "teacher_seconds", "teacher_beam")
        if source.get("online") or any(source[k] != settings[k] for k in bank_keys):
            raise ValueError("Cached banks require a fixed run with the same graph, splits and teacher settings")
        settings["bank_sha256"] = {
            name: file_sha256(args.bank_from / f"{name}-data.pt") for name in ("start", "step")
        }
        if vector_source is None and source["vector_width"] == args.vector_width:
            vector_source = args.bank_from
    if vector_source is not None:
        source = json.loads((vector_source / "settings.json").read_text())
        if source["graph_id"] != graph_id or source["vector_width"] != args.vector_width:
            raise ValueError("Initial vectors must match the target graph and requested dimension")
        settings["initial_vectors_sha256"] = file_sha256(vector_source / "vectors.pt")
    if args.resume:
        if json.loads((args.out / "settings.json").read_text()) != settings:
            raise ValueError("Resume requires the same settings, target graph and query splits")
        if (args.out / "summary.json").exists():
            raise ValueError("Evaluation already completed")
    else:
        args.out.mkdir(parents=True, exist_ok=False)
        write_json(args.out / "settings.json", settings)
    target_path = args.out / "vectors.pt"
    if not target_path.exists():
        started = perf_counter()
        if vector_source is None:
            vectors, trajectory = pretrain_vectors(graph, args.pretrain_steps, args.seed,
                                                   width=args.vector_width, device=args.device)
            write_json(args.out / "vectors.json", dict(loss=trajectory, seconds=perf_counter()-started))
        else:
            vectors = load_tensor(vector_source / "vectors.pt")
            write_json(args.out / "vectors.json", dict(source=str(vector_source),
                                                       seconds=perf_counter()-started))
        atomic_save(vectors.cpu(), target_path)
    vectors = load_tensor(target_path, args.device)
    if tuple(vectors.shape) != (graph.n, args.vector_width) or not torch.isfinite(vectors).all():
        raise ValueError("Invalid target embeddings")
    best_epochs = {}
    history = {}
    reserved = set().union(*heldout.values()) if args.online else set()
    for name in ("start", "step"):
        torch.manual_seed(args.seed)
        model = model_for(vocab, args, name).to(args.device)
        tensors = make_banks(name, splits, nlf, args, vectors, vocab, args.out / "start-best.pt", wide_step_data)
        source = None
        if args.online:
            starter = None
            if name == "step":
                frozen_start = model_for(vocab, args, "start")
                starter = load_policy(args.out / "start-best.pt", frozen_start, vectors, StartPolicy)
            source = OnlineQueries(name, nlf, args, reserved, starter)
        best_epochs[name] = fit_stage(name, model, vectors, tensors, args, milestones, online=source,
                                      embedding_lr=args.embedding_lr)
        if source is not None:
            history[name] = source.history
            reserved.update(key for row in source.history for key in row["query_hashes"])
        del model, tensors
    if args.online:
        store_rows(args.out / "online-epochs.jsonl.gz",
                   (dict(phase=phase, **row) for phase, epochs in history.items() for row in epochs))

    starts, steps = {"heur": None}, {"heur": None}
    snapshots = {f"e{n}": f"epoch-{n}" for n in milestones if n != args.epochs}
    snapshots.update(best="best", last=f"epoch-{args.epochs}")
    for name, collection, wrapper in (("start", starts, StartPolicy), ("step", steps, StepPolicy)):
        for tag, file in snapshots.items():
            model = model_for(vocab, args, name)
            collection[tag] = load_policy(args.out / f"{name}-{file}.pt", model, vectors, wrapper)
    positive = [c for c in splits["test"] if c.origin]
    audit = Random(args.test_seed+19).sample(positive, min(len(positive), args.audit_queries))
    known = defaultdict(set, {case.key: {case.origin} for case in positive})
    rows = []
    for row in component_rows(splits["test"], nlf, args, starts, steps):
        rows.append(row)
    print(f"Finished {len(rows)} natural-start trials", flush=True)
    for row in controlled_rows(audit, nlf, args, steps):
        rows.append(row)
    keys = {(r["cohort"], r["query"], r["repeat"], r["mode"]) for r in rows}
    if len(keys) != len(rows) or any(r["steps"] > r["budget"] for r in rows):
        raise AssertionError("Duplicate trials or invalid assignment budgets")
    report = summarize(rows, known)
    store_rows(args.out / "records.jsonl.gz", rows)
    store_rows(args.out / "reference-bank.jsonl.gz",
               (dict(query=k, embeddings=sorted(v)) for k, v in known.items()))
    summary_path = args.out / "summary.json"
    temporary = summary_path.with_suffix(".tmp")
    online_report = {phase: dict(epochs=len(epochs), unique_queries=sum(len(r["query_hashes"]) for r in epochs),
                                 median_data_seconds=median(r["data_seconds"] for r in epochs))
                     for phase, epochs in history.items()}
    write_json(temporary, dict(best_epochs=best_epochs, cohorts=report, trials=len(rows),
                               audit_ids=[case.key for case in audit], online=online_report))
    temporary.replace(summary_path)
    print(f"Finished {len(rows)} trials. Results in {args.out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--online", action="store_true", help="Generate fresh training queries every epoch")
    parser.add_argument("--bank-from", type=lambda p: Path(p).resolve(),
                        help="Reuse start-data.pt and step-data.pt from a fixed-bank run")
    parser.add_argument("--vectors-from", type=lambda p: Path(p).resolve(),
                        help="Initialize the vertex table from this results directory")
    parser.add_argument("--embedding-lr", type=float,
                        help="Train a separate vertex table for each policy with this learning rate")
    parser.add_argument("--distances", type=int, nargs="+", default=(1, 3, 6, 12, 20, 28))
    parser.add_argument("--milestones", type=int, nargs="+", default=(12, 50, 100, 250, 500, 1000))
    parser.add_argument("--seconds", type=float, default=.5)
    parser.add_argument("--teacher-seconds", type=float, default=.3)
    parser.add_argument("--audit-seconds", type=float, default=.15)
    parser.add_argument("--lr", type=float, default=.0005)
    for name, default in dict(train=240, validation=48, test=72, edited_train=0, edited_validation=0, edited=24,
                              added_edges=6, seed=78461, test_seed=93451, width=64, vector_width=128,
                              pivots=3, copies=2, epochs=1000, batch=128, samples_per_epoch=1024,
                              validate_every=25, pretrain_steps=320, teacher_steps=768, teacher_beam=6,
                              beam=2, steps=4096, audit_steps=256, audit_queries=12, repeats=1,
                              online_start_queries=240, online_step_queries=96, online_copies=1,
                              online_teacher_queries=4).items():
        parser.add_argument(f"--{name.replace('_', '-')}", type=int, default=default)
    args = parser.parse_args()
    if args.bank_from and args.online:
        parser.error("--bank-from requires fixed-bank training")
    if args.embedding_lr is not None and not 0 < args.embedding_lr < float("inf"):
        parser.error("--embedding-lr must be finite and positive")
    if not (0 < args.pivots < 32 and 0 < min(args.distances) <= max(args.distances) <= 32-args.pivots
            and len(set(args.distances)) == len(args.distances)
            and args.width >= 16 and args.width % 4 == 0 and args.vector_width >= 16
            and min(args.train, args.validation, args.test, args.added_edges, args.copies, args.epochs,
                    args.batch, args.validate_every, args.pretrain_steps, args.teacher_steps,
                    args.teacher_beam, args.beam, args.steps, args.audit_steps, args.repeats,
                    args.audit_seconds, args.seconds, args.teacher_seconds, args.lr, *args.milestones) > 0
            and min(args.edited_train, args.edited_validation, args.edited, args.audit_queries,
                    args.samples_per_epoch, args.seed, args.test_seed, args.online_teacher_queries) >= 0
            and min(args.online_start_queries, args.online_step_queries, args.online_copies) > 0
            and args.online_teacher_queries <= args.online_step_queries):
        parser.error("Invalid sizes, distances, model widths or budgets")
    run(args)


if __name__ == "__main__":
    main()
