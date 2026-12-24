"""Train and audit learned starts and single-image moves on fixed WikiCS."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from platform import python_version
from random import Random
from time import perf_counter

import torch

from data.loaders import load
from experiments.benchmark_embedding_repair import banks, fingerprint, space_for, store_rows
from experiments.benchmark_state_value import digest, write_json
from experiments.single_mapping_audit import annotate, component_trials, reports
from experiments.train_single_mapping import fit, start_data, step_data
from models.embedding_repair import pretrain_vectors
from models.single_mapping import ImagePolicy, StartPolicy, StepPolicy
from search.embedding_repair import RepairProblem
from search.nlf_index import NLFIndex
from search.single_mapping import MappingSpace


def train(splits, nlf, vocab, args, graph_id):
    started = perf_counter()
    vectors, losses = pretrain_vectors(nlf.graph, args.pretrain_steps, args.seed,
                                       width=args.vector_width, device=args.device)
    vector_seconds = perf_counter() - started
    torch.manual_seed(args.seed)
    start_model = ImagePolicy(vocab, args.vector_width, args.width, step=False).to(args.device)
    step_model = ImagePolicy(vocab, args.vector_width, args.width, step=True).to(args.device)
    started = perf_counter()
    start_trace = fit(start_model, vectors, start_data(splits["train"], nlf, args.seed, args.pivots),
                      start_data(splits["validation"], nlf, args.seed+1, args.pivots),
                      args.epochs, args.batch, args.seed)
    start_seconds = perf_counter() - started
    start_policy = StartPolicy(start_model.cpu(), vectors.cpu())
    started = perf_counter()
    training, train_counts = step_data(splits["train"], nlf, args, start_policy)
    validation, val_counts = step_data(splits["validation"], nlf, args, start_policy, salt=1)
    teacher_seconds = perf_counter() - started
    started = perf_counter()
    step_trace = fit(step_model, vectors, training, validation, args.epochs, args.batch, args.seed)
    step_seconds = perf_counter() - started
    refine_trace, refine_counts = [], {}
    started = perf_counter()
    if args.refine_epochs:
        student = StepPolicy(step_model.cpu(), vectors.cpu())
        recovered, refine_counts = step_data(splits["train"], nlf, args, start_policy, student=student, salt=2)
        if recovered:
            refine_trace = fit(step_model.to(args.device), vectors, training + recovered, validation,
                               args.refine_epochs, args.batch, args.seed+2)
    write_json(args.out / "training.json", dict(
        vector_seconds=vector_seconds, start_seconds=start_seconds, teacher_seconds=teacher_seconds,
        step_seconds=step_seconds, refine_seconds=perf_counter()-started, vector_loss=losses,
        start_trace=start_trace, step_trace=step_trace, refine_trace=refine_trace,
        train=train_counts, validation=val_counts, refine=refine_counts, train_labels=len(training),
        validation_labels=len(validation)))
    checkpoint = args.out / "policies.pt"
    tmp = checkpoint.with_suffix(".tmp")
    torch.save(dict(kind="single-mapping", graph=graph_id, vectors=vectors.cpu(), width=args.width,
                    vector_width=args.vector_width, start=start_model.cpu().state_dict(),
                    step=step_model.cpu().state_dict(),
                    fit_ids=sorted(c.key for name in ("train", "validation") for c in splits[name])), tmp)
    tmp.replace(checkpoint)
    return checkpoint


def run(args):
    torch.set_num_threads(1)
    graph = load("wikics")
    graph_id = fingerprint(graph)
    vocab = int(graph.labels.max()) + 1
    nlf = NLFIndex(graph)
    splits = {name: [] for name in ("train", "validation", "test")}
    for split, case in banks(graph, args):
        splits[split].append(case)
    ids = [c.key for values in splits.values() for c in values]
    if len(set(ids)) != len(ids):
        raise AssertionError("Duplicate query across benchmark splits")
    args.out.mkdir(parents=True, exist_ok=False)
    settings = dict(vars(args), fingerprint=graph_id, graph_vertices=graph.n, graph_edges=graph.m,
                    python=python_version(), torch=torch.__version__,
                    splits={name: dict(Counter(c.group for c in cases)) for name, cases in splits.items()})
    if args.device.startswith("cuda"):
        settings["training_gpu"] = torch.cuda.get_device_name(args.device)
    write_json(args.out / "settings.json", settings)
    store_rows(args.out / "queries.jsonl.gz",
               (dict(split=split, query=case.key, group=case.group, labels=case.query.labels.tolist(),
                     edges=list(case.query.edges()), known_sat=bool(case.origin))
                for split, cases in splits.items() for case in cases))
    checkpoint = args.checkpoint or train(splits, nlf, vocab, args, graph_id)
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if weights["kind"] != "single-mapping" or weights["graph"] != graph_id:
        raise ValueError("Checkpoint belongs to a different model or graph")
    if set(weights["fit_ids"]) & {case.key for case in splits["test"]}:
        raise ValueError("Checkpoint fit split overlaps the test bank")
    vectors = weights["vectors"]
    if vectors.shape != (graph.n, weights["vector_width"]) or not torch.isfinite(vectors).all():
        raise ValueError("Invalid target graph embeddings")
    settings["checkpoint_sha256"] = digest(checkpoint)
    settings["effective_width"] = weights["width"]
    settings["effective_vector_width"] = weights["vector_width"]
    write_json(args.out / "settings.json", settings)
    if args.train_only:
        return
    start_model = ImagePolicy(vocab, weights["vector_width"], weights["width"], step=False)
    step_model = ImagePolicy(vocab, weights["vector_width"], weights["width"], step=True)
    start_model.load_state_dict(weights["start"])
    step_model.load_state_dict(weights["step"])
    starter, policy = StartPolicy(start_model, vectors), StepPolicy(step_model, vectors)
    rng = Random(args.test_seed)
    diagnostics = {c.key for c in rng.sample(splits["test"], min(args.audit_queries, len(splits["test"])))}
    # Add a small positive control if the sampled diagnostic bank contains no verified witness.
    if diagnostics and not any(c.key in diagnostics and c.origin for c in splits["test"]):
        diagnostics.add(next(c.key for c in splits["test"] if c.origin))
    rows = []
    references = defaultdict(set)
    archive = args.out / "raw-records.jsonl.gz"

    def trials():
        for i, case in enumerate(splits["test"], 1):
            problem = RepairProblem(space_for(case, nlf))
            if case.origin:
                if not problem.valid(case.origin):
                    raise AssertionError("Invalid held-out witness")
                references[case.key].add(case.origin)
            space = MappingSpace(problem)
            for repeat in range(args.repeats):
                for row in component_trials(case, space, args, starter, policy, repeat, rng,
                                            diagnostic=case.key in diagnostics):
                    rows.append(row)
                    yield row
            if i % 12 == 0 or i == len(splits["test"]):
                print(f"Completed {i}/{len(splits['test'])} held-out queries", flush=True)

    store_rows(archive, trials())
    natural = [row for row in rows if row["cohort"] == "natural"]
    expected = len(splits["test"]) * args.repeats * 8
    if len(natural) != expected or len({(r["query"], r["repeat"], r["mode"]) for r in natural}) != expected:
        raise AssertionError("Missing or duplicate primary benchmark cells")
    if any(r["steps"] > r["budget"] or r["outcome"] == "unsat" or
           (r["outcome"] == "sat") != (r["witness"] is not None and r["fms"] == r["steps"]) for r in rows):
        raise AssertionError("Recorded invalid benchmark outcome")
    annotate(rows, references)
    store_rows(args.out / "records.jsonl.gz", rows)
    store_rows(args.out / "reference-bank.jsonl.gz",
               (dict(query=query, embeddings=sorted(witnesses)) for query, witnesses in references.items()))
    write_json(args.out / "summary.json", reports(rows))
    print(f"Finished {expected} primary trials and {len(rows)-expected} diagnostic trials. Results in {args.out}",
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--train-only", action="store_true")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--sizes", nargs="+", type=int, default=(32, 40, 48))
    parser.add_argument("--seconds", type=float, default=.5)
    parser.add_argument("--teacher-seconds", type=float, default=.35)
    parser.add_argument("--audit-seconds", type=float, default=2.)
    for name, default in dict(train=60, edited_train=14, validation=14, edited_validation=6, test=24, edited=12,
                              added_edges=6, seed=60823, test_seed=70193, width=64, vector_width=128,
                              epochs=12, refine_epochs=5, pretrain_steps=320, batch=32, pivots=3, beam=2,
                              teacher_beam=6, steps=4096, teacher_steps=768, audit_steps=512,
                              audit_queries=24, repeats=2).items():
        parser.add_argument(f"--{name.replace('_', '-')}", type=int, default=default)
    args = parser.parse_args()
    if not (args.width >= 16 and args.width % 4 == 0 and args.vector_width >= 16 and min(args.sizes) >= 3
            and min(args.train, args.validation, args.test, args.added_edges, args.steps, args.beam,
                    args.teacher_beam, args.teacher_steps, args.audit_steps, args.batch, args.epochs,
                    args.pretrain_steps, args.seconds, args.teacher_seconds, args.audit_seconds, args.repeats) > 0
            and args.audit_steps <= args.steps and 0 < args.pivots < min(args.sizes)
            and min(args.edited, args.edited_train, args.edited_validation, args.refine_epochs,
                    args.audit_queries, args.seed, args.test_seed) >= 0):
        parser.error("Invalid sizes, model widths, counts or budgets")
    run(args)


if __name__ == "__main__":
    main()
