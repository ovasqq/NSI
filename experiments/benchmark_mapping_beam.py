"""Learn to guide bounded search over full mappings on WikiCS."""

import argparse
from collections import Counter
from pathlib import Path
from random import Random
from statistics import median
from time import perf_counter

import torch

from data.loaders import load
from experiments.benchmark_embedding_repair import (
    banks, fingerprint, perturb, space_for, state_features, store_rows,
)
from experiments.benchmark_state_value import HORIZON, digest, features, train_value, write_json
from experiments.check_policy_report import paired_report, proof_step_report
from models.embedding_repair import pretrain_vectors
from models.state_value import StateValue
from search.embedding_repair import RepairProblem
from search.nlf_index import NLFIndex
from search.state_moves import neighbors


def beam(problem, start, deadline, budget, width, limit, score=None):
    """Expand complete assignments. A finished beam can fail to find a witness."""
    if not start[1]:
        return start[0], 0, 0, 0
    seen = {start[0]}
    frontier = [start]
    steps = expanded = calls = 0
    while frontier and steps < budget and perf_counter() < deadline:
        proposals = []
        for mapping, broken in frontier:
            if steps >= budget or perf_counter() >= deadline:
                break
            moves, work = neighbors(problem, mapping, broken, seen, deadline, budget - steps,
                                    limit, 0, exact_blocks=False)
            steps += work
            expanded += 1
            for candidate, defects in moves:
                if not defects:
                    return candidate, steps, expanded, calls
                seen.add(candidate)
                proposals.append((candidate, defects))
        if score is not None and len(proposals) > 1 and steps < budget and perf_counter() < deadline:
            frontier = score(problem, proposals, budget - steps)[:width]
            calls += 1
        else:
            frontier = sorted(proposals, key=lambda item: len(item[1]))[:width]
    return None, steps, expanded, calls


def collect_groups(cases, nlf, args):
    groups, counts = [], Counter()
    rng = Random(args.seed)
    for i, case in enumerate(cases, 1):
        problem = RepairProblem(space_for(case, nlf))
        greedy = problem.initial(perf_counter() + args.teacher_seconds, case.query.n).mapping
        starts = [("greedy", greedy)]
        if case.origin:
            starts.append(("perturbed", perturb(problem, case.origin, rng)))
        for source, mapping in starts:
            if mapping is None:
                counts["missing_start"] += 1
                continue
            broken = problem.violations(mapping)
            candidates, _ = neighbors(problem, mapping, broken, {mapping}, perf_counter() + args.teacher_seconds,
                                      HORIZON, args.moves, 0, exact_blocks=False)
            siblings = rng.sample(candidates, min(len(candidates), args.label_neighbors))
            group = []
            for state in [(mapping, broken), *siblings]:
                deadline = perf_counter() + args.teacher_seconds
                found, steps, _, _ = beam(problem, state, deadline, HORIZON, args.teacher_beam, args.moves)
                if found is None and steps < HORIZON and perf_counter() >= deadline:
                    counts["teacher_timeout"] += 1
                    continue
                group.append((state_features(problem, *state, []), steps if found else HORIZON + 1))
                counts[f"{source}_labeled"] += 1
                counts[f"{source}_found"] += found is not None
            if group:
                groups.append(group)
        if i % 36 == 0 or i == len(cases):
            print(f"Teacher {i}/{len(cases)} queries, {dict(counts)}", flush=True)
    return groups, dict(counts)


class BeamScore:
    def __init__(self, model, vectors):
        self.model, self.vectors = model.eval(), vectors

    @torch.inference_mode()
    def __call__(self, problem, states, budget):
        inputs = [state_features(problem, mapping, broken, []) for mapping, broken in states]
        logits = self.model(self.vectors, *features(inputs, self.vectors.device))
        costs = self.model.capped_work(logits, min(budget, HORIZON)).tolist()
        order = sorted(range(len(states)), key=lambda i: (costs[i], len(states[i][1])))
        return [states[i] for i in order]


def trial(problem, args, score):
    started = perf_counter()
    deadline = started + args.seconds
    start = problem.initial(deadline, args.steps)
    mapping, steps, expanded, calls = None, start.steps, 0, 0
    if start.mapping is not None:
        root = (start.mapping, problem.violations(start.mapping))
        mapping, extra, expanded, calls = beam(problem, root, deadline, args.steps - steps,
                                               args.beam, args.moves, score)
        steps += extra
        if mapping is not None and not problem.valid(mapping):
            raise AssertionError("Invalid embedding from mapping beam")
    elapsed = perf_counter() - started
    if elapsed >= args.seconds:
        outcome = "timeout"
    elif mapping is not None:
        outcome = "sat"
    elif steps >= args.steps:
        outcome = "step_limit"
    else:
        outcome = "exhausted"
    return dict(outcome=outcome, seconds=elapsed, deadline=args.seconds, steps=steps,
                fms=steps if outcome == "sat" else None, initial_steps=start.steps,
                expanded_states=expanded, model_calls=calls)


def run(args):
    torch.set_num_threads(1)
    graph = load("wikics")
    graph_id = fingerprint(graph)
    nlf = NLFIndex(graph)
    vocab = int(graph.labels.max()) + 1
    splits = {split: [] for split in ("train", "validation", "test")}
    for split, case in banks(graph, args):
        splits[split].append(case)
    args.out.mkdir(parents=True, exist_ok=False)
    settings = dict(vars(args), graph_sha256=graph_id, teacher_horizon=HORIZON,
                    counts={split: dict(Counter(c.group for c in cases)) for split, cases in splits.items()})
    write_json(args.out / "settings.json", settings)
    if args.checkpoint:
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        if checkpoint.get("teacher") != "mapping-beam" or checkpoint["graph"] != graph_id:
            raise ValueError("Expected a mapping-beam checkpoint for this graph")
        model = StateValue(vocab, checkpoint["width"])
        model.load_state_dict(checkpoint["model"])
        vectors = checkpoint["vectors"]
        path = args.checkpoint
    else:
        started = perf_counter()
        vectors, losses = pretrain_vectors(graph, args.pretrain_steps, args.seed,
                                            width=args.width, device=args.device)
        trained_vectors = perf_counter()
        train, train_counts = collect_groups(splits["train"], nlf, args)
        validation, validation_counts = collect_groups(splits["validation"], nlf, args)
        labeled = perf_counter()
        model, trace = train_value(train, validation, vectors, vocab, args)
        write_json(args.out / "training.json", dict(vector_loss=losses, trace=trace, train=train_counts,
                   validation=validation_counts, vectors_seconds=trained_vectors-started,
                   label_seconds=labeled-trained_vectors, train_seconds=perf_counter()-labeled))
        path = args.out / "mapping_value.pt"
        torch.save(dict(model=model.cpu().state_dict(), vectors=vectors.cpu(), graph=graph_id,
                        teacher="mapping-beam", width=args.width), path)
    settings["checkpoint_sha256"] = digest(path)
    write_json(args.out / "settings.json", settings)
    if args.train_only:
        return
    scores = {"beam-heuristic": None, "beam-net": BeamScore(model.cpu(), vectors.cpu())}
    rng = Random(args.test_seed)
    rows = []

    def comparisons():
        for i, case in enumerate(splits["test"], 1):
            problem = RepairProblem(space_for(case, nlf))
            for repeat in range(args.repeats):
                modes = list(scores)
                rng.shuffle(modes)
                for mode in modes:
                    row = dict(trial(problem, args, scores[mode]), mode=mode, query=case.key,
                               group=case.group, repeat=repeat)
                    rows.append(row)
                    yield row
            if i % 12 == 0 or i == len(splits["test"]):
                print(f"Benchmarked {i}/{len(splits['test'])} queries", flush=True)

    store_rows(args.out / "records.jsonl.gz", comparisons())
    report = paired_report(rows, [("beam-net", "beam-heuristic")])
    for mode, metrics in report["modes"].items():
        subset = [r for r in rows if r["mode"] == mode]
        metrics["median_ms"] = 1000 * median(r["seconds"] for r in subset)
        for key in ("model_calls", "expanded_states"):
            metrics[key] = sum(r[key] for r in subset)
    fms = [dict(r, mode="off" if r["mode"] == "beam-heuristic" else r["mode"]) for r in rows]
    write_json(args.out / "summary.json", report)
    write_json(args.out / "fms.json", proof_step_report(fms, args.steps))
    print(f"Finished {len(rows)} trials over complete mappings. Results in {args.out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--train-only", action="store_true")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--sizes", type=int, nargs="+", default=(32, 40, 48))
    parser.add_argument("--seconds", type=float, default=.5)
    parser.add_argument("--teacher-seconds", type=float, default=.5)
    for name, default in dict(train=60, edited_train=14, validation=14, edited_validation=6, test=24, edited=12,
                              added_edges=6, seed=41849, test_seed=70193, width=128, epochs=16, batch=64,
                              pretrain_steps=320, repeats=2, steps=4096, beam=4, teacher_beam=8, moves=10,
                              label_neighbors=4).items():
        parser.add_argument(f"--{name.replace('_', '-')}", type=int, default=default)
    args = parser.parse_args()
    if not (args.width >= 32 and args.width % 4 == 0 and min(args.sizes) >= 3
            and min(args.train, args.validation, args.test, args.added_edges, args.steps, args.beam,
                    args.teacher_beam, args.moves, args.batch, args.epochs, args.pretrain_steps,
                    args.seconds, args.teacher_seconds, args.repeats) > 0
            and min(args.edited, args.edited_train, args.edited_validation,
                    args.label_neighbors, args.seed, args.test_seed) >= 0):
        parser.error("Expected positive budgets and counts, sizes >= 3, and width >= 32 divisible by four")
    run(args)


if __name__ == "__main__":
    main()
