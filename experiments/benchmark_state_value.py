"""Train a cost-to-go model and compare exact WikiCS search policies."""

import argparse
from bisect import bisect_left
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path
from platform import python_version
from random import Random
from statistics import median
from time import perf_counter
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from data.loaders import load
from experiments.benchmark_embedding_repair import (
    Hint, NeuralMoves, banks, benchmark, collect, fit, fingerprint, pack, space_for, state_features, store_rows,
)
from experiments.check_policy_report import paired_report, proof_step_report
from models.embedding_repair import RepairTransformer, pretrain_vectors
from models.state_value import WORK_BINS, StateValue
from queries.euler import euler_sequence
from search.bit_domains import LabelBitsets, bit_search
from search.embedding_repair import RepairProblem
from search.nlf_index import NLFIndex
from search.state_moves import neighbors
from train.train_neugn import load_model


MODES = ("adaptive", "adaptive-support", "greedy-hint", "block", "transformer", "neugn",
         "value-heuristic", "value-net")
HORIZON = WORK_BINS[-1]


def write_json(path, value):
    path.write_text(json.dumps(value, default=str, indent=2) + "\n")


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def rollout(problem, index, mapping, broken, seconds):
    if not broken:
        return 0
    result = bit_search(problem.space, index, SimpleNamespace(seconds=seconds, budget=HORIZON),
                        backjump=True, reorder=Hint(mapping))
    if result["outcome"] == "sat":
        return result["steps"]
    if result["outcome"] == "timeout":
        return None
    return HORIZON + 1


def make_training_data(cases, nlf, args):
    """Label parents and proposed neighbors using fixed-budget symbolic rollouts."""
    index = LabelBitsets(nlf.graph)
    groups, counts = [], Counter()
    for query_id, case in enumerate(cases, 1):
        problem = RepairProblem(space_for(case, nlf))
        mapping = problem.initial(perf_counter() + args.teacher_seconds, case.query.n).mapping
        if mapping is None:
            counts["missing_start"] += 1
            continue
        states = {mapping: problem.violations(mapping)}
        outcomes = {}
        for _ in range(args.teacher_rounds):
            broken = states[mapping]
            seen = set(states)
            moves, _ = neighbors(problem, mapping, broken, seen, perf_counter() + args.teacher_seconds,
                                 args.repair_steps, args.moves, args.scope_steps)
            states.update(moves)
            group = []
            for state, defects in [(mapping, broken), *moves]:
                if state not in outcomes:
                    outcomes[state] = rollout(problem, index, state, defects, args.teacher_seconds)
                    key = "teacher_timeout" if outcomes[state] is None else str(bisect_left(WORK_BINS, outcomes[state]))
                    counts[key] += 1
                steps = outcomes[state]
                if steps is None:
                    continue
                group.append((state_features(problem, state, defects, []), steps))
            if group:
                groups.append(group)
            # Continue on the best counterfactual path and retain every labeled sibling.
            choices = [(state, outcomes[state]) for state, _ in moves if outcomes[state] is not None]
            if not choices:
                break
            next_state, steps = min(choices, key=lambda pair: (pair[1], len(states[pair[0]]), pair[0]))
            previous = outcomes[mapping]
            if steps == 0 or (previous is not None and steps > previous):
                break
            mapping = next_state
        if query_id % 36 == 0 or query_id == len(cases):
            print(f"Rollouts for {query_id}/{len(cases)} queries, {sum(counts.values())} evaluated states", flush=True)
    return groups, dict(counts)


def features(rows, device):
    return tuple(t.to(device) for t in pack(rows)[:5])


def train_value(train_groups, validation, vectors, vocab, args):
    if not train_groups or not validation:
        raise ValueError("Both splits need successful symbolic labeling")
    device = vectors.device
    torch.manual_seed(args.seed)
    rng = Random(args.seed)
    model = StateValue(vocab, args.width).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)

    groups_per_batch = max(1, args.batch // (args.moves + 1))

    def batch(groups):
        states, work = zip(*(item for group in groups for item in group))
        labels = torch.tensor([bisect_left(WORK_BINS, steps) for steps in work], device=device)
        target = torch.tensor(work, device=device, dtype=torch.float32).clamp(max=HORIZON)
        return features(states, device), labels, target, [len(group) for group in groups]

    val = [batch(validation[i:i + groups_per_batch]) for i in range(0, len(validation), groups_per_batch)]
    best_loss, weights, trace = float("inf"), None, []
    for epoch in range(1, args.epochs + 1):
        rng.shuffle(train_groups)
        model.train()
        for i in range(0, len(train_groups), groups_per_batch):
            x, y, target, sizes = batch(train_groups[i:i + groups_per_batch])
            logits = model(vectors, *x)
            predicted = -2 * model.capped_work(logits, HORIZON).log1p()
            sibling_loss = []
            for estimate, truth in zip(predicted.split(sizes), (-2 * target.log1p()).split(sizes)):
                sibling_loss.append(-(estimate.log_softmax(0) * truth.softmax(0)).sum())
            loss = F.cross_entropy(logits, y) + .25 * torch.stack(sibling_loss).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            predictions = torch.cat([model(vectors, *x) for x, _, _, _ in val])
            labels = torch.cat([y for _, y, _, _ in val])
            loss = F.cross_entropy(predictions, labels).item()
            cdf = predictions.softmax(-1).cumsum(-1)[:, :-1]
            observed = labels[:, None] <= torch.arange(len(WORK_BINS), device=device)
            brier = (cdf - observed.float()).square().mean(0).tolist()
        trace.append(dict(epoch=epoch, validation_loss=loss, validation_brier=brier))
        if loss < best_loss:
            best_loss = loss
            weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"Epoch {epoch}/{args.epochs} validation NLL {loss:.4f}", flush=True)
    model.load_state_dict(weights)
    return model, trace


class ValuePolicy:
    def __init__(self, model, vectors):
        self.model = model.eval()
        self.vectors = vectors

    @torch.inference_mode()
    def choose(self, problem, current, broken, moves, budget):
        states = [state_features(problem, f, defects, []) for f, defects in [(current, broken), *moves]]
        logits = self.model(self.vectors, *features(states, self.vectors.device))
        work = self.model.capped_work(logits, budget)
        choice = int(work.argmin())
        return choice - 1 if choice and float(work[0] - work[choice]) >= 1 else None

    def attempt(self, space, mode, deadline, args):
        problem = RepairProblem(space)
        start = problem.initial(deadline, args.steps)
        stats = Counter(initial_steps=start.steps, repair_steps=0, repair_calls=0, model_calls=0,
                        accepted_moves=0, nonimproving_moves=0, proposed_moves=0)
        mapping = start.mapping
        if mapping is None:
            return None, False, stats
        broken = problem.violations(mapping)
        stats["initial_violations"] = len(broken)
        seen = {mapping}
        for _ in range(args.rounds):
            budget = min(args.repair_steps, args.steps - start.steps) - stats["repair_steps"]
            if not broken or perf_counter() >= deadline or budget <= 0:
                break
            moves, work = neighbors(problem, mapping, broken, seen, deadline, budget, args.moves, args.scope_steps)
            stats["repair_steps"] += work
            stats["repair_calls"] += 1
            stats["proposed_moves"] += len(moves)
            if not moves:
                break
            choice = next((i for i, (_, defects) in enumerate(moves) if not defects), None)
            if choice is None:
                if mode == "value-net" and perf_counter() < deadline:
                    left = args.steps - start.steps - stats["repair_steps"]
                    choice = self.choose(problem, mapping, broken, moves, min(HORIZON, left))
                    stats["model_calls"] += 1
                elif mode == "value-heuristic":
                    best = min(range(len(moves)), key=lambda i: len(moves[i][1]))
                    if len(moves[best][1]) < len(broken):
                        choice = best
            if choice is None:
                break
            candidate, defects = moves[choice]
            stats["accepted_moves"] += 1
            stats["nonimproving_moves"] += len(defects) >= len(broken)
            mapping, broken = candidate, defects
            seen.add(mapping)
        stats["remaining_violations"] = len(broken)
        return mapping, not broken, stats


def audit_first_move(cases, nlf, args, value):
    """Replay all first proposals against the teacher on held-out queries."""
    index = LabelBitsets(nlf.graph)
    sample = Random(args.test_seed).sample(cases, min(args.audit, len(cases)))
    for case in sample:
        problem = RepairProblem(space_for(case, nlf))
        mapping = problem.initial(perf_counter() + args.teacher_seconds, case.query.n).mapping
        if mapping is None:
            continue
        broken = problem.violations(mapping)
        moves, steps = neighbors(problem, mapping, broken, {mapping}, perf_counter() + args.teacher_seconds,
                                 args.repair_steps, args.moves, args.scope_steps)
        if not moves:
            continue
        exact = next((i for i, (_, defects) in enumerate(moves) if not defects), None)
        heuristic = network = exact
        if exact is None:
            best = min(range(len(moves)), key=lambda i: len(moves[i][1]))
            if len(moves[best][1]) < len(broken):
                heuristic = best
            network = value.choose(problem, mapping, broken, moves, HORIZON)
        before = rollout(problem, index, mapping, broken, args.teacher_seconds)
        costs = [rollout(problem, index, f, remaining, args.teacher_seconds) for f, remaining in moves]
        oracle = min((cost for cost in [before, *costs] if cost is not None), default=None)
        yield dict(query=case.key, group=case.group, candidates=len(moves), move_steps=steps, before=before,
                   heuristic=before if heuristic is None else costs[heuristic],
                   network=before if network is None else costs[network], best_observed=oracle,
                   net_moves=network is not None, heuristic_moves=heuristic is not None)


def run(args):
    torch.set_num_threads(1)
    graph = load("wikics")
    graph_id = fingerprint(graph)
    nlf = NLFIndex(graph)
    vocab = int(graph.labels.max()) + 1
    cases = {split: [] for split in ("train", "validation", "test")}
    for split, case in banks(graph, args):
        cases[split].append(case)
    args.out.mkdir(parents=True, exist_ok=False)
    settings = dict(vars(args), work_bins=WORK_BINS, target_fingerprint=graph_id,
                    target_vertices=graph.n, target_edges=graph.m, python=python_version(),
                    torch=torch.__version__, counts={split: dict(Counter(c.group for c in items))
                                                    for split, items in cases.items()})
    if args.device.startswith("cuda"):
        settings["training_gpu"] = torch.cuda.get_device_name(args.device)
    neugn = None
    if not args.train_only and "neugn" in args.modes:
        neugn = load_model(args.neugn_checkpoint, "cpu").eval()
        if (neugn.cfg.num_g, neugn.cfg.num_labels) != (graph.n, vocab):
            raise ValueError("NeuGN vocabulary differs from WikiCS")
        longest = max(len(euler_sequence(case.query)) for case in cases["test"])
        if longest > neugn.cfg.max_len:
            raise ValueError(f"Test bank needs NeuGN max_len >= {longest}, checkpoint has {neugn.cfg.max_len}")
        settings["neugn"] = dict(config=neugn.cfg.to_dict(), checkpoint_sha256=digest(args.neugn_checkpoint))
    write_json(args.out / "settings.json", settings)
    queries = (dict(query=c.key, group=c.group, labels=c.query.labels.tolist(), edges=list(c.query.edges()))
               for c in cases["test"])
    store_rows(args.out / "test-queries.jsonl.gz", queries)

    if args.value_checkpoint:
        checkpoint = torch.load(args.value_checkpoint, map_location="cpu", weights_only=True)
        if checkpoint["graph"] != graph_id or tuple(checkpoint["bins"]) != WORK_BINS:
            raise ValueError("State-value checkpoint has a different graph or work bins")
        model = StateValue(vocab, checkpoint["width"])
        model.load_state_dict(checkpoint["model"])
        vectors = checkpoint["vectors"]
        settings["value_checkpoint_sha256"] = digest(args.value_checkpoint)
    else:
        started = perf_counter()
        vectors, vector_loss = pretrain_vectors(graph, args.pretrain_steps, args.seed,
                                               width=args.width, device=args.device)
        vectors_seconds = perf_counter() - started
        started = perf_counter()
        train_rows, train_counts = make_training_data(cases["train"], nlf, args)
        val_rows, validation_counts = make_training_data(cases["validation"], nlf, args)
        label_seconds = perf_counter() - started
        started = perf_counter()
        model, trace = train_value(train_rows, val_rows, vectors, vocab, args)
        write_json(args.out / "training.json", dict(vector_loss=vector_loss, trace=trace, train=train_counts,
                   validation=validation_counts, vectors_seconds=vectors_seconds, label_seconds=label_seconds,
                   train_seconds=perf_counter() - started))
        checkpoint_path = args.out / "value.pt"
        torch.save(dict(model=model.cpu().state_dict(), vectors=vectors.cpu(), graph=graph_id,
                        width=args.width, bins=WORK_BINS), checkpoint_path)
        settings["value_checkpoint_sha256"] = digest(checkpoint_path)
        write_json(args.out / "settings.json", settings)
    if args.train_only:
        return

    value = ValuePolicy(model.cpu(), vectors.cpu())
    learned = None
    if "transformer" in args.modes:
        repair = RepairTransformer(vocab)
        repair_path = args.repair_checkpoint
        if repair_path:
            checkpoint = torch.load(repair_path, map_location="cpu", weights_only=True)
            if checkpoint["graph"] != graph_id:
                raise ValueError("Repair checkpoint has a different graph")
            repair.load_state_dict(checkpoint["model"])
            repair_vectors = checkpoint["vectors"]
        else:
            repair_vectors, _ = pretrain_vectors(graph, 80, args.seed, device=args.device)
            repair_vectors = repair_vectors.cpu()
            train, _ = collect([c for c in cases["train"] if c.origin], nlf, args.seed)
            val, _ = collect([c for c in cases["validation"] if c.origin], nlf, args.seed + 1)
            repair, repair_trace = fit(train, val, repair_vectors, vocab, 24, args.seed)
            write_json(args.out / "repair-training.json", repair_trace)
            repair_path = args.out / "repair.pt"
            torch.save(dict(model=repair.state_dict(), vectors=repair_vectors, graph=graph_id), repair_path)
        learned = NeuralMoves(repair.eval(), repair_vectors)
        settings["repair_checkpoint_sha256"] = digest(repair_path)
    write_json(args.out / "settings.json", settings)

    rows = []

    def record_trials():
        for row in benchmark(cases["test"], nlf, args, learned, neugn, value):
            rows.append(row)
            yield row

    store_rows(args.out / "records.jsonl.gz", record_trials())
    pairs = [(mode, "adaptive-support") for mode in args.modes if mode != "adaptive-support"]
    pairs.extend(("value-net", mode) for mode in args.modes if mode not in ("adaptive-support", "value-net"))
    summary = paired_report(rows, pairs)
    for mode, metrics in summary["modes"].items():
        selected = [row for row in rows if row["mode"] == mode]
        metrics["median_ms"] = median(row["seconds"] for row in selected) * 1000
        for key in ("initial_steps", "repair_steps", "dfs_steps", "accepted_moves", "nonimproving_moves",
                    "proposed_moves", "model_calls", "repair_solved", "repair_seconds"):
            metrics[key] = sum(row.get(key, 0) for row in selected)
    fms_rows = [dict(row, mode="off" if row["mode"] == "adaptive-support" else row["mode"]) for row in rows]
    write_json(args.out / "fms.json", proof_step_report(fms_rows, args.steps))
    write_json(args.out / "summary.json", summary)
    if args.audit:
        store_rows(args.out / "first-move-audit.jsonl.gz", audit_first_move(cases["test"], nlf, args, value))
    print(f"Finished {len(rows)} paired trials. Results in {args.out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    for name in ("value", "repair", "neugn"):
        parser.add_argument(f"--{name}-checkpoint", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--train-only", action="store_true")
    parser.set_defaults(show_progress=True)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    parser.add_argument("--sizes", nargs="+", type=int, default=(32, 40, 48))
    parser.add_argument("--seconds", type=float, default=.5)
    parser.add_argument("--teacher-seconds", type=float, default=.4)
    parser.add_argument("--repair-ms", type=float, default=25.)
    for name, default in dict(train=60, edited_train=14, validation=14, edited_validation=6, test=24, edited=12,
                              added_edges=6, seed=41849, test_seed=70193, width=128, epochs=20, batch=64,
                              pretrain_steps=320, repeats=2, steps=30000, rounds=3, teacher_rounds=2, moves=10,
                              repair_steps=900, scope_steps=144, neugn_depth=10, audit=24).items():
        parser.add_argument(f"--{name.replace('_', '-')}", type=int, default=default)
    args = parser.parse_args()
    if args.width < 32 or args.width % 4:
        parser.error("Use --width at least 32 and divisible by four")
    if min(*args.sizes, args.train, args.validation, args.test, args.batch, args.epochs, args.pretrain_steps,
           args.seconds, args.repair_ms, args.teacher_seconds, args.steps, args.repeats, args.moves,
           args.rounds, args.teacher_rounds, args.repair_steps, args.scope_steps, args.added_edges) <= 0:
        parser.error("Use positive counts and budgets")
    if min(args.sizes) < 3 or min(args.edited, args.edited_train, args.edited_validation, args.seed,
                                  args.test_seed, args.neugn_depth, args.audit) < 0:
        parser.error("Use sizes of at least three and nonnegative edit counts, seeds and NeuGN depth")
    if "adaptive-support" not in args.modes or len(set(args.modes)) != len(args.modes):
        parser.error("Choose distinct modes including adaptive-support")
    if not args.train_only and "neugn" in args.modes and not args.neugn_checkpoint:
        parser.error("Provide the WikiCS Paper NeuGN checkpoint or select modes without neugn")
    run(args)


if __name__ == "__main__":
    main()
