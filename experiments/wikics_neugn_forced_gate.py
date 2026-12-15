"""Test whether cached NeuGN ranking context improves a learned forced-check gate."""

import argparse
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from math import isfinite, log1p
from pathlib import Path
from random import Random
from statistics import median
from time import perf_counter

import numpy as np
import torch
from torch import nn

from data.loaders import load
from experiments.gpu_selector import dump, indexed_space, query_id
from experiments.nell_frontier import Frame, Kernel, Node, explore
from experiments.proof_selector import emit, is_embedding, query_pool
from models.pruning_controller import checkpoint_digest
from search.check_gates import CheckTiming, fixed_check, gate_features, opportunity
from search.nlf_index import NLFIndex
from train.train_neugn import load_model

ANCHOR_WIDTH = 16
CONTEXT_WIDTH = ANCHOR_WIDTH + 5
MODES = ("base", "forced_backtracked", "forced_capture", "domains_gain", "context_gain",
         "domains_budget", "context_budget")


@dataclass(frozen=True)
class CandidateContext:
    anchor: np.ndarray
    depth: int
    margin: float
    rank: float
    spread: float


@dataclass(frozen=True)
class ContextNode(Node):
    context: CandidateContext | None = None


@dataclass(frozen=True)
class ContextFrame(Frame):
    anchor: np.ndarray | None = None
    scores: np.ndarray | None = None


class ContextKernel(Kernel):
    """Read the anchor and candidate scores from the same forward used for ordering."""

    def __init__(self, space, teacher, device, projection):
        super().__init__(space, "neugn", teacher, None, None, device)
        self.root = ContextNode(**vars(self.root))
        self.hook.capture_state = self.hook.capture_scores = True
        self.projection = projection
        self.check_context = None

    def order(self, node):
        frame = super().order(node)
        cached = self.hook.ranking_context.pop(node.depth, None)
        if cached is None:
            return frame
        anchor, scores = cached
        return ContextFrame(**vars(frame), anchor=self.projection @ anchor.numpy(), scores=scores.numpy())

    def child(self, frame, index):
        child = super().child(frame, index)
        if child is None:
            self.check_context = None
            return None
        context = frame.node.context
        if isinstance(frame, ContextFrame):
            scores = frame.scores
            context = CandidateContext(frame.anchor, frame.node.depth,
                                       float(scores[index] - scores[0]), index / max(1, len(scores)-1),
                                       float(scores[0] - scores[-1]))
        # The frontier invokes the checker or branch observer immediately after this extension.
        self.check_context = context
        return ContextNode(**vars(child), context=context)


def context_features(context, depth):
    if context is None:
        return np.zeros(CONTEXT_WIDTH, dtype=np.float32)
    return np.concatenate((context.anchor, np.asarray(
        (1., log1p(depth-context.depth-1), np.arcsinh(context.margin), context.rank, np.arcsinh(context.spread)),
        dtype=np.float32)))


def eligible(space, domains, step):
    return len(domains) >= 2 and step > space.q.n - len(domains)


def collect(space, teacher, projection, item, args):
    kernel = ContextKernel(space, teacher, args.device, projection)
    rng = Random(f"{args.seed}/{query_id(item)}")
    pool = []
    seen = 0

    def observe(node, step, search_work):
        nonlocal seen
        if not eligible(space, node.domains, step):
            return None
        pivot = opportunity("forced", node.domains, node.parent)
        if pivot is None:
            return None
        seen += 1
        slot = len(pool) if len(pool) < args.samples else rng.randrange(seen)
        if slot >= args.samples:
            return None
        row = dict(node=node, step=step, pivot=pivot)
        if slot == len(pool):
            pool.append(row)
        else:
            pool[slot] = row

        def finish(end_step, end_work, complete):
            row.update(saved_steps=end_step-step, saved_us=max(0., 1e6*(end_work-search_work)),
                       censored=not complete)

        return finish

    baseline = explore(kernel, "base", None, [("expand", kernel.root)], deque(),
                       args.trace_steps, args.trace_seconds, branch_observer=observe)
    for row in pool:
        node, step, pivot = (row.pop(key) for key in ("node", "step", "pivot"))
        costs = []
        for _ in range(3):
            started = perf_counter()
            proof, _ = fixed_check(space, "forced", node.domains, node.parent, pivot, args.check_work)
            costs.append(1e6*(perf_counter()-started))
        for embedding in (item[-1].origin, baseline["mapping"]):
            if proof is not None and embedding and all(a < 0 or a == b for a, b in zip(node.mapping, embedding, strict=True)):
                raise AssertionError("Forced check rejected a known embedding")
        row.update(query=query_id(item), base=gate_features(node.domains, node.parent, node.depth, step),
                   context=context_features(node.context, node.depth).tolist(),
                   context_age=node.depth-node.context.depth-1 if node.context is not None else None,
                   cost_us=median(costs), cut=proof is not None)
        yield row


def inputs(row, use_context):
    return [*row["base"], *(row["context"] if use_context else [0.]*CONTEXT_WIDTH)]


def reward(row, cap):
    return (min(row["saved_us"], cap) if row["cut"] else 0.) - row["cost_us"]


def fit(rows, use_context, cap, seed):
    x = np.asarray([inputs(row, use_context) for row in rows], dtype=np.float32)
    mean, scale = x.mean(axis=0), np.maximum(x.std(axis=0), .01)
    train = torch.from_numpy((x-mean)/scale)
    target = torch.tensor([reward(row, cap)/max(1., cap) for row in rows], dtype=torch.float32)
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    head = nn.Sequential(nn.Linear(train.shape[1], 24), nn.ReLU(), nn.Linear(24, 1))
    optimizer = torch.optim.AdamW(head.parameters(), lr=.003)
    for _ in range(30):
        for batch in torch.randperm(len(rows), generator=rng).split(128):
            loss = nn.functional.mse_loss(head(train[batch]).squeeze(1), target[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    first, last = head[0], head[-1]
    weight = first.weight.detach().numpy()/scale
    bias = first.bias.detach().numpy() - weight @ mean
    if not use_context:
        weight = weight[:, :-CONTEXT_WIDTH]
    return dict(first=weight.tolist(), bias=bias.tolist(), last=last.weight[0].detach().tolist(),
                intercept=last.bias.item(), use_context=use_context)


class Head:
    def __init__(self, model):
        self.first, self.bias, self.last = (np.asarray(model[k], dtype=np.float32) for k in ("first", "bias", "last"))
        self.intercept = model["intercept"]
        self.use_context = model["use_context"]

    def __call__(self, x):
        return float(self.last @ np.maximum(self.first @ np.asarray(x, dtype=np.float32) + self.bias, 0.) + self.intercept)

    def score(self, row):
        return self(inputs(row, True) if self.use_context else row["base"])


def calibrate(head, rows, cap, rate):
    scores = np.asarray([head.score(row) for row in rows])
    gains = np.asarray([reward(row, cap) for row in rows])
    counts = Counter(row["query"] for row in rows)
    weights = np.asarray([1/counts[row["query"]] for row in rows])
    grid = sorted({1e30, -1e30, *np.quantile(scores, np.linspace(0., 1., 41))})
    by_gain = max(grid, key=lambda t: (float((gains[scores > t]*weights[scores > t]).sum()), t))
    by_budget = float(np.quantile(scores, 1.-rate))
    return dict(gain=dict(threshold=float(by_gain), calls=int((scores > by_gain).sum())),
                budget=dict(threshold=by_budget, calls=int((scores > by_budget).sum())))


class LearnedGate(CheckTiming):
    def __init__(self, space, kernel, head, threshold, work_limit):
        super().__init__(space, "forced", "backtracked", spacing=1, fraction=.1, work_limit=work_limit)
        self.kernel, self.head, self.threshold = kernel, head, threshold
        if threshold == 1e30:
            self.next_step = float("inf")
            self.stats["proof_gate_static_off"] = 1

    def _call(self, domains, parent, task, step):
        start = perf_counter()
        depth = self.space.q.n-len(domains)
        base = gate_features(domains, parent, depth, step)
        if self.head.use_context:
            context = self.kernel.check_context
            scope = "absent" if context is None else "fresh" if depth == context.depth+1 else "inherited"
            self.stats[f"proof_context_{scope}"] += 1
            base = np.concatenate((base, context_features(context, depth)))
        call = self.head(base) > self.threshold
        self.stats["proof_gate_inferences"] += 1
        self.stats["proof_gate_inference_seconds"] += perf_counter()-start
        return call


def offline(rows, heads, thresholds, cap):
    groups = {"all": rows}
    groups.update({name: [r for r in rows if predicate(r["context_age"])] for name, predicate in (
        ("fresh", lambda age: age == 0), ("inherited", lambda age: age is not None and age > 0),
        ("absent", lambda age: age is None),
    )})
    report = {}
    for name, samples in groups.items():
        block = dict(opportunities=len(samples), proofs=sum(r["cut"] for r in samples),
                     censored_proofs=sum(r["cut"] and r["censored"] for r in samples),
                     profitable=sum(reward(r, cap) > 0 for r in samples),
                     all_checks_payoff_us=sum(reward(r, cap) for r in samples))
        for mode, (head, threshold) in thresholds.items():
            accepted = [row for row in samples if heads[head].score(row) > threshold]
            block[mode] = dict(calls=len(accepted), proofs=sum(r["cut"] for r in accepted),
                               capped_payoff_us=sum(reward(r, cap) for r in accepted))
        report[name] = block
    return report


def paired(rows, seconds):
    series = defaultdict(dict)
    for row in rows:
        series[row["mode"]][row["query"], row["repeat"]] = row
    result = {}
    for mode, current in series.items():
        for control in ("base", "forced_backtracked", "forced_capture", "domains_gain", "domains_budget"):
            if mode == control or control not in series:
                continue
            reference = series[control]
            if current.keys() != reference.keys():
                raise AssertionError("Unpaired benchmark rows")
            delta = defaultdict(list)
            gained = lost = 0
            current_ms, reference_ms = [], []
            for key, row in current.items():
                other = reference[key]
                sat, other_sat = row["outcome"] == "sat", other["outcome"] == "sat"
                gained += sat and not other_sat
                lost += other_sat and not sat
                if sat and other_sat and row["mapping"] != other["mapping"]:
                    raise AssertionError("The first embedding changed under proof-only pruning")
                now = 1e3*(row["seconds"] if sat else seconds)
                before = 1e3*(other["seconds"] if other_sat else seconds)
                delta[key[0]].append(before-now)
                current_ms.append(now)
                reference_ms.append(before)
            values = np.asarray([np.mean(group) for group in delta.values()])
            rng = np.random.default_rng(890)
            interval = np.quantile(rng.choice(values, size=(2000, len(values))).mean(axis=1), [.025, .975])
            result[f"{mode}_vs_{control}"] = dict(
                gained=gained, lost=lost, trials=len(current), mode_mean_ms=float(np.mean(current_ms)),
                reference_mean_ms=float(np.mean(reference_ms)), gain_ms=float(values.mean()),
                bootstrap95_ms=interval.tolist())
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--sizes", nargs="+", type=int, default=(24, 32))
    ap.add_argument("--seconds", type=float, default=1.)
    ap.add_argument("--trace-seconds", type=float, default=.8)
    ap.add_argument("--call-rate", type=float, default=.25)
    for name, default in dict(train_queries=48, validation_queries=24, queries=48, repeats=3,
                              budget=20000, trace_steps=6000, samples=48, check_work=128, seed=97871).items():
        ap.add_argument("--"+name.replace("_","-"), type=int, default=default)
    args = ap.parse_args()
    if (any(not isfinite(v) or v <= 0 for v in vars(args).values() if isinstance(v, (int,float)))
            or not 0 < args.call_rate < 1 or min(args.sizes) < 3 or len(set(args.sizes)) != len(args.sizes)):
        ap.error("Invalid split sizes, call rate, or resource limits")
    torch.set_num_threads(1)
    graph = load("wikics")
    teacher = load_model(args.checkpoint, args.device).requires_grad_(False)
    if (teacher.cfg.num_g, teacher.cfg.num_labels) != (graph.n, int(graph.labels.max())+1):
        raise ValueError("NeuGN checkpoint vocabulary does not match WikiCS")
    projection = np.random.default_rng(args.seed).standard_normal((ANCHOR_WIDTH, teacher.cfg.d), dtype=np.float32)
    projection /= np.sqrt(teacher.cfg.d)

    reserve = args.train_queries+args.validation_queries
    pool, test = query_pool(graph, argparse.Namespace(
        graph="wikics", query_dir=None, sizes=args.sizes, densities=("dense","sparse"),
        seed=args.seed, train_queries=reserve, queries=args.queries))
    train = [item for i,item in enumerate(pool) if i % reserve < args.train_queries]
    validation = [item for i,item in enumerate(pool) if i % reserve >= args.train_queries]
    index = NLFIndex(graph)
    args.out.mkdir(parents=True, exist_ok=False)
    dump(args.out/"manifest.json", dict(params=vars(args), train=[query_id(item) for item in train],
         validation=[query_id(item) for item in validation], test=[query_id(item) for item in test],
         checkpoint_sha256=checkpoint_digest(args.checkpoint), anchor_projection=projection.tolist()))

    def label(items, filename):
        rows = []
        with (args.out/filename).open("w", buffering=1) as stream:
            for i, item in enumerate(items, 1):
                space = indexed_space(item[-1].graph, index)
                for row in collect(space, teacher, projection, item, args):
                    emit(stream, row)
                    rows.append(row)
                if i % 10 == 0 or i == len(items):
                    print(f"{filename}: {i}/{len(items)} queries, {len(rows)} eligible states", flush=True)
        return rows

    fit_rows, val_rows = label(train,"train.jsonl"), label(validation,"validation.jsonl")
    cap = float(np.quantile([r["saved_us"] for r in fit_rows if r["cut"]] or [0.], .95))
    models, calibration, thresholds = {}, {}, {}
    if fit_rows and val_rows:
        for name in ("domains", "context"):
            models[name] = fit(fit_rows, name == "context", cap, args.seed)
            calibration[name] = calibrate(Head(models[name]), val_rows, cap, args.call_rate)
            thresholds.update({f"{name}_{rule}": (name, config["threshold"])
                               for rule, config in calibration[name].items()})
    heads = {name: Head(model) for name, model in models.items()}
    dump(args.out/"models.json", dict(cap_us=cap, models=models, calibration=calibration,
         train_opportunities=len(fit_rows), validation_opportunities=len(val_rows)))
    held = label(test,"test.jsonl")
    dump(args.out/"offline.json", offline(held,heads,thresholds,cap))

    rows = []
    modes = [mode for mode in MODES if mode in thresholds or mode in MODES[:3]]
    with (args.out/"records.jsonl").open("w", buffering=1) as stream:
        for i,item in enumerate(test,1):
            space = indexed_space(item[-1].graph,index)
            if not is_embedding(space,item[-1].origin):
                raise AssertionError("Generated query is missing its source embedding")
            for repeat in range(args.repeats):
                for mode in Random(f"{args.seed}/{query_id(item)}/{repeat}").sample(modes,len(modes)):
                    start = perf_counter()
                    if mode.startswith("context_") or mode == "forced_capture":
                        kernel = ContextKernel(space,teacher,args.device,projection)
                    else:
                        kernel = Kernel(space,"neugn",teacher,None,None,args.device)
                    if mode in thresholds:
                        head, threshold = thresholds[mode]
                        gate = LearnedGate(space,kernel,heads[head],threshold,args.check_work)
                    elif mode == "base":
                        gate = None
                    else:
                        gate = CheckTiming(space,"forced","backtracked",spacing=1,fraction=.1,work_limit=args.check_work)
                    setup = perf_counter()-start
                    row = explore(kernel,mode,None,[("expand",kernel.root)],deque(),args.budget,
                                  max(0.,args.seconds-setup),proof_selector=gate)
                    row["seconds"] += setup
                    if row["outcome"] == "unsat" or (row["mapping"] is not None and not is_embedding(space,row["mapping"])):
                        raise AssertionError("Invalid outcome on a query with a known embedding")
                    row.update(query=query_id(item),mode=mode,repeat=repeat,neugn_calls=kernel.hook.calls)
                    emit(stream,row)
                    rows.append(row)
            if i % 10 == 0 or i == len(test):
                print(f"Timed: {i}/{len(test)} queries",flush=True)

    dump(args.out/"paired.json",paired(rows,args.seconds))
    dump(args.out/"summary.json",{mode: {
        "outcomes": dict(Counter(r["outcome"] for r in rows if r["mode"] == mode)),
        "work": dict(sum_work(rows,mode)),
    } for mode in modes})
    print(f"Completed WikiCS NeuGN gate: {args.out}",flush=True)


def sum_work(rows, mode):
    counts = Counter()
    for row in rows:
        if row["mode"] == mode:
            counts.update({key: value for key,value in row.items()
                           if key.startswith("proof_") or key in ("steps","neugn_calls","rank_seconds")})
    return counts


if __name__ == "__main__":
    main()
