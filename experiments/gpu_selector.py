"""Compare GPU fragment selectors with fixed NeuGN, MLP and dynamic DFS."""

import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
from copy import deepcopy
import gzip
from hashlib import sha256
from itertools import combinations
import json
from math import copysign, isfinite, log1p
from pathlib import Path
from pickle import UnpicklingError
from random import Random
from statistics import median
import sys
import platform
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from data.loaders import load
from experiments.deep_pruning import fingerprint
from experiments.residual_policy import fit_cost_ensemble, predict_cost_deltas
from experiments.joint_search import (benchmark, compare_pilot, indexed_space, paired_summary,
                                     rank_examples, run)
from models.fragment import manual_fragment, proposals as connected_proposals
from models.joint_dfs import Inference, JointModel, vertex_features
from models.pruning_controller import checkpoint_digest
from models.triple_pointer import TriplePointer
from queries.storage import load_query_set
from search.dynamic_dfs import AC3_MIN_REMAINING, dynamic_search
from search.gpu_fragments import FRAGMENT_SIZE, FragmentCheck
from search.nlf_index import NLFIndex
from search.residual_proofs import ProofCache
from search.pruning import ResidualPruner
from train.train_neugn import load_model

RANKERS = ("neugn", "mlp", "dynamic")
FAMILIES = tuple(FRAGMENT_SIZE)
NEUGN_MAX_DEPTH = 10
FEATURE_COUNT = 15


def dump(path, payload):
    path.write_text(json.dumps(payload, indent=2, default=str) + "\n")


def query_id(item):
    size, density, index, _ = item
    return f"{size}_{density}_{index}"


def split_queries(args):
    sets = {"train": [], "validation": [], "test": []}
    seen = set()
    for size in args.sizes:
        for density in ("dense", "sparse"):
            path = args.query_dir / f"size{size}_{density}.json"
            queries, metadata = load_query_set(path)
            if metadata.get("graph") != args.graph:
                raise ValueError(f"{path} does not belong to {args.graph}")
            candidates = iter(enumerate(queries))
            for split, count in zip(sets, (args.train_queries, args.validation_queries, args.queries), strict=True):
                added = 0
                for index, query in candidates:
                    key = fingerprint(query)
                    if key in seen:
                        continue
                    seen.add(key)
                    sets[split].append((size, density, index, query))
                    added += 1
                    if added == count:
                        break
                if added != count:
                    raise ValueError(f"{path}: need {count} distinct {split} queries, found {added}")
    return sets


def query_edges(space, fragment):
    return tuple((i, j) for i, u in enumerate(fragment) for j in range(i + 1, len(fragment))
                 if fragment[j] in space.q.adj_set[u])


def proposals(space, domains, family, limit, budget):
    """Generate a bounded list by starting at narrow residual vertices."""
    widths = {u: len(values) for u, values in domains.items()}
    order = sorted(domains, key=lambda u: (widths[u], u))
    adj = space.q.adj_set

    def with_work(fragment):
        return fragment, FragmentCheck.work(family, [widths[u] for u in fragment])

    if family == "triple":
        narrow = tuple(sorted(order[:3]))
        connected = (fragment for fragment in connected_proposals(space, domains, 2 * limit)
                     if len(fragment) == 3)
        alternatives = (tuple(sorted(group)) for group in combinations(order[:limit+2], 3))
        options = dict.fromkeys((narrow, *connected))
        for fragment in alternatives:
            if len(options) >= limit:
                break
            options[fragment] = None
        return [with_work(fragment) for fragment in list(options)[:limit]]

    if family == "subset":
        # A narrow prefix minimizes the work estimate for its size. Keep one
        # such candidate for every feasible size before adding alternatives.
        options = {}
        max_size = 1
        for size in range(2, len(order) + 1):
            fragment, work = with_work(tuple(sorted(order[:size])))
            options[fragment] = work
            if work > budget:
                break
            max_size = size
        density_order = sorted(order, key=lambda u: (-len(adj[u] & widths.keys()), widths[u], u))
        alternate_orders = (density_order, order[1:] + order[:1], order[2:] + order[:2])
        for size in range(max_size, 1, -1):
            for alternative in alternate_orders:
                if len(options) >= limit:
                    return list(options.items())
                fragment, work = with_work(tuple(sorted(alternative[:size])))
                if work <= budget:
                    options[fragment] = work
        return list(options.items())

    def adjacent(u):
        return sorted(adj[u] & widths.keys(), key=lambda v: (widths[v], v))

    options = {}
    for u in order:
        neighbors = adjacent(u)
        if family == "edge":
            candidates = (tuple(sorted((u, v))) for v in neighbors[:limit])
        elif family in ("star", "injective_star"):
            candidates = ((u, *neighbors),) if len(neighbors) >= 3 else ()
        else:
            candidates = (tuple(sorted((u, a, b))) for a, b in combinations(neighbors[:limit], 2)
                          if b in adj[a])
        for fragment in candidates:
            if fragment in options:
                continue
            _, work = with_work(fragment)
            options[fragment] = work
            if len(options) >= limit:
                return list(options.items())
    return list(options.items())


def features(space, domains, fragment, work):
    order = [len(domains[u]) for u in fragment]
    widths = sorted(order)
    graph_degree = [int(space.q.degree[u]) for u in fragment]
    shrink = [len(domains[u]) / max(1, len(space.cand_set[u])) for u in fragment]
    leading = [log1p(width) for width in order[:4]]
    size = len(fragment)
    edges = len(query_edges(space, fragment))
    return [len(domains) / space.q.n, log1p(work), log1p(sum(widths)),
            log1p(widths[0]), log1p(widths[-1]), log1p(sum(graph_degree)), min(shrink),
            max(shrink), log1p(size), log1p(edges), 2. * edges / (size * (size - 1)),
            *leading, *([0.] * (4 - len(leading)))]


def verify(checker, family, tasks, triangle_kernel="matrix", *, subset_refinement=True, stats=None):
    domains = [tuple(state[u] for u in fragment) for space, state, fragment in tasks]
    edges = ([query_edges(space, fragment) for space, _, fragment in tasks]
             if family in ("triple", "subset") else None)
    return checker(family, domains, triangle_kernel=triangle_kernel, required_edges=edges,
                   subset_refinement=subset_refinement, stats=stats)


def gate_features(space, domains):
    widths = [len(domain) for domain in domains.values()]
    return [len(widths) / space.q.n, log1p(space.q.n),
            log1p(min(widths)), log1p(max(widths)), log1p(sum(widths) / len(widths)),
            widths.count(1) / len(widths)]


def transition_features(space, domains, parent):
    base = gate_features(space, domains)
    removed = largest = shrunk = new_singletons = 0
    for u, current in domains.items():
        width = len(current)
        drop = len(parent[u]) - width
        if drop > 0:
            removed += drop
            largest = max(largest, drop)
            shrunk += 1
            new_singletons += width == 1
    return [*base, log1p(removed), log1p(largest), shrunk / len(domains),
            new_singletons / len(domains)]


def mlp_scores(weights, inputs):
    first_weight, first_bias, last_weight, last_bias = weights
    return (np.maximum(inputs @ first_weight.T + first_bias, 0.) @ last_weight.T + last_bias).ravel()


class Policy:
    def __init__(self, family, checker, args, parameter, model=None, kernel="matrix", *,
                 check_family=None, subset_refinement=True, pointer=None, call_gate=None,
                 external_skip=False, proof_cache=False):
        self.family, self.checker = family, checker
        self.limit, self.events = args.proposals, args.decision_events
        self.parameter, self.model, self.kernel = parameter, model, kernel
        self.check_family = check_family or family
        self.subset_refinement = subset_refinement
        self.pointer = pointer
        self.call_gate = call_gate
        self.external_skip = external_skip or call_gate is not None
        self.min_size = FRAGMENT_SIZE[family]
        self.records = []
        self.cache = ProofCache() if proof_cache else None

    def __call__(self, space, domains, anchor, stats):
        depth = space.q.n - len(domains)
        gate_event = {}
        if self.cache is not None and self.cache.entries:
            tick = perf_counter()
            conflict = self.cache.conflict(domains)
            stats["cache_seconds"] += perf_counter() - tick
            stats["cache_lookups"] += 1
            if conflict is not None:
                stats["cache_fragment_cuts"] += 1
                if self.events:
                    self.records.append(dict(depth=depth, decision="cache_fragment",
                                             selector_seconds=0., checker_seconds=0.))
                return True
        if self.call_gate is not None:
            tick = perf_counter()
            weights, threshold = self.call_gate
            inputs = np.asarray(gate_features(space, domains), dtype=np.float32)
            score = float(mlp_scores(weights, inputs)[0])
            gate_seconds = perf_counter() - tick
            stats["gate_calls"] += 1
            stats["gate_seconds"] += gate_seconds
            stats["gate_max_seconds"] = max(stats["gate_max_seconds"], gate_seconds)
            stats[f"gate_calls_depth_{depth}"] += 1
            if self.events:
                gate_event = dict(gate_score=score, gate_seconds=gate_seconds)
            if score < threshold:
                stats["gate_skips"] += 1
                stats[f"gate_skips_depth_{depth}"] += 1
                if self.events:
                    self.records.append(dict(depth=depth, decision="gate_skip", fragment=None,
                                             selector_seconds=0., checker_seconds=0., **gate_event))
                return False
        start = perf_counter()
        options = ([] if self.pointer is not None else
                   proposals(space, domains, self.family, self.limit, self.checker.budget))
        stats["proposal_seconds"] += perf_counter() - start
        selection_start = perf_counter()
        eligible = [(fragment, work) for fragment, work in options if work <= self.checker.budget]
        fragment = None
        score = None
        decision = "no_fragment" if not options else "over_budget" if not eligible else "threshold"
        if self.pointer is not None:
            fragment, _ = self.pointer(space, domains, None, allow_skip=not self.external_skip)
            if not fragment:
                fragment, decision = None, "pointer"
        elif eligible and self.model is None:
            affordable = [(f, w) for f, w in eligible if w <= self.parameter * self.checker.budget]
            if affordable and self.family == "triple":
                fragment = manual_fragment(space, domains, [f for f, _ in affordable])
            elif affordable and self.family == "subset":
                fragment, _ = min(affordable, key=lambda row: (-len(row[0]), -len(query_edges(space, row[0])),
                                                                row[1], row[0]))
            elif affordable:
                fragment, _ = min(affordable, key=lambda row: (row[1], row[0]))
        if eligible and self.model is not None:
            matrix = np.asarray([features(space, domains, f, w) for f, w in eligible], dtype=np.float32)
            scores = mlp_scores(self.model, matrix)
            best = int(scores.argmax())
            score = float(scores[best])
            if self.external_skip or score > self.parameter:
                fragment = eligible[best][0]
        stats["selection_seconds"] += perf_counter() - selection_start
        decision_seconds = perf_counter() - start
        stats["decisions"] += 1
        stats["decision_seconds"] += decision_seconds
        stats["decision_max_seconds"] = max(stats["decision_max_seconds"], decision_seconds)
        stats[f"decisions_depth_{depth}"] += 1
        check_seconds = 0.
        if fragment is None:
            stats["skips"] += 1
            stats[f"skip_{decision}"] += 1
            stats[f"skip_depth_{depth}"] += 1
        else:
            tick = perf_counter()
            supported, = verify(self.checker, self.check_family, [(space, domains, fragment)], self.kernel,
                                subset_refinement=self.subset_refinement, stats=stats)
            check_seconds = perf_counter() - tick
            decision = "contradiction" if supported is False else "unknown" if supported is None else "supported"
            stats[f"check_{self.family}"] += 1
            stats["checker_calls"] += 1
            stats["check_seconds"] += check_seconds
            stats["check_max_seconds"] = max(stats["check_max_seconds"], check_seconds)
            stats[f"check_depth_{depth}"] += 1
            stats[f"check_size_{len(fragment)}"] += 1
            stats[decision] += 1
            if supported is False:
                if self.cache is not None:
                    tick = perf_counter()
                    self.cache.add_fragment(fragment, domains)
                    stats["cache_seconds"] += perf_counter() - tick
                stats[f"proved_{self.family}"] += 1
                stats[f"proved_depth_{depth}"] += 1
                stats[f"proved_size_{len(fragment)}"] += 1
            if supported is None:
                stats[f"unknown_{self.family}"] += 1
        if self.events:
            self.records.append(dict(depth=depth, options=len(options), eligible=len(eligible),
                                     fragment=fragment, score=score, decision=decision,
                                     selector_seconds=decision_seconds, checker_seconds=check_seconds,
                                     **gate_event))
        return decision == "contradiction"


class EventStarPolicy(Policy):
    """Decide whether to call the star selector using a parent-to-child transition."""

    def __init__(self, checker, args, model, kind, gate, threshold):
        super().__init__("injective_star", checker, args, None, model=model, external_skip=True)
        self.kind, self.gate, self.threshold = kind, gate, threshold

    def check_transition(self, space, domains, anchor, stats, parent):
        tick = perf_counter()
        inputs = transition_features(space, domains, parent)
        stats["event_feature_seconds"] += perf_counter() - tick
        if self.kind == "rule":
            score = inputs[6]
        elif self.kind == "mlp":
            score = float(mlp_scores(self.gate, np.asarray(inputs, dtype=np.float32))[0])
        else:
            score = -predict_cost_deltas(self.gate, inputs)[0]
        elapsed = perf_counter() - tick
        depth = space.q.n - len(domains)
        stats["gate_calls"] += 1
        stats["gate_seconds"] += elapsed
        stats["gate_max_seconds"] = max(stats["gate_max_seconds"], elapsed)
        stats[f"gate_calls_depth_{depth}"] += 1
        if score >= self.threshold:
            result = super().__call__(space, domains, anchor, stats)
            if self.events:
                self.records[-1].update(gate_score=score, gate_seconds=elapsed)
            return result
        stats["gate_skips"] += 1
        stats[f"gate_skips_depth_{depth}"] += 1
        if self.events:
            self.records.append(dict(depth=depth, decision="gate_skip", gate_score=score,
                                     gate_seconds=elapsed, selector_seconds=0., checker_seconds=0.))
        return False


def run_ranker(space, teacher, data, args, ranker, *, graph_model, policy=None, observe=None,
               observe_parent=False, ac3_mode=None, predict_ac3=None):
    rank_events = [] if args.decision_events else None
    if policy is not None:
        policy.records.clear()
        if policy.cache is not None:
            policy.cache.entries.clear()
    if ranker == "dynamic":
        result = dynamic_search(space, args, False, policy=policy, observe=observe, profile=True,
                                rank_events=rank_events, observe_parent=observe_parent,
                                ac3_mode=ac3_mode, predict_ac3=predict_ac3)
    else:
        def collect(_representation, frame, depth, step, *parent):
            return observe(frame.domains, depth, step, *parent)
        mode = "neugn_forward" if ranker == "neugn" else "joint_graph_rank"
        result = run(space, teacher, data, args, mode, graph_model=graph_model, rank_all_depths=False,
                     triple_policy=policy, observe=None if observe is None else collect,
                     observe_anchor=False, measure_first_match=True, store_embedding=True,
                     rank_events=rank_events, observe_parent=observe_parent)
    for field in ("rank_calls", "rank_seconds", "rank_setup_seconds", "state_seconds", "cut_empty", "direct_cuts", "decisions",
                  "decision_seconds", "decision_max_seconds", "skips", "checker_calls", "check_seconds",
                  "check_max_seconds", "supported", "contradiction", "unknown",
                  "gate_calls", "gate_skips", "gate_seconds", "gate_max_seconds"):
        result.setdefault(field, 0)
    result.update(selector_calls=result["decisions"], selector_seconds=result["decision_seconds"],
                  selector_mean_seconds=(result["decision_seconds"] / result["decisions"]
                                         if result["decisions"] else None),
                  rank_mean_seconds=(result["rank_seconds"] / result["rank_calls"]
                                     if result["rank_calls"] else None),
                  gate_mean_seconds=(result["gate_seconds"] / result["gate_calls"]
                                     if result["gate_calls"] else None),
                  checker_mean_seconds=(result["check_seconds"] / result["checker_calls"]
                                        if result["checker_calls"] else None))
    if rank_events is not None:
        result["rank_events"] = rank_events
        result["decision_events"] = [] if policy is None else list(policy.records)
    return result


def train_ranker(items, index, data, args):
    rng = Random(args.seed)
    states, diffs, ids = [], [], []
    with (args.out / "mlp_training_queries.jsonl").open("w", buffering=1) as stream:
        for item in items:
            start = perf_counter()
            query = item[-1]
            space = indexed_space(query.graph, index)
            labeled = list(rank_examples(space, data, query.origin, rng, args.negatives))
            key = query_id(item)
            states.extend(row[1] for row in labeled)
            diffs.extend(row[3] for row in labeled)
            ids.extend([key] * len(labeled))
            print(json.dumps(dict(query=key, pairs=len(labeled), label_seconds=perf_counter() - start)),
                  file=stream)
    if not states:
        raise ValueError("No structural MLP rank pairs")
    x = torch.as_tensor(np.asarray(states), device=args.train_device)
    d = torch.as_tensor(np.asarray(diffs), device=args.train_device)
    model = JointModel(x.shape[1], d.shape[1], 1).to(args.train_device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003)
    with (args.out / "mlp_training_epochs.jsonl").open("w", buffering=1) as stream:
        order = np.random.default_rng(args.seed)
        for epoch in range(1, args.rank_epochs + 1):
            start = perf_counter()
            for batch in np.array_split(order.permutation(len(x)), (len(x) + 127) // 128):
                ranks, _ = model(x[batch])
                loss = F.softplus(-(ranks * d[batch]).sum(1)).mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            with torch.no_grad():
                margins = (model(x)[0] * d).sum(1)
                losses = F.softplus(-margins).cpu().tolist()
                correct = (margins > 0).cpu().tolist()
            groups = defaultdict(list)
            for key, item_loss, hit in zip(ids, losses, correct, strict=True):
                groups[key].append((item_loss, hit))
            print(json.dumps(dict(epoch=epoch, seconds=perf_counter() - start, pairs=len(x),
                                  loss=sum(losses) / len(losses), pair_accuracy=sum(correct) / len(correct),
                                  by_query={key: dict(pairs=len(rows), loss=sum(r[0] for r in rows) / len(rows),
                                                      pair_accuracy=sum(r[1] for r in rows) / len(rows))
                                            for key, rows in groups.items()})), file=stream)
    torch.save(model.state_dict(), args.out / "structural_mlp.pt")
    return Inference.from_model(model)


def label_traces(items, split, ranker, index, teacher, data, graph_model, checker, args, families,
                 pointer_rows=None, event_rows=None):
    samples = defaultdict(list)
    rng = Random(args.seed)
    name = f"{split}_{ranker}"
    label_output = (gzip.open(args.out / f"{name}_labels.jsonl.gz", "wt", compresslevel=3)
                    if args.label_logs else nullcontext())
    with ((args.out / f"{name}_traces.jsonl").open("w", buffering=1) as traces,
          label_output as labels):
        for item in items:
            key = query_id(item)
            start = perf_counter()
            space = indexed_space(item[-1].graph, index)
            prep = perf_counter() - start
            seen, pools = Counter(), defaultdict(list)

            def observe(domains, depth, step, parent=None):
                seen[depth] += 1
                pool = pools[depth]
                slot = len(pool) if len(pool) < args.samples else rng.randrange(seen[depth])
                if slot >= args.samples:
                    return None
                row = dict(domains=domains, depth=depth, entry_step=step)
                if event_rows is not None:
                    row["event_features"] = transition_features(space, domains, parent)
                tick = perf_counter()
                if slot == len(pool):
                    pool.append(row)
                else:
                    pool[slot] = row

                def finish(end, complete):
                    row.update(branch_steps=end - step, branch_seconds=perf_counter() - tick,
                               complete=complete)
                return finish

            record = run_ranker(space, teacher, data, args, ranker, graph_model=graph_model, observe=observe,
                                observe_parent=event_rows is not None)
            rows = [row for pool in pools.values() for row in pool]
            family_stats = {}
            for family in families:
                pending = []
                skipped = 0
                for row in rows:
                    domains = row["domains"]
                    if len(domains) < FRAGMENT_SIZE[family]:
                        continue
                    for fragment, work in proposals(space, domains, family, args.proposals, checker.budget):
                        if work <= checker.budget:
                            pending.append((row, fragment, work))
                        else:
                            skipped += 1
                tick = perf_counter()
                checker_stats = Counter()
                outcomes = verify(checker, family, [(space, row["domains"], fragment)
                                                    for row, fragment, _ in pending], stats=checker_stats)
                elapsed = perf_counter() - tick
                family_stats[family] = dict(labels=len(pending), over_budget=skipped,
                                            contradictions=outcomes.count(False), unknown=outcomes.count(None),
                                            gpu_batch_wall_seconds=elapsed, **checker_stats)
                # Use endpoint-observed branch time as gross savings. The call cost is calibrated
                # on full validation searches, where batch size and transfer costs match testing.
                for (row, fragment, work), outcome in zip(pending, outcomes, strict=True):
                    x = features(space, row["domains"], fragment, work)
                    reward_ms = 1000 * row["branch_seconds"] if outcome is False else 0.
                    samples[family].append((key, x, reward_ms))
                    if pointer_rows is not None and family == "subset" and outcome is False:
                        target = (work, len(fragment), fragment)
                        if "witness" not in row or target < row["witness"]:
                            row["witness"] = target
                        if len(fragment) <= 3 and ("witness_three" not in row or target < row["witness_three"]):
                            row["witness_three"] = target
                    if labels is not None:
                        info = {name: value for name, value in row.items()
                                if name not in ("domains", "witness", "witness_three")}
                        print(json.dumps(dict(query=key, family=family, fragment=fragment, work=work,
                                              features=x, supported=outcome, gross_savings_ms=reward_ms,
                                              **info)), file=labels)
            if pointer_rows is not None:
                pointer_rows.extend((key, space, row["domains"], row["branch_seconds"],
                                     row.get("witness", (0, 0, ()))[2],
                                     row.get("witness_three", (0, 0, ()))[2]) for row in rows)
            if event_rows is not None:
                event_rows.extend((key, space, row["domains"], row["branch_seconds"], row["event_features"])
                                  for row in rows if len(row["domains"]) >= min(
                                      AC3_MIN_REMAINING, FRAGMENT_SIZE["injective_star"]))
            print(json.dumps(dict(query=key, prepare_seconds=prep, trace=record,
                                  sampled_states=len(rows), visited_states=sum(seen.values()),
                                  by_family=family_stats)), file=traces)
    return samples


def fit_pointer(rows, ranker, checker, args, stream, *, max_size=None):
    variant = "pointer_three" if max_size == 3 else "pointer"
    model = TriplePointer(args.train_device, variable_size=True, allow_skip=True, max_size=max_size)
    imitation_tag = f"{variant}_il"
    rl_tags = [f"{variant}_rl_{epoch}" for epoch in sorted({10, 20, args.pointer_rl_epochs})
               if 0 < epoch <= args.pointer_rl_epochs]

    def restore(tag):
        filename = f"{ranker}_subset_{tag}.pt"
        source = args.reuse_pointer_from / filename
        if not source.is_file():
            return None
        restored = deepcopy(model)
        try:
            restored.load_state_dict(torch.load(source, map_location=args.train_device, weights_only=True))
        except (RuntimeError, OSError, EOFError, ValueError, UnpicklingError) as error:
            print(f"{source}: could not restore Pointer checkpoint ({error})", flush=True)
            return None
        return restored

    checkpoints = {}
    if args.reuse_pointer_from is not None:
        restored = {tag: restore(tag) for tag in (imitation_tag, *rl_tags)}
        complete = all(value is not None for value in restored.values())
        for tag in (restored.keys() if complete else (imitation_tag,)):
            if restored[tag] is not None:
                saved = restored[tag]
                torch.save(saved.state_dict(), args.out / f"{ranker}_subset_{tag}.pt")
                checkpoints[tag] = deepcopy(saved).eval()
                print(json.dumps(dict(ranker=ranker, variant=variant, stage="restored", checkpoint=tag)),
                      file=stream)
        if complete:
            return checkpoints
        if imitation_tag in checkpoints:
            model = restored[imitation_tag]

    rows = [row[:-2] + (row[-1] if max_size == 3 else row[-2],) for row in rows]
    positive = [row for row in rows if row[-1]]
    negative = [row for row in rows if not row[-1]]
    print(json.dumps(dict(ranker=ranker, variant=variant, stage="dataset", examples=len(rows), witnesses=len(positive),
                          skip_labels=len(negative))), file=stream)
    if not rows or not positive and imitation_tag not in checkpoints:
        print(f"{ranker}: {variant} skipped because no certified subset witnesses were collected", flush=True)
        return checkpoints

    rng = Random(args.seed)
    for stage, epochs, lr in (("il", args.pointer_il_epochs, .001), ("rl", args.pointer_rl_epochs, .0002)):
        if stage == "il" and imitation_tag in checkpoints:
            continue
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
        for epoch in range(1, epochs + 1):
            started = perf_counter()
            cap = args.pointer_states
            if stage == "il":
                witnesses = rng.sample(positive, min(len(positive), cap))
                skips = rng.sample(negative, min(len(negative), len(witnesses), cap // 2))
                batch_rows = witnesses[:cap - len(skips)] + skips
                rng.shuffle(batch_rows)
            else:
                batch_rows = rng.sample(rows, min(len(rows), cap))
            total_loss, total_reward, proofs, skip_actions, unknown = 0., 0., 0, 0, 0
            for start in range(0, len(batch_rows), args.pointer_batch_size):
                batch = batch_rows[start:start + args.pointer_batch_size]
                if stage == "il":
                    losses = [-model(space, domains, None, witness=witness)[1]
                              for _, space, domains, _, witness in batch]
                else:
                    tick = perf_counter()
                    with torch.no_grad():
                        actions = [model(space, domains, None, sample=True)[0]
                                   for _, space, domains, _, _ in batch]
                        policy_seconds = (perf_counter() - tick) / len(batch)
                        tasks = [(space, domains, subset) for (_, space, domains, _, _), subset
                                 in zip(batch, actions, strict=True) if subset]
                        tick = perf_counter()
                        results = verify(checker, "subset", tasks)
                        check_seconds = (perf_counter() - tick) / max(1, len(tasks))
                    outcomes = iter(results)
                    losses = []
                    for (_, space, domains, seconds, _), subset in zip(batch, actions, strict=True):
                        outcome = next(outcomes) if subset else None
                        proved = outcome is False
                        reward = (seconds if proved else 0.) - policy_seconds - (check_seconds if subset else 0.)
                        proofs += proved
                        skip_actions += not subset
                        unknown += bool(subset) and outcome is None
                        total_reward += reward
                        advantage = float(np.sign(reward) * np.log1p(abs(reward) * 1000.))
                        losses.append(-model(space, domains, None, forced=subset)[1] * advantage)
                loss = torch.stack(losses).mean()
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.)
                optimizer.step()
                total_loss += loss.item() * len(batch)
            print(json.dumps(dict(ranker=ranker, variant=variant, stage=stage, epoch=epoch, examples=len(batch_rows),
                                  loss=total_loss / len(batch_rows), proofs=proofs, skips=skip_actions,
                                  unknown=unknown, reward_seconds=total_reward,
                                  seconds=perf_counter() - started)), file=stream)
            if epoch == epochs or stage == "rl" and epoch in (10, 20):
                tag = f"{variant}_il" if stage == "il" else f"{variant}_rl_{epoch}"
                torch.save(model.state_dict(), args.out / f"{ranker}_subset_{tag}.pt")
                checkpoints[tag] = deepcopy(model).eval()
    return checkpoints


def empty_selector_weights():
    return tuple(np.zeros(shape, dtype=np.float32) for shape in ((1, FEATURE_COUNT), (1,), (1, 1), (1,)))


def fit_model(rows, validation, args, ranker, family, stream, *, signed=False, binary=False):
    if not rows:
        print(json.dumps(dict(ranker=ranker, family=family, epoch=0, examples=0,
                              status="no_eligible_training_fragments")), file=stream)
        return empty_selector_weights()

    def dataset(records):
        if not records:
            return None
        keys, inputs, rewards = zip(*records)
        device = "cpu" if signed or binary else args.train_device
        targets = (torch.tensor([copysign(log1p(abs(reward)), reward) for reward in rewards])
                   if signed else torch.tensor(rewards, device=device))
        if not (signed or binary):
            targets = targets.log1p()
        return keys, torch.tensor(inputs, device=device), targets

    def report(split):
        if split is None:
            return None
        keys, inputs, rewards = split
        with torch.no_grad():
            error = loss_fn(model(inputs).flatten(), rewards, reduction="none").cpu().tolist()
        groups = defaultdict(list)
        for key, value in zip(keys, error, strict=True):
            groups[key].append(value)
        return dict(examples=len(error), loss=sum(error) / len(error),
                    by_query={key: dict(examples=len(values), loss=sum(values) / len(values))
                              for key, values in groups.items()})

    train, heldout = dataset(rows), dataset(validation)
    _, x, y = train
    loss_fn = F.smooth_l1_loss
    if binary:
        positives = float(y.sum())
        pos_weight = y.new_tensor((len(y) - positives) / positives if 0 < positives < len(y) else 1.)
        def loss_fn(logits, targets, *, reduction="mean"):
            return F.binary_cross_entropy_with_logits(logits, targets, pos_weight=pos_weight,
                                                     reduction=reduction)
    model = nn.Sequential(nn.Linear(x.shape[1], 24), nn.ReLU(), nn.Linear(24, 1)).to(x.device)
    opt = torch.optim.AdamW(model.parameters(), lr=.003)
    rng = np.random.default_rng(args.seed)
    for epoch in range(1, args.selector_epochs + 1):
        start = perf_counter()
        for batch in np.array_split(rng.permutation(len(x)), (len(x) + 127) // 128):
            loss = loss_fn(model(x[batch]).flatten(), y[batch])
            opt.zero_grad()
            loss.backward()
            opt.step()
        train_report, validation_report = report(train), report(heldout)
        print(json.dumps(dict(epoch=epoch, ranker=ranker, family=family,
                              seconds=perf_counter() - start, train=train_report,
                              validation=validation_report)), file=stream)
    torch.save(model.state_dict(), args.out / f"{ranker}_{family}_selector.pt")
    return tuple(parameter.detach().cpu().numpy().copy() for parameter in model.parameters())


def fit_call_gates(rows, policies, ranker, checker, args, stream):
    gates = {}
    with torch.random.fork_rng(devices=[]):
        for tag, (family, options) in policies.items():
            eligible = [row for row in rows if len(row[2]) >= FRAGMENT_SIZE[family]]
            sampled = Random(args.seed).sample(eligible, min(len(eligible), args.call_gate_states))
            if not sampled:
                print(json.dumps(dict(ranker=ranker, mode=tag, stage="no_eligible_states")), file=stream)
                continue
            policy = Policy(family, checker, args, None, external_skip=True, **options)
            labels, outcomes, cost = [], Counter(), Counter()
            with torch.no_grad():
                for key, space, domains, branch_seconds, *_ in sampled:
                    stats = Counter()
                    proved = policy(space, domains, None, stats)
                    decision_seconds, check_seconds = stats["decision_seconds"], stats["check_seconds"]
                    cost["selector_seconds"] += decision_seconds
                    cost["checker_seconds"] += check_seconds
                    for outcome in ("contradiction", "unknown", "supported", "skips"):
                        outcomes[outcome] += stats[outcome]
                    saved = branch_seconds if proved else 0.
                    net_ms = 1000 * (saved - decision_seconds - check_seconds)
                    labels.append((key, gate_features(space, domains), net_ms))
            print(json.dumps(dict(ranker=ranker, mode=tag, stage="labels", examples=len(labels),
                                  positive=sum(net > 0 for _, _, net in labels), **outcomes, **cost)),
                  file=stream)
            weights = fit_model(labels, [], args, ranker, f"{tag}_call_gate", stream, signed=True)
            scores = mlp_scores(weights, np.asarray([inputs for _, inputs, _ in labels], dtype=np.float32))
            thresholds = sorted({0., *map(float, np.quantile(scores, (.5, .75, .9)))})
            gates[tag] = (family, options, weights, thresholds)
    return gates


def restore_selectors(source, args, families, train_pointer):
    state = torch.load(source / "structural_mlp.pt", map_location="cpu", weights_only=True)
    width, state_dim = state["state.weight"].shape
    model = JointModel(state_dim, state["rank.weight"].shape[0], state["check.weight"].shape[0], width)
    model.load_state_dict(state)
    graph_model = Inference.from_model(model)

    def weights(path):
        layers = torch.load(path, map_location="cpu", weights_only=True)
        return tuple(layers[key].numpy() for key in ("0.weight", "0.bias", "2.weight", "2.bias"))

    learned, pointers, call_gates = {}, {}, {}
    with (source / "selector_training_epochs.jsonl").open() as stream:
        empty = {(row["ranker"], row["family"]) for line in stream if line.endswith("\n")
                 for row in (json.loads(line),) if row.get("status") == "no_eligible_training_fragments"}
    threshold_file = source / "call_gate_thresholds.json"
    saved_thresholds = json.loads(threshold_file.read_text()) if threshold_file.exists() else {}
    unavailable = set()
    if args.learned_call_gate or args.pointer_call_gate:
        with (source / "call_gate_training.jsonl").open() as stream:
            unavailable = {(row["ranker"], row["mode"]) for line in stream
                           for row in (json.loads(line),) if row.get("stage") == "no_eligible_states"}
        if not saved_thresholds:
            print("Original gate threshold candidates were not saved; recalibrating on a fixed grid.", flush=True)
    no_witness = set()
    if train_pointer:
        with (source / "pointer_training_epochs.jsonl").open() as stream:
            no_witness = {(row["ranker"], row["variant"]) for line in stream
                          for row in (json.loads(line),) if row.get("stage") == "dataset" and row["witnesses"] == 0}
    for ranker in RANKERS:
        policies = {}
        for family in families:
            path = source / f"{ranker}_{family}_selector.pt"
            if not path.exists() and (ranker, family) in empty:
                learned[ranker, family] = empty_selector_weights()
            else:
                learned[ranker, family] = weights(path)
            if args.learned_call_gate and family in ("triple", "subset"):
                policies[f"{family}_learned"] = (family, dict(model=learned[ranker, family]))
        pointers[ranker] = {}
        if train_pointer:
            for variant, max_size in (("pointer", None), ("pointer_three", 3)):
                prefix = f"{ranker}_subset_{variant}"
                tags = [f"{variant}_il", *(f"{variant}_rl_{epoch}"
                        for epoch in sorted({10, 20, args.pointer_rl_epochs})
                        if 0 < epoch <= args.pointer_rl_epochs)]
                if not (source / f"{prefix}_il.pt").is_file() and (ranker, variant) in no_witness:
                    continue
                for tag in tags:
                    path = source / f"{ranker}_subset_{tag}.pt"
                    pointer = TriplePointer(args.train_device, variable_size=True, allow_skip=True, max_size=max_size)
                    pointer.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
                    pointers[ranker][tag] = pointer.eval()
                    if args.pointer_call_gate:
                        policies[f"subset_{tag}"] = ("subset", dict(pointer=pointer))
        call_gates[ranker] = {}
        for tag, (family, options) in policies.items():
            path = source / f"{ranker}_{tag}_call_gate_selector.pt"
            if not path.exists() and (ranker, tag) in unavailable:
                continue
            gate_weights = weights(path)
            # Legacy runs saved weights but not the original score quantiles.
            thresholds = saved_thresholds.get(ranker, {}).get(tag, [-.5, -.1, 0., .1])
            call_gates[ranker][tag] = (family, options, gate_weights, thresholds)
    return graph_model, learned, pointers, call_gates


def fit_event_star(rows, model, ranker, checker, args, stream):
    policy = Policy("injective_star", checker, args, None, model=model, external_skip=True)
    rows = [row for row in rows if len(row[2]) >= policy.min_size]
    if not rows:
        raise ValueError(f"No eligible star transition states for {ranker}")
    sampled = Random(args.seed).sample(rows, min(len(rows), args.call_gate_states))
    labels = []
    with torch.no_grad():
        for key, space, domains, branch_seconds, inputs in sampled:
            stats = Counter()
            proved = policy(space, domains, None, stats)
            net_ms = 1000 * ((branch_seconds if proved else 0.) -
                             stats["decision_seconds"] - stats["check_seconds"])
            labels.append((key, inputs, net_ms))
    print(json.dumps(dict(ranker=ranker, stage="event_labels", examples=len(labels),
                          positive=sum(reward > 0 for _, _, reward in labels))), file=stream)
    weights = fit_model(labels, [], args, ranker, "event_star", stream, signed=True)
    matrix = np.asarray([inputs for _, inputs, _ in labels], dtype=np.float32)
    rewards = np.asarray([copysign(log1p(abs(y)), y) for _, _, y in labels])
    ensemble = fit_cost_ensemble(matrix, np.column_stack((np.zeros_like(rewards), -rewards)))
    dump(args.out / f"{ranker}_event_star_ensemble.json", ensemble)
    candidates = {"rule": (None, [log1p(n) for n in (1, 4, 16)])}
    for kind, gate, scores in (
        ("mlp", weights, mlp_scores(weights, matrix)),
        ("ensemble", ensemble, [-predict_cost_deltas(ensemble, x)[0] for x in matrix]),
    ):
        candidates[kind] = (gate, sorted({0., *map(float, np.quantile(scores, (.5, .9)))}))
    return candidates


def fit_ac3_predictor(rows, args, stream):
    rows = [row for row in rows if len(row[2]) >= AC3_MIN_REMAINING]
    sampled = Random(args.seed).sample(rows, min(len(rows), args.call_gate_states))
    if not sampled:
        raise ValueError("No eligible transition states for AC-3 labeling")
    labels = []
    started = perf_counter()
    pruners = {}
    for key, space, domains, _, inputs in sampled:
        if key not in pruners:
            pruners[key] = ResidualPruner(space, "forward")
        conflict = not pruners[key].check_arcs(domains.copy())
        labels.append((key, inputs, float(conflict)))
    positives = sum(y for _, _, y in labels)
    print(json.dumps(dict(ranker="dynamic", stage="ac3_labels", examples=len(labels),
                          positive=int(positives), seconds=perf_counter() - started)), file=stream)
    weights = fit_model(labels, [], args, "dynamic", "ac3_prediction", stream, binary=True)
    thresholds = [None]
    if positives:
        matrix = np.asarray([x for _, x, _ in labels], dtype=np.float32)
        thresholds[:0] = sorted(set(map(float, np.quantile(mlp_scores(weights, matrix), (.75, .9, .98)))))
    dump(args.out / "ac3_threshold_candidates.json", thresholds)
    return weights, thresholds


def ac3_options(mode, weights, threshold):
    def predict(space, domains, parent):
        inputs = np.asarray(transition_features(space, domains, parent), dtype=np.float32)
        return float(mlp_scores(weights, inputs)[0]) >= threshold

    return dict(ac3_mode=mode, predict_ac3=None if threshold is None else predict)


def calibrate(items, index, teacher, data, args, graph_model, checker, families, learned, call_gates, event_stars, ac3_predictor):
    modes = {f"{ranker}_base": (ranker, {}) for ranker in RANKERS}
    candidates = {}
    for ranker in RANKERS:
        for family in families:
            for kind, values, model in (
                ("heuristic", args.heuristic_gates, None),
                ("learned", args.learned_margins, learned[ranker, family]),
            ):
                names = {}
                for value in values:
                    tag = f"{ranker}_{family}_{kind}_{value:g}"
                    names[tag] = value
                    parameter = log1p(value) if model is not None else value
                    modes[tag] = (ranker, dict(policy=Policy(family, checker, args, parameter, model)))
                candidates[f"{ranker}_{family}_{kind}"] = names
        for tag, (family, options, weights, thresholds) in call_gates.get(ranker, {}).items():
            name = f"{ranker}_{tag}_gated"
            candidates[name] = {}
            for i, threshold in enumerate(thresholds):
                candidate = f"{name}_{i}"
                candidates[name][candidate] = threshold
                modes[candidate] = (ranker, dict(policy=Policy(
                    family, checker, args, None, call_gate=(weights, threshold), **options)))
        for kind, (gate, thresholds) in event_stars.get(ranker, {}).items():
            name = f"{ranker}_injective_star_event_{kind}"
            candidates[name] = {}
            for i, threshold in enumerate(thresholds):
                tag = f"{name}_{i}"
                candidates[name][tag] = threshold
                modes[tag] = (ranker, dict(policy=EventStarPolicy(
                    checker, args, learned[ranker, "injective_star"], kind, gate, threshold)))
    if ac3_predictor is not None:
        weights, thresholds = ac3_predictor
        modes["dynamic_ac3_exact"] = ("dynamic", dict(ac3_mode="exact"))
        for mode in ("selective", "defer"):
            name = f"dynamic_ac3_{mode}"
            candidates[name] = {}
            for i, threshold in enumerate(thresholds):
                tag = f"{name}_{i}"
                candidates[name][tag] = threshold
                modes[tag] = ("dynamic", ac3_options(mode, weights, threshold))
    with torch.no_grad():
        records = benchmark(items, modes, index, teacher, data, args, dict(graph_model=graph_model),
                            args.out / "validation_search.jsonl", args.validation_repeats,
                            solver=run_ranker)
    summary = paired_summary(records, modes)
    chosen, selected = {}, {}
    for name, candidates_for_policy in candidates.items():
        # First maximize coverage, then minimize summed latency, including attempts hitting a limit.
        def priority(name):
            stats = summary[name]
            return -sum(stats["solved_by_repeat"]), stats["seconds"]
        best = min(candidates_for_policy, key=priority)
        chosen[name] = candidates_for_policy[best]
        selected[name] = modes[best]
    if ac3_predictor is not None:
        selected["dynamic_ac3_exact"] = modes["dynamic_ac3_exact"]
    dump(args.out / "validation_summary.json", dict(chosen=chosen, summary=summary))
    return chosen, selected


def summarize(path, records, modes, families):
    def profile(rows):
        summary = paired_summary(rows, modes)
        for name, entry in summary.items():
            trials = [row[name] for row in rows]
            elapsed = [median(t["seconds"] for t in runs) for runs in trials]
            entry["p95_ms"] = float(np.quantile(elapsed, .95) * 1000)
            for phase, time_field, count_field in (
                ("rank", "rank_seconds", "rank_calls"),
                ("gate", "gate_seconds", "gate_calls"),
                ("selector", "selector_seconds", "selector_calls"),
                ("checker", "check_seconds", "checker_calls"),
            ):
                total_time = sum(t[time_field] for runs in trials for t in runs)
                total_calls = sum(t[count_field] for runs in trials for t in runs)
                entry[count_field] = total_calls / len(trials[0])
                entry[f"{phase}_mean_us_per_call"] = 1e6 * total_time / total_calls if total_calls else None
            for field in ("gate_seconds", "gate_skips", "proposal_seconds",
                          "selection_seconds", "event_feature_seconds", "cache_seconds",
                          "cache_lookups", "cache_fragment_cuts", "ac3_prediction_calls",
                          "ac3_prediction_seconds", "ac3_predicted_conflicts"):
                entry[field] = sum(t.get(field, 0) for runs in trials for t in runs) / len(trials[0])
        return summary

    panels = {}
    for ranker in RANKERS:
        base = f"{ranker}_base"
        panel = tuple(mode for mode in modes if mode.startswith(ranker + "_"))
        comparisons = {base: compare_pilot(records, panel, base)}
        if ranker == "dynamic" and "dynamic_ac3_exact" in modes:
            ac3_modes = tuple(mode for mode in panel if mode.startswith("dynamic_ac3_"))
            for reference in ("dynamic_ac3_exact", "dynamic_ac3_selective"):
                comparisons[reference] = compare_pilot(records, ac3_modes, reference)
        for gated in panel:
            if gated.endswith("_gated"):
                original = gated.removesuffix("_gated")
                comparisons[original] = compare_pilot(records, (original, gated), original)
        for family in families:
            heuristic = f"{ranker}_{family}_heuristic"
            learned = f"{ranker}_{family}_learned"
            peers = tuple(name for name in panel if name.startswith(heuristic + "_"))
            if family == "subset":
                pointer_modes = tuple(name for name in panel if name.startswith(f"{ranker}_subset_pointer_"))
                peers += pointer_modes
                if pointer_modes:
                    comparisons.setdefault(learned, {}).update(
                        compare_pilot(records, (learned, *pointer_modes), learned))
                for variant in ("pointer", "pointer_three"):
                    prefix = f"{ranker}_subset_{variant}"
                    imitation = prefix + "_il"
                    if imitation in pointer_modes:
                        checkpoints = tuple(name for name in pointer_modes
                                            if name.startswith(prefix + "_rl_") and not name.endswith("_gated"))
                        comparisons.setdefault(imitation, {}).update(
                            compare_pilot(records, (*checkpoints, imitation), imitation))
            if family == "injective_star":
                event_peers = tuple(name for name in panel if name.startswith(f"{ranker}_injective_star_event_")
                                    or name == learned + "_cache")
                if event_peers:
                    comparisons[learned] = compare_pilot(records, (learned, *event_peers), learned)
            comparisons[heuristic] = compare_pilot(records, (heuristic, learned, *peers), heuristic)
        panels[ranker] = comparisons
    groups = sorted({(row["size"], row["density"]) for row in records})
    dump(path, dict(summary=profile(records), paired=panels,
                    by_group={f"{size}_{density}": profile(
                        [row for row in records if (row["size"], row["density"]) == (size, density)])
                              for size, density in groups}))


def test_search(split, modes, index, teacher, data, args, graph_model, stem, repeats):
    sink = ((args.out / f"{stem}_events.jsonl").open("w", buffering=1)
            if args.decision_events else nullcontext())
    with sink as stream, torch.no_grad():
        def write_events(size, density, index, mode, repeat, trial):
            print(json.dumps(dict(size=size, density=density, index=index, mode=mode, repeat=repeat,
                                  rank=trial.pop("rank_events"), selector=trial.pop("decision_events"))),
                  file=stream)

        return benchmark(split, modes, index, teacher, data, args, dict(graph_model=graph_model),
                         args.out / f"{stem}_records.jsonl", repeats, solver=run_ranker,
                         trial_observer=write_events if stream is not None else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "query-dir", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--graph", choices=("hamster", "wikics", "lastfm", "nell_planetoid", "dblp_proxy15"),
                        required=True)
    parser.add_argument("--device", default="cpu", help="NeuGN backend")
    parser.add_argument("--check-device", help="Fragment kernels, default --device")
    parser.add_argument("--train-device", help="Selector and structural MLP training, default --device")
    parser.add_argument("--sizes", nargs="+", type=int, default=(16, 24, 32))
    parser.add_argument("--families", nargs="+", choices=FAMILIES, default=FAMILIES)
    parser.add_argument("--heuristic-gates", nargs="+", type=float, default=(.25, 1.))
    parser.add_argument("--learned-margins", nargs="+", type=float, default=(.02, .1, .5),
                        help="Minimum predicted gross savings, in milliseconds")
    parser.add_argument("--seconds", type=float, default=1.)
    parser.add_argument("--step-test", action="store_true", help="Repeat test without a wall-time cap")
    parser.add_argument("--decision-events", action="store_true",
                        help="Write individual selector and rank calls to test JSONL")
    parser.add_argument("--label-logs", action=argparse.BooleanOptionalAction, default=True,
                        help="Write compressed per-fragment label diagnostics")
    parser.add_argument("--reuse-selectors-from", type=Path,
                        help="Load completed selector, gate and structural ranker training from a previous run")
    parser.add_argument("--reuse-pointer-from", type=Path,
                        help="Restore completed Pointer stages from a compatible results directory")
    parser.add_argument("--pointer-call-gate", action="store_true",
                        help="Add a CPU MLP before each Pointer checkpoint")
    parser.add_argument("--learned-call-gate", action="store_true",
                        help="Add a CPU MLP before learned triple and subset selectors")
    parser.add_argument("--ac3-defer", action="store_true",
                        help="Compare exact, predicted-selective and deferred AC-3 on dynamic DFS")
    parser.add_argument("--event-star", action="store_true",
                        help="Compare event-triggered star policies and a proof cache")
    parser.add_argument("--progress", action=argparse.BooleanOptionalAction, default=True)
    for key, value in dict(train_queries=60, validation_queries=12, queries=60, repeats=2,
                           validation_repeats=1, budget=30000, samples=2, proposals=8,
                           work_budget=65536, check_batch=32, rank_epochs=6, selector_epochs=8,
                           pointer_il_epochs=200, pointer_rl_epochs=40, pointer_states=1024,
                           pointer_batch_size=16, call_gate_states=1024,
                           negatives=4, seed=19).items():
        parser.add_argument("--" + key.replace("_", "-"), type=int, default=value)
    args = parser.parse_args()
    for name in ("train_queries", "validation_queries", "queries", "repeats", "validation_repeats",
                 "budget", "samples", "proposals", "work_budget", "check_batch", "rank_epochs",
                 "selector_epochs", "pointer_states", "pointer_batch_size", "call_gate_states", "negatives"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if min(args.pointer_il_epochs, args.pointer_rl_epochs) < 0:
        parser.error("Pointer epoch counts must be nonnegative")
    if args.pointer_call_gate and ("subset" not in args.families or not args.pointer_il_epochs):
        parser.error("--pointer-call-gate requires the subset family and positive Pointer IL epochs")
    if args.learned_call_gate and not {"triple", "subset"}.intersection(args.families):
        parser.error("--learned-call-gate requires the triple or subset family")
    if not isfinite(args.seconds) or args.seconds <= 0:
        parser.error("--seconds must be finite and positive")
    if any(not 0 < gate <= 1 for gate in args.heuristic_gates):
        parser.error("--heuristic-gates must be in (0, 1]")
    if any(not isfinite(margin) or margin < 0 for margin in args.learned_margins):
        parser.error("--learned-margins must be finite and nonnegative")
    if len(set(args.sizes)) != len(args.sizes) or len(set(args.families)) != len(args.families):
        parser.error("sizes and families must be unique")
    args.check_device = args.check_device or args.device
    args.train_device = args.train_device or args.device
    # NeuGNReorder uses an exclusive limit and counts the root as depth zero.
    args.depth = NEUGN_MAX_DEPTH + 1
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        parser.error("--out must be empty")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    if args.graph == "dblp_proxy15":
        from data.dblp import load_dblp_proxy15
        graph = load_dblp_proxy15()
    else:
        graph = load(args.graph)
    index, data = NLFIndex(graph), vertex_features(graph)
    teacher = load_model(args.checkpoint, args.device)
    if teacher.cfg.num_g != graph.n or teacher.cfg.num_labels != int(graph.labels.max()) + 1:
        raise ValueError("NeuGN checkpoint vocabulary differs from the data graph")
    sets = split_queries(args)
    families = tuple(args.families)
    train_pointer = "subset" in families and args.pointer_il_epochs > 0
    train_gate = args.pointer_call_gate or args.learned_call_gate
    checker = FragmentCheck(graph, args.check_device, args.work_budget, args.check_batch)
    events = args.decision_events
    args.decision_events = False
    graph_digest = sha256(graph.labels.astype("<i8", copy=False).tobytes())
    for row in graph.adj:
        graph_digest.update(len(row).to_bytes(8, "little"))
        graph_digest.update(row.astype("<i8", copy=False).tobytes())
    manifest = dict(params={**vars(args), "decision_events": events},
                                          neugn_max_depth=NEUGN_MAX_DEPTH,
                                          selector_training=dict(objective="supervised_gross_savings",
                                                                 call_gate_objective="signed_log_net_ms" if train_gate else None,
                                                                 pointer_imitation_epochs=args.pointer_il_epochs if train_pointer else 0,
                                                                 pointer_reinforcement_epochs=args.pointer_rl_epochs if train_pointer else 0),
                                          command=sys.argv, torch=torch.__version__, host=platform.platform(),
                                          gpu=[torch.cuda.get_device_name(i)
                                               for i in range(torch.cuda.device_count())],
                                          checkpoint_sha256=checkpoint_digest(args.checkpoint),
                                          graph=dict(vertices=graph.n, edges=graph.m, labels=graph.num_labels,
                                                     sha256=graph_digest.hexdigest()),
                                          query_files={path.name: checkpoint_digest(path)
                                                       for path in args.query_dir.glob("size*.json")},
                                          splits={key: [query_id(item) for item in items]
                                                  for key, items in sets.items()})
    if args.event_star and ("injective_star" not in families or args.reuse_selectors_from):
        parser.error("--event-star requires injective_star and fresh selector training")
    if args.ac3_defer and args.reuse_selectors_from:
        parser.error("--ac3-defer requires training labels from the current run")
    if args.reuse_selectors_from and args.reuse_pointer_from:
        parser.error("Choose one checkpoint source")
    reuse_from = args.reuse_selectors_from or args.reuse_pointer_from
    if reuse_from is not None:
        try:
            old = json.loads((reuse_from / "manifest.json").read_text())
        except (OSError, ValueError) as error:
            parser.error(f"Cannot read the earlier manifest: {error}")
        fields = ("graph", "splits", "query_files", "checkpoint_sha256", "neugn_max_depth")
        settings = ("families", "seed", "seconds", "budget", "samples", "proposals", "work_budget",
                    "rank_epochs", "negatives", "pointer_il_epochs", "pointer_rl_epochs", "pointer_states",
                    "pointer_batch_size", "device", "train_device", "check_device", "check_batch")
        if args.reuse_selectors_from:
            settings += ("selector_epochs", "pointer_call_gate", "learned_call_gate", "call_gate_states")
        mismatches = [key for key in fields if old.get(key) != manifest[key]]
        mismatches += [key for key in settings if old.get("params", {}).get(key)
                       != json.loads(json.dumps(vars(args)[key]))]
        if mismatches:
            parser.error(f"Incompatible training manifest: {', '.join(mismatches)}")
    dump(args.out / "manifest.json", manifest)
    event_stars = {}
    ac3_predictor = None
    if args.reuse_selectors_from:
        print(f"Restoring trained ranker, selectors and gates from {args.reuse_selectors_from}", flush=True)
        graph_model, learned, pointers, call_gates = restore_selectors(
            args.reuse_selectors_from, args, families, train_pointer)
    else:
        print(f"{args.graph}: training structural MLP", flush=True)
        graph_model = train_ranker(sets["train"], index, data, args)
        learned = {}
        pointers = {}
        call_gates = {}
        gate_output = ((args.out / "call_gate_training.jsonl").open("w", buffering=1)
                       if train_gate else nullcontext())
        with ((args.out / "selector_training_epochs.jsonl").open("w", buffering=1) as stream,
              (args.out / "pointer_training_epochs.jsonl").open("w", buffering=1) as pointer_log,
              gate_output as gate_log):
            for ranker in RANKERS:
                print(f"{args.graph}: labeling and training {ranker} selectors", flush=True)
                state_rows = [] if train_pointer or train_gate else None
                train_ac3 = args.ac3_defer and ranker == "dynamic"
                event_rows = [] if args.event_star or train_ac3 else None
                training, validation = [label_traces(sets[split], split, ranker, index, teacher, data,
                                                    graph_model, checker, args, families,
                                                    state_rows if split == "train" else None,
                                                    event_rows if split == "train" else None)
                                        for split in ("train", "validation")]
                for family in families:
                    learned[ranker, family] = fit_model(training[family], validation[family], args,
                                                        ranker, family, stream)
                del training, validation
                if train_pointer:
                    pointers[ranker] = fit_pointer(state_rows, ranker, checker, args, pointer_log)
                    pointers[ranker].update(fit_pointer(state_rows, ranker, checker, args, pointer_log, max_size=3))
                if gate_log is not None:
                    policies = {}
                    if args.learned_call_gate:
                        policies.update((f"{family}_learned", (family, dict(model=learned[ranker, family])))
                                        for family in families if family in ("triple", "subset"))
                    if args.pointer_call_gate:
                        policies.update((f"subset_{tag}", ("subset", dict(pointer=pointer)))
                                        for tag, pointer in pointers[ranker].items())
                    print(f"{args.graph}: labeling and training {ranker} call gates", flush=True)
                    call_gates[ranker] = fit_call_gates(state_rows, policies, ranker, checker, args, gate_log)
                if args.event_star:
                    event_stars[ranker] = fit_event_star(
                        event_rows, learned[ranker, "injective_star"], ranker, checker, args, stream)
                if train_ac3:
                    print(f"{args.graph}: labeling and training the AC-3 predictor", flush=True)
                    ac3_predictor = fit_ac3_predictor(event_rows, args, stream)
                del state_rows, event_rows
    dump(args.out / "call_gate_thresholds.json",
         {ranker: {tag: gate[3] for tag, gate in gates.items()} for ranker, gates in call_gates.items()})
    chosen, selected = calibrate(sets["validation"], index, teacher, data, args, graph_model,
                                 checker, families, learned, call_gates, event_stars, ac3_predictor)
    args.decision_events = events
    for _, options in selected.values():
        if "policy" in options:
            options["policy"].events = events
    if "triangle" in families:
        for ranker in RANKERS:
            name = f"{ranker}_triangle_heuristic"
            selected[name + "_intersection"] = (
                ranker, dict(policy=Policy("triangle", checker, args, chosen[name],
                                           kernel="intersection")))
    for ranker in RANKERS:
        if "subset" in families:
            name = f"{ranker}_subset_heuristic"
            selected[name + "_plain"] = (
                ranker, dict(policy=Policy("subset", checker, args, chosen[name], subset_refinement=False)))
        if args.event_star:
            name = f"{ranker}_injective_star_learned"
            selected[f"{name}_cache"] = (ranker, dict(policy=Policy(
                "injective_star", checker, args, log1p(chosen[name]),
                model=learned[ranker, "injective_star"], proof_cache=True)))
        if "injective_star" in families:
            name = f"{ranker}_injective_star_heuristic"
            selected[name + "_independent"] = (
                ranker, dict(policy=Policy("injective_star", checker, args, chosen[name], check_family="star")))
        for name, pointer in pointers.get(ranker, {}).items():
            selected[f"{ranker}_subset_{name}"] = (
                ranker, dict(policy=Policy("subset", checker, args, None, pointer=pointer)))
    modes = {f"{ranker}_base": (ranker, {}) for ranker in RANKERS} | selected
    records = test_search(sets["test"], modes, index, teacher, data, args, graph_model, "test", args.repeats)
    summarize(args.out / "test_summary.json", records, modes, families)
    if args.step_test:
        args.seconds = None
        records = test_search(sets["test"], modes, index, teacher, data, args, graph_model, "step", 1)
        summarize(args.out / "step_summary.json", records, modes, families)
    print(args.out / "test_summary.json", flush=True)


if __name__ == "__main__":
    main()
