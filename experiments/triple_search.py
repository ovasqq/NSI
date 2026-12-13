"""Imitate triple witnesses and improve the pointer with measured branch rewards."""
import argparse
from ast import literal_eval
from collections import Counter
from copy import copy, deepcopy
import csv
import json
from pathlib import Path
from random import Random
from shutil import copy2
from time import perf_counter

import torch
from tqdm import tqdm

from data.loaders import load
from experiments.joint_search import (benchmark, collect, compare_pilot, indexed_space,
                                     paired_summary, read_queries, run)
from models.fragment import manual_fragment, proposals
from models.joint_dfs import Inference, JointModel, train_joint, vertex_features
from models.triple_pointer import TriplePointer
from search.joint_checks import MODEL_ACTIONS
from search.nlf_index import NLFIndex
from search.pruning import check_fragment, hall_conflict
from search.triple_check import TripleCheck
from train.train_neugn import load_model


def options(space, domains):
    triples = [p for p in proposals(space, domains, 12) if len(p) == 3]
    narrow = tuple(sorted(sorted(domains, key=lambda u: (len(domains[u]), u))[:3]))
    return list(dict.fromkeys([*triples, narrow]))


def teacher_target(space, domains, checker, *, variable_size=False):
    candidates = options(space, domains) if len(domains) >= 3 else []
    if variable_size:
        candidates.extend(proposals(space, domains, 12))
        candidates.append(tuple(sorted(domains)))
    hall = hall_conflict(domains)
    if variable_size and hall:
        candidates.insert(0, tuple(sorted(hall[0])))
    if hall and len(hall[0]) <= 3:
        members = list(hall[0])
        members.extend(sorted(domains.keys()-set(members), key=lambda u: (len(domains[u]), u))[:3-len(members)])
        candidates.insert(0, tuple(sorted(members)))
    candidates = list(dict.fromkeys(candidates))
    outcomes = checker(space, domains, candidates)
    return next((t for t, o in zip(candidates, outcomes) if o is False), None)


def traces(items, index, teacher, data, args, ranker="neugn_forward", runtime=None):
    rng = Random(args.seed)
    rows = []
    for query_id, item in enumerate(tqdm(items, desc="Baseline traces", disable=not args.progress)):
        query = item[-1] if isinstance(item, tuple) else item
        space = indexed_space(query.graph, index)
        seen, pools = Counter(), {}

        def observe(rep, frame, depth, step):
            if len(frame.domains) < (2 if args.variable_subsets else 3):
                return None
            seen[depth] += 1
            slot = rng.randrange(seen[depth]) if seen[depth] > args.samples else seen[depth]-1
            if slot >= args.samples:
                return None
            context = frame.action_input[0].ranking_context if frame.action_input else None
            row = dict(space=space, domains=frame.domains, anchor=context[0] if context else None,
                       depth=depth, query=query_id,
                       group=list(item[:3]) if isinstance(item, tuple) else None)
            pool = pools.setdefault(depth, [])
            if slot == len(pool):
                pool.append(row)
            else:
                pool[slot] = row
            tick = perf_counter()

            def finish(end, complete):
                row.update(steps=end-step, seconds=perf_counter()-tick, complete=complete)
            return finish

        with torch.no_grad():
            run(space, teacher, data, args, ranker, observe=observe,
                rank_all_depths=True, **(runtime or {}))
        rows.extend(row for pool in pools.values() for row in pool)
    return rows


class Policy:
    def __init__(self, model, checker):
        self.model, self.checker = model, checker
        self.uses_anchor = model is not None and model.anchor is not None
        self.min_size = 2 if model is not None and model.stop is not None else 3

    def action(self, space, domains, anchor, sample=False):
        if self.model is None:
            return manual_fragment(space, domains, options(space, domains)), None
        return self.model(space, domains, anchor, sample=sample)

    def __call__(self, space, domains, anchor, stats):
        start = perf_counter()
        triple, _ = self.action(space, domains, anchor)
        middle = perf_counter()
        outcome, = self.checker(space, domains, [triple])
        stats["decision_seconds"] += middle-start
        stats["check_seconds"] += perf_counter()-middle
        stats["check_triple"] += 1
        stats[f"check_subset_size_{len(triple)}"] += 1
        if outcome is False:
            stats["proved_triple"] += 1
            stats[f"proved_subset_size_{len(triple)}"] += 1
        if outcome is None:
            stats["unknown_triple"] += 1
        return outcome is False


def train(rows, args, checker, anchor_dim, tag, architecture, *, variable_size=False,
          imitation_checkpoint=None):
    model = TriplePointer(args.device, anchor_dim, architecture=architecture, variable_size=variable_size)
    label = "subset_witness" if variable_size else "witness"
    rows = [row for row in rows if len(row["domains"]) >= (2 if variable_size else 3)]
    if not rows and args.reward_epochs:
        raise ValueError(f"No training branches eligible for {tag} reward training")
    teacher_rows = [r for r in rows if r[label] is not None]
    if imitation_checkpoint is None and not teacher_rows:
        raise ValueError("No certified training triples; increase train-queries, samples or fragment-budget")
    rng = Random(args.seed)
    history = []
    modes = {}
    if imitation_checkpoint is not None:
        model.load_state_dict(torch.load(imitation_checkpoint, map_location=args.device, weights_only=True))
        print(f"{tag}: starting reward training from {imitation_checkpoint}", flush=True)
    stages = ("imitation", "reward") if args.reward_epochs else ("imitation",)
    for stage in stages:
        opt = torch.optim.AdamW(model.parameters(), lr=.001 if stage == "imitation" else .0002)
        examples = teacher_rows[:] if stage == "imitation" else list(rows)
        # Without a proof only check cost is charged, including on paths ending at a match.
        # With a proof a censored trace supplies a lower bound on avoidable DFS time.
        epochs = args.epochs if stage == "imitation" else args.reward_epochs
        if stage == "imitation" and imitation_checkpoint is not None:
            epochs = 0
        for epoch in range(epochs):
            epoch_start = perf_counter()
            rng.shuffle(examples)
            epoch_rows = (examples[:args.reward_states] if stage == "reward" and args.reward_states
                          else examples)
            total_reward, proofs = 0., 0
            loss_sum = torch.zeros((), device=args.device)
            for offset in range(0, len(epoch_rows), args.batch_size):
                losses = []
                for row in epoch_rows[offset:offset+args.batch_size]:
                    tick = perf_counter()
                    key = (row["space"], row["domains"], row["anchor"])
                    if stage == "imitation":
                        _, lp = model(*key, witness=row[label])
                        losses.append(-lp)
                    else:
                        # Measure deployment-like sampling and verification, independently of autograd.
                        with torch.no_grad():
                            triple, _ = model(*key, sample=True)
                            outcome, = checker(key[0], key[1], [triple])
                        cost = perf_counter()-tick
                        reward = (row["seconds"] if outcome is False else 0.) - cost
                        total_reward += reward
                        proofs += outcome is False
                        _, lp = model(*key, forced=triple)
                        losses.append(-lp * reward * 1000.)
                opt.zero_grad()
                batch_loss = torch.stack(losses).mean()
                batch_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                opt.step()
                loss_sum.add_(batch_loss.detach() * len(losses))
            mean_loss = loss_sum.item() / len(epoch_rows)
            report = dict(model=tag, stage=stage, epoch=epoch+1, examples=len(epoch_rows),
                          loss=mean_loss, epoch_seconds=perf_counter()-epoch_start,
                          proofs=proofs if stage == "reward" else None,
                          reward_seconds=total_reward if stage == "reward" else None)
            history.append(report)
            print(report, flush=True)
            if stage == "imitation" and epoch+1 in args.imitation_milestones:
                name = f"{tag}_imitation_e{epoch+1}"
                modes[name] = deepcopy(model).eval()
                torch.save(model.state_dict(), args.out / f"{name}.pt")
        modes[tag+"_"+stage] = deepcopy(model).eval()
        torch.save(model.state_dict(), args.out/(tag+"_"+stage+".pt"))
    return modes, history


def replay(rows, policies, path):
    with torch.no_grad(), path.open("w") as stream:
        for row in rows:
            record = {k:row[k] for k in ("query","group","depth","seconds","steps","complete")}
            for name, policy in policies.items():
                if len(row["domains"]) < policy.min_size:
                    continue
                stats = Counter()
                proved = policy(row["space"], row["domains"], row["anchor"], stats)
                cost = stats["decision_seconds"]+stats["check_seconds"]
                record[name] = dict(proved=proved, **stats,
                                    gain=(row["seconds"]*proved-cost) if row["complete"] else None)
            print(json.dumps(record), file=stream)
    return replay_summary(path, policies)


def read_records(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def replay_summary(path, policies):
    totals = {}
    for row in read_records(path):
        group = ("censored" if not row["complete"] else
                 "closed_1ms_or_more" if row["seconds"] >= .001 else "closed_under_1ms")
        for name in policies:
            if name not in row:
                continue
            stats = row[name]
            proved = int(stats["proved"])
            bucket = totals.setdefault(name, {}).setdefault(group, Counter())
            bucket.update(states=1, proofs=proved, unknown=stats.get("unknown_triple", 0),
                          policy_seconds=stats["decision_seconds"] + stats["check_seconds"],
                          observed_saved_seconds=row["seconds"]*proved,
                          observed_saved_steps=row["steps"]*proved)
            bucket.update({key: value for key, value in stats.items() if "_subset_size_" in key})
    return totals


def load_structural_ranker(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if tuple(saved["proof_actions"]) != tuple(MODEL_ACTIONS):
        raise ValueError(f"{path}: saved controller actions differ from this version")
    weights = saved["graph"]
    model = JointModel(weights["state.weight"].shape[1], weights["rank.weight"].shape[0],
                       weights["check.weight"].shape[0], width=weights["state.weight"].shape[0])
    model.load_state_dict(weights)
    return Inference.from_model(model)


def write_selector_table(path, records, summary, panels):
    paired = {base: compare_pilot(records, names, base) for base, names in panels.items()}
    fields = ("search", "mode", "queries", "solved_by_repeat", "total_seconds", "median_fms_solved",
              "common_solved", "seconds_on_common", "baseline_seconds_on_common",
              "median_fms_on_common", "baseline_median_fms_on_common", "only_mode", "only_baseline")
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        for base, names in panels.items():
            for name in names:
                totals = summary[name]
                comparison = paired[base].get(name, {})
                writer.writerow(dict(
                    search=base, mode=name, queries=totals["queries"],
                    solved_by_repeat="/".join(map(str, totals["solved_by_repeat"])),
                    total_seconds=totals["seconds"], median_fms_solved=totals["median_fms_solved"],
                    common_solved=comparison.get("common"), seconds_on_common=comparison.get("common_mode_seconds"),
                    baseline_seconds_on_common=comparison.get("common_reference_seconds"),
                    median_fms_on_common=comparison.get("common_mode_fms_median"),
                    baseline_median_fms_on_common=comparison.get("common_reference_fms_median"),
                    only_mode=len(comparison["only_mode"]) if comparison else None,
                    only_baseline=len(comparison["only_reference"]) if comparison else None,
                ))
    return paired


def joint_graph_controls(training, validation, index, teacher, data, args, *, rank_only=False):
    with torch.no_grad():
        rank_rows, check_rows, _ = collect(training, index, data, teacher, args)
    model = train_joint(rank_rows, check_rows, graph=True, epochs=args.joint_epochs,
                        seed=args.seed, device=args.device)
    torch.save(model.state_dict(), args.out/"joint_graph.pt")
    runtime = {"graph_model": Inference.from_model(model)}
    candidates = {"joint_graph_rank": ("joint_graph_rank", {})}
    if rank_only:
        return candidates, runtime
    for margin in (0., .5, 1.):
        candidates[f"joint_graph_{margin:g}"] = "joint_graph", {"margin": margin}
    with torch.no_grad():
        records = benchmark(validation, candidates, index, teacher, data, args, runtime,
                            args.out/"joint_graph_validation.jsonl", 1)
    summary = paired_summary(records, candidates)
    pairs = compare_pilot(records, candidates, "joint_graph_rank")
    best = min((name for name in candidates if name != "joint_graph_rank"),
               key=lambda name: (len(pairs[name]["only_reference"]), summary[name]["seconds"]))
    return {"joint_graph_rank": candidates["joint_graph_rank"], "joint_graph": candidates[best]}, runtime


def resume_nell(args):
    source = args.resume_from
    learned = {}
    for tag in ("pointer", "pointer_subset"):
        for stage in ("imitation", "reward"):
            name = f"{tag}_{stage}"
            path = source / f"{name}.pt"
            model = TriplePointer(args.device, variable_size=tag == "pointer_subset")
            model.load_state_dict(torch.load(path, map_location=args.device, weights_only=True))
            learned[name] = model.eval()
            copy2(path, args.out / path.name)
    path = source / "joint_graph.pt"
    weights = torch.load(path, map_location="cpu", weights_only=True)
    joint = JointModel(weights["state.weight"].shape[1], weights["rank.weight"].shape[0],
                       weights["check.weight"].shape[0], width=weights["state.weight"].shape[0])
    joint.load_state_dict(weights)
    copy2(path, args.out / path.name)
    for name in ("training_traces.jsonl", "validation_branches.jsonl", "test_branches.jsonl"):
        copy2(source / name, args.out / name)
    history = []
    log = source.parent / "run.log"
    saved_history = source / "selector_history.json"
    if saved_history.is_file():
        history = json.loads(saved_history.read_text())
    elif log.is_file():
        for line in log.read_text().splitlines():
            if line.startswith("{'model': 'pointer"):
                history.append(literal_eval(line))
    if not history and (source / "results.json").is_file():
        history = json.loads((source / "results.json").read_text())["history"]
    return learned, {"graph_model": Inference.from_model(joint)}, history


def nell_suite_solver(space, teacher, data, args, mode, *, graph_model, triple_policy=None, count_matches=False):
    from experiments.coverage_portfolio import dynamic_search, solve

    if mode in ("dynamic", "dynamic_arc"):
        return dynamic_search(space, args, mode == "dynamic_arc", count_matches=count_matches)
    if mode == "dynamic_fallback":
        if not count_matches:
            return solve(space, teacher, data, args, mode, graph_model=graph_model,
                         policy=triple_policy, schedule=("dynamic", "graph_triple"), first_share=.2)
        started = perf_counter()
        first = dynamic_search(space, args, False, count_matches=True, first_match_seconds=.2 * args.seconds)
        remaining = args.seconds - (perf_counter() - started)
        if first["solved"] or not first["timed_out"] or remaining <= 0:
            return first
        limits = copy(args)
        limits.seconds = remaining
        second = run(space, teacher, data, limits, "joint_graph_rank", graph_model=graph_model,
                     triple_policy=triple_policy, count_matches=True)
        second["steps"] += first["steps"]
        if second["fms"] is not None:
            second["fms"] += first["steps"]
        if second["first_match_seconds"] is not None:
            second["first_match_seconds"] += args.seconds - remaining
        second["seconds"] = perf_counter() - started
        return second
    return run(space, teacher, data, args, mode, graph_model=graph_model,
               rank_all_depths=not count_matches, triple_policy=triple_policy, count_matches=count_matches)


def throughput_summary(records, modes, seconds, *, include_setup=True):
    result = {}
    for name in modes:
        trials = [trial for row in records for trial in row[name]]
        total = sum(trial["num_matches"] for trial in trials)
        result[name] = dict(
            matches=total, runs=len(trials), found_first=sum(trial["solved"] for trial in trials),
            matches_per_budget_second=total/(seconds*len(trials)),
            matches_per_elapsed_second=total/sum(
                trial["seconds"] - (0. if include_setup else trial["prepare_seconds"]) for trial in trials),
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint","query-dir","out"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--joint-graph", action="store_true", help="Train and benchmark both structural MLP controls.")
    parser.add_argument("--structural-ranker", action="store_true",
                        help="Use joint_graph_rank for proof traces and all triple policies.")
    parser.add_argument("--rank-step-test", action="store_true",
                        help="Also compare the two bare rankers at the same step budget without a deadline.")
    parser.add_argument("--variable-subsets", action="store_true",
                        help="Add a learned STOP selector and use the same bounded CPU verifier for all selectors.")
    parser.add_argument("--selectors", nargs="+", choices=("attention", "anchor", "mlp", "message"),
                        default=("attention", "anchor"))
    parser.add_argument("--graph", choices=("wikics", "hamster", "nell_planetoid"), default="wikics")
    parser.add_argument("--nell-suite", action="store_true",
                        help="Compare three light methods and four variants of the same NeuGN.")
    parser.add_argument("--resume-from", type=Path,
                        help="Reuse NELL models, branch reports and completed benchmark rows from this results directory.")
    parser.add_argument("--imitation-milestones", type=int, nargs="+", default=(),
                        help="Evaluate these intermediate imitation checkpoints in addition to the final one.")
    parser.add_argument("--warm-start-imitation", type=Path,
                        help="Reuse matching *_imitation.pt files from a previous run's results directory.")
    parser.add_argument("--evaluate-pointer-from", type=Path,
                        help="Only benchmark saved fixed-pointer weights from this results directory.")
    parser.add_argument("--evaluate-mlp-from", type=Path,
                        help="Add a separate structural MLP comparison using a saved joint_models.pt.")
    parser.add_argument("--mlp-margin", type=float, default=0.,
                        help="The previously calibrated structural controller margin.")
    parser.add_argument("--reward-states", type=int, default=0,
                        help="Sample at most this many training branches per reward epoch (0 uses all).")
    parser.add_argument("--sizes", nargs="+", type=int, default=[16,24,32])
    for name, value in dict(train_queries=40, validation_queries=8, queries=20, test_offset=90,
                            budget=30000, repeats=3, samples=2, epochs=4, reward_epochs=2,
                            batch_size=16, fragment_budget=4096, seed=19,
                            joint_epochs=6, negatives=4).items():
        parser.add_argument("--"+name.replace("_","-"), type=int, default=value)
    parser.add_argument("--seconds", type=float, default=1.)
    parser.add_argument("--progress", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    if args.resume_from is not None and not args.nell_suite:
        parser.error("--resume-from requires --nell-suite")
    if args.evaluate_mlp_from is not None and args.evaluate_pointer_from is None:
        parser.error("--evaluate-mlp-from requires --evaluate-pointer-from")
    if args.evaluate_pointer_from is not None:
        if any((args.nell_suite, args.joint_graph, args.structural_ranker, args.rank_step_test,
                args.variable_subsets, args.warm_start_imitation, args.imitation_milestones)):
            parser.error("--evaluate-pointer-from benchmarks only the fixed pointer and its NeuGN controls")
        if not (args.evaluate_pointer_from / "pointer_imitation.pt").is_file():
            parser.error("--evaluate-pointer-from requires pointer_imitation.pt")
    if args.nell_suite:
        if args.structural_ranker or args.rank_step_test:
            parser.error("--nell-suite compares selectors on NeuGN traces with the fixed suite")
        if not args.reward_epochs or args.imitation_milestones:
            parser.error("--nell-suite requires reward training and uses a fixed set of selectors")
        args.joint_graph, args.variable_subsets, args.selectors = True, True, ("attention",)
    if args.structural_ranker and (not args.joint_graph or "anchor" in args.selectors):
        parser.error("--structural-ranker requires --joint-graph and selectors without anchor")
    if args.rank_step_test and not args.joint_graph:
        parser.error("--rank-step-test requires --joint-graph")
    if len(set(args.selectors)) != len(args.selectors):
        parser.error("--selectors must be unique")
    args.depth, args.test_query_dir, args.step_value_us = 10, None, 10.
    if args.reward_epochs < 0:
        parser.error("--reward-epochs must be nonnegative")
    if args.reward_states < 0:
        parser.error("--reward-states must be nonnegative")
    if args.warm_start_imitation is not None and (args.resume_from or args.imitation_milestones):
        parser.error("--warm-start-imitation cannot be combined with resume or imitation milestones")
    if any(not 1 <= epoch < args.epochs for epoch in args.imitation_milestones):
        parser.error("--imitation-milestones must precede the final epoch")
    if args.test_offset < args.train_queries+args.validation_queries or min(
        args.seconds,args.repeats,args.samples,args.epochs,args.batch_size,
        args.fragment_budget,args.budget,args.train_queries,args.validation_queries,args.queries,
        args.joint_epochs,args.negatives) <= 0:
        parser.error("use positive budgets and disjoint query splits")
    args.out.mkdir(exist_ok=True, parents=True)
    if any(args.out.iterdir()):
        parser.error("output directory must be empty")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    # Keep additive relational attention biases identical during training and evaluation.
    torch.backends.mha.set_fastpath_enabled(False)
    graph = load(args.graph)
    index, data = NLFIndex(graph), vertex_features(graph)
    teacher = load_model(args.checkpoint,args.device)
    if teacher.cfg.num_g != graph.n or teacher.cfg.num_labels != int(graph.labels.max())+1:
        raise ValueError(f"checkpoint vocabulary differs from {args.graph}")
    if args.variable_subsets or args.evaluate_pointer_from is not None:
        def checker(space, domains, subsets):
            return [check_fragment(space, domains, subset, args.fragment_budget) for subset in subsets]
    else:
        checker = TripleCheck(graph, args.device, args.fragment_budget).many
    training, validation, test = read_queries(args)
    controls, runtime = ({}, {})
    ranker = "joint_graph_rank" if args.structural_ranker else "neugn_forward"
    if args.evaluate_pointer_from is not None:
        rows, history, learned = [], [], {}
        for name in ("pointer_imitation", "pointer_reward"):
            weights = args.evaluate_pointer_from / f"{name}.pt"
            if weights.is_file():
                model = TriplePointer(args.device)
                model.load_state_dict(torch.load(weights, map_location=args.device, weights_only=True))
                learned[name] = model.eval()
                print(f"Loaded {name} from {weights}", flush=True)
        if args.evaluate_mlp_from is not None:
            runtime["graph_model"] = load_structural_ranker(args.evaluate_mlp_from)
    elif args.resume_from is not None:
        learned, runtime, history = resume_nell(args)
        controls = {"joint_graph_rank": ("joint_graph_rank", {})}
        rows = read_records(args.out / "training_traces.jsonl")
    else:
        selectors = [
            ({"attention": "pointer", "anchor": "pointer_anchor"}.get(name, name),
             teacher.cfg.d if name == "anchor" else 0,
             "attention" if name == "anchor" else name, False)
            for name in args.selectors
        ]
        if args.variable_subsets:
            selectors.append(("pointer_subset", 0, "attention", True))
        warm = {}
        if args.warm_start_imitation is not None:
            for tag, *_ in selectors:
                path = args.warm_start_imitation / f"{tag}_imitation.pt"
                if path.is_file():
                    warm[tag] = path
            if not warm:
                parser.error("--warm-start-imitation contains no weights for the requested selectors")
        need_triple_witness = any(not variable and tag not in warm for tag, _, _, variable in selectors)
        need_subset_witness = args.variable_subsets and "pointer_subset" not in warm
        if args.joint_graph:
            controls, runtime = joint_graph_controls(training, validation, index, teacher, data, args,
                                                     rank_only=args.nell_suite)
        rows = traces(training,index,teacher,data,args,ranker,runtime)
        with (args.out/"training_traces.jsonl").open("w") as stream:
            for row in tqdm(rows, desc="Teacher witnesses", disable=not args.progress):
                row["witness"] = (teacher_target(row["space"], row["domains"], checker)
                                  if need_triple_witness and len(row["domains"]) >= 3 else None)
                row["subset_witness"] = (teacher_target(row["space"], row["domains"], checker, variable_size=True)
                                         if need_subset_witness else None)
                print(json.dumps({k:row[k] for k in (
                    "query","depth","complete","steps","seconds","witness","subset_witness")}),file=stream)
        learned, history = {}, []
        for tag, dim, architecture, variable_size in selectors:
            torch.manual_seed(args.seed)
            variants, logs = train(rows,args,checker,dim,tag,architecture,
                                   variable_size=variable_size, imitation_checkpoint=warm.get(tag))
            learned.update(variants)
            history.extend(logs)
    (args.out / "selector_history.json").write_text(json.dumps(history, indent=2)+"\n")
    policies = {"heuristic":Policy(None,checker), **{k:Policy(v,checker) for k,v in learned.items()}}
    validation_path = args.out / "validation_branches.jsonl"
    test_path = args.out / "test_branches.jsonl"
    if args.evaluate_pointer_from is not None:
        val_branches, test_branches = {}, {}
    elif args.resume_from is None:
        val_branches = replay(traces(validation,index,teacher,data,args,ranker,runtime), policies,
                              validation_path)
        test_branches = replay(traces(test,index,teacher,data,args,ranker,runtime), policies, test_path)
    else:
        val_branches = replay_summary(validation_path, policies)
        test_branches = replay_summary(test_path, policies)
    modes = {"forward":("neugn_forward",dict(rank_all_depths=True))}
    modes.update({k:(ranker,dict(rank_all_depths=True,triple_policy=p)) for k,p in policies.items()})
    modes.update(controls)
    panels = {}
    if args.evaluate_pointer_from is not None:
        panels["forward"] = tuple(modes)
        if args.evaluate_mlp_from is not None:
            mlp_modes = {
                "mlp_base": ("joint_graph_rank", {}),
                "mlp_heuristic": ("joint_graph_rank", {"triple_policy": policies["heuristic"]}),
                "mlp_learned": ("joint_graph", {"margin": args.mlp_margin}),
            }
            panels["mlp_base"] = tuple(mlp_modes)
            modes.update(mlp_modes)
    solver = run
    if args.nell_suite:
        modes = {
            "dynamic": ("dynamic", {}),
            "joint_graph_rank": controls["joint_graph_rank"],
            "dynamic_fallback": ("dynamic_fallback", {"triple_policy": policies["heuristic"]}),
            **{name: modes[name] for name in ("forward", "heuristic", "pointer_reward", "pointer_subset_reward")},
        }
        # The suite solver controls NeuGN depth according to the evaluation protocol.
        modes = {name: (mode, {key: value for key, value in options.items() if key != "rank_all_depths"})
                 for name, (mode, options) in modes.items()}
        solver = nell_suite_solver
    previous = read_records(args.resume_from / "test_records.jsonl") if args.resume_from else []
    if args.resume_from:
        print(f"Resuming NELL benchmark with {len(previous)}/{len(test)} completed queries", flush=True)
    with torch.no_grad():
        records = benchmark(test,modes,index,teacher,data,args,runtime,args.out/"test_records.jsonl",
                            args.repeats, solver=solver, previous_records=previous)
    by_group = {f"{size}_{density}": paired_summary(
        [row for row in records if (row["size"], row["density"]) == (size, density)], modes)
        for size in args.sizes for density in ("dense", "sparse")}
    summary = paired_summary(records, modes)
    if panels:
        paired = write_selector_table(args.out/"selector_table.csv", records, summary, panels)
    else:
        paired = {base:compare_pilot(records,modes,base) for base in modes}
    result = dict(params=vars(args), history=history, train_states=len(rows),
                  validation_branches=val_branches, test_branches=test_branches,
                  complete_train_states=sum(r["complete"] for r in rows),
                  teacher_witnesses=sum(r["witness"] is not None for r in rows),
                  subset_teacher_witnesses=sum(r["subset_witness"] is not None for r in rows),
                  summary=summary,
                  by_group=by_group,
                  joint_graph_margin=controls["joint_graph"][1]["margin"] if "joint_graph" in controls else None,
                  paired=paired)
    (args.out/"results.json").write_text(json.dumps(result,default=str,indent=2)+"\n")
    print({k:(v["solved_by_repeat"],round(v["seconds"],3)) for k,v in result["summary"].items()})
    if args.nell_suite and 32 in args.sizes:
        throughput_args = copy(args)
        throughput_args.depth, throughput_args.budget = 16, None
        throughput_modes = {
            name: (mode, {**options, "count_matches": True}) for name, (mode, options) in modes.items()
        }
        with torch.no_grad():
            throughput = benchmark([item for item in test if item[0] == 32], throughput_modes, index,
                                   teacher, data, throughput_args, runtime,
                                   args.out/"throughput_records.jsonl", args.repeats, solver=solver)
        metrics = throughput_summary(throughput, modes, args.seconds)
        (args.out/"throughput_results.json").write_text(json.dumps(metrics, indent=2)+"\n")
    if args.rank_step_test:
        step_args = copy(args)
        step_args.seconds = None
        rank_modes = {name: modes[name] for name in ("forward", "joint_graph_rank")}
        with torch.no_grad():
            step_records = benchmark(test, rank_modes, index, teacher, data, step_args, runtime,
                                     args.out/"rank_step_records.jsonl", 1)
        step_result = dict(budget=args.budget, summary=paired_summary(step_records, rank_modes),
                           paired=compare_pilot(step_records, rank_modes, "forward"))
        (args.out/"rank_step_results.json").write_text(json.dumps(step_result, indent=2)+"\n")


if __name__ == "__main__":
    main()
