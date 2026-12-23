"""Train a graph encoder and benchmark verified completion proposals on labeled graphs."""

import argparse
from collections import defaultdict
import json
from math import isfinite
from pathlib import Path
from random import Random
import sqlite3
from time import perf_counter
from types import SimpleNamespace

import torch

from data import loaders
from data.dblp import load_dblp_proxy15
from experiments.benchmark_check_policy_matrix import banks, graph_digest, write_json
from experiments.benchmark_dblp_night import load_bank
from experiments.check_policy_report import paired_report
from experiments.run_dblp_followup import checksum
from models.completion import CompletionModel, QueryGraph, TargetGraph
from search.completion import propose, verify_completion
from search.dynamic_dfs import dynamic_search, ordered_candidates
from search.enumerate import SearchSpace
from search.nlf_index import NLFIndex
from search.order import gql_order
from search.pruning import ResidualPruner
from search.selector_checks import CPUChecks
from search.selector_dfs import search


SIZES = {'dblp_proxy15': (48, 64), 'wikics': (16, 24)}


def make_space(index, query):
    candidates = index.filter(query)
    return SearchSpace(query, index.graph, candidates, gql_order(query, candidates))


def probe_options(args):
    return dict(seconds=args.seconds, step_limit=args.steps, delay=0, depths=(min(args.depths), max(args.depths)),
                probe_at=frozenset(args.depths), max_probes=args.attempts)


def snapshots(space, args):
    """Record the first few opportunities the deployed proposal would encounter."""
    rows = []

    def collect(probe):
        rows.append(probe)
        return False

    search(space, **probe_options(args), policy=collect)
    return rows


def teach(space, probe, args):
    solutions = []

    def collect(embedding):
        if not verify_completion(space, probe.mapping, probe.domains, embedding):
            raise AssertionError('teacher returned an invalid embedding')
        solutions.append(embedding)
        return len(solutions) >= args.teacher_solutions

    limits = SimpleNamespace(seconds=args.teacher_seconds, budget=args.steps)
    teacher = dynamic_search(space, limits, False, count_matches=True, initial_domains=probe.domains,
                             prefix=probe.mapping, on_embedding=collect)
    pruner = ResidualPruner(space, 'forward')
    decisions = []
    first_coverage = False
    covered_witnesses = 0

    def visit(domains, witnesses, parent=-1, previous=-1):
        nonlocal first_coverage, covered_witnesses
        if parent < 0:
            root = probe.continuation[0]
            vertex, candidates = root.vertex, root.candidates[:args.shortlist]
        else:
            vertex, candidates = ordered_candidates(space, domains, limit=args.shortlist)
        positions = {v: i for i, v in enumerate(candidates)}
        by_image = defaultdict(list)
        for witness in witnesses:
            if witness[vertex] in positions:
                by_image[witness[vertex]].append(witness)
        if parent < 0:
            first_coverage = bool(by_image)
        if not by_image:
            return
        node = len(decisions)
        decisions.append((parent, previous, vertex, len(domains[vertex]), candidates,
                          [positions[v] for v in by_image]))
        if len(domains) > 1:
            for image, compatible in by_image.items():
                child = pruner.extend_domains(domains, vertex, image)
                visit(child, compatible, node, image)
        else:
            covered_witnesses += sum(map(len, by_image.values()))

    if solutions:
        visit(probe.domains, solutions)
    stats = dict(teacher_outcome=teacher['outcome'], witnesses=len(solutions),
                 first_coverage=first_coverage, covered_witnesses=covered_witnesses,
                 decisions=len(decisions), depth=probe.depth,
                 max_domain=max(map(len, probe.domains.values())),
                 min_domain=min(map(len, probe.domains.values())))
    trace = (probe.mapping, {u: len(row) for u, row in probe.domains.items()}, decisions)
    return trace, stats


def trace_loss(model, target, query, trace, *, image_embeddings=None):
    mapping, widths, decisions = trace
    ids = sorted({v for v in mapping if v >= 0} | {v for row in decisions for v in row[4]})
    index = {v: i for i, v in enumerate(ids)}
    if image_embeddings is None:
        images = model.encode_images(target, torch.tensor(ids, device=query.labels.device))
    else:
        images = image_embeddings[ids]
    nodes, initial = model.encode_query(query, mapping, widths, images[[index[v] for v in mapping if v >= 0]])
    states, losses = [], []
    for parent, previous, vertex, width, candidates, positives in decisions:
        if parent < 0:
            state = initial
        else:
            state = model.advance(nodes[decisions[parent][2]], images[index[previous]], states[parent])
        states.append(state)
        if len(positives) == len(candidates):
            continue
        logits = model.logits(nodes[vertex], state, width, images[[index[v] for v in candidates]])
        losses.append(logits.logsumexp(dim=0) - logits[positives].logsumexp(dim=0))
    return torch.stack(losses).mean()


def teacher_traces(index, args, split):
    path = args.out / ('teacher.pt' if split == 'train' else 'validation-teacher.pt')
    if path.exists():
        payload = torch.load(path, weights_only=True)
    else:
        cases, _ = load_bank(args.out / f'{split}.json')
        traces, rows = [], []
        for i, case in enumerate(cases, 1):
            space = make_space(index, case.query)
            for probe in snapshots(space, args):
                trace, stats = teach(space, probe, args)
                rows.append(dict(query=case.key, **stats))
                if any(len(row[4]) > len(row[5]) for row in trace[2]):
                    traces.append((case.key, trace))
            if i % 10 == 0 or i == len(cases):
                print(f'Teacher {split} {i}/{len(cases)} queries, {len(traces)} informative traces', flush=True)
        payload = dict(traces=traces, rows=rows)
        torch.save(payload, path.with_suffix('.tmp'))
        path.with_suffix('.tmp').replace(path)
    if split == 'train':
        traces, rows = payload['traces'], payload['rows']
        write_json(args.out / 'teacher-summary.json', dict(
            states=len(rows), with_witness=sum(bool(row['witnesses']) for row in rows),
            first_step_covered=sum(row['first_coverage'] for row in rows),
            full_path_covered=sum(bool(row['covered_witnesses']) for row in rows), informative_traces=len(traces)))
    return payload


@torch.inference_mode()
def image_cache(model, target):
    device = target.labels.device
    return torch.cat([model.encode_images(target, torch.arange(lo, min(lo + 2048, len(target.labels) - 1), device=device))
                      for lo in range(0, len(target.labels) - 1, 2048)])


def run_case(space, mode, args, model, images, *, width=4):
    totals = dict(proposals=0, hits=0, proposal_seconds=0., full_calls=0, full_cuts=0, check_seconds=0.)
    events = []
    common = probe_options(args)
    if mode == 'dfs':
        result = search(space, **common)
    elif mode == 'full':
        checker = CPUChecks(space, fragment_budget=1)

        def check(probe):
            tick = perf_counter()
            outcome, _ = checker(probe, 'FULL')
            totals['full_calls'] += 1
            totals['full_cuts'] += outcome == 'unsat'
            totals['check_seconds'] += perf_counter() - tick
            return outcome == 'unsat'

        result = search(space, **common, policy=check, keep_continuations=False)
    else:
        def completion(probe, deadline):
            tick = perf_counter()
            witness = propose(space, probe.mapping, probe.domains, min(deadline, tick + args.proposal_seconds),
                              width, args.shortlist, model if mode == 'learned' else None, images,
                              root=probe.continuation[0])
            totals['proposals'] += 1
            totals['hits'] += witness is not None
            totals['proposal_seconds'] += perf_counter() - tick
            widths = [len(domain) for domain in probe.domains.values()]
            events.append(dict(depth=probe.depth, min_domain=min(widths), max_domain=max(widths),
                               domain_entries=sum(widths), hit=witness is not None))
            return witness

        result = search(space, **common, completion=completion)
    embedding = result.pop('embedding')
    result.pop('fms')  # DFS assignments alone omit the work done by the beam.
    if result['outcome'] == 'sat' and not verify_completion(space, (-1,) * space.q.n,
                                                           dict(enumerate(space.cand_set)), embedding):
        raise AssertionError('search returned an invalid embedding')
    if result['seconds'] > args.seconds:
        result['outcome'] = 'timeout'
    return dict(**result, **totals, deadline=args.seconds, probes=result['trigger_calls'], proposal_events=events)


def fit(index, target, model, args):
    checkpoint = args.out / 'model.pt'
    report = args.out / 'training.json'
    if checkpoint.exists() and report.exists():
        model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location=args.device))
        return
    traces = teacher_traces(index, args, 'train')['traces']
    if not traces:
        raise ValueError('No informative training traces. Increase teacher budget or shortlist size.')
    cases, _ = load_bank(args.out / 'train.json')
    queries = {c.key: QueryGraph(make_space(index, c.query), args.device) for c in cases}
    cases, _ = load_bank(args.out / 'validation.json')
    validation = [(case.key, make_space(index, case.query)) for case in cases]
    validation_traces, validation_queries = [], {}
    if args.loss_patience:
        validation_traces = teacher_traces(index, args, 'validation')['traces']
        if not validation_traces:
            raise ValueError('No informative validation traces for early stopping. Increase --teacher-seconds.')
        validation_queries = {key: QueryGraph(space, args.device) for key, space in validation}
        print(f'Watching validation loss on {len(validation_traces)} fixed traces', flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    rng = Random(args.seed)
    history = []
    best = None
    loss_reference = float('inf')
    stale_epochs = 0
    stop_reason = 'epoch_limit'
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        rng.shuffle(traces)
        for key, trace in traces:
            optimizer.zero_grad(set_to_none=True)
            loss = trace_loss(model, target, queries[key], trace)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            losses.append(loss.item())
        model.eval()
        images = image_cache(model, target)
        validation_loss = None
        if validation_traces:
            with torch.inference_mode():
                validation_loss = torch.stack([
                    trace_loss(model, target, validation_queries[key], trace, image_embeddings=images)
                    for key, trace in validation_traces
                ]).mean().item()
            if not isfinite(validation_loss):
                raise ValueError(f'Non-finite validation loss at epoch {epoch}')
            if loss_reference - validation_loss > args.loss_min_delta:
                loss_reference = validation_loss
                stale_epochs = 0
            else:
                stale_epochs += 1
        runs = [run_case(space, 'learned', args, model, images, width=args.validation_width)
                for _, space in validation]
        solved = sum(row['outcome'] == 'sat' for row in runs)
        hits = sum(row['hits'] for row in runs)
        charged = sum(row['seconds'] if row['outcome'] == 'sat' else args.seconds for row in runs)
        score = (-hits, -solved, charged)
        entry = dict(epoch=epoch, loss=sum(losses) / len(losses), validation_loss=validation_loss, queries=len(runs),
                     solved=solved, hits=hits, mean_capped_ms=1000 * charged / len(runs))
        history.append(entry)
        print(json.dumps(entry), flush=True)
        if best is None or score < best[0]:
            best = score, epoch
            torch.save(model.state_dict(), checkpoint.with_suffix('.tmp'))
            checkpoint.with_suffix('.tmp').replace(checkpoint)
        if args.loss_patience and stale_epochs >= args.loss_patience:
            stop_reason = 'validation_loss_plateau'
            print(f'Stopped at epoch {epoch}: validation loss plateau', flush=True)
            break
    write_json(report, dict(best_epoch=best[1], epochs=history, stop_reason=stop_reason,
                            validation_traces=len(validation_traces)))
    model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location=args.device))


def test(index, model, images, args):
    cases, entries = load_bank(args.out / 'test.json')
    modes = [('dfs', 'dfs', 0), ('full', 'full', 0)]
    modes += [(f'{name}_{k}', name, k) for k in args.beams for name in ('heuristic', 'learned')]
    rows = []
    with sqlite3.connect(args.out / 'trials.sqlite') as db:
        db.execute('CREATE TABLE IF NOT EXISTS trials (query TEXT, repeat INTEGER, mode TEXT, row TEXT, '
                   'PRIMARY KEY (query, repeat, mode))')
        for i, (case, entry) in enumerate(zip(cases, entries, strict=True), 1):
            space = make_space(index, case.query)
            for repeat in range(args.repeats):
                order = Random(f'{args.seed}/{case.key}/{repeat}').sample(modes, len(modes))
                for label, mode, width in order:
                    key = (case.key, repeat, label)
                    cached = db.execute('SELECT row FROM trials WHERE query=? AND repeat=? AND mode=?', key).fetchone()
                    if cached:
                        rows.append(json.loads(cached[0]))
                        continue
                    row = run_case(space, mode, args, model, images, width=width)
                    row.update(query=case.key, size=case.query.n, density=entry.density, repeat=repeat, mode=label)
                    db.execute('INSERT INTO trials VALUES (?, ?, ?, ?)', (*key, json.dumps(row)))
                    db.commit()
                    rows.append(row)
            if i % 10 == 0 or i == len(cases):
                print(f'Test {i}/{len(cases)} queries, {len(rows)} trials', flush=True)
    contrasts = [(label, 'dfs') for label, _, _ in modes if label != 'dfs']
    contrasts += [(f'learned_{k}', other) for k in args.beams for other in (f'heuristic_{k}', 'full')]

    def summarize(group):
        report = paired_report(group, contrasts)
        for name, bucket in report['modes'].items():
            selected = [r for r in group if r['mode'] == name]
            bucket.update({metric: sum(row[metric] for row in selected)
                           for metric in ('proposals', 'hits', 'proposal_seconds')})
        return report

    summary = dict(all=summarize(rows), by_size={n: summarize([r for r in rows if r['size'] == n])
                                                  for n in args.sizes})
    write_json(args.out / 'summary.json', summary)
    with (args.out / 'records.jsonl').open('w') as stream:
        for row in rows:
            stream.write(json.dumps(row) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--graph', choices=SIZES, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--raw-dir', type=Path)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--sizes', type=int, nargs='+')
    parser.add_argument('--beams', type=int, nargs='+', default=[1, 4, 8])
    parser.add_argument('--depths', type=int, nargs='+', default=[4, 8, 12])
    parser.add_argument('--exclude-bank', type=Path, action='append', default=[])
    parser.add_argument('--loss-patience', type=int, default=0,
                        help='Stop after this many epochs without sufficient validation loss improvement (0 disables)')
    parser.add_argument('--loss-min-delta', type=float, default=.001,
                        help='Required absolute improvement in validation loss')
    defaults = dict(seed=27423, train_queries=32, validation_queries=8, test_queries=24, repeats=2,
                    epochs=8, shortlist=128, attempts=3, validation_width=4,
                    steps=100000, teacher_solutions=4, width=128, fanout=12, seconds=2.,
                    proposal_seconds=.08, teacher_seconds=.50, lr=.001)
    for name, value in defaults.items():
        parser.add_argument('--' + name.replace('_', '-'), type=type(value), default=value)
    args = parser.parse_args()
    args.sizes = args.sizes or list(SIZES[args.graph])
    if (not 0 <= min(args.depths) <= max(args.depths) < min(args.sizes) - 1
            or any(not isfinite(v) or v <= 0 for k, v in vars(args).items() if isinstance(v, (int, float))
                   and k not in ('seed', 'loss_patience', 'loss_min_delta'))
            or args.loss_patience < 0 or not isfinite(args.loss_min_delta) or args.loss_min_delta < 0
            or min(args.beams) <= 0 or len(set(args.beams)) != len(args.beams)
            or min(args.sizes) < 3 or len(set(args.sizes)) != len(args.sizes) or args.seed < 0):
        parser.error('Invalid sizes, beam widths, depths, counts or limits')
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    if args.raw_dir:
        loaders.RAW_DIR = args.raw_dir
    graph = loaders.load_wikics() if args.graph == 'wikics' else load_dblp_proxy15()
    args.out.mkdir(parents=True, exist_ok=True)
    settings = args.out / 'settings.json'
    request = json.loads(json.dumps(dict(config=vars(args), graph_sha256=graph_digest(graph),
                                         vertices=graph.n, edges=graph.m, torch=torch.__version__,
                                         excluded_banks={str(path): checksum(path) for path in args.exclude_bank},
                                         gpu=torch.cuda.get_device_name(args.device) if args.device != 'cpu' else None),
                                    default=str))
    if settings.exists() and json.loads(settings.read_text()) != request:
        raise ValueError('Resume requires the same graph and settings')
    write_json(settings, request)
    digests = banks(graph, args, max_len=max(args.sizes) ** 2)
    manifest = args.out / 'manifest.json'
    if manifest.exists() and json.loads(manifest.read_text()) != digests:
        raise ValueError('A query bank changed since the run started')
    write_json(manifest, digests)
    index = NLFIndex(graph)
    target = TargetGraph(graph, args.device, fanout=args.fanout, seed=args.seed)
    model = CompletionModel(int(graph.labels.max()) + 1, args.width).to(args.device)
    fit(index, target, model, args)
    started = perf_counter()
    images = image_cache(model.eval(), target)
    if images.is_cuda:
        torch.cuda.synchronize(images.device)
    write_json(args.out / 'image-cache.json', dict(seconds=perf_counter() - started, bytes=images.nbytes))
    test(index, model, images, args)


if __name__ == '__main__':
    main()
