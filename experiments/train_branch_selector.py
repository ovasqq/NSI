"""Train and evaluate an independent Transformer on one fixed DBLP graph."""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import file_digest, sha256
import json
from math import inf, isfinite
from pathlib import Path
from random import Random
from statistics import median
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from data.dblp import DIGEST, load_dblp_proxy15
from models.branch_selector import BranchSelector, candidate_indices, prepare_query
from queries.random_walk import sample_query
from queries.storage import load_query_set, save_query_set
from search.enumerate import SearchSpace
from search.graph import Graph
from search.nlf_index import NLFIndex
from search.order import gql_order
from search.selector_checks import CPUChecks, DeviceChecks, DeviceGraph, check_local_arcs
from search.selector_dfs import search


BUCKETS = (16, 64, 256, 1024)
GAIN_UNIT_SECONDS = .01
GAIN_STEP_EDGES = (128, 512, 2048)
MODES = ('dfs', 'arc_rule', 'always_full', 'transformer')


@dataclass
class Case:
    key: str
    split: str
    query: Graph


def json_line(stream, record):
    stream.write(json.dumps(record, allow_nan=False) + '\n')


def query_keys(entry):
    pattern = (tuple(entry.graph.labels.tolist()), tuple(entry.graph.edges()))
    origin = tuple(sorted(entry.origin))
    return tuple(sha256(repr(key).encode()).digest() for key in (pattern, origin) if key)


def read_cases(args, *, include_train=True, seen=None):
    if seen is None:
        seen = set()
    groups = defaultdict(list)
    digests = {}
    files = {}
    # Reserve the test first, so changing training sizes or duplicates cannot change its membership.
    splits = [('test', args.test_sizes, args.test_queries, args.test_offset),
              ('validation', args.validation_sizes, args.validation_queries, args.validation_offset)]
    if include_train:
        splits.append(('train', args.train_sizes, args.train_queries, args.offset))
    for split, sizes, count, offset in splits:
        for size in sizes:
            for density in ('dense', 'sparse'):
                path = args.query_dir / f'size{size}_{density}.json'
                if path not in files:
                    queries, meta = load_query_set(path)
                    if meta.get('graph') != 'dblp_proxy15':
                        raise ValueError(f'{path} is not for dblp_proxy15')
                    files[path] = queries
                    digests[path.name] = sha256(path.read_bytes()).hexdigest()
                queries = files[path]
                cursor = offset
                added = 0
                while added < count and cursor < len(queries):
                    entry = queries[cursor]
                    key = f'{size}_{density}_{cursor}'
                    cursor += 1
                    query = entry.graph
                    # Exclude repeated underlying vertex sets and identical ordered patterns.
                    keys = query_keys(entry)
                    if any(k in seen for k in keys):
                        continue
                    seen.update(keys)
                    groups[split].append(Case(key, split, query))
                    added += 1
                if added != count:
                    raise ValueError(f'{path}: only {added}/{count} distinct {split} queries')
    return groups, digests


def fresh_cases(graph, args, epoch, seen, path):
    cases, entries = [], []
    for size in args.train_sizes:
        for kind, density in enumerate(('dense', 'sparse')):
            rng = np.random.default_rng([args.seed, epoch, size, kind])
            added = 0
            for _ in range(200_000):
                entry = sample_query(graph, size, rng)
                if entry is None or entry.density != density:
                    continue
                keys = query_keys(entry)
                if any(key in seen for key in keys):
                    continue
                seen.update(keys)
                key = f'epoch{epoch:04d}_{size}_{density}_{added}'
                cases.append(Case(key, 'train', entry.graph))
                entries.append(entry)
                added += 1
                if added == args.train_queries:
                    break
            if added != args.train_queries:
                raise ValueError(f'Epoch {epoch}: sampled only {added}/{args.train_queries} fresh {size} {density} queries')
    save_query_set(path, entries, dict(graph='dblp_proxy15', seed=args.seed, epoch=epoch,
                                      keys=[case.key for case in cases]))
    return cases


def prepare(case, index, args, model_device, device_graph, label_count):
    tick = perf_counter()
    cand = index.filter(case.query)
    space = SearchSpace(case.query, index.graph, cand, gql_order(case.query, cand))
    setup = perf_counter() - tick
    tick = perf_counter()
    query = prepare_query(case.query, model_device, label_count)
    fragment_check = getattr(args, 'fragment_check', 'enumerate')
    if device_graph is None:
        checker = CPUChecks(space, args.fragment_budget, fragment_check)
    else:
        checker = DeviceChecks(space, device_graph, query, args.fragment_budget, args.arc_rounds, fragment_check)
    if model_device.type == 'cuda':
        torch.cuda.synchronize(model_device)
    return space, query, checker, setup, perf_counter() - tick


def pack(probe):
    return [*(u+1 for u in probe.mapping), probe.branch_steps, probe.branch_returns]


def replay(space, probe, args):
    return search(space, seconds=inf if args.objective == 'steps' else args.replay_seconds, step_limit=args.replay_steps,
                  continuation=probe.continuation)


def measure_check(checker, probe, action):
    tick = perf_counter()
    outcome, reason = checker(probe, action)
    return outcome, reason, perf_counter() - tick


def describe_replay(reference, proof, overhead):
    complete = reference['outcome'] in ('sat', 'unsat')
    if proof and reference['outcome'] == 'sat':
        raise AssertionError('Exact check rejected a branch with an embedding')
    return dict(baseline_outcome=reference['outcome'], baseline_steps=reference['steps'],
                baseline_seconds=reference['seconds'], baseline_complete=complete,
                saved_steps=reference['steps'] if proof else 0,
                saved_seconds=reference['seconds'] - overhead if proof else -overhead,
                savings_lower_bound=proof and not complete)


def solve(space, args, delay, policy=None, *, overhead=0., audit=False, steps_only=False,
          probe_delays=None, depths=None):
    return search(space, seconds=inf if steps_only else max(0., args.seconds-overhead), step_limit=args.steps,
                  delay=delay, depths=tuple(depths or args.depths), policy=policy, max_probes=args.max_calls,
                  keep_continuations=audit, probe_delays=probe_delays)


def balanced_replays(space, probes, args, rng):
    groups = defaultdict(list)
    for probe in probes:
        reference = replay(space, probe, args)
        bucket = bisect_right(BUCKETS, reference['steps'])
        groups[probe.probe_delay, bucket].append((probe, reference))
    pools = list(groups.values())
    for pool in pools:
        rng.shuffle(pool)
    rng.shuffle(pools)
    selected = []
    while pools and len(selected) < args.train_states:
        for pool in pools:
            selected.append(pool.pop())
            if len(selected) == args.train_states:
                break
        pools = [pool for pool in pools if pool]
    return selected


def collect(case, space, query, checker, args, stream, rng, *, training=False):
    probes = []
    delays = args.train_delays if training else None
    solve(space, args, args.delay, probes.append, audit=True, steps_only=args.objective == 'steps',
          probe_delays=delays, depths=args.train_depths if training else None)
    if delays:
        selected = balanced_replays(space, probes, args, rng)
    else:
        selected = [(probe, replay(space, probe, args))
                    for probe in rng.sample(probes, min(len(probes), args.train_states))]
    samples = []
    for probe, reference in selected:
        inputs = pack(probe)
        assigned = torch.as_tensor([u >= 0 for u in probe.mapping], device=query.bank.device).float()
        indices = candidate_indices(query, assigned).tolist()
        actions = ['FULL', *(query.fragments[i] for i in indices)]
        outcomes = []
        for action in actions:
            if action != 'FULL' and (not action or any(probe.mapping[u] >= 0 for u in action)):
                outcomes.append(None)
                continue
            verdict, reason, cost = measure_check(checker, probe, action)
            outcomes.append(dict(action=action, outcome=verdict, proof=reason, check_seconds=cost,
                                 **describe_replay(reference, verdict == 'unsat', cost)))
        row = dict(query=case.key, depth=probe.depth, step=probe.step, inputs=inputs,
                   probe_delay=probe.probe_delay, branch_steps=probe.branch_steps,
                   baseline_steps=reference['steps'], baseline_outcome=reference['outcome'], actions=outcomes)
        json_line(stream, row)
        samples.append(row)
    return samples


def step_gain_loss(scores, steps, bounds, mask, levels):
    positive = steps[..., None] >= levels
    known = mask[..., None] & (~bounds[..., None] | positive)
    loss = F.binary_cross_entropy_with_logits(scores, positive.to(scores.dtype), reduction='none')
    return (loss * known).sum() / known.sum().clamp_min(1)


def label_tensors(rows, objective, device):
    gain_field = 'saved_steps' if objective == 'steps' else 'saved_seconds'
    actions = [r['actions'] for r in rows]
    return (torch.as_tensor([r['inputs'] for r in rows], device=device),
            torch.tensor([[a is not None for a in row] for row in actions], device=device),
            torch.tensor([[a[gain_field] if a else 0 for a in row] for row in actions], device=device),
            torch.tensor([[a is not None and a['savings_lower_bound'] for a in row] for row in actions], device=device),
            torch.tensor([r['baseline_steps'] for r in rows], device=device),
            torch.tensor([r['baseline_outcome'] in ('sat', 'unsat') for r in rows], device=device))


def selector_losses(model, query, batch, objective, bucket_edges, step_levels):
    inputs, mask, target, bounds, actual, finished = batch
    scores, buckets, _, _ = model(query, inputs)
    if objective == 'steps':
        gain_loss = step_gain_loss(scores, target, bounds, mask, step_levels)
    else:
        residual = target / GAIN_UNIT_SECONDS - scores
        residual = torch.where(bounds, residual.clamp_min(0), residual)
        gain_loss = F.smooth_l1_loss(residual[mask], torch.zeros_like(residual[mask]))
    target_bucket = torch.bucketize(actual, bucket_edges, right=True)
    all_buckets = torch.arange(buckets.size(-1), device=buckets.device)
    allowed = torch.where(finished[:, None], all_buckets == target_bucket[:, None],
                          all_buckets >= target_bucket[:, None])
    bucket_loss = -buckets.log_softmax(-1).masked_fill(~allowed, -torch.inf).logsumexp(-1).mean()
    return gain_loss, bucket_loss


def train(model, epochs, args, out):
    embedding = model.image.weight if model.image is not None else None
    dense = torch.optim.AdamW([p for p in model.parameters() if p is not embedding], lr=args.lr)
    sparse = torch.optim.SparseAdam([embedding], lr=args.lr) if embedding is not None else None
    device = next(model.parameters()).device
    rng = Random(args.seed)
    bucket_edges = torch.tensor(BUCKETS, device=device)
    step_levels = torch.tensor(GAIN_STEP_EDGES, device=device)
    step_objective = args.objective == 'steps'
    model.train()
    updates = 0
    for epoch, examples in enumerate(epochs, 1):
        losses = []
        for query, rows in rng.sample(examples, len(examples)):
            for start in range(0, len(rows), args.batch):
                batch = rows[start:start+args.batch]
                dense.zero_grad(set_to_none=True)
                if sparse is not None:
                    sparse.zero_grad(set_to_none=True)
                gain_loss, bucket_loss = selector_losses(model, query, label_tensors(batch, args.objective, device),
                                                         args.objective, bucket_edges, step_levels)
                loss = gain_loss + .15 * bucket_loss
                loss.backward()
                dense.step()
                if sparse is not None:
                    sparse.step()
                losses.append(float(loss.detach()))
        if not losses:
            print(f'epoch {epoch}: no states reached the trigger', flush=True)
            continue
        updates += len(losses)
        print(f'epoch {epoch}: loss={sum(losses)/len(losses):.5f} batches={len(losses)} updates={updates}', flush=True)
        state = dict(model=model.state_dict(), epoch=epoch, graph='dblp_proxy15', graph_sha256=DIGEST,
                     objective=args.objective, gain_step_edges=GAIN_STEP_EDGES if step_objective else None,
                     image_embeddings=model.image is not None, fragment_check=args.fragment_check)
        temporary = out/'selector.pt.tmp'
        torch.save(state, temporary)
        temporary.replace(out/'selector.pt')
    if not updates:
        raise ValueError('No training states reached the trigger. Try smaller --delay or shallower --depths.')


def decide(model, query, probe, threshold, objective):
    tick = perf_counter()
    inputs = torch.tensor([pack(probe)], device=query.bank.device)
    packed_seconds = perf_counter() - tick
    tick = perf_counter()
    scores, bucket, indices, valid = model(query, inputs)
    if objective == 'steps':
        probabilities = scores[0].sigmoid().cummin(-1).values
        levels = scores.new_tensor((0, *GAIN_STEP_EDGES))
        scores = probabilities @ levels.diff()
    else:
        scores = scores[0] * GAIN_UNIT_SECONDS
    available = F.pad(valid[0], (1, 0), value=True)
    scores = scores.masked_fill(~available, -torch.inf)
    value, action = scores.max(0)
    choice = torch.where(value > threshold, action, -1)
    # One synchronization for the selected action and the small diagnostic payload.
    payload = torch.cat((choice.reshape(1).float(), bucket.argmax(-1).float(),
                         scores, indices[0].float())).tolist()
    selected, best_bucket = map(int, payload[:2])
    values = payload[2:2+len(scores)]
    proposals = [query.fragments[int(i)] for i in payload[2+len(scores):]]
    picked = 'SKIP' if selected == -1 else 'FULL' if selected == 0 else proposals[selected-1]
    return picked, dict(input_seconds=packed_seconds, forward_and_read_seconds=perf_counter()-tick,
                        predicted_steps_bucket=best_bucket, fragment_options=proposals,
                        **{f'predicted_{objective}': [x if isfinite(x) else None for x in values]})


@torch.inference_mode()
def evaluate(case, space, query, checker, model, args, mode, threshold, setup, model_setup, calls_out,
             *, alternatives=False):
    events = []
    totals = Counter()
    audit = calls_out is not None
    steps_only = audit and args.objective == 'steps'
    threshold_info = {f'threshold_{args.objective}': threshold}

    def policy(probe):
        tick = perf_counter()
        if mode == 'transformer':
            action, diagnostics = decide(model, query, probe, threshold, args.objective)
            selector_seconds = perf_counter() - tick
            verdict, reason, cost = ('skip', None, 0.) if action == 'SKIP' else measure_check(checker, probe, action)
        elif mode == 'arc_rule':
            verdict, reason = check_local_arcs(space, probe)
            cost = perf_counter() - tick
            action = 'SKIP' if verdict == 'skip' else 'ARC_RULE'
            selector_seconds, diagnostics = 0., {}
        else:
            action, diagnostics = 'FULL', {}
            selector_seconds = 0.
            verdict, reason, cost = measure_check(checker, probe, action)
        totals.update({'selector_seconds': selector_seconds, 'check_seconds': cost,
                       'checks': action != 'SKIP', 'cuts': verdict == 'unsat', 'skips': action == 'SKIP'})
        if audit:
            events.append((probe, dict(action=action, outcome=verdict, proof=reason,
                                      selector_seconds=selector_seconds, check_seconds=cost, **diagnostics)))
        return verdict == 'unsat'

    overhead = setup + (model_setup if mode in ('always_full', 'transformer') else 0.)
    result = solve(space, args, args.delay, None if mode == 'dfs' else policy, overhead=overhead,
                   audit=audit, steps_only=steps_only)
    result['search_seconds'] = result['seconds']
    result['seconds'] += overhead
    result['in_budget'] = result['steps'] <= args.steps if steps_only else result['seconds'] <= args.seconds
    if result['embedding'] is not None:
        verify_embedding(space, result['embedding'])
    for number, (probe, event) in enumerate(events, 1):
        reference = replay(space, probe, args)
        overhead = event['selector_seconds'] + event['check_seconds']
        counterfactual = describe_replay(reference, event['outcome'] == 'unsat', overhead)
        widths = [len(d) for d in probe.domains.values()]
        diagnostics = {}
        if alternatives and mode == 'transformer':
            actions = ['FULL', *(fragment for fragment in event['fragment_options']
                                 if fragment and all(probe.mapping[u] < 0 for u in fragment))]
            measured = []
            for action in actions:
                if action == event['action']:
                    verdict, reason, cost = event['outcome'], event['proof'], event['check_seconds']
                else:
                    verdict, reason, cost = measure_check(checker, probe, action)
                measured.append(dict(action=action, outcome=verdict, proof=reason, check_seconds=cost,
                                     **describe_replay(reference, verdict == 'unsat', event['selector_seconds']+cost)))
            diagnostics['alternatives'] = measured
        json_line(calls_out, dict(query=case.key, mode=mode, call=number,
                                  depth=probe.depth, live_depth=probe.depth+len(probe.continuation)-1,
                                  dfs_step=probe.step, branch_steps=probe.branch_steps,
                                  branch_returns=probe.branch_returns, prefix=probe.mapping,
                                  residual_vertices=len(widths), domain_min=min(widths), domain_max=max(widths),
                                  domain_median=median(widths), domain_sum=sum(widths),
                                  **threshold_info, **event, **counterfactual, **diagnostics))
    return dict(query=case.key, mode=mode, **threshold_info, **result, **totals)


def verify_embedding(space, embedding):
    if (len(set(embedding)) != space.q.n or any(v not in space.cand_set[u] for u, v in enumerate(embedding))
            or any(embedding[v] not in space.g.adj_set[embedding[u]] for u, v in space.q.edges())):
        raise AssertionError('DFS returned an invalid embedding')


def summarize(rows):
    return dict(queries=len({r['query'] for r in rows}), trials=len(rows), sat=sum(r['outcome'] == 'sat' for r in rows),
                sat_in_budget=sum(r['outcome'] == 'sat' and r['in_budget'] for r in rows),
                unsat=sum(r['outcome'] == 'unsat' for r in rows),
                unsat_in_budget=sum(r['outcome'] == 'unsat' and r['in_budget'] for r in rows),
                seconds=sum(r['seconds'] for r in rows), steps=sum(r['steps'] for r in rows),
                calls=sum(r['trigger_calls'] for r in rows),
                checks=sum(r.get('checks', 0) for r in rows), cuts=sum(r.get('cuts', 0) for r in rows),
                selector_seconds=sum(r.get('selector_seconds', 0.) for r in rows),
                check_seconds=sum(r.get('check_seconds', 0.) for r in rows))


def compare(rows):
    def key(r):
        return r['query'], r.get('repeat', 0)

    def solved(r):
        return r['in_budget'] and r['outcome'] in ('sat', 'unsat')

    base = {key(r): r for r in rows if r['mode'] == 'dfs'}
    report = {}
    for mode in MODES:
        selected = [r for r in rows if r['mode'] == mode]
        paired = [(r, base[key(r)]) for r in selected]
        if any(solved(r) and solved(b) and r['outcome'] != b['outcome'] for r, b in paired):
            raise AssertionError('Exact modes disagreed on a completed query')
        common = [(r, b) for r, b in paired if solved(r) and solved(b)]
        report[mode] = dict(**summarize(selected), time_saved_vs_dfs=sum(b['seconds']-r['seconds'] for r, b in paired),
                            common_resolved=len(common), common_time_saved=sum(b['seconds']-r['seconds'] for r, b in common),
                            median_time_saved_common=median(b['seconds']-r['seconds'] for r, b in common) if common else None,
                            gained=[key(r) for r, b in paired if solved(r) and not solved(b)],
                            lost=[key(r) for r, b in paired if solved(b) and not solved(r)])
    return report


def summarize_calls(path, threshold_field):
    groups = defaultdict(list)
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            kind = row['action'] if isinstance(row['action'], str) else 'FRAGMENT'
            groups[row['mode'], row[threshold_field], row['depth'], kind].append(row)
    rows = []
    for (mode, threshold, depth, kind), calls in sorted(groups.items()):
        proofs = [r for r in calls if r['proof'] is not None]
        exact = [r for r in proofs if not r['savings_lower_bound']]
        rows.append(dict(mode=mode, depth=depth, action=kind, **{threshold_field: threshold},
                         calls=len(calls), proofs=len(proofs),
                         skips=sum(r['outcome'] == 'skip' for r in calls), unknown=sum(r['outcome'] == 'unknown' for r in calls),
                         exact_proofs=len(exact), censored_proofs=len(proofs)-len(exact),
                         estimated_net_wins=sum(r['saved_seconds'] > 0 for r in calls),
                         median_saved_steps_on_exact_proofs=median(r['saved_steps'] for r in exact) if exact else None,
                         median_net_seconds_all_calls=median(r['saved_seconds'] for r in calls),
                         selector_seconds=sum(r['selector_seconds'] for r in calls),
                         check_seconds=sum(r['check_seconds'] for r in calls)))
    return rows


def protocol_order(args):
    controls = [(mode, 0.) for mode in MODES if mode != 'transformer']
    return [*controls, *(('transformer', threshold) for threshold in args.thresholds)]


def initialize_shared_weights(model, state):
    if state.get('graph_sha256') != DIGEST or state.get('graph') != 'dblp_proxy15':
        raise ValueError('Initialization checkpoint belongs to a different graph')
    if state.get('objective', 'seconds') != 'seconds':
        raise ValueError('Initialization expects a selector trained in seconds')
    if state.get('image_embeddings') != (model.image is not None):
        raise ValueError('Initialization checkpoint has a different image embedding configuration')
    prefixes = ('image.', 'image_projection.', 'features.', 'labels.', 'blocks.', 'final_norm.', 'fragment.0.')
    target = model.state_dict()
    source = state['model']
    shared = {name: tensor for name, tensor in source.items() if name.startswith(prefixes)}
    expected = {name for name in target if name.startswith(prefixes)}
    if set(shared) != expected or any(tensor.shape != target[name].shape for name, tensor in shared.items()):
        raise ValueError('Initialization checkpoint architecture does not match the shared model layers')
    target.update(shared)
    model.load_state_dict(target)
    return sorted(shared)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--query-dir', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument('--skip-test', action='store_true', help='Train and calibrate, then leave the wall-clock test for later')
    stage.add_argument('--evaluate-checkpoint', type=Path, help='Run the wall-clock test using a saved selector.pt and its calibration')
    parser.add_argument('--initialize-from', type=Path, help='Initialize shared layers from a DBLP selector trained in seconds')
    parser.add_argument('--device', default='cpu', help='CPU or CUDA model device')
    parser.add_argument('--checks', choices=('auto', 'cpu', 'prefix'), default='auto',
                        help='auto uses CPU reference on CPU and device-prefix checks on CUDA')
    parser.add_argument('--sizes', type=int, nargs='+', default=[48, 64], help='Default sizes for all splits')
    for split in ('train', 'validation', 'test'):
        parser.add_argument(f'--{split}-sizes', type=int, nargs='+', help=f'Override --sizes for {split}')
    parser.add_argument('--validation-offset', type=int, help='First candidate index in each validation group')
    parser.add_argument('--test-offset', type=int, help='First candidate index in each test group')
    parser.add_argument('--fresh-train-queries', action='store_true',
                        help='Sample and label new DBLP training queries every epoch')
    parser.add_argument('--train-example-limit', type=int, help='Use exactly this many labeled DFS states per training set')
    parser.add_argument('--depths', type=int, nargs=2, default=[10, 24])
    parser.add_argument('--train-depths', type=int, nargs=2, help='Override eligible depths for training labels only')
    parser.add_argument('--train-delays', type=int, nargs='+', help='Collect training probes at multiple branch ages')
    parser.add_argument('--fragment-check', choices=('enumerate', 'propagate'), default='enumerate')
    parser.add_argument('--seconds', type=float, default=1.)
    parser.add_argument('--replay-seconds', type=float, default=.15)
    parser.add_argument('--objective', choices=('seconds', 'steps'), default='seconds')
    parser.add_argument('--thresholds', type=float, nargs='+', help='Minimum predicted savings in objective units')
    parser.add_argument('--lr', type=float, default=.001)
    parser.add_argument('--no-image-embeddings', action='store_true')
    for name, count in dict(train_queries=60, validation_queries=20, test_queries=40, offset=0, delay=128,
                            steps=30000, replay_steps=10000, train_states=8, max_calls=32, epochs=8,
                            batch=16, fragment_budget=4096, arc_rounds=16, test_repeats=3, seed=19).items():
        parser.add_argument('--'+name.replace('_', '-'), type=int, default=count)
    args = parser.parse_args()
    step_objective = args.objective == 'steps'
    if args.initialize_from and (not step_objective or args.evaluate_checkpoint):
        parser.error('--initialize-from requires a new --objective steps training run')
    threshold_field = f'threshold_{args.objective}'
    if args.thresholds is None:
        args.thresholds = [64, 128, 256, 512, 2048] if step_objective else [0., .001, .005, .01]
    for split in ('train', 'validation', 'test'):
        field = split+'_sizes'
        if getattr(args, field) is None:
            setattr(args, field, args.sizes)
    if args.validation_offset is None:
        args.validation_offset = args.offset + args.train_queries
    if args.test_offset is None:
        args.test_offset = args.validation_offset + args.validation_queries
    positive = (args.train_queries, args.validation_queries, args.test_queries, args.steps,
                args.replay_steps, args.train_states, args.max_calls, args.epochs, args.batch,
                args.fragment_budget, args.arc_rounds, args.test_repeats, args.lr, args.seconds, args.replay_seconds)
    sizes = (args.train_sizes, args.validation_sizes, args.test_sizes)
    if (any(not isfinite(x) or x <= 0 for x in positive)
            or min(args.offset, args.validation_offset, args.test_offset) < 0
            or args.delay < 0
            or any(min(group) < 3 or len(set(group)) != len(group) for group in sizes)
            or (args.train_example_limit is not None and args.train_example_limit < 1)
            or (step_objective and args.replay_steps < GAIN_STEP_EDGES[-1])
            or (args.train_depths and not 1 <= args.train_depths[0] <= args.train_depths[1])
            or (args.train_delays and (min(args.train_delays) < 0 or len(args.train_delays) > args.max_calls
                                      or len(set(args.train_delays)) != len(args.train_delays)))
            or not 1 <= args.depths[0] <= args.depths[1]
            or len(set(args.thresholds)) != len(args.thresholds) or any(not isfinite(x) or x < 0 for x in args.thresholds)):
        parser.error('Invalid split, depth, budget, or threshold')
    device = torch.device(args.device)
    if device.type not in ('cpu', 'cuda') or (device.type == 'cuda' and not torch.cuda.is_available()):
        parser.error('Use an available CPU or CUDA device')
    seen = set()
    cases, query_digests = read_cases(args, include_train=not (args.fresh_train_queries or args.evaluate_checkpoint), seen=seen)
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        parser.error('Use an empty output directory')
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    rng = Random(args.seed)
    graph = load_dblp_proxy15()
    index = NLFIndex(graph)
    use_prefix = args.checks == 'prefix' or (args.checks == 'auto' and device.type == 'cuda')
    device_graph = DeviceGraph(graph, device) if use_prefix else None
    model = BranchSelector(graph.degree, graph.num_labels, image_embeddings=not args.no_image_embeddings,
                           gain_buckets=len(GAIN_STEP_EDGES) if step_objective else 1)
    initialization = None
    if args.initialize_from:
        source_manifest = args.initialize_from.with_name('manifest.json')
        if source_manifest.is_file():
            previous = json.loads(source_manifest.read_text())
            test_files = {f'size{size}_{density}.json' for size in args.test_sizes for density in ('dense', 'sparse')}
            if (previous['splits']['test'] != [case.key for case in cases['test']]
                    or any(previous['query_sha256'].get(name) != query_digests[name] for name in test_files)):
                parser.error('Initialization checkpoint used a different held-out test split')
        with args.initialize_from.open('rb') as checkpoint:
            digest = file_digest(checkpoint, 'sha256').hexdigest()
            checkpoint.seek(0)
            state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        initialization = dict(path=str(args.initialize_from.resolve()), sha256=digest, epoch=state['epoch'],
                              parameters=initialize_shared_weights(model, state))
        del state
        print(f"Initialized shared layers from {initialization['path']} at epoch {initialization['epoch']}", flush=True)
    model = model.to(device)
    protocol = dict(params=vars(args), graph='dblp_proxy15', graph_sha256=DIGEST, vertices=graph.n,
                    edges=graph.m, query_sha256=query_digests, torch=torch.__version__,
                    device_name=torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU',
                    check_backend='device_prefix' if use_prefix else 'cpu_domains',
                    architecture=dict(layers=4, width=128, heads=4, image_width=64,
                                      parameters=sum(p.numel() for p in model.parameters()),
                                      image_embedding_parameters=model.image.weight.numel() if model.image is not None else 0),
                    bucket_edges=BUCKETS, gain_step_edges=GAIN_STEP_EDGES if step_objective else None, modes=MODES,
                    initialization=initialization,
                    splits={split: [c.key for c in group] for split, group in cases.items()})
    manifest = args.out/'manifest.json'
    manifest.write_text(json.dumps(protocol, default=str, indent=2)+'\n')
    def training_sets(stream, progress):
        for epoch in range(1, (args.epochs if args.fresh_train_queries else 1) + 1):
            started = perf_counter()
            train_cases = cases.get('train')
            if args.fresh_train_queries:
                path = args.out/'training_queries'/f'epoch{epoch:04d}.json'
                train_cases = fresh_cases(graph, args, epoch, seen, path)
            examples = []
            for case in train_cases:
                space, query, checker, _, _ = prepare(case, index, args, device, device_graph, graph.num_labels)
                samples = collect(case, space, query, checker, args, stream, rng, training=True)
                if samples:
                    examples.append((query, samples))
                print(f'train trace {case.key}: {len(samples)} states', flush=True)
            state_count = sum(len(rows) for _, rows in examples)
            if args.train_example_limit is not None:
                if state_count < args.train_example_limit:
                    raise ValueError(f'Only {state_count} states generated for --train-example-limit {args.train_example_limit}')
                selected = set(Random(args.seed + epoch - 1).sample(range(state_count), args.train_example_limit))
                cursor = 0
                retained = []
                for query, rows in examples:
                    keep = [row for i, row in enumerate(rows, cursor) if i in selected]
                    cursor += len(rows)
                    if keep:
                        retained.append((query, keep))
                examples = retained
            used = sum(len(rows) for _, rows in examples)
            if not used and not args.fresh_train_queries:
                raise ValueError('No training states reached the trigger. Try smaller --delay or shallower --depths.')
            protocol['available_training_states'] = protocol.get('available_training_states', 0) + state_count
            protocol['used_training_states'] = protocol.get('used_training_states', 0) + used
            protocol['training_queries'] = protocol.get('training_queries', 0) + len(train_cases)
            manifest.write_text(json.dumps(protocol, default=str, indent=2)+'\n')
            labeling_seconds = perf_counter() - started
            print(f'epoch {epoch}: {len(train_cases)} queries, {used}/{state_count} states, labeling {labeling_seconds:.1f}s', flush=True)
            training_started = perf_counter()
            for _ in range(1 if args.fresh_train_queries else args.epochs):
                yield examples
            json_line(progress, dict(epoch=epoch, queries=len(train_cases), available_states=state_count,
                                     used_states=used, labeling_seconds=labeling_seconds,
                                     training_seconds=perf_counter()-training_started))

    if args.evaluate_checkpoint is None:
        with ((args.out/'train_labels.jsonl').open('w', buffering=1) as stream,
              (args.out/'training_progress.jsonl').open('w', buffering=1) as progress):
            train(model, training_sets(stream, progress), args, args.out)
        model.eval()
        validation = []
        with ((args.out/'validation_queries.jsonl').open('w', buffering=1) as queries_out,
              (args.out/'validation_calls.jsonl').open('w', buffering=1) as calls_out):
            for case in cases['validation']:
                space, query, checker, setup, model_setup = prepare(case, index, args, device, device_graph, graph.num_labels)
                modes = protocol_order(args)
                for mode, threshold in rng.sample(modes, len(modes)):
                    row = evaluate(case, space, query, checker, model, args, mode, threshold, setup, model_setup, calls_out)
                    validation.append(row)
                    json_line(queries_out, row)
        tuning = {t: summarize([r for r in validation if r['mode'] == 'transformer' and r[threshold_field] == t])
                  for t in args.thresholds}
        def validation_key(t):
            row = tuning[t]
            solved = row['sat_in_budget'] + row['unsat_in_budget']
            if step_objective:
                return -solved, row['steps'], row['checks'], -t
            return -solved, row['seconds'], t

        threshold = min(tuning, key=validation_key)
        depth_report = summarize_calls(args.out/'validation_calls.jsonl', threshold_field)
        (args.out/'validation_by_depth.json').write_text(json.dumps(depth_report, indent=2)+'\n')
        (args.out/'validation_summary.json').write_text(json.dumps(dict(objective=args.objective, selected_threshold=threshold, tuning=tuning,
            selected=compare([r for r in validation if r['mode'] != 'transformer' or r[threshold_field] == threshold])),
            indent=2)+'\n')
        if args.skip_test:
            return
    else:
        source = args.evaluate_checkpoint.parent
        previous = json.loads((source/'manifest.json').read_text())
        calibration = json.loads((source/'validation_summary.json').read_text())
        state = torch.load(args.evaluate_checkpoint, map_location='cpu', weights_only=True)
        if (state['graph_sha256'] != DIGEST or state.get('objective', 'seconds') != args.objective
                or state['image_embeddings'] != (model.image is not None)
                or state.get('fragment_check', 'enumerate') != args.fragment_check
                or calibration.get('objective', 'seconds') != args.objective
                or previous['splits']['test'] != protocol['splits']['test']
                or any(previous['query_sha256'].get(name) != digest for name, digest in query_digests.items()
                       if name.split('_', 1)[0] in {f'size{size}' for size in args.test_sizes})):
            parser.error('Checkpoint, calibration or test set does not match the requested protocol')
        model.load_state_dict(state['model'])
        threshold = calibration['selected_threshold']
    model.eval()
    results = []
    test_rng = Random(args.seed)
    with (args.out/'test_queries.jsonl').open('w', buffering=1) as stream:
        for case in cases['test']:
            space, query, checker, setup, model_setup = prepare(case, index, args, device, device_graph, graph.num_labels)
            for repeat in range(args.test_repeats):
                for mode in test_rng.sample(MODES, len(MODES)):
                    row = evaluate(case, space, query, checker, model, args, mode,
                                   threshold if mode == 'transformer' else 0., setup, model_setup, None)
                    row['repeat'] = repeat
                    row['size'] = case.query.n
                    results.append(row)
                    json_line(stream, row)
    report = dict(objective=args.objective, **{threshold_field: threshold}, test=compare(results),
                  by_size={size: compare([r for r in results if r['size'] == size]) for size in args.test_sizes},
                  by_repeat=[compare([r for r in results if r['repeat'] == i]) for i in range(args.test_repeats)])
    (args.out/'test_summary.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
