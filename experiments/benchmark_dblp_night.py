"""Compare ranking and proof policies on one fresh held-out DBLP bank."""

from collections import Counter, defaultdict
import json
from math import inf, log1p
from random import Random
from statistics import median
from time import perf_counter
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from data.dblp import DIGEST
from experiments.audit_dblp_full_depths import sample_probes
from experiments.train_branch_selector import Case, GAIN_STEP_EDGES, decide, json_line, measure_check, prepare, verify_embedding
from models.branch_selector import BranchSelector
from models.hook import NeuGNReorder
from queries.storage import load_query_set
from search.selector_dfs import search
from train.train_neugn import load_model


GATE_AGES = (64, 128, 256)
MODES = [('dfs', 'dfs', 'skip', 128, False), ('neugn', 'neugn', 'skip', 128, False),
         ('dfs_full128', 'dfs', 'full', 128, False), ('neugn_full128', 'neugn', 'full', 128, False),
         ('dfs_full0', 'dfs', 'full', 0, False), ('dfs_full256', 'dfs', 'full', 256, False),
         ('dfs_light128', 'dfs', 'light', 128, False),
         ('dfs_light', 'dfs', 'light', GATE_AGES, False), ('neugn_light', 'neugn', 'light', GATE_AGES, False),
         *[(f'dfs_transformer_{delay}_{range_name}', 'dfs', 'transformer', delay, restricted)
           for delay in (0, 128) for range_name, restricted in (('all', False), ('10_32', True))]]


def features(n, probe):
    return [n/64, probe.depth/64, (n-probe.depth)/64, log1p(probe.branch_steps)/8,
            log1p(probe.branch_returns)/8, log1p(probe.step)/12]


def domain_features(n, probe):
    sizes = [len(domain) for domain in probe.domains.values()]
    return [*features(n, probe), log1p(min(sizes))/8, log1p(max(sizes))/12,
            log1p(sum(sizes)/len(sizes))/12, sizes.count(1)/len(sizes),
            sum(size <= 4 for size in sizes)/len(sizes)]


def fit(rows):
    if not 0 < sum(r['useful'] for r in rows) < len(rows):
        # No class contrast to fit. Keep the gate closed and report label counts.
        return -100., [0.] * (len(rows[0]['features']) if rows else 6)
    x = torch.tensor([r['features'] for r in rows], dtype=torch.float32)
    y = torch.tensor([float(r['useful']) for r in rows])
    linear = torch.nn.Linear(x.shape[1], 1)
    optimizer = torch.optim.LBFGS(linear.parameters(), max_iter=40, line_search_fn='strong_wolfe')

    def closure():
        optimizer.zero_grad()
        loss = F.binary_cross_entropy_with_logits(linear(x).flatten(), y) + .001*linear.weight.square().sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(linear.bias.detach()[0]), linear.weight.detach()[0].tolist()


def score(gate, x):
    return gate[0] + sum(a*b for a, b in zip(gate[1], x, strict=True))


def tune(rows, grid):
    if not rows:
        return 1e30, []
    ordered = sorted(s for s, _, _ in rows)
    grid = sorted(set(grid) | {ordered[i*(len(ordered)-1)//20] for i in range(21)})
    result = []
    for threshold in grid:
        calls = sum(s > threshold for s, _, _ in rows)
        positives = sum(useful for _, useful, _ in rows)
        correct = sum(s > threshold and right for s, _, right in rows)
        result.append(dict(threshold=threshold, states=len(rows), useful=positives, calls=calls, correct=correct,
                           f1=2*correct/(calls+positives) if calls+positives else 0.))
    return max(result, key=lambda r: (r['f1'], -r['calls'], r['threshold']))['threshold'], result


def rank_hook(model, case, args):
    return NeuGNReorder(model, case.query, args.rank_depth, args.device, domain_only=True)


def measure_fragment(checker, probe, vertices):
    started = perf_counter()
    fragment = SimpleNamespace(mapping=probe.mapping, domains={u: probe.domains[u] for u in vertices})
    verdict, reason = checker(fragment, 'FULL')
    return verdict, reason, perf_counter()-started


@torch.inference_mode()
def labels(cases, index, device_graph, ranker, selector, args, output, validation=False,
           rankings=('dfs', 'neugn'), record_domain_cost=False):
    rng = Random(args.seed + validation)
    rows = defaultdict(list)
    for i, case in enumerate(cases, 1):
        space, query, checker, _, _ = prepare(case, index, args, torch.device(args.device), device_graph, index.graph.num_labels)
        for name in rankings:
            reorder = rank_hook(ranker, case, args) if name == 'neugn' else None
            delays = (0, *GATE_AGES) if validation and name == 'dfs' and not record_domain_cost else GATE_AGES
            config = SimpleNamespace(steps=args.label_steps, depths=(0, case.query.n-2), delays=delays, samples_per_depth=1)
            _, _, pools = sample_probes(space, config, rng, reorder=reorder)
            probes = [p for stratum in pools.values() for p in stratum]
            by_delay = defaultdict(list)
            for probe in probes:
                by_delay[probe.probe_delay].append(probe)
            selected = [p for pool in by_delay.values() for p in rng.sample(pool, min(args.samples, len(pool)))]
            for probe in selected:
                verdict, reason, check_seconds = measure_check(checker, probe, 'FULL')
                before = reorder.calls if reorder else 0
                control = search(space, seconds=inf, step_limit=args.replay_steps, continuation=probe.continuation,
                                 reorder=reorder, prefix=probe.mapping)
                if verdict == 'unsat' and control['outcome'] == 'sat':
                    raise AssertionError('FULL rejected a feasible continuation')
                rank_calls = reorder.calls-before if reorder else 0
                useful = verdict == 'unsat' and (control['steps'] >= 128 or rank_calls >= 16)
                row = dict(query=case.key, ranker=name, delay=probe.probe_delay, depth=probe.depth,
                           features=features(case.query.n, probe), useful=useful, proof=reason,
                           check_seconds=check_seconds, baseline_steps=control['steps'],
                           baseline_outcome=control['outcome'], baseline_rank_calls=rank_calls)
                if record_domain_cost:
                    row.update(domain_features=domain_features(case.query.n, probe), verdict=verdict,
                               baseline_seconds=control['seconds'])
                if selector is not None and validation and name == 'dfs' and probe.probe_delay in (0, 128):
                    action, info = decide(selector, query, probe, 0., 'steps')
                    row['selector_score'] = max(v for v in info['predicted_steps'] if v is not None)
                    row['selector_useful'] = useful if action == 'FULL' else False
                    if isinstance(action, tuple):
                        action_result, _, _ = measure_check(checker, probe, action)
                        row['selector_useful'] = action_result == 'unsat' and control['steps'] >= 128
                rows[name].append(row)
                json_line(output, row)
        if i % 10 == 0:
            print(f'{"validation" if validation else "training"} labels: {i}/{len(cases)} queries', flush=True)
    return rows


@torch.inference_mode()
def timed(case, prepared, ranker, selector, gates, thresholds, mode, args, *, choose_fragment=None):
    name, ranking, policy, delay, restricted = mode
    space, query, checker, setup, check_setup = prepared
    tick = perf_counter()
    reorder = rank_hook(ranker, case, args) if ranker is not None and ranking != 'dfs' else None
    rank_setup = perf_counter()-tick if reorder else 0.
    overhead = setup + rank_setup + (check_setup if policy != 'skip' else 0.)
    stats = Counter()
    checked_prefixes = set()
    ages = delay if isinstance(delay, tuple) else (delay,)

    def check(probe):
        tick = perf_counter()
        if policy == 'transformer':
            action, _ = decide(selector, query, probe, thresholds[name], 'steps')
        elif policy in ('light', 'light_domains'):
            action = 'SKIP'
            if thresholds[name] < 1e30 and probe.mapping not in checked_prefixes:
                inputs = domain_features(case.query.n, probe) if policy == 'light_domains' else features(case.query.n, probe)
                gate = gates[name] if name in gates else gates[ranking]
                if score(gate, inputs) > thresholds[name]:
                    action = 'FULL'
                    checked_prefixes.add(probe.mapping)
        elif policy == 'fragment':
            action = choose_fragment(name, space, probe)
        else:
            action = 'FULL'
        if policy != 'full':
            stats['gate_calls'] += 1
            stats['gate_seconds'] += perf_counter()-tick
        if action == 'SKIP':
            stats['skips'] += 1
            return False
        while True:
            measure = measure_fragment if policy == 'fragment' and isinstance(action, tuple) else measure_check
            verdict, _, elapsed = measure(checker, probe, action)
            stats.update(check_seconds=elapsed, checks=1, cuts=verdict=='unsat',
                         fragment_calls=isinstance(action, tuple), unknown=verdict=='unknown')
            if policy != 'fragment' or action == 'FULL' or verdict == 'unsat':
                break
            stats['full_fallbacks'] += 1
            action = 'FULL'
        return verdict == 'unsat'

    result = search(space, seconds=max(0., args.seconds-overhead), step_limit=args.steps, probe_delays=ages,
                    depths=(10, 32) if restricted else (0, case.query.n-2), max_probes=len(ages)*(args.steps+1),
                    keep_continuations=False, policy=check if policy!='skip' else None, reorder=reorder)
    if result['outcome'] == 'unsat':
        raise AssertionError('Search rejected a query with a known embedding')
    if result['embedding'] is not None:
        verify_embedding(space, result['embedding'])
    result['seconds'] += overhead
    return dict(query=case.key, mode=name, rank_seconds=(reorder.seconds if reorder else 0.),
                rank_calls=(reorder.calls if reorder else 0), solved=result['outcome']=='sat' and result['seconds']<=args.seconds,
                **result, **stats)


def summarize(rows, modes):
    controls = {(r['mode'], r['query'], r['repeat']): r for r in rows}
    summary = {}
    for name, ranker, *_ in modes:
        selected = [r for r in rows if r['mode']==name]
        pairs = [(r, controls[ranker, r['query'], r['repeat']]) for r in selected]
        times, steps, relative = defaultdict(list), defaultdict(list), defaultdict(list)
        for r, base in pairs:
            times[r['query']].append(r['seconds'])
            if r['solved'] and base['solved']:
                steps[r['query']].append(base['steps']-r['steps'])
                relative[r['query']].append((base['steps']-r['steps'])/max(1, base['steps']))
        gains = [median(v) for v in steps.values()]
        gains_histogram = Counter()
        for values in relative.values():
            gain = median(values)
            label = ('negative' if gain < 0 else 'same' if gain == 0 else
                     '0_to_10pct' if gain < .1 else '10_to_50pct' if gain < .5 else '50pct_or_more')
            gains_histogram[label] += 1
        summary[name] = dict(control=ranker, trials=len(selected), solved=sum(r['solved'] for r in selected),
            seconds=sum(r['seconds'] for r in selected), median_query_seconds=median(map(median, times.values())),
            gained=sum(r['solved'] and not b['solved'] for r,b in pairs), lost=sum(b['solved'] and not r['solved'] for r,b in pairs),
            common_queries=len(gains), step_gain_histogram=dict(gains_histogram), step_gain_counts={'less':sum(v>0 for v in gains),'same':sum(v==0 for v in gains),
                                                       'more':sum(v<0 for v in gains)},
            **{k:sum(r.get(k,0) for r in selected) for k in ('steps','rank_calls','rank_seconds','gate_seconds',
                'check_seconds','checks','cuts','gate_calls','skips','unknown','fragment_calls','full_fallbacks')})
    return summary



def load_bank(path):
    entries, meta = load_query_set(path)
    cases = [Case(key, path.stem, entry.graph) for key, entry in zip(meta['keys'], entries, strict=True)]
    return cases, entries


def load_ranker(path, graph, device):
    ranker = load_model(path, 'cpu').to(device).eval()
    if (ranker.cfg.num_g, ranker.cfg.num_labels) != (graph.n, graph.num_labels):
        raise ValueError('NeuGN checkpoint vocabulary does not match target graph')
    return ranker


def load_selector(path, graph, args):
    state = torch.load(path, map_location='cpu', weights_only=True)
    if state['graph_sha256'] != DIGEST or state['objective'] != 'steps' or tuple(state['gain_step_edges']) != GAIN_STEP_EDGES:
        raise ValueError('Expected a DBLP steps selector')
    if state.get('fragment_check', 'enumerate') != 'enumerate':
        raise ValueError('Expected the original enumeration-based DBLP selector')
    selector = BranchSelector(graph.degree, graph.num_labels, image_embeddings=state['image_embeddings'],
                              gain_buckets=len(GAIN_STEP_EDGES))
    selector.load_state_dict(state['model'])
    return selector.to(args.device).eval()


def calibrate(train, validation):
    gates = {k: fit(train.get(k, [])) for k in ('dfs', 'neugn')}
    thresholds, reports = {}, {}
    for name, ranking, policy, delay, restricted in MODES:
        ages = delay if isinstance(delay, tuple) else (delay,)
        candidates = [r for r in validation[ranking] if r['delay'] in ages and (not restricted or 10<=r['depth']<=32)]
        if policy == 'light':
            pairs = [(score(gates[ranking], r['features']), r['useful'], r['useful']) for r in candidates]
            thresholds[name], reports[name] = tune(pairs, [-50,-3,-2,-1,0,1,2,50])
            training_rows = train.get(ranking, [])
            if not 0 < sum(r['useful'] for r in training_rows) < len(training_rows):
                thresholds[name] = 1e30
        elif policy == 'transformer':
            pairs = [(r['selector_score'], r['useful'] or r['selector_useful'], r['selector_useful']) for r in candidates]
            thresholds[name], reports[name] = tune(pairs, [0,64,128,256,384,448,512,1024,2048])
    counts = {key: dict(train=len(train.get(key, [])), train_useful=sum(r['useful'] for r in train.get(key, [])),
                        validation=len(validation[key]), validation_useful=sum(r['useful'] for r in validation[key]))
              for key in gates}
    return dict(gates=gates, thresholds=thresholds, reports=reports, counts=counts)


def run_timed(bank, index, device_graph, ranker, selector, modes, args, out, calibration=None,
              *, choose_fragment=None):
    rng = Random(args.seed)
    rows = []
    gates, thresholds = (calibration[k] if calibration else {} for k in ('gates', 'thresholds'))
    cases, entries = load_bank(bank)
    out.mkdir(parents=True, exist_ok=False)
    with (out/'trials.jsonl').open('w', buffering=1) as stream:
        for i, (case, entry) in enumerate(zip(cases, entries, strict=True), 1):
            prepared = prepare(case, index, args, torch.device(args.device), device_graph, index.graph.num_labels)
            for repeat in range(args.repeats):
                for mode in rng.sample(modes, len(modes)):
                    model = ranker.get(mode[1]) if isinstance(ranker, dict) else ranker
                    row = timed(case, prepared, model, selector, gates, thresholds, mode, args,
                                choose_fragment=choose_fragment)
                    row.update(repeat=repeat, size=case.query.n, density=entry.density)
                    rows.append(row)
                    json_line(stream, row)
            if i % 10 == 0 or i == len(entries):
                print(f'{out.name}: timed {i}/{len(entries)} queries', flush=True)
    groups = sorted({(r['size'], r['density']) for r in rows})
    report = dict(all=summarize(rows, modes), by_size_density={
        f'{z}_{d}':summarize([r for r in rows if r['size']==z and r['density']==d], modes)
        for z, d in groups})
    (out/'summary.json').write_text(json.dumps(report, indent=2)+'\n')
