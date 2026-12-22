"""Estimate FULL proof rates and avoided DFS work at each depth on unpruned trajectories."""

import argparse
import csv
from collections import Counter, defaultdict
import json
from math import inf
from pathlib import Path
from random import Random
from statistics import median
from types import SimpleNamespace

import torch

from data.dblp import DIGEST, load_dblp_proxy15
from experiments.train_branch_selector import describe_replay, fresh_cases, json_line, measure_check, prepare, verify_embedding
from queries.storage import load_query_set
from search.nlf_index import NLFIndex
from search.selector_checks import DeviceGraph
from search.selector_dfs import search


def sample_probes(space, args, rng, *, reorder=None, rank_features=None):
    seen = Counter()
    pools = defaultdict(list)
    slot = None

    def admit(delay, depth):
        nonlocal slot
        key = delay, depth
        seen[key] += 1
        slot = rng.randrange(seen[key])
        return slot < args.samples_per_depth

    def collect(probe):
        pool = pools[probe.probe_delay, probe.depth]
        if len(pool) < args.samples_per_depth:
            pool.append(probe)
        else:
            pool[slot] = probe
        return False

    baseline = search(space, seconds=getattr(args, "seconds", inf), step_limit=args.steps, depths=tuple(args.depths), policy=collect,
                      probe_delays=args.delays, probe_filter=admit, max_probes=len(args.delays)*(args.steps+1),
                      reorder=reorder, rank_features=rank_features)
    return baseline, seen, pools


def matches_prefix(prefix, embedding):
    return embedding is not None and all(u < 0 or u == v for u, v in zip(prefix, embedding, strict=True))


def summary(rows, population, delays, depths):
    groups = {(d, h, size, density): [] for d in delays for h in range(depths[0], depths[1]+1)
              for size, density in population}
    for row in rows:
        keys = [(None, None), (row['size'], None), (row['size'], row['density'])]
        for size, density in keys:
            groups[row['delay'], row['depth'], size, density].append(row)
    report = []
    for (delay, depth, size, density), bucket in sorted(groups.items(), key=lambda item: (
            item[0][0], item[0][1], item[0][2] or 0, item[0][3] or '')):
        proofs = [row for row in bucket if row['outcome'] == 'unsat']
        complete = [row for row in proofs if row['baseline_complete']]
        # Inverse inclusion weights recover the relative size of each query/depth population.
        def weight(row):
            return row['eligible_at_depth'] / row['sampled_at_depth']

        proof_rate = len(proofs)/len(bucket) if bucket else None
        lower = median(row['saved_steps'] for row in proofs) if proofs else None
        # Every censored replay stopped at the same step cap, above all completed replays.
        # The central order statistics are exact only when both precede the censored tail.
        median_identified = bool(proofs) and len(complete) > len(proofs)//2
        report.append(dict(delay=delay, depth=depth, size=size, density=density,
                           queries_in_group=population[size, density],
                           queries_with_trigger=len({row['query'] for row in bucket}),
                           queries_with_proof=len({row['query'] for row in proofs}),
                           eligible_states=round(sum(map(weight, bucket))), sampled_states=len(bucket),
                           proofs=len(proofs), proof_rate=proof_rate,
                           state_weighted_proof_rate=sum(map(weight, proofs))/sum(map(weight, bucket)) if bucket else None,
                           open=sum(row['outcome']=='open' for row in bucket), unknown=sum(row['outcome']=='unknown' for row in bucket),
                           arc_proofs=sum(row['proof']=='arc' for row in proofs),
                           matching_proofs=sum(row['proof']=='matching' for row in proofs),
                           control_sat=sum(row['baseline_outcome']=='sat' for row in bucket),
                           control_unsat=sum(row['baseline_outcome']=='unsat' for row in bucket),
                           control_censored=sum(not row['baseline_complete'] for row in bucket),
                           proofs_128=sum(row['saved_steps']>=128 for row in proofs),
                           proofs_512=sum(row['saved_steps']>=512 for row in proofs),
                           proofs_2048=sum(row['saved_steps']>=2048 for row in proofs),
                           completed_proofs=len(complete), censored_proofs=len(proofs)-len(complete),
                           median_saved_steps=lower if median_identified else None,
                           median_saved_steps_lower_bound=lower,
                           median_saved_steps_completed_only=median(row['saved_steps'] for row in complete) if complete else None,
                           median_check_ms=1000*median(row['check_seconds'] for row in bucket) if bucket else None,
                           median_net_ms=1000*median(row['saved_seconds'] for row in bucket) if bucket else None,
                           confirmed_time_wins=sum(row['saved_seconds']>0 for row in proofs)))
    return report


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--checks', choices=('prefix', 'cpu'), default='prefix')
    parser.add_argument('--sizes', nargs='+', type=int, default=[48, 64])
    parser.add_argument('--queries', type=int, default=40, help='Queries per size and density')
    parser.add_argument('--depths', nargs=2, type=int, default=[4, 32])
    parser.add_argument('--delays', nargs='+', type=int, default=[0, 128])
    parser.add_argument('--samples-per-depth', type=int, default=1, help='Per query, depth, and delay')
    parser.add_argument('--steps', type=int, default=100000)
    parser.add_argument('--replay-steps', type=int, default=30000)
    parser.add_argument('--arc-rounds', type=int, default=16)
    parser.add_argument('--seed', type=int, default=74048)
    args = parser.parse_args()
    if (min(args.queries, args.samples_per_depth, args.steps, args.replay_steps, args.arc_rounds) < 1
            or min(args.sizes) < 3 or len(set(args.sizes)) != len(args.sizes)
            or not 1 <= args.depths[0] <= args.depths[1] <= min(args.sizes)-2
            or min(args.delays) < 0 or len(set(args.delays)) != len(args.delays) or args.seed < 0):
        parser.error('Invalid counts, sizes, depths, delays, or seed')
    torch.set_num_threads(1)
    graph = load_dblp_proxy15()
    device = torch.device(args.device)
    if args.checks == 'cpu' and device.type != 'cpu':
        parser.error('--checks cpu requires --device cpu')
    device_graph = DeviceGraph(graph, device) if args.checks == 'prefix' else None
    index = NLFIndex(graph)
    args.out.mkdir(parents=True, exist_ok=False)
    model_config = SimpleNamespace(fragment_budget=1, arc_rounds=args.arc_rounds)
    query_config = SimpleNamespace(train_sizes=args.sizes, train_queries=args.queries, seed=args.seed)
    cases = fresh_cases(graph, query_config, 1, set(), args.out/'query_bank.json')
    queries, metadata = load_query_set(args.out/'query_bank.json')
    population = Counter()
    for entry in queries:
        population.update(((None, None), (entry.graph.n, None), (entry.graph.n, entry.density)))
    manifest = dict(params=vars(args), graph_sha256=DIGEST, queries=metadata['keys'], control='unpruned_step_budget')
    (args.out/'manifest.json').write_text(json.dumps(manifest, default=str, indent=2)+'\n')
    rng = Random(args.seed)
    rows = []
    with ((args.out/'queries.jsonl').open('w', buffering=1) as results,
          (args.out/'states.jsonl').open('w', buffering=1) as states):
        for i, (case, entry) in enumerate(zip(cases, queries, strict=True), 1):
            space, _, checker, _, _ = prepare(case, index, model_config, device, device_graph, graph.num_labels)
            baseline, eligible, pools = sample_probes(space, args, rng)
            embedding = baseline['embedding']
            verify_embedding(space, entry.origin)
            if embedding is not None:
                verify_embedding(space, embedding)
            json_line(results, dict(query=case.key, size=case.query.n, density=entry.density, known_embedding=entry.origin,
                                    eligibility=[dict(delay=d, depth=h, count=n) for (d, h), n in sorted(eligible.items())],
                                    **baseline))
            for (delay, depth), probes in sorted(pools.items()):
                for probe in probes:
                    reference = search(space, seconds=inf, step_limit=args.replay_steps, continuation=probe.continuation)
                    verdict, proof, seconds = measure_check(checker, probe, 'FULL')
                    known = matches_prefix(probe.mapping, entry.origin) or matches_prefix(probe.mapping, embedding)
                    if known and verdict == 'unsat':
                        raise AssertionError(f'FULL rejected a prefix with a known embedding: {case.key}')
                    raw = dict(query=case.key, size=case.query.n, density=entry.density, depth=depth, delay=delay,
                               prefix=probe.mapping, dfs_step=probe.step, branch_age=probe.branch_steps,
                               domain_median=median(map(len, probe.domains.values())),
                               known_embedding_extends_prefix=known,
                               eligible_at_depth=eligible[delay, depth], sampled_at_depth=len(probes),
                               outcome=verdict, proof=proof, check_seconds=seconds,
                               **describe_replay(reference, verdict == 'unsat', seconds))
                    rows.append(raw)
                    json_line(states, raw)
            print(f'{i}/{len(cases)} {case.key}: {sum(eligible.values())} triggers, '
                  f'{sum(map(len, pools.values()))} sampled', flush=True)
    report = summary(rows, population, args.delays, args.depths)
    (args.out/'by_depth.json').write_text(json.dumps(report, indent=2)+'\n')
    if report:
        with (args.out/'by_depth.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(report[0]))
            writer.writeheader()
            writer.writerows(report)
    print(f'Completed. Reports: {args.out}', flush=True)


if __name__ == '__main__':
    main()
