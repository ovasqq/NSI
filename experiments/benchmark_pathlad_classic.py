"""Paired first-solution benchmark on the authors' PathLAD+ Classic instances."""

import argparse
from collections import Counter, defaultdict
import json
from math import ceil, inf
from pathlib import Path
import random
import re
import shlex
import signal
import subprocess
from time import perf_counter

from search.enumerate import SearchSpace
from search.graph import Graph
from search.nlf_index import NLFIndex
from search.selector_dfs import search


class UnsupportedGraph(ValueError):
    pass


class DeadlineReached(Exception):
    pass


def expire(_sig, _frame):
    raise DeadlineReached


def load_graph(path):
    with path.open() as stream:
        n = int(stream.readline())
        neighbors = []
        for u, row in enumerate(stream):
            degree, *vertices = map(int, row.split())
            # Some Classic files list the same loop twice. The native reader
            # represents loops as a flag, while repeated ordinary edges are invalid.
            distinct = set(vertices)
            if degree != len(vertices) or len(distinct) + max(0, vertices.count(u) - 1) != degree:
                raise ValueError(f'Invalid adjacency row in {path}')
            neighbors.append(distinct)
    if len(neighbors) != n or any(w < 0 or w >= n for row in neighbors for w in row):
        raise ValueError(f'Invalid vertex count or ID in {path}')
    if any(v not in neighbors[w] for v, row in enumerate(neighbors) for w in row):
        raise UnsupportedGraph(f'{path}: directed edges')
    loops = {v for v, row in enumerate(neighbors) if v in row}
    graph = Graph.from_edges(n, ((v, w) for v, row in enumerate(neighbors) for w in row if v < w), [0]*n)
    return graph, loops


def classic_pairs(script, data):
    for row in script.read_text().splitlines():
        fields = shlex.split(row)
        if not fields:
            continue
        if '-f' not in fields or '-i' in fields:
            raise ValueError(f'Expected non-induced first match: {row}')
        pattern, target = (fields[fields.index(flag)+1] for flag in ('-p', '-t'))
        family = Path(pattern).parts[0]
        if family == '..':
            # The archive nests phase files under two phase directories.
            pattern, target = (f'phase/phase/{Path(name).name}' for name in (pattern, target))
            family = 'phase'
        for name in (pattern, target):
            if not (data / name).is_file():
                raise FileNotFoundError(data / name)
        yield family, pattern, target


def verify(pattern, target, pattern_loops, target_loops, mapping):
    if (mapping is None or len(mapping) != pattern.n or len(set(mapping)) != pattern.n
            or any(v < 0 or v >= target.n for v in mapping)
            or any(mapping[u] not in target_loops for u in pattern_loops)
            or any(mapping[v] not in target.adj_set[mapping[u]] for u, v in pattern.edges())):
        raise ValueError('Invalid embedding')


def dfs(pattern_path, target_path, seconds):
    started = perf_counter()
    try:
        signal.setitimer(signal.ITIMER_REAL, seconds)
        pattern, pattern_loops = load_graph(pattern_path)
        target, target_loops = load_graph(target_path)
        candidates = NLFIndex(target).filter(pattern)
        # In non-induced matching a pattern loop is required in the image,
        # and a target loop is allowed even if the pattern vertex has no loop.
        for u in pattern_loops:
            domain = candidates[u]
            candidates[u] = domain[[v in target_loops for v in domain]]
        space = SearchSpace(pattern, target, candidates, range(pattern.n))
        result = search(space, seconds=max(0, seconds - (perf_counter() - started)), step_limit=inf)
        if result['outcome'] == 'sat':
            verify(pattern, target, pattern_loops, target_loops, result['embedding'])
        return {'outcome': result['outcome'], 'seconds': perf_counter()-started,
                'steps': result['steps'], 'pattern_n': pattern.n, 'target_n': target.n}
    except UnsupportedGraph as exc:
        return {'outcome': 'unsupported', 'reason': str(exc)}
    except DeadlineReached:
        return {'outcome': 'timeout', 'seconds': seconds, 'steps': None}
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


def pathlad(binary, pattern, target, seconds):
    started = perf_counter()
    try:
        proc = subprocess.run(
            [str(binary), '-p', str(pattern), '-t', str(target), '-f', '-s', str(ceil(seconds))],
            capture_output=True, text=True, timeout=seconds,
        )
    except subprocess.TimeoutExpired:
        return {'outcome': 'timeout', 'seconds': seconds, 'nodes': None}
    elapsed = perf_counter()-started
    results = re.findall(r'^(Run completed|CPU time exceeded): (\d+) solutions; (\d+) fail nodes; (\d+) nodes;',
                         proc.stdout, flags=re.MULTILINE)
    if proc.returncode not in (0, 1) or not results:
        return {'outcome': 'error', 'seconds': elapsed, 'exit_code': proc.returncode,
                'output': (proc.stderr + proc.stdout)[-1200:]}
    status, solutions, fails, nodes = results[-1]
    if len(results) > 1:
        raise ValueError(f'Ambiguous PathLAD+ output for {pattern}: {results}')
    outcome = 'timeout' if status == 'CPU time exceeded' else 'sat' if int(solutions) else 'unsat'
    return {'outcome': outcome, 'seconds': elapsed, 'nodes': int(nodes), 'fail_nodes': int(fails)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True, type=Path)
    parser.add_argument('--instances', required=True, type=Path)
    parser.add_argument('--pathlad', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--seconds', default=1.0, type=float)
    parser.add_argument('--per-family', default=12, type=int, help='0 runs all instances in the selected families.')
    parser.add_argument('--seed', default=27023, type=int)
    parser.add_argument('--family', action='append', help='Repeat to select several families.')
    args = parser.parse_args()
    if args.seconds <= 0 or args.per_family < 0:
        parser.error('Expected a positive timeout and a nonnegative sample count')
    families = defaultdict(list)
    for family, pattern, target in classic_pairs(args.instances, args.data):
        families[family].append((pattern, target))
    if not families or (args.family and not set(args.family).issubset(families)):
        parser.error('Unknown family in selection')
    rng = random.Random(args.seed)
    signal.signal(signal.SIGALRM, expire)
    args.out.mkdir(parents=True)
    outcomes = {}
    with (args.out / 'records.jsonl').open('w', buffering=1) as stream:
        for family, cases in sorted(families.items()):
            selected = rng.sample(cases, args.per_family) if 0 < args.per_family < len(cases) else cases
            if args.family and family not in args.family:
                continue
            group = []
            for i, (pattern, target) in enumerate(selected):
                calls = {
                    'dfs': lambda: dfs(args.data / pattern, args.data / target, args.seconds),
                    'pathlad': lambda: pathlad(args.pathlad.resolve(), args.data / pattern,
                                               args.data / target, args.seconds),
                }
                order = ('dfs', 'pathlad') if i % 2 == 0 else ('pathlad', 'dfs')
                result = {mode: calls[mode]() for mode in order}
                row = {'family': family, 'pattern': pattern, 'target': target, **result}
                stream.write(json.dumps(row) + '\n')
                group.append(row)
            outcomes[family] = {
                'instances': len(group),
                'dfs': dict(Counter(r['dfs']['outcome'] for r in group)),
                'pathlad': dict(Counter(r['pathlad']['outcome'] for r in group)),
                'disagreements': sum({r['dfs']['outcome'], r['pathlad']['outcome']} == {'sat', 'unsat'}
                                     for r in group),
            }
            print(f'{family}: {outcomes[family]}', flush=True)
    settings = dict(seconds=args.seconds, seed=args.seed, per_family=args.per_family)
    (args.out / 'summary.json').write_text(json.dumps(
        {'settings': settings, 'families': outcomes}, indent=2) + '\n')


if __name__ == '__main__':
    main()
