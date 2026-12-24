"""Generate non-repeating training queries for each completed epoch."""

from collections import Counter
from time import perf_counter

import networkx as nx
import numpy as np

from experiments.benchmark_embedding_repair import Case, fingerprint
from experiments.single_mapping_long_data import tensorize, wide_step_data
from experiments.train_single_mapping import start_data, step_data
from queries.random_walk import sample_query


def query_hash(graph):
    return nx.weisfeiler_lehman_graph_hash(graph.to_networkx(), node_attr="label")


class OnlineQueries:
    def __init__(self, phase, nlf, args, reserved, starter=None):
        self.phase = phase
        self.nlf = nlf
        self.args = args
        self.reserved = frozenset(reserved)
        self.seen = set(reserved)
        self.starter = starter
        self.history = []

    def restore(self, history):
        self.seen = set(self.reserved)
        self.history = []
        for row in history:
            ids = row["query_hashes"]
            if row["epoch"] != len(self.history) + 1 or len(set(ids)) != len(ids) or self.seen.intersection(ids):
                raise ValueError("Online checkpoint repeats a query or has a broken epoch sequence")
            self.seen.update(ids)
            self.history.append(row)

    def __call__(self, epoch):
        if epoch != len(self.history) + 1:
            raise ValueError("Online epoch is out of sequence")
        started = perf_counter()
        args = self.args
        phase = int(self.phase == "step")
        seed = (args.seed * 100003 + epoch * 1009 + phase * 100000007) % (2**63)
        rng = np.random.default_rng(seed)
        count = args.online_step_queries if phase else args.online_start_queries
        cases, ids = [], []
        rejected = Counter()
        for _ in range(max(3000, count * 100)):
            if len(cases) == count:
                break
            sample = sample_query(self.nlf.graph, 32, rng)
            if sample is None or sample.density != "dense":
                rejected["walk_or_density"] += 1
                continue
            key = query_hash(sample.graph)
            if key in self.seen:
                rejected["reserved_or_seen"] += 1
                continue
            self.seen.add(key)
            ids.append(key)
            cases.append(Case(sample.graph, tuple(sample.origin), fingerprint(sample.graph), "32/walk"))
        if len(cases) != count:
            raise RuntimeError(f"Could not build a fresh {self.phase} epoch: {len(cases)}/{count} queries")
        if phase:
            rows, distances = wide_step_data(cases, self.nlf, args, args.online_copies, seed)
            natural, teacher_counts = step_data(cases[:args.online_teacher_queries], self.nlf, args, self.starter,
                                               salt=seed, include_corruption=False, progress=False)
            rows.extend(natural)
        else:
            rows = start_data(cases, self.nlf, seed, args.pivots)
            distances, teacher_counts = {}, {}
        bank = tensorize(rows, args.device, step=bool(phase))
        self.history.append(dict(epoch=epoch, query_hashes=ids, train_rows=len(rows), distances=distances,
                                 teacher=teacher_counts, rejected=dict(rejected), data_seconds=perf_counter()-started))
        return bank
