from random import Random
from time import perf_counter

import numpy as np
import pytest

from experiments.single_mapping_audit import Start, annotate, trial
from search.embedding_repair import Repair, RepairProblem
from search.enumerate import SearchSpace
from search.graph import Graph
from search.single_mapping import MappingSpace, corrupted_start, move, search


def fixture():
    query = Graph.from_edges(3, [(0, 1), (1, 2)], [0, 1, 2])
    target = Graph.from_edges(5, [(0, 1), (3, 4), (4, 2)], [0, 1, 2, 0, 1])
    domains = [np.array([0, 3]), np.array([1, 4]), np.array([2])]
    return RepairProblem(SearchSpace(query, target, domains, range(3)))


def test_oracle_initializer_preserves_pivot_and_removes_incompatible_images():
    problem = fixture()
    space = MappingSpace(problem)
    assert space.articulations == {1}
    assert space.pivot_conflict({1: 1})
    assert not space.pivot_conflict({1: 4})
    scores = np.zeros((3, 5))
    scores[0, 0] = 100
    assert space.initial(perf_counter()+2, 3, {1: 4}, lambda *_: scores) == Repair((3, 4, 2), 3)


def test_releasing_a_pivot_can_restore_reachability():
    problem = fixture()
    start = (0, 1, 2)
    frozen = search(problem, start, (1,), perf_counter()+2, 16)
    assert frozen.mapping is None
    assert frozen.stalled[1] == (1,)
    assert frozen.stalled[0] in frozen.stalled[2]
    free = search(problem, start, (), perf_counter()+2, 16, trace=True)
    assert free.mapping == (3, 4, 2)
    assert len(free.path) == 2
    with pytest.raises(AssertionError):
        move(problem, start, (1, 4), (1,))
    capped = search(problem, start, (), perf_counter()+2, 1)
    assert capped.mapping is None and capped.steps == 1


def test_controlled_corruption_has_a_single_move_reverse_path():
    problem = fixture()
    witness = (3, 4, 2)
    mapping, inverse = corrupted_start(problem, witness, (2,), 2, Random(1))
    assert len(inverse) == 2 and mapping[2] == 2
    for action in inverse:
        mapping = move(problem, mapping, action, (2,))
    assert mapping == witness


def test_fms_charges_start_and_distances_use_one_reference_bank():
    problem = fixture()
    initial = Start(Repair((0, 1, 2), 3), 0., ())
    row, _ = trial(problem, initial, (), None, 2., 16, 2)
    assert row["fms"] == row["steps"] >= 5
    row.update(query="q", parent=(3, 1, 2))
    references = {"q": set()}
    annotate([row], references)
    assert references == {"q": {(3, 4, 2)}}
    assert row["start_distance"] == 2 and row["parent_distance"] == 1
