from types import SimpleNamespace

import pytest

from experiments.single_mapping_online_data import OnlineQueries, query_hash
from search.graph import Graph


def test_query_hash_ignores_vertex_order_but_accounts_for_labels():
    first = Graph.from_edges(4, [(0, 1), (0, 2), (2, 3)], [0, 1, 2, 1])
    order = [3, 0, 2, 1]
    second = first.induced_subgraph(order)
    relabeled = Graph.from_edges(second.n, second.edges(), [2, *second.labels[1:]])
    assert query_hash(first) == query_hash(second)
    assert query_hash(first) != query_hash(relabeled)


def test_online_history_disallows_reserved_or_previous_epoch_queries():
    source = OnlineQueries("start", None, SimpleNamespace(), {"reserved"})
    source.restore([dict(epoch=1, query_hashes=["a", "b"]), dict(epoch=2, query_hashes=["c"])])
    assert source.seen == {"reserved", "a", "b", "c"}
    with pytest.raises(ValueError, match="repeats a query"):
        source.restore([dict(epoch=1, query_hashes=["reserved"])])
    with pytest.raises(ValueError, match="repeats a query"):
        source.restore([dict(epoch=1, query_hashes=["a"]), dict(epoch=2, query_hashes=["a"])])
