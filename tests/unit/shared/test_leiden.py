"""Leiden via graspologic-native (MIT): same shape igraph returned, no GPL dependency left."""
import pathlib

from tilellm.shared.leiden import leiden_partition


def _clique(nodes):
    return [(a, b) for i, a in enumerate(nodes) for b in nodes[i + 1:]]


def test_two_cliques_joined_by_a_weak_edge_are_two_communities():
    edges = _clique([0, 1, 2, 3]) + _clique([4, 5, 6, 7]) + [(3, 4)]
    weights = [1.0] * (len(edges) - 1) + [0.01]
    parts = leiden_partition(8, edges, weights)
    assert sorted(sorted(p) for p in parts) == [[0, 1, 2, 3], [4, 5, 6, 7]]


def test_isolated_nodes_are_singletons_and_every_node_is_assigned():
    parts = leiden_partition(5, _clique([0, 1, 2]))
    assert sorted(i for p in parts for i in p) == [0, 1, 2, 3, 4]
    assert [3] in parts and [4] in parts


def test_no_edges_and_no_nodes():
    assert leiden_partition(0, []) == []
    assert leiden_partition(2, []) == [[0], [1]]


def test_same_input_same_partition():
    edges = _clique([0, 1, 2]) + _clique([3, 4, 5]) + [(2, 3)]
    assert leiden_partition(6, edges) == leiden_partition(6, edges)


def test_no_module_imports_igraph():
    src = pathlib.Path(__file__).resolve().parents[3] / "tilellm"
    offenders = [str(p) for p in src.rglob("*.py") if "import igraph" in p.read_text(encoding="utf-8")]
    assert offenders == []
