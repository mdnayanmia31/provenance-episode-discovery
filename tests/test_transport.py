import networkx as nx
import numpy as np
import pytest

from provenance_bench.curvature import (
    betweenness, edge_curvatures, marginal_matrix, ollivier_ricci, walk,
)


def test_row_major_transport_and_redundant_last_marginal():
    rng = np.random.default_rng(42)
    for m in range(1, 7):
        for n in range(1, 7):
            p = rng.random((m, n))
            p /= p.sum()
            a = marginal_matrix(m, n)
            assert a.shape == (m+n-1, m*n)
            assert np.linalg.matrix_rank(a) == m+n-1
            rhs = a @ p.ravel()
            np.testing.assert_allclose(rhs[:m], p.sum(axis=1))
            np.testing.assert_allclose(rhs[m:], p.sum(axis=0)[:-1])
            assert 1 - sum(rhs[m:]) == pytest.approx(p[:, -1].sum())


def test_walk_support_keeps_nonlazy_center_and_isolate():
    graph = nx.Graph([(4, 2), (4, 1)])
    graph.add_node(0)
    support, p = walk(graph, 4, 0)
    assert support == [4, 1, 2]
    np.testing.assert_array_equal(p, [0, 0.5, 0.5])
    support, p = walk(graph, 0, 0.5)
    assert support == [0]
    np.testing.assert_array_equal(p, [1])
    for alpha in [-0.1, 1, float("nan")]:
        with pytest.raises(ValueError):
            walk(graph, 4, alpha)
    with pytest.raises(ValueError):
        ollivier_ricci(graph, 1, 2)


def test_disconnected_projection_includes_isolates_in_normalization():
    graph = nx.path_graph(3)
    graph.add_node(3)
    assert betweenness(graph) == pytest.approx({(0, 1): 1/3, (1, 2): 1/3})
    assert edge_curvatures(graph, 0.5) == pytest.approx({(0, 1): 0.5, (1, 2): 0.5})


def test_triangle_alone_does_not_guarantee_positive_curvature():
    g = nx.complete_graph(3)
    g.add_edges_from((0, i) for i in range(3, 7))
    g.add_edges_from((1, i) for i in range(7, 11))
    for u, v in [(0, 1), (1, 0)]:
        assert ollivier_ricci(g, u, v) == pytest.approx(-5/12, abs=1e-9)
