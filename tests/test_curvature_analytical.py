import networkx as nx
import numpy as np
import pytest

from provenance_bench.curvature import forman, ollivier_ricci


@pytest.mark.parametrize("graph,edge,expected", [
    (nx.complete_graph(3), (0, 1), (3/4, 1/2, 0, 3)),
    (nx.star_graph(4), (0, 1), (1/4, 0, -1, -1)),
    (nx.star_graph(5), (0, 1), (1/5, 0, -2, -2)),
    (None, (0, 1), None),  # general star family
    (nx.barbell_graph(3, 0), (2, 3), (-1/3, -2/3, -2, -2)),
    (nx.barbell_graph(3, 0), (0, 1), (3/4, 1/2, 0, 3)),
    (nx.barbell_graph(3, 0), (0, 2), (5/12, 1/3, -1, 2)),
    (nx.barbell_graph(4, 0), (3, 4), (-1/2, -1, -4, -4)),
    (nx.barbell_graph(4, 0), (0, 1), (2/3, 2/3, -2, 4)),
    (nx.barbell_graph(4, 0), (0, 3), (5/12, 1/2, -3, 3)),
], ids=["triangle", "star4", "star5", "star-d", "b3-bridge", "b3-far",
        "b3-head", "b4-bridge", "b4-far", "b4-head"])
def test_oracles(graph, edge, expected):
    def check(g, target):
        actual = (ollivier_ricci(g, *edge), ollivier_ricci(g, *edge, alpha=0),
                  *forman(g, *edge))
        np.testing.assert_allclose(actual, target, rtol=0, atol=1e-9)

    if graph is None:
        for d in range(2, 21):
            check(nx.star_graph(d), (1/d, 0, 3-d, 3-d))
    else:
        check(graph, expected)
