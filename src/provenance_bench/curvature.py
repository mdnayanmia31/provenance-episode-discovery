"""Edge scores on the simple, undirected call graph."""

from functools import lru_cache
import warnings

import networkx as nx
import numpy as np
from scipy.optimize import OptimizeWarning, linprog


def walk(graph: nx.Graph, u, alpha: float):
    """Return the center-first support and lazy walk probabilities at u."""
    if not 0 <= alpha < 1:
        raise ValueError("alpha must be in [0, 1)")
    nodes = [u, *sorted(graph[u])]
    degree = len(nodes) - 1
    if not degree:
        return nodes, np.ones(1)
    mass = np.full(degree + 1, (1 - alpha) / degree)
    mass[0] = alpha
    return nodes, mass


@lru_cache(maxsize=256)
def marginal_matrix(m: int, n: int) -> np.ndarray:
    """Map a row-major coupling to all row sums and the first n-1 column sums."""
    matrix = np.zeros((m + n - 1, m * n))
    for i in range(m):
        matrix[i, i*n:(i+1)*n] = 1
    # Total mass fixes the final column, so its equation would be redundant.
    for j in range(n - 1):
        matrix[m + j, j::n] = 1
    matrix.setflags(write=False)
    return matrix


def _transport(left, right, distances):
    x, a = left
    y, b = right
    cost = np.array([[distances[i][j] for j in y] for i in x], dtype=float)
    with warnings.catch_warnings():
        # SciPy passes the native thread setting through to HiGHS.
        warnings.filterwarnings("ignore", "Unrecognized options detected: .*threads",
                                OptimizeWarning)
        result = linprog(cost.ravel(), A_eq=marginal_matrix(len(a), len(b)),
                         b_eq=np.concatenate((a, b[:-1])), bounds=(0.0, None),
                         method="highs", options={"threads": 1})
    if not result.success:
        raise RuntimeError(f"transport LP failed: {result.message}")
    return result.fun


def ollivier_ricci(graph: nx.Graph, u, v, alpha: float = 0.5) -> float:
    """Compute curvature for an edge of unit length."""
    if u == v or not graph.has_edge(u, v):
        raise ValueError("expected adjacent, distinct endpoints")
    distances = dict(nx.all_pairs_shortest_path_length(graph))
    return 1 - _transport(walk(graph, u, alpha), walk(graph, v, alpha), distances)


def edge_curvatures(graph: nx.Graph, alpha: float) -> dict:
    """Share BFS distances and walk measures across the LPs for one query."""
    distances = dict(nx.all_pairs_shortest_path_length(graph))
    walks = {u: walk(graph, u, alpha) for u in graph}
    return {(u, v): 1 - _transport(walks[u], walks[v], distances)
            for u, v in graph.edges}


def forman(graph: nx.Graph, u, v) -> tuple[int, int]:
    """Return degree-only and triangle-augmented Forman curvature."""
    f1 = 4 - len(graph[u]) - len(graph[v])
    return f1, f1 + 3 * len(graph[u].keys() & graph[v].keys())


def betweenness(graph: nx.Graph) -> dict:
    return nx.edge_betweenness_centrality(graph, normalized=True)
