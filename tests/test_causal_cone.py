import networkx as nx
import pytest

from provenance_bench.projection import extract_causal_cone, project_call_graph


def test_read_time_is_stricter_than_sink_horizon(make_graph):
    graph = make_graph([
        ("a", "early", 0, "invoke"),
        ("early", "s", 1, "write"),
        ("b", "sink", 2, "invoke"),
        ("s", "sink", 3, "read"),
        ("a", "late", 4, "invoke"),
        ("late", "s", 5, "write"),
        ("sink", "out", 6, "write"),
        ("a", "future", 7, "invoke"),
        ("future", "s", 8, "write"),
    ], s="mutable", out="append")
    cone = extract_causal_cone(graph, "sink")
    assert cone.upper == {"sink": 6, "early": 1}
    assert cone.ids == {0, 1, 2, 3}
    calls = project_call_graph(graph, cone)
    assert set(calls.directed.edges) == {("early", "sink")}
    assert set(calls.sym.neighbors("sink")) == {"early"}
    assert calls.witnesses == {("early", "sink"): (3, 1, 0)}


def test_later_bound_reopens_call_and_source_timestamp_decides_witness(make_graph):
    graph = make_graph([
        ("a", "p", 0, "invoke"),
        ("b", "q", 0, "invoke"),
        ("b", "r", 0, "invoke"),
        ("a", "sink", 0, "invoke"),
        ("q", "x", 1, "write"),
        ("p", "q", 2, "msg"),
        ("q", "r", 3, "msg"),
        ("r", "sink", 4, "msg"),
        ("x", "sink", 5, "read"),
        ("p", "q", 4, "msg"),  # after both departures of q
    ], x="mutable")
    cone = extract_causal_cone(graph, "sink")
    assert cone.upper == {"sink": 5, "q": 3, "p": 2, "r": 4}
    assert cone.ids == set(range(9))
    calls = project_call_graph(graph, cone)
    assert calls.witnesses == {("p", "q"): (5, 0), ("q", "r"): (6, 1),
                               ("r", "sink"): (7, 2), ("q", "sink"): (8, 4, 1)}
    assert nx.triangles(calls.sym, "sink") == 1


@pytest.mark.parametrize("mode,bound,old", [
    ("mutable", False, True), ("mutable", True, False), ("append", True, True)
])
def test_version_binding_changes_edges_and_keeps_all_cone_nodes(make_graph, mode, bound, old):
    graph = make_graph([
        ("a", "old", 0, "invoke"),
        ("a", "new", 1, "invoke"),
        ("a", "sink", 1, "invoke"),
        ("old", "s", 2, "write"),
        ("new", "s", 2, "write"),
        ("s", "sink", 2, "read"),
        ("s", "sink", 4, "read"),
    ], s=mode)
    cone = extract_causal_cone(graph, "sink")
    assert cone.ids == set(range(7))
    p = project_call_graph(graph, cone, version_bound=bound)
    assert set(p.directed) == set(p.sym) == {"old", "new", "sink"}
    assert p.directed.has_edge("old", "sink") == old
    assert p.witnesses["new", "sink"] == (5, 4, 1)
    assert all(set(ids) <= cone.ids for ids in p.witnesses.values())


def test_canonical_prefers_latest_source_then_earliest_consumer_then_highest_id(make_graph):
    graph = make_graph([
        ("a", "p", 0, "invoke"),
        ("a", "sink", 0, "invoke"),
        ("p", "sink", 1, "msg"),
        ("p", "s", 2, "write"),
        ("p", "s", 2, "write"),
        ("s", "sink", 4, "read"),
        ("p", "t", 2, "write"),
        ("t", "sink", 5, "read"),
        ("s", "sink", 6, "read"),
    ], s="append", t="append")
    p = project_call_graph(graph, extract_causal_cone(graph, "sink"))
    assert p.witnesses == {("p", "sink"): (5, 4, 0)}


def test_simultaneous_cycle_and_self_read_terminate_without_self_projection(make_graph):
    graph = make_graph([
        ("a", "p", 0, "invoke"),
        ("b", "sink", 0, "invoke"),
        ("p", "sink", 1, "msg"),
        ("sink", "p", 1, "msg"),
        ("p", "s", 1, "write"),
        ("s", "p", 1, "read"),
    ], s="mutable")
    cone = extract_causal_cone(graph, "sink")
    assert cone.ids == set(range(6))
    p = project_call_graph(graph, cone)
    assert p.witnesses == {("p", "sink"): (2, 0), ("sink", "p"): (3, 1)}
    assert p.sym.number_of_edges() == 1


def test_empty_history_has_no_predecessor(make_graph):
    g = make_graph([("a", "sink", 0, "invoke"), ("x", "sink", 1, "read")],
                   x="append")
    cone = extract_causal_cone(g, "sink")
    assert cone.ids == {0}
    assert not project_call_graph(g, cone).witnesses
