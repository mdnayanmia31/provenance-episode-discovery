import pytest

from provenance_bench.generator import generate
from provenance_bench.projection import extract_causal_cone
from provenance_bench.selectors import (
    CAUSAL, SELECTORS, select, single_agent_history, stopping_cost,
)

NAMES = ("FixedTimeWindow", "StaticBackwardBFS", "CausalBackwardBFS",
         "VersionedHubIDF", "NaiveLastWriter", "CausalBetweenness",
         "OllivierRicci", "FormanRicciF2", "OllivierRicciAlpha0")


def test_window_is_past_only_but_can_include_unrelated_work(make_graph):
    g = make_graph([
        ("a", "p", 0, "invoke"), ("p", "s", 1, "write"),
        ("b", "sink", 2, "invoke"), ("a", "other", 2, "invoke"),
        ("s", "sink", 3, "read"), ("a", "future", 4, "invoke"),
        ("future", "s", 5, "write"),
    ], s="mutable")
    assert set(SELECTORS) == set(NAMES)
    assert set(CAUSAL) == set(NAMES[2:])
    assert select(g, "sink", "FixedTimeWindow", 15) == (4, 3, 2, 1, 0)
    assert select(g, "sink", "StaticBackwardBFS", 4) == (2, 4, 6, 5)
    for name in CAUSAL:
        assert select(g, "sink", name, 15) == (2, 4, 1, 0)
    with pytest.raises(ValueError):
        select(g, "sink", "unknown", 15)
    with pytest.raises(ValueError):
        select(g, "sink", "OllivierRicci", -1)


@pytest.mark.parametrize("name", NAMES)
def test_prefix_budget_and_termination_on_equal_time_cycle(make_graph, name):
    g = make_graph([
        ("a", "p", 0, "invoke"), ("b", "sink", 0, "invoke"),
        ("p", "sink", 1, "msg"), ("sink", "p", 1, "msg")
    ])
    order = select(g, "sink", name)
    assert set(order) == {0, 1, 2, 3}
    assert len(order) == len(set(order))
    if name != "FixedTimeWindow":
        assert order == (1, 2, 0, 3)
    for budget in range(6):
        assert select(g, "sink", name, budget) == order[:budget]


@pytest.mark.parametrize("name", NAMES[1:])
def test_partial_witness_and_stopping_position(make_graph, name):
    g = make_graph([
        ("a", "p", 0, "invoke"), ("p", "s", 0, "write"),
        ("b", "sink", 1, "invoke"), ("s", "sink", 1, "read"),
        ("a", "unrelated", 3, "invoke"),
    ], s="append")
    assert select(g, "sink", name, 3) == (2, 3, 1)
    order = select(g, "sink", name)
    assert stopping_cost(order, {1, 2, 3}, 5) == 3
    assert stopping_cost(order, {0, 1, 2, 3}, 5) == 4
    assert stopping_cost(order, {4}, 5) == 5


def test_bfs_time_order_and_idf_reader_penalty(make_graph):
    # Equal read times, two prior writers. The more recent one has many readers.
    g = make_graph([
        ("a", "p", 0, "invoke"), ("p", "x", 0, "write"),
        ("b", "q", 1, "invoke"), ("q", "y", 1, "write"),
        ("a", "other", 1, "invoke"), ("y", "other", 1, "read"),
        ("b", "sink", 2, "invoke"), ("y", "sink", 2, "read"),
        ("x", "sink", 2, "read"), ("x", "other", 3, "read"),
    ], x="mutable", y="mutable")
    assert select(g, "sink", "StaticBackwardBFS", 4) == (6, 8, 1, 0)
    assert select(g, "sink", "CausalBackwardBFS", 4) == (6, 7, 3, 2)
    assert select(g, "sink", "VersionedHubIDF", 4) == (6, 8, 1, 0)


def test_bfs_reopens_call_at_later_time(make_graph):
    g = make_graph([
        ("a", "p", 0, "invoke"), ("b", "q", 0, "invoke"),
        ("a", "sink", 0, "invoke"), ("q", "x", 1, "write"),
        ("p", "q", 2, "msg"), ("q", "sink", 3, "msg"),
        ("x", "sink", 4, "read"),
    ], x="mutable")
    assert select(g, "sink", "CausalBackwardBFS") == (2, 6, 3, 1, 5, 4, 0)


def test_geometric_priority_uses_direction_and_bridge_order(make_graph):
    g = make_graph([
        *[(f"a{i}", str(i), 0, "invoke") for i in range(6)],
        *[(str(i), str(j), 1, "msg") for i, j in [
            (0, 1), (0, 2), (1, 2), (2, 3), (4, 3), (5, 3), (5, 4),
        ]],
    ])
    for name in NAMES[5:]:
        assert select(g, "3", name, 3) == (3, 9, 2)


@pytest.mark.parametrize("motif", ["M1", "M2", "M3", "M4"])
def test_budget_determinism_and_single_actor_failure(motif):
    case = generate(motif, "Arch-A", 0)
    g, sink = case.graph, case.sink
    cone = extract_causal_cone(g, sink)
    assert not case.truth <= single_agent_history(g, sink)
    for name in NAMES:
        order = select(g, sink, name)
        assert len(order) == len(set(order)) <= len(g.events)
        if name in CAUSAL:
            assert set(order) <= cone.ids
        assert select(g, sink, name, 15) == order[:15]
        for b in (5, 10, 15, 25, 40, 60):
            assert len(order[:b]) <= b
            assert (case.truth <= set(order[:b])) == (stopping_cost(order, case.truth, len(g.events)) <= b)
        if motif == "M4" and name == "NaiveLastWriter":
            assert not case.truth <= set(order)
        elif name != "FixedTimeWindow":
            assert case.truth <= set(order)


def test_versioned_search_obeys_intermediate_call_deadline(make_graph):
    graph = make_graph([
        ("a", "origin", 0, "invoke"), ("b", "p", 0, "invoke"),
        ("c", "sink", 0, "invoke"), ("p", "sink", 1, "msg"),
        ("origin", "p", 2, "msg"), ("sink", "s", 3, "write"),
    ], s="append")
    for name in CAUSAL:
        assert select(graph, "sink", name) == (2, 3, 1)
    assert select(graph, "sink", "StaticBackwardBFS") == (2, 3, 1, 4, 0)


def test_extra_local_input_consumes_three_witnesses_before_config():
    # The pilot changed only the distribution of this input count.
    for seed in range(20):
        case = generate("M2", "Arch-A", seed)
        g = case.graph
        order = select(g, case.sink, "VersionedHubIDF")
        k = len(g.inputs[case.sink]) - 2
        if k == 0:
            assert set(order[:7]) == case.truth
        else:
            assert len(set(order[:15]) - case.truth) >= 9
            assert stopping_cost(order, case.truth, len(g.events)) >= 16
