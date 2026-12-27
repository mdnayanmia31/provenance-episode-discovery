from dataclasses import FrozenInstanceError

import pytest

from provenance_bench.models import BenchmarkInstance, ProvenanceEvent, ProvenanceGraph


def test_graph_indexes_by_id_and_orders_writes_by_time_then_id():
    modes = {"config": "mutable"}
    rows = (
        ("p", "worker", 0, "invoke"),
        ("q", "sink", 1, "invoke"),
        ("worker", "config", 3, "write"),
        ("worker", "config", 2, "write"),
        ("config", "sink", 3, "read"),
        ("worker", "config", 3, "write"),
        ("sink", "config", 4, "write"),
    )
    events = tuple(ProvenanceEvent(i, *row) for i, row in enumerate(rows))
    graph = ProvenanceGraph(events, modes)
    modes.clear()
    assert graph.modes["config"] == "mutable"
    assert graph.invocations["sink"] == events[1]
    assert graph.inputs["sink"] == (events[4],)
    assert [e.eid for e in graph.writes["config"]] == [3, 2, 5, 6]
    assert graph.horizon("sink") == 4
    case = BenchmarkInstance(graph, "sink", "M1", "Arch-A", 0, frozenset({0, 1}))
    assert case.t_sink == 4
    for obj, name in [(events[0], "src"), (graph, "events"), (case, "truth")]:
        with pytest.raises(FrozenInstanceError):
            setattr(obj, name, None)
    with pytest.raises(TypeError):
        graph.modes["config"] = "append"


@pytest.mark.parametrize("bad", [
    (2, "c", "s", 1, "write"),  # gap
    (1, "a", "c", 1, "invoke"),
    (1, "s", "uninvoked", 1, "read"),
    (1, "unknown", "s", 1, "write"),
    (1, "c", "c", 1, "msg"),
    (1, "c", "s", 0.9, "write"),
    (1, "c", "s", float("nan"), "write"),
    (1, "c", "s", -1, "write"),
    (1, "c", "s", 2, "read"),
    (1, "c", "s", 1, "other"),
    (1, "c", "x", 1, "invoke"),
])
def test_malformed_log(bad):
    with pytest.raises(ValueError):
        ProvenanceGraph((ProvenanceEvent(0, "a", "c", 1, "invoke"),
                         ProvenanceEvent(*bad)), {"s": "mutable"})


def test_unknown_state_mode_is_rejected():
    with pytest.raises(ValueError, match="storage mode"):
        ProvenanceGraph((), {"record": "immutable"})
