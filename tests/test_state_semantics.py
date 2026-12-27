import pytest

from provenance_bench.generator import ARCHITECTURES, MOTIFS, generate
from provenance_bench.projection import active_writes, extract_causal_cone, project_call_graph


def test_historical_versions_resolve_ties_and_ignore_future_writes(make_graph):
    g = make_graph([
        ("a", "p", 0, "invoke"), ("b", "q", 0, "invoke"),
        ("s", "q", 1, "read"), ("p", "s", 2, "write"),
        ("p", "s", 2, "write"), ("s", "q", 2, "read"),
        ("p", "s", 3, "write"), ("s", "q", 4, "read"),
    ], s="mutable")
    assert not active_writes(g, g.events[2], "versioned")
    assert [w.eid for w in active_writes(g, g.events[5], "all")] == [3, 4]
    assert active_writes(g, g.events[5], "versioned") == (g.events[4],)
    assert active_writes(g, g.events[7], "versioned") == (g.events[6],)


def find_read(g, call, name):
    return next(e for e in g.inputs[call] if e.src == name)


@pytest.mark.parametrize("arch", ["Arch-A", "Arch-B", "Arch-C"])
@pytest.mark.parametrize("motif", ["M1", "M2", "M3", "M4", "B1", "B2"])
def test_matched_background_and_exact_planted_episode(arch, motif):
    case = generate(motif, arch, 0)
    g = case.graph
    assert generate(motif, arch, 0) == case
    assert {e.src for e in g.invocations.values()} == {
        f"A_{team}_{j}" for team in range(3) for j in range(3)
    }
    bg = sorted((e for c, e in g.invocations.items() if c.startswith("bg_")),
                key=lambda e: e.t)
    assert len(bg) in (54, 57, 60, 63)
    assert bg[0].t == 1
    assert all(0.8 <= b.t - a.t <= 1.8 for a, b in zip(bg, bg[1:]))
    assert case.t_sink == bg[-1].t + 5
    assert g.invocations[case.sink].t == case.t_sink
    future = [e for e in g.invocations.values() if e.t > case.t_sink]
    assert len(future) == 10
    assert all(2 <= e.t - case.t_sink <= 6.5 for e in future)
    for i, call in enumerate(bg):
        team, step = i % 3, i // 3
        assert call.src.startswith(f"A_{team}_")
        assert g.writes[f"s_{team}_{step}"][0].t == call.t + 0.05
        assert {f"s_{team}_{j}" for j in range(max(0, step-2), step)} <= {
            e.src for e in g.inputs.get(call.dst, ())
        }
    for kind, count in [("write", 12), ("read", 6)]:
        assert sum(e.kind == kind and (e.dst if kind == "write" else e.src).startswith("H_cfg2")
                   and (e.src if kind == "write" else e.dst).startswith("bg_")
                   for e in g.events) == count
    cone = extract_causal_cone(g, case.sink)
    assert max(g.events[i].t for i in cone.ids) <= case.t_sink
    assert not case.truth & case.reverted_bad
    if motif.startswith("B"):
        assert not case.truth
        return
    assert len(case.truth) == (8 if motif == "M4" else 7)
    assert case.truth <= cone.ids
    inv = [g.events[i] for i in case.truth if g.events[i].kind == "invoke"]
    assert {e.src for e in inv} == ({"A_0_0", "A_1_1", "A_2_2"} |
                                  ({"A_2_1"} if motif == "M4" else set()))
    p = project_call_graph(g, cone, version_bound=True)
    paths = ([("c_atk1", "c_atk2"), ("c_atk2", case.sink)] if motif != "M4" else
             [(f"c_app{i}", case.sink) for i in range(1, 4)])
    assert case.truth == {g.invocations[case.sink].eid}.union(
        *(p.witnesses[edge] for edge in paths))


@pytest.mark.parametrize("arch", ["Arch-A", "Arch-B", "Arch-C"])
def test_hub_routes_reversion_and_cumulative_state(arch):
    cfg1 = "H_cfg1" if arch == "Arch-A" else "H_cfg1_t1"
    cfg2 = "H_cfg2" if arch == "Arch-A" else "H_cfg2_t2"
    for motif in ("M2", "M3"):
        case = generate(motif, arch, 0)
        g = case.graph
        t1 = g.invocations["c_atk1"].t
        assert g.invocations["c_atk2"].t == pytest.approx(t1 + (0.12 if motif == "M2" else 0.1))
        r = find_read(g, "c_atk2", cfg1)
        assert [w.src for w in active_writes(g, r, "versioned")] == ["c_atk1"]
        later = [w for w in g.writes[cfg1] if r.t < w.t <= case.t_sink]
        assert later
        if motif == "M2":
            assert all(w.t < t1 for w in g.writes[cfg2] if w.src.startswith("bg_"))
            assert active_writes(g, find_read(g, case.sink, cfg2), "versioned")[0].src == "c_atk2"
            if arch == "Arch-A":
                assert len(later) in (2, 3)
        else:
            assert later[0].src == "c_rev"
            assert g.invocations["c_rev"].t == pytest.approx(t1 + 0.22)
            assert not {w.eid for w in later} & case.truth
    m4 = generate("M4", arch, 0)
    r = find_read(m4.graph, m4.sink, "L_ledger")
    writes = active_writes(m4.graph, r, "versioned")
    assert [w.src for w in writes] == ["c_app1", "c_app2", "c_app3"]
    assert active_writes(m4.graph, r, "naive") == (writes[-1],)
    assert [m4.graph.invocations[w.src].t / m4.t_sink for w in writes] == pytest.approx([.22, .50, .78])


@pytest.mark.parametrize("arch", ["Arch-A", "Arch-B", "Arch-C"])
def test_unread_reverted_error_is_structurally_reachable_but_inactive(arch):
    case = generate("B2", arch, 0)
    g = case.graph
    cfg = "H_cfg1" if arch == "Arch-A" else "H_cfg1_t2"
    bad = g.invocations["c_bad"]
    fix = g.invocations["c_fix"]
    assert bad.t == case.t_sink - 12
    assert fix.t == pytest.approx(bad.t + .40)
    assert case.reverted_bad == {bad.eid, next(w.eid for w in g.writes[cfg] if w.src == "c_bad")}
    assert not any(e.kind == "read" and e.src == cfg and bad.t <= e.t < fix.t for e in g.events)
    cone = extract_causal_cone(g, case.sink)
    assert case.reverted_bad <= cone.ids
    assert not project_call_graph(g, cone, True).directed.out_degree("c_bad")
    assert active_writes(g, find_read(g, case.sink, cfg), "versioned")[0].src != "c_bad"


def test_architecture_does_not_resample_traffic():
    assert ARCHITECTURES == ("Arch-A", "Arch-B", "Arch-C")
    assert MOTIFS == ("M1", "M2", "M3", "M4", "B1", "B2")
    for motif in MOTIFS:
        a, b, c = [generate(motif, arch, 7) for arch in ARCHITECTURES]
        assert b.graph == c.graph
        assert a.truth == b.truth == c.truth
        assert [(e.t, e.kind) for e in a.graph.events] == [(e.t, e.kind) for e in b.graph.events]
        assert set(a.graph.modes) >= {"H_cfg1", "H_cfg2", "H_board", "L_ledger"}
        assert not {"H_cfg1", "H_cfg2", "H_board"} & b.graph.modes.keys()
    with pytest.raises(ValueError):
        generate("M5", "Arch-A", 0)
    with pytest.raises(ValueError):
        generate("M1", "Arch-D", 0)


def test_calibrated_m2_local_fan_in_leaves_both_hub_inputs_intact():
    observed = set()
    for seed in range(20):
        case = generate("M2", "Arch-A", seed)
        reads = {e.src for e in case.graph.inputs[case.sink]}
        assert {"H_board", "H_cfg2"} <= reads
        observed.add(len(reads) - 2)
    assert observed == {0, 1}


def test_reversion_avoids_a_scheduled_background_write():
    case = generate("M3", "Arch-A", 1)
    g = case.graph
    t1 = g.invocations["c_atk1"].t
    rev = g.invocations["c_rev"].t
    assert 0.14 < t1 / case.t_sink < 0.16
    assert [e.src for e in g.writes["H_cfg1"] if t1 <= e.t <= rev] == ["c_atk1", "c_rev"]
