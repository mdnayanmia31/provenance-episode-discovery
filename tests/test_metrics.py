import csv
import json

import numpy as np
import pytest

from provenance_bench.generator import generate
from provenance_bench.metrics import (
    BUDGETS, PILOT, check_gates, measure, read_metrics, summarize_group, write_metrics,
)
from provenance_bench.projection import extract_causal_cone
from provenance_bench.run_experiments import require_pilot, source_id
from provenance_bench.selectors import SELECTORS, select


def test_metrics_use_edge_sets_and_unreachable_sentinel(tmp_path):
    case = generate("M4", "Arch-A", 0)
    cone = extract_causal_cone(case.graph, case.sink)
    name = "NaiveLastWriter"
    order = select(case.graph, case.sink, name)
    row = measure(case, name, order, cone.ids, False)
    assert row["b_star"] == len(case.graph.events)
    assert row["reachable"] == 0
    assert all(row[f"recov_{b}"] == 0 for b in BUDGETS)
    assert row["distractor_15"] == len(set(order[:15]) - case.truth) / 15
    assert row["out_of_cone_15"] == 0
    assert row["false_incl_15"] is None
    assert row["single_agent"] == 0
    path = tmp_path / "metrics.csv"
    write_metrics(path, [row])
    assert read_metrics(path) == [row]
    with path.open() as f:
        assert next(csv.DictReader(f))["false_incl_15"] == ""


def test_control_has_no_vacuous_recovery():
    case = generate("B2", "Arch-A", 1)
    inv = case.graph.invocations[case.sink].eid
    wrong = min(case.reverted_bad)
    row = measure(case, "StaticBackwardBFS", (inv, wrong), {inv}, False)
    assert row["false_incl_15"] == row["out_of_cone_15"] == 1
    assert row["b_star"] is row["recov_15"] is row["distractor_15"] is None
    assert row["size_15"] == 2
    assert row["out_of_cone_ids"] == str(wrong)


def test_bootstrap_resamples_seed_units_and_ranks_exact_costs():
    case = generate("M1", "Arch-A", 0)
    graph = case.graph
    rows = []
    for i, cost in enumerate([7, 11, 14, 17, 61]):
        filler = [e.eid for e in graph.events if e.eid not in case.truth]
        order = filler[:cost - 7] + sorted(case.truth)
        row = measure(case, "FixedTimeWindow", order, set(order), False)
        rows.append(dict(row, seed=i, cpu_ms=float(i+1)))
    summary = summarize_group(rows)
    assert BUDGETS == (5, 10, 15, 25, 40, 60)
    assert summary["b90"] == ">60"
    assert summary["b_star"]["median"] == 14
    assert summary["b_star"]["p90"] == pytest.approx(43.4)
    assert summary["b_star"]["iqr"] == [11, 17]
    assert summary["b_star"]["compression"] == pytest.approx(43.4 / len(graph.events))
    assert summary["cpu_ms"]["median"] == 3
    assert summary["cpu_ms"]["iqr"] == [2, 4]
    assert summary["recov"]["15"]["mean"] == 3/5
    draws = np.random.default_rng(20270113).choice([1, 1, 1, 0, 0], size=(10000, 5))
    expected = np.percentile(draws.mean(axis=1), [2.5, 97.5])
    np.testing.assert_array_equal(summary["recov"]["15"]["ci95"], expected)
    assert summarize_group(rows[:-1])["b90"] == 25


def gate_rows():
    rows = []
    for arch in ("Arch-A", "Arch-B", "Arch-C"):
        for motif in ("M1", "M2", "M3", "M4", "B1", "B2"):
            for name in SELECTORS:
                for seed in range(20):
                    success = False
                    if motif == "M1":
                        success = ((name == "OllivierRicci" and seed < 7) or
                                   (name == "VersionedHubIDF" and seed < 3) or
                                   (name == "CausalBetweenness" and arch == "Arch-B" and seed < 6))
                    if motif in ("M2", "M3", "M4") and name == "VersionedHubIDF":
                        success = seed < {"M2": 7, "M3": 13, "M4": 12}[motif]
                    if motif == "M3" and name == "FixedTimeWindow":
                        success = seed < 3
                    rows.append(dict(
                        seed=seed, arch=arch, motif=motif, selector=name,
                        recov_15=int(success), b_star=30 if arch == "Arch-B" else 40,
                        false_incl_15=int(name == "CausalBackwardBFS" and seed < 10),
                        out_of_cone_15=int(name == "FixedTimeWindow" or
                                           (name == "StaticBackwardBFS" and seed < 5))))
    return rows


@pytest.mark.parametrize("gate,motif,name,field,value", [
    (1, "M1", "OllivierRicci", "recov_15", 0),
    (2, "M2", "VersionedHubIDF", "recov_15", 0),
    (3, "M3", "VersionedHubIDF", "recov_15", 0),
    (4, "M4", "NaiveLastWriter", "recov_15", 1),
    (5, "B2", "VersionedHubIDF", "false_incl_15", 1),
    (6, "M1", "StaticBackwardBFS", "out_of_cone_15", 0),
    (6, "B1", "FormanRicciF2", "out_of_cone_15", 1),
    (7, "M2", "all", "b_star", 39),
])
def test_gate_boundaries_and_single_bad_observation(gate, motif, name, field, value):
    rows = gate_rows()
    assert all(g["passed"] for g in check_gates(rows).values())
    for r in rows:
        if r["arch"] == "Arch-A" and r["motif"] == motif:
            if name == "all" or (r["selector"] == name and r["seed"] == 0):
                r[field] = value
    assert not check_gates(rows)[str(gate)]["passed"]


def test_gate_refuses_unpaired_or_repeated_seeds():
    rows = gate_rows()
    for broken in (rows[:-1], rows + [rows[0]], [dict(r, seed=r["seed"]+1000) for r in rows]):
        with pytest.raises(ValueError):
            check_gates(broken)


def test_saved_pilot_is_rechecked_against_raw_observations(tmp_path):
    rows = gate_rows()
    gates = check_gates(rows)
    assert gates["6"]["window_out_of_cone"] == 1
    assert gates["6"]["static_out_of_cone"] == .25
    path = tmp_path / "pilot_metrics.csv"
    write_metrics(path, rows)
    summary = dict(seeds=PILOT, source_id=source_id(), gates=gates)
    (tmp_path / "pilot_summary.json").write_text(json.dumps(summary))
    require_pilot(tmp_path)
    next(r for r in rows if r["selector"] == "CausalBackwardBFS")["out_of_cone_15"] = 1
    write_metrics(path, rows)
    with pytest.raises(RuntimeError, match="inconsistent gates"):
        require_pilot(tmp_path)


def test_table_reports_every_architecture_and_named_metric():
    from provenance_bench.metrics import table_latex
    group = {"recov": {"15": {"mean": .425}}, "false_incl_15": {"mean": 0.},
             "out_of_cone_15": {"mean": .75}, "cpu_ms": {"median": 2.345}}
    summary = {"architectures": {
        arch: {motif: {name: group for name in SELECTORS}
               for motif in ("M1", "M2", "M3", "M4", "B2")}
        for arch in ("Arch-A", "Arch-B", "Arch-C")}}
    table = table_latex(summary)
    for text in ("Arch-A", "Arch-B", "Arch-C", "Out-of-Cone", "42.5", "75.0",
                 "2.345", r"\toprule", r"\bottomrule"):
        assert text in table
    assert "TimeTravel" not in table
    assert table.count("OllivierRicci ") == 3


def test_raw_metadata_can_explain_the_calibrated_fan_in():
    rows = []
    for seed in range(20):
        case = generate("M2", "Arch-A", seed)
        cone = extract_causal_cone(case.graph, case.sink)
        order = select(case.graph, case.sink, "VersionedHubIDF")
        row = measure(case, "VersionedHubIDF", order, cone.ids, False)
        assert row["k_sink"] == len(case.graph.inputs[case.sink]) - 2
        assert row["n_agents"] == 9 and row["n_teams"] == 3
        assert row["n_bg"] in (54, 57, 60, 63) and row["n_post"] == 10
        rows.append(row)
    by_k = summarize_group(rows)["by_k_sink"]
    for k in ("0", "1"):
        recoveries = [r["recov_15"] for r in rows if r["k_sink"] == int(k)]
        assert by_k[k]["n"] == len(recoveries)
        assert by_k[k]["recov_15"]["mean"] == np.mean(recoveries)
