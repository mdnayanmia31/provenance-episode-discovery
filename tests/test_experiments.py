import json

import pytest

from provenance_bench.metrics import PILOT
from provenance_bench.run_experiments import evaluate, require_pilot, source_id, timings
from provenance_bench.selectors import SELECTORS


def test_full_run_requires_current_passing_pilot(tmp_path):
    with pytest.raises(RuntimeError, match="pilot"):
        require_pilot(tmp_path)
    path = tmp_path / "pilot_summary.json"
    report = {"seeds": list(PILOT), "source_id": source_id(),
              "gates": {str(i): {"passed": True} for i in range(1, 8)}}
    path.write_text(json.dumps(report))
    with pytest.raises(RuntimeError, match="pilot"):
        require_pilot(tmp_path)  # no raw observations
    for broken in (dict(report, source_id="stale"), dict(report, seeds=list(PILOT[:-1])),
                   dict(report, gates={}), dict(report, gates={"1": {"passed": False}})):
        path.write_text(json.dumps(broken))
        with pytest.raises(RuntimeError, match="pilot"):
            require_pilot(tmp_path)


def test_evaluate_keeps_paired_rows_and_arch_c_binding():
    rows = evaluate((0, "Arch-C", "B2"))
    assert [r["selector"] for r in rows] == list(SELECTORS)
    assert all(r["arch"] == "Arch-C" and r["cpu_ms"] is None for r in rows)
    assert all(r["false_incl_15"] == 0 for r in rows
               if r["selector"] in ("OllivierRicci", "CausalBetweenness", "FormanRicciF2"))


def test_timings_use_fresh_queries_with_single_thread_affinity():
    import os
    cpus = os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else None
    measurements = timings((0,), ("Arch-A",), ("B1",), names=("VersionedHubIDF",))
    assert list(measurements) == [(0, "Arch-A", "B1", "VersionedHubIDF")]
    assert min(measurements.values()) > 0
    if cpus is not None:
        assert os.sched_getaffinity(0) == cpus


def test_both_modes_are_exclusive_and_full_never_bypasses_pilot(tmp_path, monkeypatch):
    import sys
    from provenance_bench.run_experiments import main

    monkeypatch.chdir(tmp_path)
    for args in ([], ["--full", "--pilot"], ["--pilot", "--workers", "0"]):
        monkeypatch.setattr(sys, "argv", ["benchmark", *args])
        with pytest.raises(SystemExit) as error:
            main()
        assert error.value.code == 2
    monkeypatch.setattr(sys, "argv", ["benchmark", "--full"])
    with pytest.raises(RuntimeError, match="pilot"):
        main()
    assert not list((tmp_path / "results").iterdir())
