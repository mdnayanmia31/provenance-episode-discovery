"""Run the calibration and held-out experiments from the project root."""

import argparse
import hashlib
import json
import os
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from itertools import product
from pathlib import Path

from .generator import ARCHITECTURES, MOTIFS, generate
from .metrics import (
    FULL, PILOT, check_gates, measure, read_metrics, summarize, table_latex, write_metrics,
)
from .projection import extract_causal_cone
from .selectors import SELECTORS, select, single_agent_history

RESULTS = Path("results")
WARMUPS = 3
TIMED = FULL[:50]


def source_id():
    """Invalidate pilot results after any change to generation or evaluation."""
    digest = hashlib.sha256()
    for name in ("models", "curvature", "projection", "generator", "selectors",
                 "metrics", "run_experiments"):
        digest.update(Path(__file__).with_name(name + ".py").read_bytes())
    return digest.hexdigest()


def require_pilot(directory):
    """Recompute the gates from a complete saved pilot before touching full seeds."""
    try:
        report = json.loads((directory / "pilot_summary.json").read_text())
        if report["source_id"] != source_id() or report["seeds"] != list(PILOT):
            raise ValueError("pilot settings changed")
        gates = check_gates(read_metrics(directory / "pilot_metrics.csv"))
        if gates != report["gates"] or not all(g["passed"] for g in gates.values()):
            raise ValueError("failed or inconsistent gates")
    except (OSError, KeyError, ValueError) as exc:
        raise RuntimeError(f"run --pilot successfully first ({exc})") from exc


def evaluate(job):
    seed, arch, motif = job
    case = generate(motif, arch, seed)
    graph, sink = case.graph, case.sink
    cone = extract_causal_cone(graph, sink)
    single = bool(case.truth) and case.truth <= single_agent_history(graph, sink)
    if single or not (case.truth | case.reverted_bad) <= cone.ids:
        raise ValueError(f"invalid ground truth for {job}")
    rows = []
    for name in SELECTORS:
        order = select(graph, sink, name, version_bound=arch == "Arch-C")
        rows.append(measure(case, name, order, cone.ids, single))
    return rows


def timings(seeds=TIMED, architectures=ARCHITECTURES, motifs=("M1", "B1"), *, names=SELECTORS):
    """Time fresh queries on prebuilt event logs after the worker pool exits."""
    cpus = os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else None
    elapsed = {}
    try:
        if cpus:
            os.sched_setaffinity(0, {min(cpus)})
        for arch, motif in product(architectures, motifs):
            cases = [generate(motif, arch, seed) for seed in seeds]
            for name in names:
                for i in range(WARMUPS):
                    case = cases[i % len(cases)]
                    select(case.graph, case.sink, name, 15, version_bound=arch == "Arch-C")
                for case in cases:
                    start = time.perf_counter()
                    select(case.graph, case.sink, name, 15, version_bound=arch == "Arch-C")
                    ms = (time.perf_counter() - start) * 1000.0
                    elapsed[case.seed, arch, motif, name] = ms
            print(f"Timed {arch} {motif}", flush=True)
    finally:
        if cpus:
            os.sched_setaffinity(0, cpus)
    return elapsed


def run(pilot, workers):
    RESULTS.mkdir(exist_ok=True)
    if not pilot:
        require_pilot(RESULTS)
    seeds = PILOT if pilot else FULL
    stamp = source_id()
    label = "pilot" if pilot else "full"
    jobs = list(product(seeds, ARCHITECTURES, MOTIFS))
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, chunk in enumerate(pool.map(evaluate, jobs), 1):
            rows.extend(chunk)
            if i % 90 == 0 or i == len(jobs):
                print(f"{label}: {i}/{len(jobs)} logs", flush=True)
    if not pilot:
        print("Starting sequential timing", flush=True)
        times = timings()
        for row in rows:
            key = row["seed"], row["arch"], row["motif"], row["selector"]
            row["cpu_ms"] = times.get(key)

    if source_id() != stamp:
        raise RuntimeError("benchmark code changed during the run")
    path = RESULTS / ("pilot_metrics.csv" if pilot else "metrics.csv")
    write_metrics(path, rows)
    rows = read_metrics(path)
    report = summarize(rows, seeds)
    report["source_id"] = stamp
    report["environment"] = {
        "python": platform.python_version(),
        **{name: version(name) for name in ("numpy", "scipy", "networkx")},
    }
    if pilot:
        report["gates"] = check_gates(rows)
    else:
        report["timing"] = dict(seeds=list(TIMED), warmups=WARMUPS, workers=1,
                                budget=15, motifs=["M1", "B1"],
                                pinned=hasattr(os, "sched_setaffinity"))
        (RESULTS / "table1.tex").write_text(table_latex(report))
    output = RESULTS / f"{label}_summary.json"
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if pilot:
        for key, gate in report["gates"].items():
            status = "PASS" if gate["passed"] else "FAIL"
            print(f"Gate {key} {status} {gate}")
        if not all(g["passed"] for g in report["gates"].values()):
            raise SystemExit("Pilot failed. Full sweep blocked.")
    print(f"Saved {path} and {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pilot", action="store_true")
    mode.add_argument("--full", action="store_true")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1),
                        help="CPU workers for scoring only")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    run(args.pilot, args.workers)


if __name__ == "__main__":
    main()
