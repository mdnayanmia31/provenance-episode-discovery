"""Seed-level scores, paired resampling, and the pilot decision rule."""

import csv
from collections import defaultdict
from functools import lru_cache
from itertools import product
from statistics import median

import numpy as np

from .generator import ARCHITECTURES, MOTIFS
from .selectors import CAUSAL, SELECTORS, stopping_cost

BUDGETS = (5, 10, 15, 25, 40, 60)
PILOT = tuple(range(20))
FULL = tuple(range(1000, 1200))
BOOTSTRAP_SEED = 20270113
RESAMPLES = 10_000


def _ids(values):
    return " ".join(map(str, values))


def measure(case, selector, order, cone_ids, single_agent):
    """Score one full insertion order. Benign runs have no recovery target."""
    target = case.truth
    ep = set(order[:15])
    outside = ep - cone_ids
    total = len(case.graph.events)
    calls = case.graph.invocations
    agents = {e.src for e in calls.values()}
    row = dict(
        seed=case.seed, arch=case.arch, motif=case.motif, selector=selector,
        n_events=total, n_cone=len(cone_ids), n_truth=len(target),
        n_agents=len(agents), n_teams=len({a.rpartition("_")[0] for a in agents}),
        n_bg=sum(c.startswith("bg_") for c in calls),
        n_post=sum(c.startswith("post_") for c in calls),
        k_sink=sum(e.src.startswith("s_") for e in case.graph.inputs[case.sink]),
        truth_ids=_ids(sorted(target)), forbidden_ids=_ids(sorted(case.reverted_bad)),
        prefix_ids=_ids(order[:max(BUDGETS)]), out_of_cone_ids=_ids(sorted(outside)),
        single_agent=int(single_agent) if target else None,
        reachable=int(target.issubset(order)) if target else None,
        b_star=stopping_cost(order, target, total) if target else None,
        distractor_15=len(ep - target) / max(1, len(ep)) if target else None,
        false_incl_15=int(bool(ep & case.reverted_bad)) if case.reverted_bad else None,
        out_of_cone_15=int(bool(outside)), cpu_ms=None,
    )
    for b in BUDGETS:
        row[f"size_{b}"] = len(order[:b])
        row[f"recov_{b}"] = int(target.issubset(order[:b])) if target else None
    return row


def write_metrics(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_metrics(path):
    def parse(key, value):
        if key in ("arch", "motif", "selector") or key.endswith("_ids"):
            return value
        if not value:
            return None
        if key in ("cpu_ms", "distractor_15"):
            return float(value)
        return int(value)

    with path.open(newline="") as f:
        return [{k: parse(k, v) for k, v in row.items()} for row in csv.DictReader(f)]


def group_rows(rows, seeds):
    """Reject missing cells and duplicate or mispaired seed observations."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["arch"], row["motif"], row["selector"]].append(row)
    if set(groups) != set(product(ARCHITECTURES, MOTIFS, SELECTORS)):
        raise ValueError("incomplete architecture, motif or selector grid")
    for key, group in groups.items():
        group.sort(key=lambda r: r["seed"])
        if tuple(r["seed"] for r in group) != seeds:
            raise ValueError(f"unexpected seed set for {key}")
    return groups


@lru_cache(maxsize=4)
def bootstrap_indices(n):
    # Using the same draws preserves pairing across selectors and architectures.
    return np.random.default_rng(BOOTSTRAP_SEED).integers(n, size=(RESAMPLES, n))


def interval(values, statistic=np.mean):
    values = np.asarray(values)
    if np.all(values == values[0]):
        return [float(values[0])] * 2
    draws = values[bootstrap_indices(len(values))]
    return np.percentile(statistic(draws, axis=1), [2.5, 97.5]).tolist()


def _mean(values):
    return {"mean": float(np.mean(values)), "ci95": interval(values)}


def _quartiles(values):
    lo, mid, hi = np.percentile(values, [25, 50, 75])
    return {"median": float(mid), "iqr": [float(lo), float(hi)],
            "median_ci95": interval(values, np.median)}


def summarize_group(rows):
    def column(key):
        return [r[key] for r in rows if r[key] is not None]

    result = {"n": len(rows), "out_of_cone_15": _mean(column("out_of_cone_15"))}
    if column("cpu_ms"):
        ms = column("cpu_ms")
        result["cpu_ms"] = {"n": len(ms), **_quartiles(ms)}
    if column("false_incl_15"):
        result["false_incl_15"] = _mean(column("false_incl_15"))
    if not column("b_star"):
        result["sizes"] = {str(b): _quartiles(column(f"size_{b}")) for b in BUDGETS}
        return result

    recovery = {str(b): _mean(column(f"recov_{b}")) for b in BUDGETS}
    result["recov"] = recovery
    result["b90"] = next((b for b in BUDGETS if recovery[str(b)]["mean"] >= .90), ">60")
    costs = column("b_star")
    p90 = float(np.percentile(costs, 90))
    result["b_star"] = {
        **_quartiles(costs), "p90": p90,
        "compression": float(p90 / np.mean(column("n_events"))),
        "unreached": len(rows) - sum(column("reachable")),
    }
    result["distractor_15"] = _mean(column("distractor_15"))
    result["single_agent"] = _mean(column("single_agent"))
    if rows[0]["motif"] == "M2":
        result["by_k_sink"] = {}
        for k in sorted(set(column("k_sink"))):
            subset = [r["recov_15"] for r in rows if r["k_sink"] == k]
            result["by_k_sink"][str(k)] = {"n": len(subset), "recov_15": _mean(subset)}
    return result


def summarize(rows, seeds):
    groups = group_rows(rows, seeds)
    by_arch = {}
    for arch in ARCHITECTURES:
        by_arch[arch] = {"version_bound": arch == "Arch-C"}
        for motif in MOTIFS:
            by_arch[arch][motif] = {
                name: summarize_group(groups[arch, motif, name]) for name in SELECTORS
            }
    return dict(n_seeds=len(seeds), seeds=list(seeds), budgets=list(BUDGETS),
                bootstrap=dict(seed=BOOTSTRAP_SEED, resamples=RESAMPLES, level=.95),
                architectures=by_arch)


def check_gates(rows):
    """Evaluate thresholds as counts, avoiding subtraction of rounded rates."""
    groups = group_rows(rows, PILOT)
    n = len(PILOT)
    bfs, idf, orc = "CausalBackwardBFS", "VersionedHubIDF", "OllivierRicci"

    def count(motif, name, field="recov_15", arch="Arch-A"):
        return sum(r[field] for r in groups[arch, motif, name])

    def cost(arch, name):
        return median(r["b_star"] for r in groups[arch, "M2", name])

    def gate(ok, **details):
        return {"passed": bool(ok), **details}

    bridge = count("M1", orc)
    d1 = bridge - count("M1", bfs)
    d2 = bridge - count("M1", idf)
    hub = count("M2", idf)
    d3 = hub - count("M2", orc)
    d4 = hub - count("M2", bfs)
    delayed = count("M3", idf)
    window = count("M3", "FixedTimeWindow")
    ledger = count("M4", idf)
    naive = count("M4", "NaiveLastWriter")
    fp = count("B2", idf, "false_incl_15")
    fp_bfs = count("B2", bfs, "false_incl_15")
    static = count("M1", "StaticBackwardBFS", "out_of_cone_15")
    violations = sum(r["out_of_cone_15"] for r in rows if r["selector"] in CAUSAL)
    lift = count("M1", "CausalBetweenness", arch="Arch-B") - count("M1", "CausalBetweenness")
    savings = {name: 1 - cost("Arch-B", name)/cost("Arch-A", name) for name in (bfs, orc)}
    return {
        "1": gate(100*d1 >= 35*n and 100*d2 >= 20*n, orc_minus_bfs=d1/n, orc_minus_idf=d2/n),
        "2": gate(100*d3 >= 35*n and 100*d4 >= 35*n, idf_minus_orc=d3/n, idf_minus_bfs=d4/n),
        "3": gate(100*delayed >= 65*n and 100*window <= 15*n, idf=delayed/n, window=window/n),
        "4": gate(100*(ledger-naive) >= 60*n and naive == 0, idf=ledger/n, naive=naive/n),
        "5": gate(fp == 0 and 100*fp_bfs >= 50*n, idf_false_incl=fp/n, bfs_false_incl=fp_bfs/n),
        "6": gate(100*static >= 25*n and violations == 0, static_out_of_cone=static/n,
                  window_out_of_cone=count("M1", "FixedTimeWindow", "out_of_cone_15")/n,
                  causal_violations=violations),
        "7": gate(100*lift >= 30*n and max(savings.values()) >= .25,
                  betweenness_lift=lift/n, median_reduction=savings),
    }


def table_latex(summary):
    """Recovery and control rates are percentages. Latency is measured on M1."""
    lines = [
        r"\begin{tabular}{@{}lrrrrrrr@{}}", r"\toprule",
        r"Selector & M1 & M2 & M3 & M4 & B2 FalseIncl & Out-of-Cone & CPU ms \\",
    ]
    for arch, data in summary["architectures"].items():
        lines.extend([r"\midrule", rf"\multicolumn{{8}}{{@{{}}l}}{{\textit{{{arch}}}}} \\"])
        for name in SELECTORS:
            rates = [data[m][name]["recov"]["15"]["mean"] for m in MOTIFS[:4]]
            rates += [data["B2"][name]["false_incl_15"]["mean"],
                      data["M1"][name]["out_of_cone_15"]["mean"]]
            ms = data["M1"][name]["cpu_ms"]["median"]
            cells = [name, *(f"{v*100:.1f}" for v in rates), f"{ms:.3f}"]
            lines.append(" & ".join(cells) + r" \\")
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}", ""])
