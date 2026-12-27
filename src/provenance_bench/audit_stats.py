"""Paired comparisons from the raw held-out observations."""

import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, wilcoxon

from .metrics import FULL, bootstrap_indices, group_rows, interval, read_metrics
from .run_experiments import TIMED


def wilson(values):
    """A score interval remains informative for zero or perfect recovery."""
    result = binomtest(int(sum(values)), len(values)).proportion_ci(method="wilson")
    return [float(result.low), float(result.high)]


def _paired(left, right):
    a, b = np.asarray(left), np.asarray(right)
    if a.ndim != 1 or a.shape != b.shape or not a.size:
        raise ValueError("expected nonempty paired samples of equal length")
    return a, b


def binary_pair(left, right):
    x, y = _paired(left, right)
    delta = x.astype(int) - y.astype(int)
    b, c = int(sum(delta > 0)), int(sum(delta < 0))
    p = binomtest(b, b + c).pvalue if b + c else 1.0
    return dict(test="McNemar exact", n=len(delta), left_only=b, right_only=c,
                delta=float(delta.mean()), ci95=interval(delta), p=float(p),
                left_wilson=wilson(left), right_wilson=wilson(right))


def median_pair(left, right):
    """Bootstrap the difference of medians. Test the signed paired differences."""
    a, b = _paired(left, right)
    idx = bootstrap_indices(len(a))
    diff = np.median(a[idx], axis=1) - np.median(b[idx], axis=1)
    p = wilcoxon(a - b, method="asymptotic").pvalue if np.any(a != b) else 1.0
    return dict(test="Wilcoxon signed rank", n=len(a), delta=float(np.median(a) - np.median(b)),
                ci95=np.percentile(diff, [2.5, 97.5]).tolist(), p=float(p))


def holm(p_values):
    n = len(p_values)
    order = np.argsort(p_values)
    scaled = np.array(p_values)[order] * np.arange(n, 0, -1)
    adjusted = np.minimum(1, np.maximum.accumulate(scaled))
    return adjusted[np.argsort(order)].tolist()


def audit(rows):
    groups = group_rows(rows, FULL)
    a, b, c = "Arch-A", "Arch-B", "Arch-C"
    bfs, idf, bw = "CausalBackwardBFS", "VersionedHubIDF", "CausalBetweenness"
    orc, f2 = "OllivierRicci", "FormanRicciF2"
    tests = []

    def compare(motif, left, right, metric="recov_15", arch_left=a, arch_right=a):
        def samples(arch, selector):
            return {r["seed"]: r[metric] for r in groups[arch, motif, selector]
                    if r[metric] is not None}

        x, y = samples(arch_left, left), samples(arch_right, right)
        expected = TIMED if metric == "cpu_ms" else FULL
        if tuple(x) != expected or tuple(y) != expected:
            raise ValueError(f"incomplete or unpaired observations for {metric} on {motif}")
        test = median_pair if metric in ("b_star", "cpu_ms") else binary_pair
        stats = test([x[i] for i in x], [y[i] for i in x])
        tests.append(dict(motif=motif, metric=metric, left=[arch_left, left],
                          right=[arch_right, right], **stats))

    for other in (bfs, idf, "OllivierRicciAlpha0", f2):
        compare("M1", orc, other)
    for other in (orc, bfs):
        compare("M2", idf, other)
    compare("M3", idf, "FixedTimeWindow")
    compare("M4", idf, "NaiveLastWriter")
    compare("B2", bfs, idf, "false_incl_15")
    compare("M1", "StaticBackwardBFS", bfs, "out_of_cone_15")
    compare("M1", bw, bw, arch_left=b)
    compare("M2", orc, orc, arch_left=b)
    compare("M2", orc, orc, arch_left=c, arch_right=b)
    for name in (bfs, orc):
        compare("M2", name, name, "b_star", b, a)
    for name in (f2, idf):
        compare("M1", orc, name, "cpu_ms")

    for test, adjusted in zip(tests, holm([t["p"] for t in tests]), strict=True):
        test["p_holm"] = adjusted
    return tests


def main():
    directory = Path("results")
    tests = audit(read_metrics(directory / "metrics.csv"))
    path = directory / "statistical_audit.json"
    path.write_text(json.dumps(tests, indent=2, allow_nan=False) + "\n")
    print(f"Saved {len(tests)} paired comparisons to {path}")


if __name__ == "__main__":
    main()
