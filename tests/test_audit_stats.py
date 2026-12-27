from itertools import product

import numpy as np
import pytest

from provenance_bench.audit_stats import audit, binary_pair, holm, median_pair, wilson
from provenance_bench.generator import ARCHITECTURES, MOTIFS
from provenance_bench.metrics import FULL
from provenance_bench.run_experiments import TIMED
from provenance_bench.selectors import SELECTORS


def test_wilson_has_nonzero_width_at_both_boundaries():
    lo, hi = wilson([0] * 200)
    assert lo == 0
    assert 0 < hi < 1
    np.testing.assert_allclose(wilson([1] * 200), [1 - hi, 1])


def test_paired_test_uses_discordant_seeds_only_and_resamples_pairs():
    a = [1] * 8 + [0, 0]
    b = [0] * 6 + [1, 1, 0, 0]
    result = binary_pair(a, b)
    assert result["left_only"] == 6 and result["right_only"] == 0
    assert result["delta"] == .6
    assert result["p"] == 2 / 2**6
    assert binary_pair(a, a)["p"] == 1
    np.testing.assert_equal(binary_pair(a, a)["ci95"], [0, 0])
    np.testing.assert_allclose(binary_pair(b, a)["ci95"], -np.array(result["ci95"])[::-1])
    with pytest.raises(ValueError):
        binary_pair(a, b[:-1])


def test_holm_unsorts_caps_and_enforces_monotonicity():
    assert holm([.05, .01, .011, .9]) == pytest.approx([.10, .04, .04, .9])
    assert holm([.9, 1]) == [1, 1]


def test_paired_median_intervals_preserve_common_offsets():
    a = np.arange(50, dtype=float)
    result = median_pair(a + 3, a)
    assert result["delta"] == 3
    assert result["ci95"] == [3, 3]
    assert result["p"] < .05
    assert median_pair(a, a)["p"] == 1


@pytest.mark.parametrize("compare", [binary_pair, median_pair])
def test_pair_rejects_a_singleton_broadcast_or_empty_sample(compare):
    for left, right in [([0, 1], [1]), ([], [])]:
        with pytest.raises(ValueError, match="paired"):
            compare(left, right)


def audit_rows():
    for arch, motif, name, seed in product(ARCHITECTURES, MOTIFS, SELECTORS, FULL):
        timed = motif in ("M1", "B1") and seed in TIMED
        yield dict(arch=arch, motif=motif, selector=name, seed=seed, b_star=9,
                   recov_15=int(name == "OllivierRicci" and seed in FULL[:8]),
                   cpu_ms=0.5 if timed else None, false_incl_15=0, out_of_cone_15=0)


def test_paired_audit_obeys_seed_plan_even_if_both_sides_are_missing():
    rows = list(audit_rows())
    tests = audit(rows[::-1])
    assert len(tests) == 17
    assert tests[0]["left_only"] == 8 and tests[0]["right_only"] == 0
    assert tests[0]["p"] == 2 / 2**8
    assert all(t["n"] == (50 if t["metric"] == "cpu_ms" else 200) for t in tests)
    for row in rows:
        if row["seed"] == TIMED[-1]:
            row["cpu_ms"] = None
    with pytest.raises(ValueError, match="cpu_ms"):
        audit(rows)
