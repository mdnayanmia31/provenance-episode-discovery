import struct

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from provenance_bench.metrics import BUDGETS
from provenance_bench.plot_figures import (
    crossover, motifs_and_curves, save_figures, sharding,
)
from provenance_bench.selectors import PRIMARY, SELECTORS


def example():
    summary = {"architectures": {}, "budgets": list(BUDGETS)}
    for j, arch in enumerate(("Arch-A", "Arch-B", "Arch-C")):
        diagrams = {}
        for m in ("M1", "M2", "M3", "M4", "B2"):
            diagrams[m] = {
                name: {
                    "recov": {str(b): {"mean": b/100 + j/10, "ci95": [b/100, b/100+j/10]}
                              for b in BUDGETS},
                    "false_incl_15": {"mean": .52, "ci95": [.5, .6]},
                    "out_of_cone_15": {"mean": .28, "ci95": [.22, .32]},
                    "cpu_ms": {"median": float(i+1)},
                    "b_star": {"median": 40-j, "iqr": [31, 48]},
                } for i, name in enumerate(SELECTORS)
            }
        summary["architectures"][arch] = diagrams
    return summary


def test_grid_and_ordinates_use_measurements():
    s = example()
    fig = motifs_and_curves(s)
    panels = [ax for ax in fig.axes if ax.get_ylabel() == "Recovery (%)" or ax.get_title(loc="left").startswith("M")]
    assert len(panels) == 4
    for ax in panels:
        series = [line for line in ax.lines if len(line.get_xdata()) == len(BUDGETS)]
        assert len(series) == len(PRIMARY)
        for line in series:
            np.testing.assert_array_equal(line.get_xdata(), BUDGETS)
            np.testing.assert_allclose(line.get_ydata(), BUDGETS)
    plt.close(fig)
    fig = crossover(s)
    assert len(fig.axes) == 3
    assert fig.axes[2].get_xscale() == "log"
    points = np.vstack([obj.get_offsets() for obj in fig.axes[2].collections])
    assert len(points) == 4
    np.testing.assert_allclose(points[:, 1], 15)
    plt.close(fig)
    fig = sharding(s)
    assert len(fig.axes) == 2
    assert sorted({round(p.get_height()) for p in fig.axes[0].patches}) == [15, 25, 35]
    assert sorted({p.get_height() for p in fig.axes[1].patches}) == [38, 39, 40]
    plt.close(fig)


def test_formats_dpi_and_dimensions(tmp_path):
    save_figures(example(), tmp_path)
    for stem, size in [
        ("fig1_motifs_and_curves", (2040, 1350)),
        ("fig2_regime_crossover", (2040, 780)),
        ("fig3_part3_sharding", (1620, 750)),
    ]:
        png = (tmp_path / f"{stem}.png").read_bytes()
        assert struct.unpack(">II", png[16:24]) == size
        start = png.index(b"pHYs") + 4
        assert struct.unpack(">IIB", png[start:start+9]) == (round(300/.0254),)*2 + (1,)
        pdf = (tmp_path / f"{stem}.pdf").read_bytes()
        assert pdf.startswith(b"%PDF") and b"/Subtype /Image" not in pdf


def test_tied_curves_share_a_point_without_superposed_markers():
    fig = motifs_and_curves(example())
    for ax in fig.axes[1:]:
        positions = []
        for line in ax.lines:
            if line.get_marker() != "None":
                where = line.get_markevery()
                positions.extend(range(len(BUDGETS)) if where is None else where)
        assert sorted(positions) == list(range(len(BUDGETS)))
    plt.close(fig)
