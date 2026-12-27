"""Draw the three paper figures from full_summary.json."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

from .selectors import PRIMARY

WINDOW, STATIC, BFS, IDF, BETWEEN, ORC = PRIMARY
NAIVE, FORMAN = "NaiveLastWriter", "FormanRicciF2"
INK = "#1A3041"
FAINT = "#BCCAD2"
STYLES = {
    WINDOW: ("Window", "#7F7F7F", ":", None),
    STATIC: ("Static BFS", "#CC79A7", "--", None),
    BFS: ("Causal BFS", "#56B4E9", "-.", None),
    IDF: ("Hub-IDF", "#009E73", "-", "s"),
    BETWEEN: ("Betweenness", "#E69F00", "-", "^"),
    ORC: ("ORC", "#0072B2", "-", "o"),
    NAIVE: ("Naive", "#D55E00", "-", "x"),
    FORMAN: ("Forman", "#625093", "-", "D"),
}
STYLE = {
    "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 9.5, "axes.titlesize": 9.5,
    "axes.labelsize": 9.5, "axes.titleweight": "bold", "axes.titlepad": 5,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.5,
    "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": "#90A2AF",
    "xtick.color": INK, "ytick.color": INK, "axes.linewidth": .55,
    "xtick.major.width": .55, "ytick.major.width": .55,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
    "axes.axisbelow": True, "grid.alpha": .25, "grid.linewidth": .55,
    "pdf.fonttype": 42,
}


def _schematic(ax):
    ax.set(xlim=(0, 480), ylim=(0, 58))
    ax.axis("off")
    blue, green, red = (STYLES[k][1] for k in (ORC, IDF, NAIVE))

    def link(x, y, end, height, color=INK):
        ax.annotate("", (end, height), (x, y), arrowprops=dict(
            arrowstyle="-|>", color=color, lw=1, mutation_scale=7, shrinkA=4, shrinkB=4))

    def dot(x, y, color=INK, marker="o", size=18):
        ax.scatter(x, y, c=color, s=size, marker=marker, zorder=4, linewidth=.7,
                   edgecolors="white" if marker != "x" else None)

    for x in (160, 320):
        ax.plot([x, x], [3, 55], color=FAINT, lw=.55)
    for x, label in [(80, "M1   Cross-cluster bridge"), (240, "M2   Mutable hubs"),
                     (400, "B2   Reverted write")]:
        ax.text(x, 50, label, ha="center", va="center", weight="bold")

    for x in (30, 80, 130):
        ax.plot([x, x-10, x+10, x], [28, 11, 11, 28], lw=1, color=FAINT)
        dot(x-10, 11, "#899EAD")
        dot(x+10, 11, "#899EAD")
        dot(x, 28, blue, size=32)
        if x != 130:
            link(x, 28, x+50, 28, blue)

    for i, x in enumerate((178, 209, 240, 271, 302)):
        if i:
            link(x-31, 24, x, 24, green)
        if i % 2:
            for dx, dy in ((-11, -15), (11, -15), (0, 14)):
                ax.plot([x, x+dx], [24, 24+dy], color=FAINT, lw=.9)
                dot(x+dx, 24+dy, "#899EAD", size=13)
            dot(x, 24, green, "s", 48)
        else:
            dot(x, 24, INK, size=24)

    for x, label, color in [(350, "error", red), (400, "repair", green), (450, "read", INK)]:
        dot(x, 27, color, "s" if x != 450 else "o", 36)
        ax.text(x, 8, label, ha="center", fontsize=8.5)
    link(350, 27, 400, 27, "#8497A5")
    link(400, 27, 450, 27, green)
    dot(375, 27, red, "x", 34)


def _legend(fig, handles, y, gap=1.25, length=2):
    fig.legend(handles=handles, ncol=len(handles), loc="center",
               bbox_to_anchor=(.5, y), handletextpad=.45, columnspacing=gap,
               handlelength=length, borderaxespad=0, borderpad=0)


def _marker_positions(series, name):
    # Rotate the visible marker at ties without moving an observation off its budget.
    positions = []
    for i, value in enumerate(series[name]):
        tied = [n for n in series if STYLES[n][3] and series[n][i] == value]
        if tied[i % len(tied)] == name:
            positions.append(i)
    return positions


def motifs_and_curves(summary):
    fig = plt.figure(figsize=(6.8, 4.5))
    _schematic(fig.add_axes([.01, .809, .98, .18]))
    data = summary["architectures"]["Arch-A"]
    x = summary["budgets"]
    titles = ("M1   Bridge chain", "M2   Shared configuration",
              "M3   Delayed use", "M4   Cumulative ledger")
    for i, title in enumerate(titles):
        left = [.088, .57][i % 2]
        bottom = [.439, .114][i // 2]
        ax = fig.add_axes([left, bottom, .405, .218])
        ax.set_title(title, loc="left")
        ax.set(xlim=(2, 63), ylim=(-7, 107), xticks=x, yticks=[0, 50, 100])
        ax.grid(axis="y")
        handles = []
        panel = data[f"M{i+1}"]
        series = {n: [100*panel[n]["recov"][str(b)]["mean"] for b in x] for n in PRIMARY}
        for name in PRIMARY:
            label, color, style, marker = STYLES[name]
            rates = panel[name]["recov"]
            y = series[name]
            lo, hi = 100 * np.array([rates[str(b)]["ci95"] for b in x]).T
            ax.fill_between(x, lo, hi, color=color, alpha=.18, linewidth=0)
            marks = _marker_positions(series, name) if marker else None
            line, = ax.plot(x, y, color=color, ls=style, lw=1.25, label=label, marker=marker,
                            markevery=marks,
                            markersize=3.8, markerfacecolor="white", markeredgewidth=1)
            if marks:
                # Keep the center hollow even where another line passes through it.
                ax.scatter(np.array(x)[marks], np.array(y)[marks], s=3.8**2, marker=marker,
                           facecolors="white", edgecolors=color, linewidths=1, zorder=3)
            handles.append(line)
        if {n for n in PRIMARY if not any(series[n])} == {WINDOW, STATIC, BFS, ORC}:
            ax.text(.49, .48, "Window, both BFS rules\nand ORC stay at 0%",
                    transform=ax.transAxes, ha="center", va="center", fontsize=8.5)
        if i == 0:
            _legend(fig, handles, .757)
    fig.text(.017, .386, "Recovery (%)", ha="center", va="center", rotation=90)
    fig.text(.53, .017, "Provenance-edge budget", ha="center")
    return fig


def _bar_legend(fig, names):
    handles = []
    for name in names:
        label, color, *_ = STYLES[name]
        handles.append(Patch(facecolor=color, edgecolor="white", label=label,
                             hatch="////" if name == NAIVE else None))
    _legend(fig, handles, .937, gap=1.1, length=1.1)


def _bars(ax, labels, names, read, *, percent=True):
    """Each observation carries its own interval, including asymmetric quartiles."""
    width = .81 / len(names)
    for j, name in enumerate(names):
        x = np.arange(len(labels)) + width * (j - (len(names)-1)/2)
        values = [read(i, name) for i in range(len(labels))]
        y, lo, hi = np.array(values).T * (100 if percent else 1)
        color = STYLES[name][1]
        ax.bar(x, y, width*.89, color=color, hatch="////" if name == NAIVE else None,
               linewidth=0, edgecolor="white")
        # Keep a true zero visible without giving the bar a fictitious height.
        ax.hlines(np.zeros(sum(y == 0)), x[y == 0] - width*.44, x[y == 0] + width*.44,
                  color=color, linewidth=1.7, zorder=4, clip_on=False)
        mask = hi > lo
        if mask.any():
            errors = np.array([y-lo, hi-y])[:, mask]
            ax.errorbar(x[mask], y[mask], yerr=errors, fmt="none", color=INK,
                        capsize=1.9, capthick=.75, lw=.8, zorder=4)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_xlim(-.53, len(labels)-.47)
    ax.tick_params(axis="x", length=0, pad=5)
    ax.grid(axis="y")
    if percent:
        ax.set(yticks=[0, 25, 50, 75, 100], ylim=(0, 106))


def _rate(r):
    return r["mean"], *r["ci95"]


def crossover(summary):
    fig = plt.figure(figsize=(6.8, 2.6))
    data = summary["architectures"]["Arch-A"]
    names = (*PRIMARY, NAIVE)
    _bar_legend(fig, names)
    ax = fig.add_axes([.081, .212, .295, .56])
    ax.set_title("A   Recovery", loc="left")
    ax.set_ylabel("Cases (%)")
    motifs = ["M1", "M2", "M4"]
    _bars(ax, motifs, names, lambda i, n: _rate(data[motifs[i]][n]["recov"]["15"]))

    ax = fig.add_axes([.45, .212, .205, .56])
    ax.set_title("B   Inclusion rates", loc="left")

    def control(i, name):
        return _rate(data["B2"][name]["false_incl_15"] if i == 0 else
                     data["M1"][name]["out_of_cone_15"])
    _bars(ax, ["B2 false\ninclusion", "M1 out\nof cone"], names, control)

    ax = fig.add_axes([.726, .212, .252, .56])
    ax.set_title("C   Mean recovery (%)", loc="left")
    offsets = {IDF: (4, 5), FORMAN: (-4, 6), BETWEEN: (4, 6), ORC: (-5, 5)}
    latencies = [data["M1"][name]["cpu_ms"]["median"] for name in offsets]
    limits = min(.024, min(latencies)*.55), max(1300, max(latencies)*1.8)
    ax.set(xscale="log", xlabel="M1 latency (ms)", xlim=limits,
           ylim=(-4, 42), yticks=[0, 10, 20, 30, 40])
    ax.set_xticks([.1, 1, 10, 100, 1000], ["0.1", "1", "10", "100", "1k"])
    ax.minorticks_off()
    ax.grid(axis="y")
    for name, offset in offsets.items():
        label, color, _, marker = STYLES[name]
        ms = data["M1"][name]["cpu_ms"]["median"]
        mean = np.mean([data[m][name]["recov"]["15"]["mean"] for m in ("M1", "M2")])
        ax.scatter(ms, mean*100, color=color, marker=marker, s=28, zorder=3)
        ax.annotate(label, (ms, mean*100), xytext=offset, textcoords="offset points",
                    ha="left" if offset[0] > 0 else "right", fontsize=8.5)
    return fig


def sharding(summary):
    fig = plt.figure(figsize=(5.4, 2.5))
    data = summary["architectures"]
    labels = ["Arch-A", "Arch-B", "Arch-C"]
    names = (BFS, IDF, BETWEEN, ORC, FORMAN)
    _bar_legend(fig, names)
    ax = fig.add_axes([.105, .166, .369, .582])
    ax.set_title("A   M1 at 15 edges", loc="left")
    ax.set_ylabel("Recovery (%)")
    _bars(ax, labels, names, lambda i, n: _rate(data[labels[i]]["M1"][n]["recov"]["15"]))

    ax = fig.add_axes([.61, .166, .371, .582])
    ax.set_title(r"B   M2 stopping cost $B^*_{50}$", loc="left")
    ax.set_ylabel("Provenance edges")

    def cost(i, name):
        item = data[labels[i]]["M2"][name]["b_star"]
        return item["median"], *item["iqr"]
    _bars(ax, labels, names, cost, percent=False)
    ax.set_ylim(bottom=0)
    return fig


def save_figures(summary, output: Path):
    output.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        for stem, draw in (("fig1_motifs_and_curves", motifs_and_curves),
                           ("fig2_regime_crossover", crossover),
                           ("fig3_part3_sharding", sharding)):
            fig = draw(summary)
            fig.savefig(output / f"{stem}.pdf", metadata={"CreationDate": None})
            fig.savefig(output / f"{stem}.png", dpi=300)
            plt.close(fig)


def main():
    summary = json.loads(Path("results/full_summary.json").read_text())
    save_figures(summary, Path("figures"))
    alias = Path("results/figures")
    if not alias.exists():
        alias.symlink_to("../figures", target_is_directory=True)


if __name__ == "__main__":
    main()
