# Time-Stamped Provenance Graphs and Discrete Curvature for Split-Action Episode Recovery

[Technical note](paper/provenance-episode-recovery.pdf) · [LaTeX source](paper/provenance-episode-recovery.tex) · [Experiment report](docs/experiment_report.md) · [Zenodo DOI](https://doi.org/10.5281/zenodo.25725835)

An operator relaxes a validation rule, and a worker uses it to stage a batch. The operator restores the rule before release. A reviewer who checks only the final setting misses the change.

I built a CPU benchmark to test how often a search can recover a split action like this from a simulated log. It covers four attack scenarios and two benign controls across three workflow designs.

## Results

In Arch-A, teams share two tables and a board. Each percentage is the share of 200 runs in which the 15 events shown to the reviewer included every required event.

| Method | Private handoffs (M1) | Shared-table handoffs (M2) |
|---|---:|---:|
| Ollivier–Ricci | 65.0% | 0.0% |
| VersionedHubIDF | 0.0% | 54.0% |

Private handoffs linked groups of calls with little overlap, so Ollivier–Ricci ranked them early. On shared tables, VersionedHubIDF could trace the version each worker read.

The same events can describe an attack or an authorized handoff.

![Recovery, false inclusions and query time in Arch-A at 15 events](figures/fig2_regime_crossover.png)

## Reproduce

[Inspect the saved results](results/full_summary.json) or run these commands from the repository root. You need Python 3.11 or newer and uv. No API keys are required.

```bash
uv sync --locked
uv run pytest -v
```

The next commands overwrite the saved results, timings and figures. Use a separate copy to keep the originals.

```bash
uv run python -m provenance_bench.run_experiments --pilot
uv run python -m provenance_bench.run_experiments --full
uv run python -m provenance_bench.audit_stats
uv run python -m provenance_bench.plot_figures
```

<details>
<summary>Rebuild the technical note</summary>

Rebuilding requires pdfLaTeX and the packages listed in the source. It replaces the PDF.

```bash
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=paper paper/provenance-episode-recovery.tex
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=paper paper/provenance-episode-recovery.tex
```

</details>
