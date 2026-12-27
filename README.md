[Technical note](./paper/provenance-episode-recovery.pdf) | [LaTeX source](./paper/provenance-episode-recovery.tex) | [Experiment report](./docs/experiment_report.md)

```sh
uv sync --locked
uv run pytest -v
uv run python -m provenance_bench.run_experiments --pilot
uv run python -m provenance_bench.run_experiments --full
uv run python -m provenance_bench.audit_stats
uv run python -m provenance_bench.plot_figures
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=paper paper/provenance-episode-recovery.tex
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=paper paper/provenance-episode-recovery.tex
```
