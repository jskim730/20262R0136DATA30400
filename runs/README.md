# Per-run artifacts

Use one new `runs/<run_id>/` directory per experiment. Do not overwrite previous
results. Generated contents are ignored by Git.

Check `execution.json` and `summary.json` for each run's inputs, versions, hashes
and metrics. Keep these receipts with the checkpoints, score arrays and predictions
they identify. When moving a run between machines, preserve the run directory name
because experiment configs use it to locate inputs.

Copy small, reviewed summaries to `reports/experiments.csv`. Preserve required
checkpoints and large input artifacts alongside the receipts. See the
[R2_FULL replay guide](../docs/reproduction.md) for the files needed to reproduce
the Top-500 submission from saved scores; `python scripts/00_release.py download` fetches them.
