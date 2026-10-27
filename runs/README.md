# Per-run artifacts

Use one new `runs/<run_id>/` directory per experiment. Do not overwrite previous
results. Generated contents are ignored by Git.

Once experiments begin, each run should save its resolved config, seed, source
Git commit (and whether the working tree was dirty), data hashes, runtime versions,
metrics, logs, checkpoints and predictions. These are future logging requirements;
no run or automated training logger has been implemented yet.

Copy small, reviewed summaries to `reports/experiments.csv`. Preserve required
final checkpoints externally and document their download links and checksums
before submitting the final repository.
