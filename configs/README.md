# Configuration

`project.json` records shared project paths and the assignment seed (42).
It does not select a model, training method, validation split, or hyperparameters.
Paths are relative to the repository root, not the current notebook directory.

Environment variables `DATA_DIR` and `RUNS_DIR` can override the respective paths.
Relative overrides are also resolved from the repository root.
Files named `*.local.*` are ignored by Git. Every future run should save its
resolved configuration in its own `runs/<run_id>/` folder.
