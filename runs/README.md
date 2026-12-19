# Run artifacts

Each stage writes to its own `runs/<run_id>/` folder, with `execution.json` and `summary.json` recording inputs, versions and hashes. `python scripts/00_release.py download <level>` places the released artifacts here. Keep folder names unchanged: configs locate inputs by run ID. Contents are not tracked by Git.
