# Workspace organization record

Date: 2026-10-28 (KST).

- Moved four supplied data files to `data/raw/` and two PDFs plus the original dummy notebook to `reference/`.
- Verified all seven originals against the previous audit before and after moving; bytes and SHA-256 were unchanged. Recorded the portable paths in `data/source_manifest.json`.
- Preserved the previous full audit in `review/archive/2026-10-28_pre_layout_data_audit.json` and reran the updated audit: all 13 checks passed. Catalog, train, test, taxonomy and cross-split statistics exactly match the previous audit.
- Added portable path configuration, environment/data inspection notebooks, shared-code directory, per-run artifact directory and an empty experiment register. No retrieval/training method was implemented.
- Verified Python and notebook cell syntax. Executed the code cells of all three new notebooks sequentially in fresh Python namespaces from the notebook directory; all passed. This is a local cell-execution check, not verification of a running AWS Jupyter kernel.
- Verified default, relative and absolute `DATA_DIR` path resolution. Verified that supplied data/reference files, generated outputs and local environment files are ignored by Git.
- Checked Bash syntax and executed the environment inspection wrapper. The reserved final script correctly exits 2 with an explicit unimplemented message. The initial Git Bash launch was blocked by Windows sandbox process restrictions; the bounded local checks passed after approved execution outside that restriction.
- Initialized a local Git repository on `main`. Did not stage files, create a commit, configure a remote or push. The user's GitHub repository was checked read-only and was private and empty at that time.
- No AWS resource was started or modified. No research packages were installed. CUDA and training on AWS remain unverified.

The user owns GitHub push operations; see the root README for the exact manual commands.
