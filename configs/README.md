# Configuration

`project.json` records shared project paths and the assignment seed (42).
It does not select a model, training method, validation split, or hyperparameters.
Paths are relative to the repository root, not the current notebook directory.

Environment variables `DATA_DIR` and `RUNS_DIR` can override the respective paths.
Relative overrides are also resolved from the repository root.
Files named `*.local.*` are ignored by Git. Every future run should save its
resolved configuration in its own `runs/<run_id>/` folder.

`encoder_e5_base_v2.json` and `encoder_bge_base_en_v1_5.json` are candidate encoder
presets. They select native pooling/prefixes and default to keeping all five review
vectors. They do not certify model training-data eligibility or retrieval quality.
See `docs/인코더_구현범위.md`. Use a new config or CLI override for comparisons;
each encoding run stores its resolved settings without changing these presets.

`bm25_baseline.json` is an independent, untrained CPU retrieval baseline with
all four catalog fields and five concatenated reviews. It uses lowercased Unicode
word tokens, no stopword removal/stemming, k1=1.2, b=0.75, and saves 100 candidates
while submitting only the first 10. See `docs/BM25_기준선.md` for the exact formula.
