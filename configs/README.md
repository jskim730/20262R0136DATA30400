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

BM25 improvement presets add `query_weighting` (raw/binary/log/review_presence/
review_length_normalized) and optional `high_df_threshold`. Missing keys preserve
the original baseline defaults. `bm25_query_log.json` records the P1 intermediate
condition. Dated best/runner-up configs record final standalone candidates; their
local development scores are not Kaggle scores. Every run keeps an immutable
copy of its actual config under `runs/`.

`bm25_tuning_search.json` declares the screening size, query modes, field sets,
coarse k1/b grid, df filters and bounded refinement choices. `tune_bm25.py` loads
it using `--search-config` and snapshots it per suite. A changed search space
requires a new suite ID. The project config remains the single source for seed 42.
`bm25_best_local_20261103.json` and `bm25_runner_up_local_20261103.json` reproduce
the final 39.410% and 38.920% local development Recall@10 candidates, respectively.

`bm25_kb_interaction_20261103.json` defines a separate controlled follow-up:
the final preprocessing is fixed while k1/b vary jointly, including a wider b
sweep at k1=8. `check_bm25_interaction.py --plan <path>` uses this plan and preserves
the referenced suite. It requires the historical baseline/reference runs.
