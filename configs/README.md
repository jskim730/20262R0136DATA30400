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

`dense_four_methods.json` compares mean/max/top2/medoid exact retrieval on the
frozen E5 per-review vectors. It pins the imported encoder artifact manifest,
BM25 reference run and existing seed-42 screening IDs. Batch size, CPU threads,
saved candidate count and paired bootstrap count are configurable. It requires
these historical artifacts; see `docs/Dense_검색_실행방법.md`. It does not select
or train a final model, use ANN, or produce a Kaggle submission.

`dense_top2_submission.json` pins the selected development summary SHA-256 and
encoder/import artifacts for test CSV generation. `submit_dense.py --full` uses
the same scorer and deterministic ties as development evaluation; it does not
upload to Kaggle. The source manifests, recorded encoder vectors and selected
development run are prerequisites, as described in the dense execution guide.

`dense_length_diagnostics.json` selects the existing encoder/rank artifacts and
an offline, revision-pinned tokenizer for token retention and rank-stratified
analysis. `dense_topm_refinement.json` bounds the next score-aggregation comparison
to top-3/top-4, reusing the same encoder and screening IDs. Neither creates new
embeddings or changes baseline configs. See `docs/Dense_후속_실험.md`.

`dense_top3_submission.json` pins the top-m refinement run for a separate test
candidate. It uses the same frozen encoder and exact scorer plus the recorded
top-3 aggregator. It does not replace the top-2 config or its reported score.

`ltr_candidates.json` pins the existing E5 vector hashes and BM25 settings,
then builds a label-free dense@1000/BM25@1000 union over the full catalog.
`ltr_experiments.json` defines a fixed product-grouped outer/inner split,
LambdaMART and four MLP conditions, effective/microbatch sizing, AMP, losses
and early stopping. `split.seed` is independent of the model-training `seed`.
See `docs/LTR_실험과_AWS_실행.md`. Copy configs for new ablations.

For separate execution, use `ltr_mlp_aws.json` with `scripts/mlp.py` on AWS
and `ltr_lambdamart_local.json` with `scripts/lambdamart.py` on the local CPU.
They retain identical split/seed settings and the same shared candidate config.
The older mixed config remains compatible but is not the AWS default.
