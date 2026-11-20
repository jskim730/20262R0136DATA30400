# Configuration

Paths in `project.json` resolve from the project root. Seed remains 42.
`DATA_DIR` selects canonical processed data, `RAW_DATA_DIR` selects supplied
originals, and `RUNS_DIR` selects independent experiment outputs.

`preprocessing.json` is the single raw-to-processed policy. It embeds basic
cleaning, exact catalog deduplication/ornament rules, tokenizer-aware rules,
pinned tokenizer revision/file hashes, runtime versions and frozen output hashes.
Run `python scripts/preprocess.py`; use `--download-tokenizer` on first setup.
No intermediate datasets or legacy configs are required. Correct existing outputs
are verified and reused. For independent reproduction, set `--output-dir` and
`--report-stem` to new locations. Exact generation requires Python 3.12 / Unicode
15.0.0 and `environment/requirements-preprocessing.txt`.

`bm25.json` is the current default: k1=8, b=1, log query weighting, all four fields,
and high_df_threshold=0.5. It retains the approved scorer settings while loading
processed data. Dated BM25 presets and baseline/search configs preserve historical
parameter choices; executing them now uses processed data and does not reproduce
raw-input scores. Historical runs include immutable config/code/data provenance.
`tune_bm25.py` requires an explicit `--baseline` from the same processed inputs.
Dated interaction plans remain historical and must be copied with new compatible
references before a new experiment.

`encoder_e5_large_v2.json` and `lora_e5_large.json` retain the historical
frozen and LoRA experiment settings. The verified embeddings still supply
the dense and LTR configurations below. `encoder_gpu.json` controls precision,
SDPA batch profiling and tokenization chunks for the shared encoder.
The E5-base preset records the earlier comparison, and the BGE preset remains available.

`dense_four_methods.json` expects `runs/encoder_e5_large_processed/encoder_artifacts.json`
and the existing byte-identical processed BM25 reference.
The four methods, scoring, seed-42 screening IDs and bootstrap settings are unchanged.
`dense_e5_large_aggregations.json` is the explicit E5-large mean/max/top2/top3
comparison. It reuses the same CPU float32 exact scorer and existing top-m
function, shares one similarity multiplication, and writes a separate run.
Use `python scripts/dense.py --config configs/dense_e5_large_aggregations.json
--full --run-id <new-ID>`. Screening is part of the development set, not holdout.
Dated dense submission/top-m/diagnostic configs pin historical raw artifacts;
they are retained for provenance and fail source validation against current data.
New comparisons/submissions require copied configs with compatible processed runs.

`dense_e5_large_top2_submission.json` pins the verified processed E5-large run
and the Top-2 development result (R@10=0.49105). Generate the full test CSV with
`python scripts/submit_dense.py --config configs/dense_e5_large_top2_submission.json --full`.
It checks the selected result/scorer hashes and replays 32 development queries
before label-free test retrieval. It does not upload to Kaggle.

`ltr_candidates.json` uses the verified full `encoder_e5_large_processed` run and
`bm25.json`, building a label-free dense@1000/BM25@1000 union. Source hashes and
ID/order/shape checks reject raw vectors. Candidate summaries record canonical
policy/data identity; CV/refit/predict reject old or mismatched caches.
`ltr_experiments.json`, `ltr_lambdamart_local.json`, and `ltr_mlp_aws.json` preserve
model, loss, split, seed and optimization settings. Generate fresh processed
caches and train fresh models. See `docs/LTR_실험과_AWS_실행.md`.

Removed development-stage configs and code are preserved in
`runs/preprocessing_transition_20261104/legacy_code.zip`. Measured historical
reports and run artifacts are retained under their original names.

For current Contriever experiments use `contriever_maxsim_server.json` and
`zeroshot_biencoder.json`. See [Contriever MaxSim](../docs/Contriever_MaxSim_Curriculum.md).
