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

`encoder_e5_large_v2.json` is the new processed-data baseline encoder. Its pinned
Hub revision is pinned to full commit `f169b11e22de13617baa190a028a32f3493550b6`. Five reviews
are encoded separately, preserving `[N,5,1024]`; no search aggregation is selected.
`encoder_gpu.json` controls native-BF16/FP32 auto selection, SDPA length-bucket
batch profiling, memory budget, CPU tokenization chunks and progress reporting.
Use `scripts/encode.py --config configs/encoder_e5_large_v2.json --gpu-config
configs/encoder_gpu.json --full --run-id encoder_e5_large_processed`, or the
self-contained `notebooks/03_e5_large_embeddings.ipynb`. Pooling/output are FP32
even when model weights/forward are BF16. Copy the GPU config with precision
`float32` for a separate numerical comparison.

`encoder_e5_base_v2.json` pins the previously resolved E5 model revision and keeps
native prefixes, mean pooling, normalization and per-review inputs. BGE remains
an optional preset. Both load canonical processed data. Use new run IDs rather
than overwriting historical vectors. See `docs/인코더_구현범위.md`.

`dense_four_methods.json` expects `runs/encoder_e5_large_processed/encoder_artifacts.json`
and the existing byte-identical processed BM25 reference. Re-encode first with
the E5-large command above.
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

`lora_e5_large.json` adds a separate end-to-end LoRA workflow. It uses shared E5
query/value rank-8 adapters, candidate-dependent Top-2 sampled-list CE, and an
optional 1024->512 conditional taxonomy head with prefix-global outputs.
Disable `category.enabled` for a ranking-only ablation. It reuses the existing
product-group split (fold 0) and chooses epochs by full-catalog inner Recall@200.
The default CLI/notebook run is a 32-query smoke; use `--full` for 14,400-query
training. Prepared pools and model runs have distinct directories. See
`docs/E5_large_LoRA_학습.md` for configuration meanings and limitations.
