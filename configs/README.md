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

`encoder_e5_base_v2.json`, `encoder_e5_large_v2.json`, and `lora_e5_large.json`
record historical experiments. `encoder_gpu.json` controls precision, SDPA batch
profiling and tokenization chunks for the shared encoder.

`dense_four_methods.json`, `dense_e5_large_aggregations.json`, and
`ltr_candidates.json` record the Dense and LTR setups that used the retired E5 v2
embeddings. Dated Dense submission, top-m, and diagnostic plans also record
historical inputs. New runs need explicit configs with compatible processed vectors
and source manifests. `ltr_candidates.json` documents the label-free dense@1000
and BM25@1000 union. CV, refit, and predict verify cache provenance.

The E5-large Top-2 submission settings are preserved in the
[original run config](../runs/dense_e5_large_top2_20261106_test_full/config.json).
`ltr_experiments.json`, `ltr_lambdamart_local.json`, and `ltr_mlp_aws.json` preserve
model, loss, split, seed and optimization settings. Generate fresh processed
caches and train fresh models. See `docs/LTR_실험과_AWS_실행.md`.

Removed development-stage configs and code are preserved in
`runs/preprocessing_transition_20261104/legacy_code.zip`. Historical reports,
submission CSVs, and run metadata are retained under their original names.

For current Contriever experiments use `contriever_maxsim_server.json` and
`zeroshot_biencoder.json`. See [Contriever MaxSim](../docs/Contriever_MaxSim_Curriculum.md).
