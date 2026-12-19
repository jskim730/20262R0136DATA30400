# Configs

The pipeline reads these files. Keep them byte-identical: several run receipts record the SHA-256 of the config they used.

| Stage | Config |
|---|---|
| Paths and seed | `project.json` |
| Release bundles | `release_assets.json` |
| 0 Preprocessing | `preprocessing.json` (`data/processed/`), `preprocessing_contriever.json` (`data/processed/contriever/`) |
| 1 BM25 | `bm25.json` |
| 1 Contriever Stage 1 / 2 | `contriever_maxsim_server.json`, `contriever_maxsim_stage2.json` |
| 1 Hybrid rankings | `contriever_hybrid.json`, `contriever_hybrid_kaggle.json`, `contriever_submission.json`, `zeroshot_biencoder.json` |
| 1 Stage 2 RRF | `contriever_stage2_rrf.json` |
| 2 ModernBERT B0 | `modernbert_finetune.json`, `reranker_zero_shot.json`, `modernbert_overlap_probe.json` |
| 2 D_new and scoring | `modernbert_document_expansion.json`, `review_memory.json` |
| 2 R2 / R2_FULL | `dnew_continuation.json`, `dnew_continuation_full.json` |
| 3 R2_FULL submission | `final_submission.json` |
| 3 Boundary post-processing | `boundary_postprocess.json` |

Keys ending in `_sha256` pin the artifacts a stage reads. After retraining a GPU stage, `scripts/repin.py <stage>` replaces them with the new artifacts' hashes.
