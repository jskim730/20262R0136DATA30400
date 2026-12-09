# Configs

The pipeline reads these files; keep them byte-identical to reproduce the archived receipts
(several runs record the SHA-256 of the config they used).

| Stage | Config |
|---|---|
| Paths and seed | `project.json` |
| 0 Preprocessing | `preprocessing.json` (`data/processed/`), `preprocessing_contriever.json` (`data/processed/contriever/`) |
| 1 BM25 | `bm25.json` |
| 1 Contriever Stage 1 | `contriever_maxsim_server.json`; dense ablations `contriever_abl_nocat.json`, `contriever_abl_pooled.json` |
| 1 Contriever Stage 2 | `contriever_maxsim_stage2.json` |
| 1 Hybrid rankings | `contriever_hybrid.json`, `contriever_hybrid_kaggle.json`, `contriever_submission.json`, `zeroshot_biencoder.json` |
| 1 Stage 2 RRF | `contriever_stage2_rrf.json` |
| 2 ModernBERT B0 | `modernbert_finetune.json`, `reranker_zero_shot.json`, `modernbert_overlap_probe.json` |
| 2 D_new and scoring | `modernbert_document_expansion.json`, `review_memory.json` (TF-IDF evidence) |
| 2 R2 / R2_FULL | `dnew_continuation.json`, `dnew_continuation_full.json` |
| 3 Final submission | `final_submission.json` |

Keys ending in `_sha256` pin the artifacts a stage reads. After retraining a GPU stage, replace
them with the new artifacts' hashes (see `docs/reproduction.md`).
