# Reports

- `experiments.csv`: every registered run with its config, seed, data manifest hash, local and
  Kaggle Recall@10. Local (development) and Kaggle scores stay in separate columns.
- `dnew_r2full_kaggle_20261204.json`: the final R2_FULL submission and its comparison runs; read by
  `scripts/13_final_submission.py`.
- Report-cited records: Contriever/hybrid (`contriever_*`), dense ablation
  (`dense_ablation_category_pooled_20261204.json`), ModernBERT reranker (`modernbert_*`,
  `reranker_*`, `overlap_submission_*`), D_new and its continuations (`dnew_*`, `five_refit_*`,
  `cn_on_fusion_*`, `sinkhorn_*`), the C_new ablation (`cnew_kaggle_top200_20261207.json`) and
  the BM25 / preprocessing baselines referenced by `experiments.csv`.
- `preprocessing.md` / `.json`: record written by `scripts/01_preprocess.py`.
- `report/`: final report source.

Kaggle scores are user-reported public-leaderboard results. Large predictions and models belong in
`runs/`; no Git-tracked file contains review text.
