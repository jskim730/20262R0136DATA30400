# Reports and experiment summaries

`experiments.csv` records actual experiment results. Keep local evaluation and
Kaggle scores in their separate columns, with the evaluation population stated.
The first BM25 run evaluates all 20,000 labeled queries without label-based fitting
or tuning; it is not a held-out protocol for future tuned methods. Its Kaggle
score is still unknown. See [BM25 execution record](bm25_baseline_20261102.md).

- `figures/`: selected figures used in analysis/reporting.
- `tables/`: small, reviewed result tables.
- `report/`: final report source and exported PDF.

Large generated predictions and models belong in `runs/`. Do not include raw
review text in Git-tracked notebook outputs or other automatically published logs.
