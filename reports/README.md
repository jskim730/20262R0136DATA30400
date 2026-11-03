# Reports and experiment summaries

`experiments.csv` records actual experiment results. Keep local evaluation and
Kaggle scores in their separate columns, with the evaluation population stated.
The first BM25 run evaluates all 20,000 labeled queries without label-based fitting
or tuning; it is not a held-out protocol for future tuned methods. Its Kaggle
score is still unknown. See [BM25 execution record](bm25_baseline_20261102.md).

[BM25 improvement results](bm25_improvement_20261103.md) compare the fixed baseline
with options selected on labeled development queries. The selected config can be
run directly without the historical suite folder. Per-run configs and source
snapshots remain under `runs/`, and full-data results are registered separately
from 4,000-query screening results.

[Controlled k1/b follow-up](bm25_kb_interaction_20261103.md) fixes the final
preprocessing, checks the missing b sweep at k1=8, and reports length-stratified
diagnostics. Its screening and full-development populations remain separate.

[BM25 Kaggle result](bm25_kaggle_20261103.md) records the user's reported 0.41957
for the selected k1=8, b=1 run, with config/submission hashes and provenance.
The untuned baseline and other variants have no reported Kaggle score.

- `figures/`: selected figures used in analysis/reporting.
- `tables/`: small, reviewed result tables.
- `report/`: final report source and exported PDF.

Large generated predictions and models belong in `runs/`. Do not include raw
review text in Git-tracked notebook outputs or other automatically published logs.
