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

[Frozen E5 four-method comparison](dense_four_methods_20261104.md) evaluates
mean/max/top2/medoid with exact search over all 50,000 products. Top-2 achieved
47.495% Recall@10 on all 20,000 development queries (no held-out split or Kaggle
score). It includes the existing 4,000-query screen, paired comparisons, candidate
recall and a diagnostic-only any-review oracle. Full vectors and predictions stay
in the referenced run folder; small aggregate JSON/CSV results remain here.

[E5 Top-2 submission receipt](dense_top2_submission_20261104.md) links the full
19,858-query test CSV and records its SHA-256 and validation.
[E5 Kaggle result](dense_kaggle_20261104.md) records the user's reported Recall@10
of 0.49561 and binds it to that CSV. Submission ID and leaderboard split remain unknown.

[E5 length diagnostics](dense_lengths_20261104.md) verify the original tokenizer
statistics exactly, then report actual field/review retention and rank groups.
[Top-m refinement](dense_topm_20261104.md) adds only top-3/top-4 means to the frozen
comparison. Top-3 has 47.890% full-development Recall@10, with a paired difference
interval that includes zero; its external performance remains unverified.

The user selected Top-2 (Kaggle 0.49561) as the frozen zero-shot dense baseline
and decided not to submit Top-3. The prepared CSV remains preserved.
[Hybrid/LTR decision plan](../docs/Hybrid_LTR_실험계획.md) separates frozen-feature
ranking, encoder fine-tuning, and input/model changes.
[Candidate union diagnostics](hybrid_candidate_diagnostics_20261104.json) reuse
verified saved rankings; candidate coverage is not final hybrid Recall@10.

[LTR implementation validation](ltr_validation_20261104.md) records 43 passing
tests and a real 128-query/full-catalog CPU smoke of six LambdaMART/MLP variants,
plus refit and 16-query test preview validation. This is not a performance
comparison; AWS GPU and full 5-fold experiments remain unverified.

[Local CPU LambdaMART results](lambdamart_cpu_20261104.md) record the subsequent
full 20,000-query 5-fold evaluation of 31/15-leaf rankers, full-data refit and
test CSV validation. The portable `lambdamart_20261104_reference.json` and NPZ
provide OOF ranks for AWS MLP comparisons with exact pool/split checks.
AWS MLP execution remains separate and unverified.
