# Local CPU LambdaMART results (2026-11-04)

outer query predictions exclude their labels from ranker training/early stopping; upstream choices previously used all development labels

20,000 development queries; all 50,000 catalog products. Fixed gold-product 5-fold outer evaluation and 10% inner validation. Candidate misses remain failures.

| Method | R@10 | MRR@10 | NDCG@10 |
|---|---:|---:|---:|
| dense | 0.47495 | 0.27628 | 0.32320 |
| bm25 | 0.39410 | 0.21327 | 0.25580 |
| rrf | 0.53185 | 0.31308 | 0.36480 |
| lambda_base | 0.54725 | 0.30908 | 0.36551 |
| lambda_small | 0.54805 | 0.31643 | 0.37132 |

## Paired changes vs RRF

| Model | Delta R@10 (pp) | 95% interval (pp) | New hits | New misses |
|---|---:|---|---:|---:|
| lambda_base | +1.540 | [+1.200, +1.885] | 779 | 471 |
| lambda_small | +1.620 | [+1.265, +1.975] | 816 | 492 |

## Outer folds

| Model | Fold | R@10 | Best trees | Train candidate misses excluded | Seconds |
|---|---:|---:|---:|---:|---:|
| lambda_base | 0 | 0.53825 | 102 | 178 | 306.7 |
| lambda_base | 1 | 0.54900 | 37 | 165 | 862.9 |
| lambda_base | 2 | 0.53250 | 119 | 167 | 261.9 |
| lambda_base | 3 | 0.55325 | 13 | 188 | 98.9 |
| lambda_base | 4 | 0.56325 | 20 | 171 | 116.5 |
| lambda_small | 0 | 0.53550 | 113 | 178 | 275.9 |
| lambda_small | 1 | 0.54675 | 276 | 165 | 612.3 |
| lambda_small | 2 | 0.53250 | 178 | 167 | 435.2 |
| lambda_small | 3 | 0.55550 | 38 | 188 | 136.2 |
| lambda_small | 4 | 0.57000 | 176 | 171 | 337.7 |

Selected: `lambda_small` by OOF Recall@10 (smaller model on tie). Refit trees: 176.
Full test CSV: `runs/lambdamart_cpu_selected_test_20261104/ltr_submission.csv` (19858 rows, 11 columns, order/catalog/uniqueness verified).
CSV SHA-256: `595aa6fc09e45427e2dfb13bdd2269d1d06382523394bbe7c92dd40a3cdcd42d`.

Selection among variants uses OOF results, so selection bias remains. Upstream BM25/E5 choices previously used all development labels. Bootstrap intervals describe paired query variability, not selection uncertainty.
The full model is refit with the median best tree count from inner validation. No test labels or Kaggle scores select the budget.
The candidate recall is an upper bound, not achieved ranker quality. No Kaggle score is measured here.
AWS uses scripts/mlp.py and configs/ltr_mlp_aws.json only; LightGBM is a local CPU dependency. The E5 backbone remains frozen.
The JSON report contains source hashes, fold metrics and paired comparisons. Portable reference JSON/NPZ contain numeric OOF ranks and split indices, no review text.
For a controlled AWS comparison, reuse the local train candidate cache; compare_ltr.py checks exact pool and split identity.
46 tests passed, including separate-family guards, MLP import without LightGBM, restart equivalence and reference alignment. AWS GPU behavior remains unverified.

## 해석과 실행 위치

- 선택한 15-leaf 모델의 OOF R@10은 **54.805%**이며 RRF 53.185% 대비 +1.620%p다.
- 31-leaf 대비 차이는 +0.080%p, paired bootstrap 95% 구간은 [-0.175, +0.340]%p로 0을 포함한다. 두 tree 크기의 확실한 우열로 해석하지 않는다.
- 전체 데이터 재학습은 176 trees를 사용했다. Test CSV는 생성·형식 검증까지 완료했으며 Kaggle 점수는 미측정이다.
- 학습 시간은 해당 로컬 실행의 wall time이며 동시 후보 생성이나 실행 환경의 정지 영향을 포함할 수 있다. GPU 시간으로 환산하지 않는다.
- AWS에서는 `scripts/mlp.py`, `configs/ltr_mlp_aws.json`, `notebooks/05_ltr_experiments.ipynb`를 사용한다.
- 같은 후보로 비교하려면 로컬 `runs/ltr_candidates_cpu_20261104_full/`을 AWS로 별도 복사한다. 원본/임베딩/캐시/checkpoint는 Git 대상에서 제외된다.
