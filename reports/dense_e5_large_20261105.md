# Processed-data E5-large: review aggregation for retrieval

2026-11-05.

Run: `runs/dense_e5_large_20261105_full`. Verification status: verified.

All 50,000 products were searched with frozen E5-large vectors over the same processed data. This is a development evaluation over all 20,000 labeled queries, not a held-out or Kaggle result. (E5-large-v2 was later ruled out and is not used on the final path.)

- Encoder: E5-large-v2 at a pinned revision, BF16 compute on GPU, stored as FP32.
- Search: local CPU FP32 exact search, seed 42, 4 threads, batch 32, deterministic tie breaking.
- Mean: inner product of the product vector with the normalised mean of the five review vectors.
- Max/Top-2/Top-3: for each product, the mean of the top 1/2/3 of the five per-review cosine scores.
- BM25: the existing fixed-configuration result on the same processed JSON, not re-tuned.

## Full development results

| Method | R@1 | R@10 | R@100 | R@500 | R@1000 | MRR@10 | R@10 hits |
|---|---:|---:|---:|---:|---:|---:|---:|
| mean | 15.545% | 43.435% | 79.830% | 94.570% | 97.340% | 0.232697 | 8,687 |
| max | 19.770% | 45.160% | 79.520% | 94.245% | 97.135% | 0.268699 | 9,032 |
| top2 | 20.815% | 49.105% | 83.195% | 95.925% | 98.040% | 0.287475 | 9,821 |
| top3 | 19.470% | 48.725% | 83.495% | 95.995% | 98.065% | 0.276854 | 9,745 |
| bm25 | 14.830% | 39.675% | 76.065% | — | — | 0.216326 | 7,935 |

## Recall@10 differences on the same queries

| Comparison | New hits | New misses | Difference (pp) | Paired bootstrap 95% interval (pp) |
|---|---:|---:|---:|---:|
| top3_vs_top2 | 796 | 872 | -0.380 | [-0.780, +0.030] |
| max_vs_mean | 2245 | 1900 | +1.725 | [+1.080, +2.355] |
| top2_vs_mean | 2147 | 1013 | +5.670 | [+5.120, +6.230] |
| top3_vs_mean | 1689 | 631 | +5.290 | [+4.825, +5.770] |
| top2_vs_bm25 | 3712 | 1826 | +9.430 | [+8.715, +10.165] |

Highest development R@10: **top2**. It was not automatically adopted for the final submission or training.
The intervals describe variability over the same development queries used to choose the method. They do not correct for selection bias or demonstrate generalisation.

## Screening

A fixed seed-42 sample of 4,000 queries, included in the full 20,000.

| Method | R@10 | R@100 | R@1000 |
|---|---:|---:|---:|
| mean | 42.900% | 79.375% | 97.525% |
| max | 44.900% | 79.300% | 97.425% |
| top2 | 48.825% | 83.825% | 98.250% |
| top3 | 48.850% | 83.625% | 98.100% |

## Verification and preservation

- 16 related unit tests and a smoke run on 32 real development queries passed; changed Python files passed a Python 3.10 syntax check.
- Input checks: hashes and ID/label alignment of the 7 original files, 14 encoder artifacts and the BM25 reference files.
- Hashes of the 30 retrieval artifacts were re-verified.
- For each method, the 20,000 × top-1000 rows were re-checked for uniqueness, ordering, catalog range, tie order and gold ranks.
- All metrics were recomputed from exact gold ranks.
- On the 32 development queries, the top-10 indices and FP32 scores matched exactly across the smoke run, the full run and label-free search.
- Full run 366.66 s, shared search 356.84 s; these are not per-method latencies.
- Earlier E5-base and BM25 runs and the original data were preserved; the existing scorer and top-m formulas were not changed.
- Code/config snapshots, per-method top-1000 indices and scores, all gold ranks and a per-query CSV are kept in the run.
- Post-processing/verification code and the detailed paired comparison are in `runs/dense_e5_large_20261105_analysis`.

## Scope of interpretation

Compared with earlier raw/E5-base/FP32 results, preprocessing, model and encoding precision all changed at once, so the difference is not attributed to E5-large alone. BM25 top-500/1000 was not measured with this reference cache.
This work compares aggregations only; no test submission, Kaggle upload or MLP training was done.
