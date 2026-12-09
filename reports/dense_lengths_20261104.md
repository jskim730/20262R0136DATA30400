# E5 token truncation and gold-rank diagnostics

Run date: 2026-11-04 KST. Run: `dense_lengths_20261104_v1`.

**Truncation of individual reviews explains few of the current failures. Plain concatenation would lose much more input.**
All source data was re-measured locally with the tokenizer at the same revision used for encoding.
No new vectors, retrieval results or model weights were produced. Performance figures are the saved full gold ranks of the four aggregation methods.

## Input loss: current per-review encoding vs plain concatenation

| Measure | Train (20,000) | Test (19,858) |
|---|---:|---:|
| Reviews longer than 512 tokens | 1,249/100,000 (1.249%) | 1,603/99,290 (1.614%) |
| Queries with at least one truncated review | **983 (4.915%)** | **1,222 (6.154%)** |
| Queries truncated when the five reviews are concatenated | **6,303 (31.515%)** | **6,590 (33.186%)** |
| Queries where concatenation drops at least one whole review | **4,404 (22.020%)** | **4,660 (23.467%)** |

Concatenating in the original order keeps 96.759% of the first review's tokens in train but only 49.424% of the last review's; in test, 96.142% and 46.334%.
These are content-token ratios measured from the offsets the tokenizer actually kept, excluding prefix and special tokens.
They are not retrieval results for concatenation itself.

A comparison of joint encodings should therefore include both plain and balanced concatenation with per-review token budgets matched, and record the difference in maximum input budget against per-review encoding.

## Product-side loss

**5,630 (11.260%)** of all catalog products and **2,078 (10.390%)** of train gold products are truncated.
With the current field order `title → store → features → description`, title and store are always kept.

| Product field | Token retention | Products with partial loss | Products losing the whole field |
|---|---:|---:|---:|
| title | 100.000% | 0 | 0 |
| store | 100.000% | 0 | 0 |
| features | 99.361% | 796 | 0 |
| description | 82.475% | 5,055 | 225 |

Field-name and value tokens are counted together; passage prefix and special tokens are excluded.
Empty fields are not counted as complete loss. Most truncation falls on the description.

## Cross groups on the same development queries

| Review truncated | Gold product truncated | Queries | Mean R@10 | Top-2 R@10 | Top-2 R@1000 |
|---|---|---:|---:|---:|---:|
| no | no | 17,063 | 43.199% | 46.985% | 97.421% |
| no | yes | 1,954 | 46.571% | 47.339% | 98.925% |
| yes | no | 859 | 51.106% | 54.482% | 99.534% |
| yes | yes | 124 | 69.355% | 71.774% | 100.000% |

Truncated groups did not perform worse. Longer inputs may carry more clues, and product/review difficulty varies together with length, so this table alone cannot show that truncation is harmful or harmless.
The real effect has to be measured by re-encoding the same queries with only the truncation handling changed.

Of the 10,501 Top-2 top-10 failures, **9,046 (86.144%)** are queries where neither the reviews nor the gold product are truncated.
Of the 465 failures outside the top 1000, 440 are in the same group.
So most of the room for improvement lies where no query or gold input tokens are lost.
These numbers do not rule out rank changes caused by chunking other candidate products.

If only the review side changed and product vectors and the other query vectors were reused, 983 queries would be affected.
426 of them are current top-10 failures, so the development Recall@10 gain from this limited review-side (TQ) handling is at most **+2.130 pp** even if all were recovered. This is an arithmetic ceiling for a fixed input change, not a prediction.
Product-side changes can reorder candidates for every query, so the same calculation does not apply.

## Top-2 gold ranks

| Rank | Queries | Share |
|---|---:|---:|
| 1–10 | 9,499 | 47.495% |
| 11–100 | 6,988 | 34.940% |
| 101–1000 | 3,048 | 15.240% |
| above 1000 | 465 | 2.325% |

## Follow-up priorities

1. With the existing vectors, add a limited Top-3/Top-4 mean comparison to settle the review aggregation choice.
   Top-1 (Max), Top-2 and Top-5 (rank-equivalent to the mean vector) were already compared.
2. For the real effect of truncation handling, compare against the current handling as control: chunking only long reviews (TQ), only long products (TP), and both (TQP), on the same 4,000 queries.
   All long products in the full catalog must be handled, independent of labels.
3. For joint inputs, separate the effect of input structure from token budget with a comparison on the 13,697 train queries whose concatenation is not truncated, and a balanced-concatenation comparison on all queries.
4. These results alone do not show that a larger model is or is not needed.

## Verification and reproduction

- Hashes and ID order of the 7 original files and the encoder and retrieval artifacts were verified.
- The original token_stats for catalog/train/test **matched exactly on every item**.
- For every row, the sums of before/kept tokens over fields and reviews plus prefix/special tokens match the full and truncated lengths; total removed tokens also match.
- The tokenizer's actual output, which keeps the final SEP, was used, so the last token is not double-counted.
- 13 related dense checks passed; cross groups and gold-rank buckets sum to 20,000.
- Test data was used for length statistics only; no gold ranks or recall were computed on it.
- No review text, product text, summaries or rewrites appear in outputs or reports.

The script used, `scripts/check_dense_lengths.py`, was removed in the cleanup and remains in the history (before commit `5d73d4f`). It needs the earlier encoder/retrieval artifacts and the local tokenizer at the same revision.
Machine-readable results (`dense_lengths_20261104.json`, removed in the cleanup), [run summary](../runs/dense_lengths_20261104_v1/summary.json),
[per-query lengths and gold ranks](../runs/dense_lengths_20261104_v1/per_query.csv).
