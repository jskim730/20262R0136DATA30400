# Stage-two hard-negative pool completion

Completed locally on 2026-11-10. This is offline mining and sampling preparation,
not an additional training run or a retrieval improvement measurement.

## Configuration and artifacts

- Configuration (`../configs/hard_negative_stage2.json`, removed in the cleanup)
- Workflow and array definitions (`../docs/Hard_negative_stage2.md`, removed in the cleanup)
- Output: `runs/hard_negative_stage2_20261110/` (39 files, about 79.38 MiB).
- Source checkpoint: `lora_e5_large_category_warm_full_05`, selected epoch 3,
  SHA-256 `2db73af7271bd15fa664acb493908ea9ea6cba50dcbbf2759d2ba95247304deb`.
- Current normalized LoRA embeddings reused after original/processed source,
  ID-order, checkpoint and artifact-hash verification. BM25 reused after the
  corresponding source/hash checks. No text re-encoding or GPU was required.
- Training: previous train 14,400 plus previous outer 4,000 = 18,400.
  Existing validation 1,600 preserved. The old outer is now training data.
- Full catalog: 50,000 products. Only the 18,400 training products contribute
  category labels; all other product path IDs remain unknown (`-1`).

| Source | Retained candidates per query | Sampled negatives |
|---|---:|---:|
| Same complete category path, LoRA Top-2 score | 12–20, mean 19.13 | 4 |
| Complete catalog, LoRA Top-2 score | 100 | 2 |
| Original BM25 Top-100 after gold removal | 99–100 | 1 |
| Uniform random | 0 | 0 |

Pool rows are score/rank ordered. Sampling is without replacement and removes
cross-source duplicates, with gold at slot zero. Four same-path negatives are
guaranteed; global/BM25 slots may also be same-path products. There is no random
fallback. Static pools are sampled using `[seed=42, epoch, canonical query index]`.

CPU float32 mining took 182.43 seconds; build including input checks and output
validation took 214.23 seconds. These timings do not include implementation or
the later independent verification.

## Validation

- Five synthetic tests passed, including end-to-end artifact reload, exact
  score/rank handling, overlap removal, held-out label exclusion and hash tampering.
- All 18,400 real queries passed pool and sampler validation. No positive product,
  duplicate sampled product or validation query row occurred in training lists.
- All 18,400 epoch-zero samples differed from epoch-one samples; repeated
  epoch-zero sampling was identical.
- Independent CLI verification passed after saving/reloading the pool.
- Gold ranks for all 18,400 rows exactly matched the previously archived LoRA
  Top-2 ranks: zero mismatches.
- Independently recomputed NumPy scores for all source pools of 12 representative
  queries differed by at most `2.980232238769531e-7` (tolerance `2e-6`).
- Syntax compilation and whitespace checks passed.

Detailed evidence: `validation.json`, `acceptance.json`, `diagnostics.json` and
the hash-pinned `manifest.json` inside the output directory.

## Sampled difficulty, epoch zero

| Source | Sampled negative count | Fraction scoring above gold |
|---|---:|---:|
| Same-path dense | 73,600 | 22.23% |
| Global dense | 36,800 | 21.08% |
| BM25 | 18,400 | 8.29% |

65.64% of all sampled negatives have a known identical full category path. Unknown
path products cannot be counted as same/different path. These are descriptive
training-pool statistics; they do not establish optimal sampling ratios or
performance gains. Difficulty by previous-train/added-outer groups, full pool
margins, overlap and diagnostic Recall@10/50/100/200 are in `diagnostics.json`.

## Remaining work

The pool and its portable `HardNegativePool.sample()` reader are ready. The
original 14,400-query training loader is preserved and does not consume this new
schema. A continuation entry point and GPU loss-specific LoRA gradient analysis
must use this split/sampler explicitly. No category-loss weight has been selected
and no additional fine-tuning has been run.
