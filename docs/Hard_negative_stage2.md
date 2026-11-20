# Category-aware hard negatives for additional LoRA fine-tuning

This workflow prepares offline candidate pools and a deterministic sampler. It
does not run gradient diagnostics, update the encoder, or start fine-tuning.
Shared code is in `src/review_matching/hard_negatives.py`; the CLI calls it directly.

## Inputs and split

- Checkpoint: `runs/lora_e5_large_category_warm_full_05/best.pt` (selected epoch 3).
- Existing normalized review/product embeddings from the same checkpoint:
  `runs/lora_e5_large_category_warm_full_05_embeddings/`.
- Existing processed-input BM25 search: `runs/bm25_v3_fixed_20261104_full/`.
- Canonical processed catalog/train inputs are checked against their manifests,
  source hashes, original supplied files, and ID order. Embedding and BM25 files
  are checked against their artifact hashes before reuse.
- Training is the union of previous train 14,400 and outer 4,000, in canonical
  query order. Previous validation 1,600 and its product groups remain separate.
  There is no new outer test split.

Only the enlarged training queries supply category labels. Category path IDs for
all other catalog products remain `-1`, even though their embeddings are still
searched globally. The mapping is not filled using validation labels or predicted
categories. Paths use the complete four-level taxonomy, not only the leaf name.

## Pools and sampling

Configuration: `configs/hard_negative_stage2.json`. Depths and sampling counts
are configurable; the initial policy is:

| Pool | Candidate generation | Stored depth | Sample per query/epoch |
|---|---|---:|---:|
| `same_path` | Training products with the exact gold category path, ranked by current LoRA score | up to 20 | 4 |
| `global_dense` | Complete 50,000-product catalog, ranked by current LoRA score | 100 | 2 |
| `bm25` | Original BM25 Top-100, retaining its order | up to 100 after gold exclusion | 1 |

Dense scores use the existing training aggregation, `top2`: each candidate's
mean of its two highest review cosine scores. Inputs are `[B,5,1024]` review
vectors and `[50000,1024]` product vectors; shared `retrieval_scores` produces
`[B,50000]`. Scoring is CPU float32, without silent renormalization or ANN.
Exact score ties use ascending original catalog position.

Gold products and duplicate IDs are removed from each pool. Same-path candidates
are searched within the complete known same-path set, so they need not appear in
global Top-100. BM25's retained depth is 99 or 100 if its original results contain
no duplicates, depending on whether gold was retrieved. Missing entries are
padded with index `-1` and metadata zero; `*_counts.npy` is authoritative.

The sampler selects same-path candidates first, then global dense, then BM25.
At every step it excludes already selected IDs. All seven negatives are distinct;
gold occupies slot zero of the resulting eight-product list. Sampling is uniform
within each retained pool, without replacement, seeded by
`[seed, epoch, canonical_query_index]`. There is no uniform-catalog random slot or
random fallback. Insufficient remaining candidates raise an error.

The fixed pool is reused across epochs while sampled combinations change. The
4/2/1 counts and depth 20/100/100 are initial experiment settings, not measured
optima. Global slots and BM25 slots can also contain same-path products; four is
the guaranteed same-path quota, not a maximum.

## Commands

Run from the project root (relative config paths are resolved from that root):

```powershell
.venv/Scripts/python.exe scripts/hard_negatives.py build --config configs/hard_negative_stage2.json
.venv/Scripts/python.exe scripts/hard_negatives.py verify --config configs/hard_negative_stage2.json
.venv/Scripts/python.exe -m unittest discover -s tests -p test_hard_negatives.py -v
```

Build refuses to overwrite an existing output folder. Choose another
`output_dir` for a changed checkpoint, aggregation, split or policy. The saved
manifest pins input identity, source checkpoint, source splits, artifact hashes,
config, code snapshot, runtime and output hashes. It records that the previous
outer is now training data. No review text or product text is copied into the pool.

## Output and downstream use

Default output: `runs/hard_negative_stage2_20261110/`.

- `manifest.json`, `provenance.json`, `config.json`, `code/` record reproducibility.
- `splits.json` and `source_splits.json` record new and previous query membership.
- `train_query_indices.npy` aligns every pool row to the canonical query index.
- `train_gold.npy`, `train_categories.npy`, `product_path_ids.npy`, `taxonomy.json`
  contain only the training labels needed for supervised continuation.
- `*_indices.npy`, `*_counts.npy`, `*_dense_scores.npy`, `*_dense_ranks.npy` and
  `*_source_ranks.npy` contain the three source pools and aligned metadata.
- `bm25_source_scores.npy` retains BM25 scores separately from dense scores.
- `gold_dense_scores.npy` and `gold_dense_ranks.npy` support difficulty analysis.
- `sampled_epoch0_indices.npy` is a reproducible example for all training queries;
  it does not replace per-epoch sampling.
- `validation.json` records full pool/sampler checks. `diagnostics.json` records
  score margins, higher-than-gold fractions, known/unknown path fractions,
  dense/BM25 overlap, and diagnostic Recall@10/50/100/200. Statistics are separated
  into previous-train and added-outer groups. These are training diagnostics,
  not new validation or holdout performance.

Use the pool independently of the old baseline data loader:

```python
from review_matching.hard_negatives import HardNegativePool

with HardNegativePool("runs/hard_negative_stage2_20261110") as pool:
    query_index = int(pool.rows[0])
    candidate_catalog_indices = pool.sample(query_index, epoch=0)
    # [gold, same_path x4, global_dense x2, bm25 x1]
```

The directory above is relative to the caller; CLI/config paths are project-root
resolved. Use an absolute directory when calling the reader from a notebook.
The reader verifies all saved artifact hashes and rejects validation query rows.
Use the context manager to release Windows memory-mapped file handles.

This pool schema intentionally differs from the original 14,400-query
`lora_e5_large_prepared` format. The old `scripts/lora.py train` command does not
yet consume it. A continuation training entry point must use these split and
sampling definitions explicitly, warm-start the existing LoRA/category weights,
and create a fresh optimizer/scheduler/run. Gradient measurements must recompute
encoder forward passes on the sampled texts; detached saved embeddings cannot
provide gradients into LoRA. Category-loss weight remains to be chosen from those
measurements and validation retrieval metrics.
