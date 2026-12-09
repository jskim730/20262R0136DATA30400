# Preprocessing check with the Contriever tokenizer

Uses `facebook/contriever-msmarco` at revision `abe8c1493371369031bcb1e02acb754cf4e162fa`. The existing basic cleaning and catalog duplicate rules were applied, and the Contriever tokenizer was loaded for the final `[UNK]` span normalisation.

| Dataset | Rows | SHA-256 matches existing processed JSON | Normalisation statistics match |
|---|---:|:---:|:---:|
| catalog | 50,000 | yes | yes |
| train_gold | 20,000 | yes | yes |
| test_queries | 19,858 | yes | yes |

The two tokenizers have the same vocabulary file, the same fast-tokenizer rules after loading, and the same special tokens and `[UNK]` ID. The hashes of the seven original files were checked before and after the run, and product/query order, IDs, labels and metadata were verified as preserved.

To rerun from the project root (this is now `configs/preprocessing_contriever.json`); add `--download-tokenizer` on a fresh machine to fetch and verify the public tokenizer files:

```bash
python scripts/01_preprocess.py --config configs/preprocessing_contriever.json
```

The output is `data/processed/contriever`, and its hashes match the data used by the earlier Contriever evaluation. Evaluation inputs and the outer split were checked; embeddings and retrieval were not re-run.
