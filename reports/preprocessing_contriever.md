# Processed data record

Source verification -> basic cleaning -> catalog duplicate/decoration cleanup -> tokenizer-aware normalisation, run as one program.
No intermediate dataset versions are read; the three JSON outputs are checked byte-for-byte against the frozen SHA-256 values.

- Output: `data/processed/contriever`

| Dataset | Rows | Rows changed from raw | Frozen hash match |
|---|---:|---:|---|
| catalog | 50,000 | 10,635 | yes |
| train_gold | 20,000 | 11,652 | yes |
| test_queries | 19,858 | 11,893 | yes |

```bash
python scripts/01_preprocess.py
```

Originals are read from data/raw/ and results written to data/processed/; retrieval, encoding and training read the processed data.
Use --download-tokenizer the first time to fetch the tokenizer files; their revision and file hashes are pinned and no review text leaves the machine.
A correct existing output is verified and reused. For an independent rebuild use --output-dir data/reproduction --report-stem reports/preprocessing_reproduction.
No embedding, retrieval, training or tuning happens in this step.
