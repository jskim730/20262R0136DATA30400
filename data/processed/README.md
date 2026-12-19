# Processed data

`catalog.json` (50,000), `train_gold.json` (20,000) and `test_queries.json` (19,858) are the inputs for retrieval and training. They come with the Release `data.tar.gz`, and `data/processed/contriever/` holds byte-identical copies.

`python scripts/01_preprocess.py` rebuilds them from `data/raw/` with the rules in `configs/preprocessing.json` (HTML/entity/whitespace cleanup, exact Features/Description deduplication, spelling normalisation at tokenizer UNK positions; IDs, labels, order and metadata preserved, no truncation). The output is checked byte for byte against the frozen hashes. A byte-exact rebuild needs Python 3.12, `environment/requirements-preprocessing.txt` and `--download-tokenizer` on first use. To rebuild into a separate folder: `--output-dir data/reproduction --report-stem reports/preprocessing_reproduction`.
