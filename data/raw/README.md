# Original dataset

`python scripts/00_release.py download` places the supplied files here from the GitHub Release:

- `catalog.json`
- `train_gold.json`
- `test_queries.json`
- `category_taxonomy.txt`

They are not edited. Every pipeline stage verifies them against `../source_manifest.json`
(size and SHA-256) before it starts.
