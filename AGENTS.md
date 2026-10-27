# Workspace instructions

- The user manages GitHub uploads personally. Do not push or perform equivalent remote code updates unless the user explicitly changes that instruction. Local edits and validation are allowed. Current setup includes no automatic commit/push commands.
- Preserve the supplied originals in `data/raw/` and `reference/`. Validate them against `data/source_manifest.json`; do not print review text, summaries, or rewritten reviews in tool outputs or send them to external LLM services.
- Read relevant code/configuration before changes. Keep future model/training choices configurable and preserve baseline results, seeds, and independent run artifacts.
- Shared implementation belongs in `src/review_matching/`; notebooks and final shell entry points should call the same code. Resolve paths from the project root rather than a notebook's working directory.
- Distinguish implemented behavior from reserved placeholders. The training/retrieval method and AWS dependencies have not yet been selected. Do not claim a placeholder reproduces final results.
