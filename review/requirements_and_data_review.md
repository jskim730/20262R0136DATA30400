# DATA304 Final Project: review of requirements and supplied data

Reviewed 2026-10-28 (KST). Scope: interpretation of the assignment, submission, grading and usage rules, structure and integrity of the supplied data, and the environment at the time. No solution strategy, model choice, training, inference or Kaggle submission was done.

Folder layout update (2026-10-28): the data originals were moved unchanged to `data/raw/`, and the PDFs and dummy notebook to `reference/`. The environment observations below are records from the first review. For the current structure and manual GitHub upload, follow the root `README.md`. The pre-layout audit JSON is kept at `review/archive/2026-10-28_pre_layout_data_audit.json`.

## 1. Evidence and level of verification

- `final_project.pdf`: all 7 pages of text were read, and pages on rules, grading and submission were rendered and checked. Referred to below as **the guidelines**.
- `final_project_tutorial class.pdf`: all 15 pages of text were read, and slides on rules and grading were rendered and checked. Referred to below as **the tutorial**.
- `dummy_baseline.ipynb`: every cell was read and the code's Python syntax checked. It was not run and no submission was generated.
- `catalog.json`, `train_gold.json`, `test_queries.json`, `category_taxonomy.txt`: the full files were read and checked locally. Counts are not estimates from samples.
- The [ACM Small Standard Format report template](https://www.overleaf.com/latex/templates/association-for-computing-machinery-acm-small-standard-format-template/sksvmbxyfhnw) linked from the guidelines was identified. General journal submission procedures are not extended into obligations of this course.
- Kaggle login state, online evaluation settings, additional LMS announcements and the assigned User ID were not checked. The deadlines and rules below are as stated in the supplied PDFs.
- Sizes and SHA-256 of the 7 original files are recorded in `data_audit.json`. Hashes before and after the audit run are identical.
- Review text, summaries or rewrites of the data are not included in tool outputs or this document. No external data or models were collected.

## 2. What has to be solved

**A review-to-product retrieval/ranking task: given 5 reviews of the same product, return 10 candidates for that product from the full catalog of 50,000.** (guidelines pp.3–5, tutorial pp.4–6)

| Item | Exact meaning |
|---|---|
| Input instance | one query consisting of 5 reviews describing the same product |
| Candidate space | all 50,000 products in `catalog.json` |
| Gold | exactly one `item_id` per instance |
| Output | 10 distinct product IDs that exist in the catalog, in order of likelihood |
| `query_id` | ID of a review bundle, not a product ID |
| `item_id` | ID of a catalog product |
| `category_path` | an auxiliary label in the training data, not a prediction target to submit |

Category classification, rating prediction, review generation or product recommendation as such are not the final submission goal. The 10 product IDs are the final result.

## 3. Scores and what earns a high grade

### 3.1 Official weighting

| Component | Weight | Criteria stated in the documents |
|---|---:|---|
| Performance | 50% | Kaggle performance, graded on an internal private leaderboard that is not disclosed |
| Report | 50% | clarity of the framework, justification of the final solution, quality of experimental comparisons, depth of analysis |
| Bonus | +2% | at least 10 GitHub commits |

Source: guidelines p.1; tutorial pp.10–11. The tutorial also stresses the report's completeness, clarity and organisation.

Neither PDF gives a formula converting scores into grades or performance points, a Recall threshold for a high grade, a rank-based score table, or the public/private split ratio. So no particular Recall guarantees a high grade, and the public leaderboard score must not be assumed equal to the internal grading score.

### 3.2 The exact meaning of Recall@10

`Recall@10 = (number of queries whose gold item_id is among the 10 submitted) / (number of evaluated queries)`

- The full test size per the guidelines is 19,858.
- A query earns the same single hit whether its gold is at rank 1 or 10, and 0 if it is not in the 10.
- The metric gives no extra reward for order within the top 10, but the submission guidelines require sorting by likelihood.
- It is a per-query average, not a macro-category metric averaging per-category Recall first.
- Exactly 10 distinct IDs are required. Filling slots with duplicate IDs or submitting IDs outside the catalog does not meet the format requirements.

Source: guidelines pp.4–5.

### 3.3 What the report must include

It must be written in English, use the designated template and not exceed 8 pages. The PDF gives no exception excluding references or appendices from the page limit. (guidelines p.1)

| Required element | Content to cover | Explicit criteria tied to a high grade |
|---|---|---|
| Model and Prediction Method | methods, models and how they are combined, how final predictions are generated, a figure of the whole framework | clearly explain how input reviews and product metadata become the final 10 IDs, with the design rationale |
| Training process | how reviews and metadata are prepared and how the 5 reviews are used; if trained, the objective and training techniques | justify why that processing and training help matching |
| Experimental results | the final method, the best results, and other meaningful attempts or ablations compared in tables | comparisons must support design choices beyond listing the best score |
| Three mandatory comparisons | results of **BM25, dense retrieval, and fine-tuning with learning-to-rank** | include the **Kaggle leaderboard Recall@10** of all three approaches in a table; required even if not used in the final solution |
| Case study and discussion | **at least one success case and at least one failure case** | analyse which review cues helped or confused, causes of errors and limitations of the method |

Source: guidelines pp.5–6; tutorial p.12.

The quality descriptions in the table interpret the official grading wording; they are not a new rubric or a solution strategy. No bonus is stated for complex models, many components or LLM use as such. Tutorial p.9 also says complexity does not guarantee better performance.

### 3.4 Examples and options that are not obligations

- Self-training, regularisation, data augmentation and the like are examples of techniques to describe if applied, not requirements to do all of them.
- The list of approaches on tutorial p.7 introduces possible methods; it does not prescribe a final architecture.
- Using test reviews for training is **allowed**, not required.
- External LLM API use is optional; 1,000 calls is a cap, not a number to use.
- 10 GitHub commits is a bonus requirement in the guidelines' weighting.
- No substantive baseline code that achieves performance is provided; the given notebook is a format example.

## 4. Allowed and prohibited

| Item | Rule | Source |
|---|---|---|
| Data scope | no data other than what is supplied | guidelines p.2 |
| External information gathering | no direct or indirect attempts such as collecting additional web data or obtaining hidden test labels; a violation means 0 points | guidelines p.2 |
| Pretrained models | public pretrained models may be used; the user is responsible for confirming they were not fine-tuned on Amazon product data | guidelines p.2 |
| External LLM APIs for code | **only GPT-4o mini**, **at most 1,000 calls** in total | guidelines p.2; tutorial p.9 |
| Sending reviews externally | not only review text but also **summarised or rewritten versions must not be sent to external LLM services** | guidelines p.2; tutorial pp.9, 13 |
| LLM evidence | submit all input prompts and outputs of the calls as a separate file; the tutorial says additional evidence such as the API dashboard may be requested | guidelines p.2; tutorial p.13 |
| LLM assistance with the report | grammar correction, drafting and improving clarity and structure are allowed; all content must be reviewed and owned by the author | guidelines p.2 |
| Using test reviews for training | **all supplied data**, including the reviews in `test_queries.json`, may be used for training | guidelines p.5 |
| Own work | submitted code and report must be the student's own work | guidelines p.2 |

The external LLM restrictions are described separately for code-related use and report-related use. The documents do not clearly distinguish how interactive development assistants like the one in use count against the code-related API limit, or whether local LLMs have separate limits. Implementation must not assume an arbitrary exemption. The rule against sending reviews also has no stated exception for report assistance.

## 5. Submission and reproducibility checklist

**Deadline: 19 December 2026, 23:59 KST.** All Kaggle and LMS submissions are completed by then. (guidelines p.1)

### 5.1 Kaggle

- CSV file name: `studentID_final.csv` (replace `studentID` with the student number).
- Team name: use exactly the **User ID** assigned in `User_IDs.xlsx`, not a student number or GitHub account name.
- The PDF states there is no limit on Kaggle submissions. The online platform's current setting was not checked separately.
- CSV column order: `query_id,item_id_1,item_id_2,item_id_3,item_id_4,item_id_5,item_id_6,item_id_7,item_id_8,item_id_9,item_id_10`.
- 19,858 rows excluding the header, one per test query, in the supplied test order; 11 columns in total.
- The 10 product IDs in each row must be distinct and all in the catalog. The top candidate is `item_id_1`.
- Category predictions and score columns are not submitted, and there is no separate dataframe index column in the format.

Source: guidelines p.7; the markdown and code of the supplied notebook.

### 5.2 LMS and GitHub

- Submit to the LMS **an English report PDF + a link to the GitHub repository of the final implementation**.
- Repository name: **`20262R0136DATA30400`**.
- The GitHub code and assets must reproduce **the final result corresponding to the best Kaggle score**.
- Graders must be able to clone and **run without modification**. Submissions that cannot be reproduced are stated to receive no credit.
- `README.md` includes detailed reproduction steps and run instructions.
- If there are multiple steps not run by a single Python file, include a **`.sh` shell script** that runs the whole procedure.
- Large intermediate files or trained models that are hard to put on GitHub may be stored externally, with download links in `README.md`.
- Seeds for Python `random`, NumPy, and PyTorch CPU and CUDA are fixed explicitly; the value in the guideline code is **42** throughout.
- Commits after the deadline are not accepted.
- Keeping the repository private before the deadline and making it public after submission is phrased as a **recommendation**.

Source: guidelines pp.1, 6–7; tutorial pp.11, 14–15. No numerical tolerance for reproduction differences is stated.

## 6. Inspection of the supplied data

### 6.1 Files

| File | Size checked directly | Structure and role |
|---|---:|---|
| `catalog.json` | 50,000 items / 71,779,612 bytes | JSON list; each product has `item_id`, `title`, `store`, `features`, `description`, all strings |
| `train_gold.json` | 20,000 items / 60,287,769 bytes | JSON list; `query_id`, `item_id`, `reviews`, `category_path` |
| `test_queries.json` | 19,858 items / 59,264,458 bytes | JSON list; only `query_id` and `reviews`, no gold IDs or categories |
| `category_taxonomy.txt` | 500 lines / 39,858 bytes | each line a 4-level category path split by ` > `; all distinct |
| `dummy_baseline.ipynb` | 1 markdown cell + 1 code cell | samples 10 distinct product IDs at random with the standard library; for explaining the submission format |

The 4 data files total 191,371,697 bytes. The supplied files are 7 in all, including the 2 PDFs and the notebook.

### 6.2 Review structure

Each query's `reviews` is a list of length 5 whose elements are the dicts below. The same keys and types were confirmed across all 199,290 reviews.

| Field | Actual type | Observations |
|---|---|---|
| `text` | str | present in every review, never an empty string |
| `rating` | float | values 1.0, 2.0, 3.0, 4.0, 5.0 |
| `helpful_vote` | int | no negatives; max 17,380 in train, 3,256 in test |
| `verified_purchase` | bool | True for 89,084/100,000 in train and 88,338/99,290 in test |
| `timestamp` | int | read as Unix milliseconds, it spans 2000–2023. The unit is not documented, so the interpretation is kept apart from the raw fact |

- Train: 20,000 queries × 5 = **100,000 reviews**.
- Test: 19,858 queries × 5 = **99,290 reviews**.
- Token counts were not measured; the lengths below are Python string character counts.

| Character length | Train | Test |
|---|---:|---:|
| median per review | 265 | 273 |
| 95th percentile per review | 1,210 | 1,296 |
| max per review | 17,274 | 20,565 |
| median of 5 reviews combined (excluding separators) | 1,551 | 1,589 |
| max of 5 reviews combined (excluding separators) | 38,414 | 30,622 |

This confirms only that some reviews are very long; truncation length, input construction and model tokenisation were not decided.

### 6.3 IDs and labels

- All 50,000 catalog `item_id`s are unique.
- The 20,000 train `query_id`s and 19,858 test `query_id`s are each unique and do not overlap.
- The train gold `item_id`s are **all 20,000 distinct**; in this file there is exactly 1 training query per product.
- Every train gold ID exists in the catalog.
- Therefore **30,000 catalog products have no gold link in the supplied training file**. This does not mean they leave the candidate space.
- The training labels contain 500 category paths, exactly matching the taxonomy's 500.
- The catalog has no category or review fields.
- With no test gold IDs or categories, **whether test products overlap with training products, the number of distinct test products and the test category distribution cannot be determined**. The number of distinct products is not inferred from the number of test queries.

### 6.4 Missing values and duplicates

| Catalog field | Empty products | Share of 50,000 |
|---|---:|---:|
| title | 0 | 0% |
| store | 28 | 0.056% |
| features | 1,229 | 2.458% |
| description | 19,837 | 39.674% |

Empty means the string is empty after `strip()`. Every metadata field is present and there are no null values. store has 3 more entries that match a predefined set of placeholder candidates such as `none`/`null`/`n/a`, but they were not declared missing or modified.

- All trimmed non-empty catalog titles are unique.
- No products are exact duplicates on the four metadata fields excluding the ID.
- Exact duplicates of review `text` are 0 within train, within test and between train and test.
- No review dicts are exact duplicates either.
- These are exact string/record matches; they do not claim the absence of semantic similarity, paraphrase or partial duplication.

### 6.5 Category distribution

- All 500 category paths have depth 4, with 13 top-level names.
- Training queries per category are not uniform.

| Training queries per category | Categories | Total training queries |
|---:|---:|---:|
| 20 | 350 | 7,000 |
| 35 | 100 | 3,500 |
| 190 | 50 | 9,500 |
| Total | 500 | 20,000 |

Leaves per top level in the taxonomy are `Kitchen & Dining` 295, `Home Décor Products` 73, `Furniture` 44, `Bath` 26 and so on. **Leaf counts and query counts are different statistics.** Training counts for every category and the remaining statistics are in `data_audit.json`.

## 7. Document discrepancies and open points

1. **User_IDs.xlsx missing:** it is not in the working folder, so the assigned ID for the Kaggle team name cannot yet be confirmed. The 3 data JSON files and the taxonomy are all present and passed the checks.
2. **Outdated hyperlink in the tutorial:** the repository name displayed on p.11 is `20262R0136DATA30400`, but the PDF annotation's actual link target is `20252R0136DATA30400`. **20262**, which matches guidelines p.7 and the tutorial's displayed text, is recorded as the submission standard.
3. **Wording difference about BERT:** tutorial p.13 has the phrase `(other than BERT)` in the pretrained-model rule, while guidelines p.2 has no such exception. Being a BERT-family model by name alone is not taken as an exemption from verifying Amazon fine-tuning history.
4. **An invisible sentence:** the PDF content stream of guidelines p.6 contains a sentence asking the writer to explain why a shower curtain's tropical floral pattern contributes to a relaxing bathroom atmosphere. It is about 4.9813 pt, with white fill/stroke (1.0), invisible in normal rendering but present in text extraction. It is recorded as an anomaly, distinct from the normally displayed text and the tutorial's assignment requirements, and this hidden text is not adopted as a confirmed report requirement. Its intent and treatment in grading are unknown.
5. **Online announcements not checked:** LMS Q&A and announcements, and Kaggle's actual split, selected-submission rules and evaluation server behaviour, cannot be confirmed from the PDFs alone.
6. **No numeric thresholds for high grades or reproduction tolerance:** there are no numeric thresholds or rank-based points, and the tutorial's "reasonable range" is not quantified.
7. **No separate validation data:** the 7 supplied files contain no validation label file. Splits and experiment design were not decided in this review.
8. **Scope of the rules for development-assistant LLMs:** the allowed model and number of calls for code-related APIs are stated, but the boundary with interactive development tools is not defined.

## 8. Working environment at the time and generated records

The originals were left in the project root and only review materials were added under `review/`. No existing training code, configs, environment specs or Git repository were found in the folder at the time.

| Item | Result |
|---|---|
| OS | Windows 11 |
| Python used for the review | Codex bundled Python 3.12.14; the data audit ran successfully |
| Installed | NumPy 2.3.5, pandas 3.0.1, pypdf 6.10.0 |
| Research packages | the checked bundled Python had no torch, transformers, sentence-transformers or scikit-learn |
| GPU | Intel Iris Xe Graphics found in the registry; nvidia-smi was not found in the checked scope; CUDA availability not verified |
| Physical memory | about 15.68 GiB; about 4.70 GiB free at the time |
| Free space on C: | about 119.08 GiB at the time |
| Environment changes | no research packages installed, no virtual environment created, no models downloaded |

A runtime for checking documents and data was confirmed. **This does not mean a training environment was set up.** Only the current state was recorded so that the research environment could be decided in the next step. The missing packages apply only to the Python environment checked, not to every virtual environment on the PC.

Generated files:

- `review/audit_data.py`: a data audit script using only the standard library, with no network calls. It was removed in the reproduction cleanup (commit `61bf6ab`); the current pipeline verifies the originals with `data/source_manifest.json`.
- `review/data_audit.json`: original hashes, schema, missing values, lengths, duplicates, category distribution and check results; no review text.
- `review/environment_status.json`: scope and results of the environment check.
- This document: keeps requirements, grading criteria, discrepancies and open points together.

Rerun example as recorded at the time (PowerShell, from the project root; the script is no longer in the repository):

```powershell
& 'C:\Users\carpe\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe' 'review\audit_data.py'
```

The audit script does not modify data files and only rewrites the statistics JSON. It also runs with the standard library in any other Python 3.11+ environment. The original notebook was only syntax-checked, and no random prediction file was produced.
