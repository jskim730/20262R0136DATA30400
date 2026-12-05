"""Review memory: propagate labels from similar labeled queries to their products.

Graph view: test query -(review TF-IDF similarity)- labeled query -(gold label)- product.
Each labeled query in train_gold has a distinct product, so the gold product of a query's
most similar *other* labeled query is never correct during development. Development runs
therefore measure only the cost of inserting memory candidates; any gain comes from test
queries that share a product with a labeled query (confirmed by a Kaggle probe, 2026-11-17).

The step post-processes any base top-10 and uses no pretrained model.
"""

import argparse
import csv
from collections import Counter
import json
from pathlib import Path
import platform
import re
import time

import numpy as np
import scipy
import scipy.sparse as sp

from .bm25_experiment import validate_submission
from .encoder_data import file_sha256, load_source
from .paths import PROJECT_ROOT, project_path


CONFIG_KEYS = {"token_pattern", "min_df", "max_df_fraction", "chunk", "slots", "min_similarity"}
SUBMISSION = "review_memory_submission.csv"
HEADER = ["query_id"] + [f"item_id_{i}" for i in range(1, 11)]


# Small torch-free helpers so this CPU step needs only NumPy and SciPy, like BM25.
def resolve(path):
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def verify_originals():
    manifest = read_json(PROJECT_ROOT / "data/source_manifest.json")
    for entry in manifest["files"]:
        path = PROJECT_ROOT / entry["path"]
        if path.stat().st_size != entry["bytes"] or file_sha256(path) != entry["sha256"]:
            raise ValueError("Original differs from source manifest: " + entry["path"])
    return len(manifest["files"])


def write_submission(path, query_ids, catalog_ids, ranked):
    if ranked.shape != (len(query_ids), 10) or (ranked < 0).any() or (ranked >= len(catalog_ids)).any():
        raise ValueError("Expected ten valid catalog positions per query")
    with Path(path).open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(HEADER)
        for query_id, row in zip(query_ids, ranked):
            writer.writerow([query_id] + [catalog_ids[int(i)] for i in row])
    return validate_submission(path, query_ids, catalog_ids)


def load_memory_config(path):
    config = read_json(path)
    if set(config) != CONFIG_KEYS:
        raise ValueError("Review memory config keys differ from " + ", ".join(sorted(CONFIG_KEYS)))
    for key in ("min_df", "chunk", "slots"):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError("Expected positive integer: " + key)
    if config["slots"] > 10:
        raise ValueError("At most ten memory slots fit in a top-10")
    if not 0 < config["max_df_fraction"] <= 1 or not 0 <= config["min_similarity"] <= 1:
        raise ValueError("Fractions must lie in [0, 1]")
    re.compile(config["token_pattern"])
    return config


def review_bags(rows, pattern):
    """Lowercased token counts of each query's five reviews joined by spaces."""
    token = re.compile(pattern)
    return [Counter(token.findall(" ".join(review["text"] for review in row["reviews"]).lower()))
            for row in rows]


def fit_tfidf(bags, min_df, max_df_fraction):
    """[N] bags -> L2-normalized CSR float64 [N, V]: (1 + log tf) * (log((N+1)/(df+1)) + 1).

    The vocabulary keeps words with min_df <= df <= max_df_fraction * N, in sorted order.
    """
    vocab, idf = tfidf_vocabulary(bags, min_df, max_df_fraction)
    return tfidf_rows(bags, vocab, idf), len(vocab)


def tfidf_vocabulary(bags, min_df, max_df_fraction):
    """Fit the fit_tfidf vocabulary {word: column} and IDF weights [V] on [N] bags."""
    doc_freq = Counter()
    for bag in bags:
        doc_freq.update(bag.keys())
    words = sorted(w for w, c in doc_freq.items() if min_df <= c <= max_df_fraction * len(bags))
    idf = np.log((len(bags) + 1) / (np.asarray([doc_freq[w] for w in words], dtype=np.float64) + 1)) + 1
    return {word: j for j, word in enumerate(words)}, idf


def tfidf_rows(bags, vocab, idf):
    """Bags -> L2-normalized CSR [N, V] under a fitted vocabulary. Unknown words are dropped."""
    rows, cols, values = [], [], []
    for r, bag in enumerate(bags):
        for word, count in bag.items():
            j = vocab.get(word)
            if j is not None:
                rows.append(r)
                cols.append(j)
                values.append((1.0 + np.log(count)) * idf[j])
    matrix = sp.csr_matrix((np.asarray(values, dtype=np.float64), (rows, cols)), shape=(len(bags), len(vocab)))
    norms = np.sqrt(np.asarray(matrix.multiply(matrix).sum(axis=1)).ravel())
    norms[norms == 0] = 1.0
    return sp.diags(1.0 / norms).dot(matrix).tocsr()


def nearest_rows(queries, memory, k, chunk, exclude=None):
    """[Q, V], [M, V] -> similarities [Q, k] (descending) and memory rows [Q, k].

    exclude[q] is a memory row that query q may not use (-1 for none). With k=1 ties keep the
    lower row; with k>1 rows are ordered by (-similarity, row) after an exact top-k partition.
    """
    if not 1 <= k <= memory.shape[0]:
        raise ValueError("Invalid neighbor count")
    memory_t = memory.T.tocsc()
    best = np.empty((queries.shape[0], k), dtype=np.float64)
    rows = np.empty((queries.shape[0], k), dtype=np.int64)
    for start in range(0, queries.shape[0], chunk):
        scores = (queries[start:start + chunk] @ memory_t).toarray()
        if exclude is not None:
            local = np.flatnonzero(exclude[start:start + len(scores)] >= 0)
            scores[local, exclude[start + local]] = -np.inf
        if k == 1:
            top = scores.argmax(axis=1)[:, None]
        else:
            part = np.argpartition(-scores, k - 1, axis=1)[:, :k]
            order = np.lexsort((part, -np.take_along_axis(scores, part, axis=1)), axis=1)
            top = np.take_along_axis(part, order, axis=1)
        rows[start:start + len(scores)] = top
        best[start:start + len(scores)] = np.take_along_axis(scores, top, axis=1)
    return best, rows


def insert_memory(top10, candidates, similarity, min_similarity):
    """Put eligible memory candidates into the last ranks of each top-10.

    top10 [Q, 10] and candidates [Q, S] are catalog positions, similarity is [Q, S].
    A candidate is eligible when it is absent from the base top-10, not a repeat, and has
    similarity >= min_similarity. With n eligible candidates, base ranks 1..10-n are kept and
    the candidates follow in similarity order. Recall@10 ignores order inside the top 10.
    """
    if top10.shape[1] != 10 or candidates.shape != similarity.shape or len(top10) != len(candidates):
        raise ValueError("Expected [Q, 10] rankings and matching [Q, S] candidates")
    result = top10.copy()
    modified = np.zeros(len(top10), dtype=bool)
    for q in range(len(top10)):
        present = set(top10[q].tolist())
        chosen = []
        for item, score in zip(candidates[q].tolist(), similarity[q].tolist()):
            if score >= min_similarity and item not in present and item not in chosen:
                chosen.append(item)
        if chosen:
            result[q, 10 - len(chosen):] = chosen
            modified[q] = True
    return result, modified


def read_ranking_csv(path, query_ids, position):
    """Validated Kaggle CSV -> [Q, 10] int64 catalog positions in test order."""
    validate_submission(path, query_ids, list(position))
    with Path(path).open(encoding="utf-8", newline="") as stream:
        rows = list(csv.reader(stream))[1:]
    return np.asarray([[position[item] for item in row[1:]] for row in rows], dtype=np.int64)


def read_ranking_run(folder, dataset, query_ids, catalog_ids):
    """Hash-checked BM25-layout ranking run -> [Q, 10] catalog positions for labeled queries."""
    folder = resolve(folder)
    summary = read_json(folder / "summary.json")
    files = ("catalog_ids.json", f"{dataset}/query_ids.json", f"{dataset}/top_indices.npy")
    for name in files:
        expected = summary.get("artifact_sha256", {}).get(name)
        if expected is not None and file_sha256(folder / name) != expected:
            raise ValueError("Ranking artifact hash mismatch: " + name)
    if read_json(folder / files[0]) != catalog_ids or read_json(folder / files[1]) != query_ids:
        raise ValueError("Ranking run order differs from the processed data")
    ranked = np.load(folder / files[2], allow_pickle=False)
    if ranked.ndim != 2 or ranked.shape[0] != len(query_ids) or ranked.shape[1] < 10:
        raise ValueError("Expected at least ten ranked items per query")
    return ranked[:, :10].astype(np.int64), {name: file_sha256(folder / name) for name in files}


def signal(top10, candidate):
    """Share of queries whose first memory candidate is at rank 1 / in the top 10."""
    hit = top10 == candidate[:, None]
    return {"candidate_at_rank_1": round(float(hit[:, 0].mean()), 6),
            "candidate_in_top10": round(float(hit.any(axis=1).mean()), 6)}


def project_relative(path):
    path = Path(path).resolve()
    return path.relative_to(PROJECT_ROOT).as_posix() if path.is_relative_to(PROJECT_ROOT) else path.as_posix()


def run(args):
    tick = time.perf_counter()
    config = load_memory_config(resolve(args.config))
    output = project_path("runs_dir") / args.run_id
    if output.exists():
        raise FileExistsError("Run folder already exists: " + output.as_posix())
    originals = verify_originals()
    data, digests = {}, {}
    for name in ("catalog", "train_gold", "test_queries"):
        data[name], digests[name] = load_source(name)
    catalog_ids = [row["item_id"] for row in data["catalog"]]
    position = {item: i for i, item in enumerate(catalog_ids)}
    labeled, test = data["train_gold"], data["test_queries"]
    labeled_ids = [row["query_id"] for row in labeled]
    test_ids = [row["query_id"] for row in test]
    gold = np.asarray([position[row["item_id"]] for row in labeled], dtype=np.int64)
    if len(np.unique(gold)) != len(gold):
        raise ValueError("Review memory expects exactly one labeled query per product")
    base_csv = resolve(args.base_csv)
    base = read_ranking_csv(base_csv, test_ids, position)

    bags = review_bags(labeled + test, config["token_pattern"])
    del data, labeled, test
    matrix, vocabulary = fit_tfidf(bags, config["min_df"], config["max_df_fraction"])
    del bags
    memory, queries = matrix[:len(gold)], matrix[len(gold):]
    similarity, rows = nearest_rows(queries, memory, config["slots"], config["chunk"])
    candidates = gold[rows]
    ranked, modified = insert_memory(base, candidates, similarity, config["min_similarity"])
    output.mkdir(parents=True)
    validation = write_submission(output / SUBMISSION, test_ids, catalog_ids, ranked)
    np.savez_compressed(output / "test_memory.npz", memory_rows=rows.astype(np.int32),
                        similarity=similarity.astype(np.float32), modified=modified)

    result = {"test": {"queries": len(test_ids), "modified_rows": int(modified.sum()),
                       "modified_share": round(float(modified.mean()), 6),
                       "base_signal": signal(base, candidates[:, 0])}}
    hashes = {**{f"processed_{k}": v for k, v in digests.items()}, "base_csv": file_sha256(base_csv)}
    if args.dev_run:
        dev_top10, dev_hashes = read_ranking_run(args.dev_run, "train_gold", labeled_ids, catalog_ids)
        hashes.update({f"dev_run/{k}": v for k, v in dev_hashes.items()})
        exclude = np.arange(len(gold), dtype=np.int64)
        dev_similarity, dev_rows = nearest_rows(memory, memory, config["slots"], config["chunk"], exclude)
        dev_candidates = gold[dev_rows]
        if (dev_candidates == gold[:, None]).any():
            raise AssertionError("A development memory candidate equals its own gold")
        dev_ranked, dev_modified = insert_memory(dev_top10, dev_candidates, dev_similarity,
                                                 config["min_similarity"])
        before = (dev_top10 == gold[:, None]).any(axis=1)
        after = (dev_ranked == gold[:, None]).any(axis=1)
        if (after & ~before).any():
            raise AssertionError("Development insertion cannot create a hit")
        result["development"] = {
            "queries": len(gold), "ranking_run": project_relative(resolve(args.dev_run)),
            "recall@10_before": round(float(before.mean()), 6), "recall@10_after": round(float(after.mean()), 6),
            "recall@10_cost": round(float(after.mean() - before.mean()), 6),
            "modified_share": round(float(dev_modified.mean()), 6),
            "base_signal": signal(dev_top10, dev_candidates[:, 0]),
            "note": "Leave-one-out memory; every inserted product is wrong, so this is the cost only.",
        }
        dev = result["development"]["base_signal"]
        result["signal_excess_test_minus_dev"] = {key: round(result["test"]["base_signal"][key] - dev[key], 6)
                                                  for key in dev}
    summary = {
        "status": "complete", "method": "review TF-IDF memory insertion", "config": config,
        "vocabulary_size": vocabulary, "base_csv": project_relative(base_csv), "submission": SUBMISSION,
        **result, "csv_validation": validation, "originals_verified": originals, "input_sha256": hashes,
        "artifact_sha256": {name: file_sha256(output / name) for name in (SUBMISSION, "test_memory.npz")},
        "code_sha256": file_sha256(Path(__file__)),
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__},
        "seconds": round(time.perf_counter() - tick, 1),
    }
    write_json(output / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/review_memory.json")
    parser.add_argument("--base-csv", required=True, help="Validated top-10 test submission to post-process")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--dev-run", help="BM25-layout ranking run with train_gold/top_indices.npy for the cost check")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.run_id):
        parser.error("Invalid run ID")
    summary = run(args)
    print(json.dumps({key: summary[key] for key in summary if key in
                      ("test", "development", "signal_excess_test_minus_dev", "csv_validation", "seconds")},
                     ensure_ascii=False, indent=2))
