"""Offline ablations on archived QQ scores. No external predictions or test labels.

Method references and differences are documented in docs/qq_transfer_20261218.md.
"""
import argparse
from collections import Counter
import re

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.sparse.linalg import lsqr
from scipy.special import logsumexp

from .qq_product_rerank import paired_result
from .r2_qq_errors import load_dev
from .rank_recovery import read_test
from ..common.io import file_sha256, read_json, resolve, save_json, verify_originals
from ..common.submission import write_submission
from ..data.loading import load_raw_source
from ..postprocess.column_norm import column_penalty, top_ten
from ..postprocess.overlap_evidence import median_years
from ..postprocess.query_top30_full import read_rotation
from ..postprocess.query_top30_pilot import difference
from ..postprocess.review_memory import tfidf_rows, tfidf_vocabulary
from ..reranker.overlap_split import take_reviews


def item_vectors(catalog, cfg):
    token = re.compile(r"\b\w\w+\b")
    bags = [Counter(token.findall(" ".join(p[k] for k in cfg["fields"]).lower())) for p in catalog]
    vocabulary, idf = tfidf_vocabulary(bags, cfg["min_df"], cfg["max_df"])
    return tfidf_rows(bags, vocabulary, idf)


def predict_year(x, ids, years, cfg, seed):
    """Use the same catalog folds for linked and unlinked items. Never fit an item's own year."""
    folds = np.random.default_rng(seed).permutation(x.shape[0]) % cfg["folds"]
    result = np.empty(x.shape[0], dtype=np.float64)
    for fold in range(cfg["folds"]):
        use = folds[ids] != fold
        y = years[use]
        if not y.size:
            raise ValueError("Empty training fold")
        weights, status, *_ = lsqr(x[ids[use]], y-y.mean(), damp=np.sqrt(cfg["ridge"]))
        if status not in (0, 1, 2):
            raise RuntimeError(f"Ridge solver did not converge: {status}")
        mask = folds == fold
        result[mask] = y.mean() + x[mask] @ weights
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite year estimate")
    return result


def support(n, ids, paths):
    counts = Counter(paths)
    sizes = np.zeros(n, dtype=int)
    sizes[ids] = [counts[p] for p in paths]
    return sizes


def prior(sizes, reference_size):
    result = np.zeros(len(sizes))
    linked = sizes > 0
    result[linked] = np.log(reference_size / sizes[linked])
    return result


def column(items, scores, size, strength):
    values, penalty, _ = column_penalty(items, scores, size, 1.)
    return values - strength * penalty


def fit_temperature(items, scores, gold, cfg):
    # Calibrate only on fit queries whose answer appears in the candidate pool.
    matches = items == gold[:, None]
    included = matches.any(axis=1)
    matrix = scores[included]
    answers = scores[matches]

    def nll(temp):
        return (logsumexp(matrix / temp, axis=1) - answers / temp).mean()

    fit = minimize_scalar(nll, method="bounded", bounds=cfg["temperature_range"])
    if not fit.success or not np.isfinite(fit.fun):
        raise ValueError("Temperature fit failed")
    return float(fit.x)


def competition(items, scores, size, temperature, cfg):
    """Sum-product on the full [queries, 500] graph with geometric damping.

    Recompute the strongest edge's alternative mass separately, avoiding cancellation
    for highly confident queries. Each item can remain unassigned.
    """
    if temperature <= 0 or not np.isfinite(temperature) or not np.isfinite(scores).all():
        raise ValueError("Invalid logits or temperature")
    affinity = np.exp((scores.astype(np.float64) - scores.max(axis=1, keepdims=True)) / temperature)
    log_free = np.zeros_like(affinity)
    rows = np.arange(len(items))
    for _ in range(cfg["rounds"]):
        mass = affinity * np.exp(log_free)
        other = mass.sum(axis=1, keepdims=True) - mass
        best = mass.argmax(axis=1)
        mass[rows, best] = 0.
        other[rows, best] = mass.sum(axis=1)
        if np.any(other <= 0):
            raise ValueError("Competition needs at least two representable alternatives")
        odds = affinity / other
        total = np.bincount(items.ravel(), weights=odds.ravel(), minlength=size)
        log_free += (1. - cfg["damping"]) * (-np.log1p(total[items] - odds) - log_free)
    return scores + temperature * log_free


def development(cfg, train, catalog, ids, x):
    plan, receipt, labels, orders, items, ref, stages = load_dev(read_json(resolve(cfg["replay"])))
    count = plan["fit_queries"]
    queries, gold, attached = (labels[k] for k in ("queries", "gold", "attached"))
    if not np.array_equal(ids[queries], gold):
        raise ValueError("Query labels disagree with catalog order")
    mask = np.ones(len(train), dtype=bool)
    mask[queries] = False
    fit_rows = np.flatnonzero(mask)
    years = median_years(train)
    predicted = predict_year(x, ids[mask], years[mask], cfg["era"], cfg["seed"])
    age = median_years([take_reviews(train[q], orders[q, :3]) for q in queries])
    gap = np.abs(predicted[items] - age[:, None])
    pre, base = stages["qq_precolumn"], stages["qq"]
    before = (top_ten(items, base) == gold[:, None]).any(axis=1)
    size, strength = len(catalog), plan["column_strength"]
    if not np.array_equal(column(items, pre, size, strength), base):
        raise ValueError("Column score replay failed")
    result = {"inputs": receipt, "training_rows": len(fit_rows),
              "mae_years": float(np.abs(predicted[gold] - years[queries]).mean()),
              "mean_only_mae_years": float(np.abs(years[mask].mean()-years[queries]).mean()),
              "assessment_queries": len(queries)-count, "fit_queries": count,
              "fit_baseline": int(before[:count].sum()), "assessment_baseline": int(before[count:].sum())}

    def hits(scores):
        return (top_ten(items, scores) == gold[:, None]).any(axis=1)

    def evaluate(hit):
        return paired_result(before[count:], hit[count:], attached[count:])

    grid = {}
    for w in cfg["era"]["strengths"]:
        hit = hits(column(items, pre - w * gap, size, strength))
        grid[w] = int(hit[:count].sum())
    weight = max(grid, key=grid.get)
    age_scores = pre - weight * gap
    result["era"] = {"fit_hits": grid, "weight": weight,
                     "assessment": evaluate(hits(column(items, age_scores, size, strength)))}
    comp = cfg["competition"]
    temp = fit_temperature(items[:count], pre[:count], gold[:count], comp)
    result["competition"] = {"temperature": temp,
                             "assessment": evaluate(hits(competition(items, pre, size, temp, comp)))}
    # The development split is stratified like train. This measures sensitivity to a
    # mismatched prior, not the effect of the unknown test category distribution.
    sizes = support(size, ids[mask], [train[q]["category_path"] for q in fit_rows])
    # Visible dev references have known categories, too. Use the same sampling fraction
    # as the 18k bank to avoid counting simulated positives differently from negatives.
    known_paths = Counter(train[q]["category_path"] for q in fit_rows)
    sizes[gold[attached]] = [known_paths[train[q]["category_path"]] for q in queries[attached]]
    if not np.all(sizes[items[ref]] > 0):
        raise ValueError("Missing visible reference category")
    category = cfg["category"]
    # Fit and assessment have separate banks, so an item can be visible in only one.
    offset = prior(sizes, category["reference_size"] * mask.mean())[items] * ref
    result["category_sensitivity"] = {
        w: evaluate(hits(column(items, pre+w*offset, size, strength))) for w in category["weights"]}
    return result


def replay_precolumn(root, plan, data, qq_weight=1.):
    path = resolve(root)/"colab_1rotation/rotation_01.npz"
    identity = read_json(path.with_suffix(".json"))["identity"]
    logits, _ = read_rotation(path, identity, plan["pairs"])
    if np.any(data["other_mass"]):
        raise ValueError("Expected all test queries for competition")
    centers = logits[data["centers"]].mean(axis=1, dtype=np.float64)
    active = data["targets"] >= 0
    delta = np.where(active, logits[data["targets"]] - centers[:, None], 0.)
    scores = data["baseline"].copy()
    np.put_along_axis(scores, data["top"], data["replacement"] + (qq_weight*plan["qq_slope"])*delta, axis=1)
    return scores


def export(cfg, catalog, train, x, ids, out, report):
    test = load_raw_source("test_queries")[0]
    plan, data, items, incumbent, _, queries, products, digest = read_test(catalog, test)
    pre = replay_precolumn(cfg["test_root"], plan, data)
    n, strength = len(catalog), plan["column_strength"]
    if not np.array_equal(column(items, pre, n, strength), incumbent):
        raise ValueError("Precolumn test replay differs from baseline")
    base = top_ten(items, incumbent)
    sizes = support(n, ids, [r["category_path"] for r in train])
    category = cfg["category"]
    offset = prior(sizes, category["reference_size"])[items]
    receipts = {}
    report["test"] = {
        "baseline_sha256": digest, "baseline_replayed": True, "size": list(items.shape),
        "groups": {int(k): {"products": int((sizes == k).sum()),
                            "first_rows": int((sizes[base[:, 0]] == k).sum()),
                            "distinct_first": int((sizes[np.unique(base[:, 0])] == k).sum())}
                   for k in np.unique(sizes)}, "exports": receipts}

    def emit(name, scores, settings):
        if not np.isfinite(scores).all():
            raise ValueError("Invalid score matrix")
        ranked = top_ten(items, scores)
        path = out / (name+".csv")
        validation = write_submission(path, queries, products, ranked)
        diff = difference(base, ranked)
        receipts[name] = {"settings": settings, "file": path.name, "sha256": file_sha256(path),
                          "validation": validation, "changed_sets": len(base)-diff["same_top10_set"],
                          "net_slots_by_size": {int(k): int((sizes[ranked] == k).sum() -
                                                           (sizes[base] == k).sum()) for k in np.unique(sizes)}}
        save_json(out/"summary.json", report)
        print("Exported", name, receipts[name]["changed_sets"], flush=True)

    for w in category["weights"]:
        emit(f"category_{w:g}", column(items, pre+w*offset, n, strength), {"category": w})
    era = report["dev"]["era"]
    if era["weight"] and era["assessment"]["delta_pp"] > 0:
        predicted = predict_year(x, ids, median_years(train), cfg["era"], cfg["seed"])
        adjusted = pre - era["weight"] * np.abs(median_years(test)[:, None]-predicted[items])
        emit("era", column(items, adjusted, n, strength), {"era": era["weight"]})
        emit("era_category_1", column(items, adjusted+offset, n, strength),
             {"era": era["weight"], "category": 1.})
    temp = report["dev"]["competition"]["temperature"]
    emit("competition", competition(items, pre, n, temp, cfg["competition"]), {"temperature": temp})
    emit("competition_category_1", competition(items, pre+offset, n, temp, cfg["competition"]),
         {"temperature": temp, "category": 1.})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/qq_transfer.json")
    parser.add_argument("--output", required=True)
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()
    cfg = read_json(resolve(args.config))
    out = resolve(args.output)
    out.mkdir(parents=True, exist_ok=False)
    report = {"config": cfg, "originals": verify_originals()}
    catalog, train = [load_raw_source(k)[0] for k in ("catalog", "train_gold")]
    index = {row["item_id"]: j for j, row in enumerate(catalog)}
    ids = np.array([index[row["item_id"]] for row in train])
    if len(np.unique(ids)) != len(ids):
        raise ValueError("Expected unique training golds")
    x = item_vectors(catalog, cfg["era"])
    print("Catalog TF-IDF", x.shape, flush=True)
    report["dev"] = development(cfg, train, catalog, ids, x)
    save_json(out/"summary.json", report)
    print("Development", report["dev"], flush=True)
    if args.export:
        export(cfg, catalog, train, x, ids, out, report)


if __name__ == "__main__":
    main()
