"""Same-leaf metadata contrast trained locally from disjoint 3/2 review subsets."""
import argparse
from collections import defaultdict

import lightgbm as lgb
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

from .qq_product_rerank import paired_result
from .qq_transfer import column, replay_precolumn
from .r2_qq_errors import load_dev
from .rank_recovery import read_test
from ..common.io import file_sha256, read_json, resolve, save_json, verify_originals
from ..common.submission import write_submission
from ..data.loading import load_raw_source
from ..postprocess.column_norm import top_ten
from ..postprocess.overlap_evidence import YEAR_MS
from ..postprocess.query_top30_pilot import difference
from ..reranker.overlap_split import review_orders


def metadata(rows, orders):
    raw = np.array([[[r["timestamp"]/YEAR_MS, np.log1p(r["helpful_vote"]), r["rating"],
                      float(r["verified_purchase"]), np.log1p(len(r["text"].split()))]
                     for r in row["reviews"]] for row in rows], dtype=np.float64)
    return raw[np.arange(len(raw))[:, None], orders]


def distances(a, b):
    # [pairs, 3, 5] x [pairs, 2, 5]. Only within-pair distances enter the tree.
    diff = np.abs(a[:, :, None, :] - b[:, None, :, :])
    both = diff.mean(axis=(1, 2))
    within = sum(np.abs(x[:, :, None, :] - x[:, None, :, :]).mean(axis=(1, 2)) for x in (a, b))
    return np.hstack([np.abs(a.mean(1) - b.mean(1)), np.abs(np.median(a, 1) - np.median(b, 1)),
                      np.abs(a.std(1) - b.std(1)), 2 * both - within,
                      diff.min(axis=(1, 2)), diff.max(axis=(1, 2)),
                      diff.min(axis=1).mean(1), diff.min(axis=2).mean(1)]).astype(np.float32)


def same_leaf_pairs(rows, paths, rng, negatives):
    groups = defaultdict(list)
    for q in rows:
        groups[paths[q]].append(q)
    result = [rows]
    for _ in range(negatives):
        match = {}
        for group in groups.values():
            order = rng.permutation(group)
            if len(order) < 2:
                raise ValueError("Need another training product from each leaf")
            match.update(zip(order, np.roll(order, 1), strict=True))
        result.append(np.array([match[q] for q in rows]))
    return np.tile(rows, len(result)), np.concatenate(result)


def fit_model(rows, paths, meta, cfg):
    rng = np.random.default_rng(cfg["seed"])
    data, labels = [], []
    for i in range(cfg["train_rotations"]):
        left, right = same_leaf_pairs(rows, paths, rng, cfg["negative_count"])
        ordered = np.roll(meta, i, axis=1)
        data.append(distances(ordered[left, :3], ordered[right, 3:]))
        labels.append(left == right)
    dset = lgb.Dataset(np.concatenate(data), label=np.concatenate(labels).astype(np.int8))
    return lgb.train(dict(cfg["booster"], seed=cfg["seed"]), dset, num_boost_round=cfg["iterations"])


def predict(model, queries, bank, owners, pre, rounds, cfg):
    # Top-K is fixed before adding metadata, with unseen or unscored items unchanged.
    pos = np.argsort(-pre, axis=1, kind="stable")[:, :cfg["depth"]]
    mask = np.zeros_like(pre, dtype=bool)
    np.put_along_axis(mask, pos, True, axis=1)
    mask &= owners >= 0
    q, k = np.where(mask)
    r = owners[q, k]
    values = np.zeros_like(pre, dtype=np.float64)
    for i in range(rounds):
        left = np.roll(queries, i, axis=1)[:, :3]
        right = np.roll(bank, i, axis=1)[:, 3:]
        for start in range(0, len(q), cfg["chunk_size"]):
            sl = slice(start, start+cfg["chunk_size"])
            features = distances(left[q[sl]], right[r[sl]])
            values[q[sl], k[sl]] += model.predict(features, raw_score=True,
                                                num_threads=cfg["booster"]["num_threads"]) / rounds
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite metadata predictions")
    return values, mask


def calibrate(pre, evidence, mask, match):
    # Fit a conditional likelihood on in-pool fit examples, keeping the QQ slope fixed.
    keep = match.any(1)
    base, y = pre[keep], match[keep].astype(float)
    features = np.stack([evidence[keep], mask[keep]], axis=-1)

    def loss(params):
        scores = base + features @ params
        nll = logsumexp(scores, axis=1) - (scores*y).sum(1)
        grad = np.einsum("ij,ijk->k", softmax(scores, axis=1)-y, features)
        return nll.mean(), grad/len(base)

    result = minimize(loss, np.zeros(2), jac=True, method="L-BFGS-B", bounds=[(0, None), (None, None)])
    if not result.success or not np.isfinite(result.fun):
        raise ValueError("Metadata calibration failed")
    return result.x


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/qq_metadata.json")
    ap.add_argument("--output", required=True)
    ap.add_argument("--export", action="store_true")
    args = ap.parse_args()
    out = resolve(args.output)
    out.mkdir(parents=True, exist_ok=False)
    cfg = read_json(resolve(args.config))
    report = {"config": cfg, "originals": verify_originals()}
    catalog, train = [load_raw_source(k)[0] for k in ("catalog", "train_gold")]
    index = {row["item_id"]: j for j, row in enumerate(catalog)}
    ids = np.array([index[row["item_id"]] for row in train])
    owners = np.full(len(index), -1, dtype=int)
    owners[ids] = np.arange(len(train))
    paths = [r["category_path"] for r in train]
    plan, receipt, labels, orders, items, ref, stages = load_dev(read_json(resolve(cfg["replay"])))
    count = plan["fit_queries"]
    q, gold, attached = (labels[k] for k in ("queries", "gold", "attached"))
    if not np.array_equal(ids[q], gold) or np.any(owners[items][ref] < 0):
        raise ValueError("Raw products disagree with development references")
    meta = metadata(train, orders)
    fit_rows = np.setdiff1d(np.arange(len(train)), q)
    model = fit_model(fit_rows, paths, meta, cfg)
    pre = stages["qq_precolumn"]
    values, mask = predict(model, meta[q], meta, np.where(ref, owners[items], -1), pre, 1, cfg)
    a, b = calibrate(pre[:count], values[:count], mask[:count], items[:count] == gold[:count, None])
    before = (top_ten(items, stages["qq"]) == gold[:, None]).any(1)
    scores = column(items, pre + a*values + b*mask, len(index), plan["column_strength"])
    after = (top_ten(items, scores) == gold[:, None]).any(1)
    report.update(inputs=receipt, train_products=len(fit_rows), weight=float(a), bias=float(b),
                  fit_before=int(before[:count].sum()), fit_after=int(after[:count].sum()),
                  assessment_before=int(before[count:].sum()),
                  assessment=paired_result(before[count:], after[count:], attached[count:]))
    save_json(out/"summary.json", report)
    print(report["fit_before"], report["fit_after"], report["assessment"], flush=True)
    if not args.export or report["assessment"]["delta_pp"] <= 0 or report["fit_after"] < report["fit_before"]:
        return
    test = load_raw_source("test_queries")[0]
    plan, data, items, incumbent, _, queries, products, digest = read_test(catalog, test)
    pre = replay_precolumn("runs/qq_top30_full_test_20261215", plan, data)
    if not np.array_equal(column(items, pre, len(index), plan["column_strength"]), incumbent):
        raise ValueError("Baseline replay failed")
    model = fit_model(np.arange(len(train)), paths, meta, cfg)
    qmeta = metadata(test, review_orders(len(test), cfg["seed"]))
    values, mask = predict(model, qmeta, meta, owners[items], pre, cfg["test_rotations"], cfg)
    scores = column(items, pre + a*values + b*mask, len(index), plan["column_strength"])
    ranked = top_ten(items, scores)
    path = out/"metadata.csv"
    report["test"] = {"validation": write_submission(path, queries, products, ranked),
                      "sha256": file_sha256(path), "baseline_sha256": digest,
                      "diff": difference(top_ten(items, incumbent), ranked)}
    save_json(out/"summary.json", report)
    print("Exported", path.name)


if __name__ == "__main__":
    main()
