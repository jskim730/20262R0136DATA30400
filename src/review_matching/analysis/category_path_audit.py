"""Replay the archived Contriever category head against the current QQ candidate pool."""

import argparse
import numpy as np
import torch

from .r2_qq_errors import gold_rank, load_dev
from .submission_patterns import RUNS, load_predictions, recorded_submissions
from ..common.io import check_hashes, file_sha256, fingerprint, read_json, resolve, save_json, verify_originals
from ..data.loading import load_raw_source
from ..data.split import PathTaxonomy, stratified_split
from ..postprocess.column_norm import top_ten
from ..postprocess.meta_evidence import bootstrap
from ..postprocess.review_memory import review_bags, tfidf_rows, tfidf_vocabulary
from ..reranker.overlap_split import take_reviews
from ..retrieval.stage1_model import PathHead


ARCHIVE = "runs/aikusrv03_report_evidence_20261204/contriever_category_head_20261119/runs/contriever_category_head_full"
DEPTHS = (2, 3, 4)
STRENGTHS = (0., .125, .25, .5, 1., 2.)


@torch.inference_mode()
def reproduce_heads(folder, taxonomy, leaf, settings, processed_hashes, dev_rows):
    receipt = read_json(folder / "execution.json")
    split = stratified_split(leaf, settings["validation_count"], settings["seed"])
    reference_dev = np.asarray(split["valid"])
    if (fingerprint(split) != receipt["split"] or not np.array_equal(np.sort(dev_rows), reference_dev)
            or receipt["inputs"] != processed_hashes or receipt["smoke"]):
        raise ValueError("Archived head does not match the processed inputs and held-out development split")
    saved = torch.load(folder / "heads.pt", map_location="cpu", weights_only=True)
    heads = torch.nn.ModuleList([PathHead(768, taxonomy, settings["category"], "conditional") for _ in range(2)])
    heads.load_state_dict(saved["state"], strict=True)
    heads.eval()
    predictions = []
    for name, head in zip(("query", "product"), heads, strict=True):
        with np.load(folder / f"{name}_features.npz", allow_pickle=False) as archive:
            values, rows = archive["values"], archive["rows"]
            if archive["identity"].item() != saved["identity"] or len(values) != len(np.unique(rows)):
                raise ValueError("Mismatched feature cache, row IDs or head identity")
        probs = torch.cat([head(t).exp().cpu() for t in torch.from_numpy(values).split(256)]).numpy()
        if not np.isfinite(probs).all() or not np.allclose(probs.sum(1), 1, atol=2e-5):
            raise ValueError("Category paths do not form valid posterior distributions")
        predictions.append((rows, probs))
    return split, predictions, file_sha256(folder / "heads.pt")


def parent_probabilities(probabilities, taxonomy, depth):
    if depth == 4:
        return probabilities
    mapping = np.eye(taxonomy.sizes[depth-1], dtype=np.float32)[taxonomy.leaf_prefix[:, depth-1]]
    return probabilities @ mapping


def neighbor_posteriors(train, train_rows, queries, leaf, count):
    """Class-vote over the existing TF-IDF review representation using the supplied training rows."""
    pattern = r"\b\w+\b"
    bags = review_bags([train[row] for row in train_rows], pattern)
    vocab, idf = tfidf_vocabulary(bags, min_df=2, max_df_fraction=.35)
    bank = tfidf_rows(bags, vocab, idf).astype(np.float32).T.tocsc()
    vector = tfidf_rows(review_bags(queries, pattern), vocab, idf).astype(np.float32)
    result = np.zeros((len(queries), count), dtype=np.float32)
    prior = (np.bincount(leaf[train_rows], minlength=count) / len(train_rows)).astype(np.float32)
    for start in range(0, len(queries), 128):
        block = (vector[start:start+128] @ bank).toarray()
        neighbors = np.argpartition(-block, kth=23, axis=1)[:, :24]
        similarities = np.take_along_axis(block, neighbors, axis=1)
        weights = np.exp((similarities - similarities.max(1, keepdims=True)) / .07)
        weights /= weights.sum(1, keepdims=True)
        votes = np.zeros((len(block), count), np.float32)
        np.add.at(votes, (np.arange(len(block))[:, None], leaf[train_rows[neighbors]]), weights)
        # Collapse an empty TF-IDF query to the training prior.
        result[start:start+len(block)] = np.where(similarities.max(1, keepdims=True) > 0, .95*votes + .05*prior, prior)
    return result, prior


def category_evidence(items, rrf, products, prior, known, query=None):
    """Compatibility relative to chance. A contender never votes for its own category."""
    weights = 1 / np.log2(np.arange(20, dtype=np.float32) + 2.)
    weights /= weights.sum()
    vote_items = rrf[:, :20]
    vote = query
    if vote is None:
        vote = np.empty((len(items), products.shape[1]), dtype=np.float32)
        for start in range(0, len(items), 128):
            stop = min(len(items), start+128)
            vote[start:stop] = np.einsum("k,qkd->qd", weights, products[vote_items[start:stop]])
    evidence = np.zeros(items.shape, dtype=np.float32)
    chance = np.maximum(products @ prior, 1e-8)
    for start in range(0, len(items), 32):
        sl = slice(start, start+32)
        rows = items[sl]
        p = products[rows]
        match = np.einsum("qkc,qc->qk", p, vote[sl])
        if query is None:
            own_vote = (rows[:, :, None] == vote_items[sl, None, :]) @ weights
            match = (match - own_vote * np.sum(p*p, axis=2)) / (1. - own_vote)
        relative = np.maximum(match, 1e-8) / chance[rows]
        evidence[sl] = np.where(known[rows], (relative-1.) / (relative+1.), 0.)
    return vote, evidence


def outcomes(baseline, ranked, gold, mask):
    before = (baseline[mask] == gold[mask, None]).any(1)
    after = (ranked[mask] == gold[mask, None]).any(1)
    wins, losses = after & ~before, before & ~after
    return {"n": int(mask.sum()), "baseline_hits": int(before.sum()), "hits": int(after.sum()),
            "wins": int(wins.sum()), "losses": int(losses.sum()),
            "paired_delta_pp": float((after.mean()-before.mean())*100),
            "changed_rows": int((np.sort(baseline[mask],1) != np.sort(ranked[mask],1)).any(1).sum())}, after.astype(float)-before


def classification(probs, truth):
    best = np.argsort(-probs, axis=1, kind="stable")[:, :3]
    return {"top1": float((best[:, 0] == truth).mean()),
            "top3": float((best == truth[:, None]).any(1).mean())}


def structural_checks(items, scores, gold, labels, mask, taxonomy):
    ranking = np.argsort(-scores[mask], axis=1, kind="stable")
    rows = np.take_along_axis(items[mask], ranking, axis=1)
    ranks = gold_rank(ranking, items[mask] == gold[mask, None])
    before_gold = np.arange(1, rows.shape[1]+1)[None, :] < ranks[:, None]
    result = {}
    for depth in DEPTHS:
        leaf = labels[rows]
        known = leaf >= 0
        prefix = taxonomy.leaf_prefix[leaf, depth-1]
        truth = taxonomy.leaf_prefix[labels[gold[mask]], depth-1]
        same = (prefix == truth[:, None]) & known
        near = (ranks >= 11) & (ranks <= 100)
        known_diff = (known & ~same & before_gold).sum(1)
        same_ahead = (same & before_gold).sum(1)
        result[str(depth)] = {"misses_gold_rank_11_to_100": int(near.sum()),
                              "near_misses_rescuable_by_removing_all_known_different_paths": int((near & (ranks-known_diff <= 10)).sum()),
                              "near_misses_with_10_or_more_confirmed_same_category_ahead": int((near & (same_ahead >= 10)).sum()),
                              "near_misses_with_confirmed_same_category_at_top1": int((near & same[:, 0]).sum()),
                              "near_misses_with_unknown_category_at_top1": int((near & ~known[:, 0]).sum())}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = resolve(args.output)
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    verified = verify_originals()
    catalog, _ = load_raw_source("catalog")
    train, _ = load_raw_source("train_gold")
    test, _ = load_raw_source("test_queries")
    raw_paths = [row["category_path"] for row in train]
    taxonomy = PathTaxonomy([p.split(" > ") for p in raw_paths])
    leaf_labels = taxonomy.leaf_ids(raw_paths)
    supplied = resolve("data/raw/category_taxonomy.txt").read_text(encoding="utf-8-sig").splitlines()
    if {tuple(p.split(" > ")) for p in supplied if p.strip()} != set(taxonomy.paths):
        raise ValueError("The training paths do not cover exactly the supplied taxonomy")
    cfg = read_json(resolve("configs/r2_qq_errors.json"))
    plan, dev_receipt, labels, orders, items, _, stages = load_dev(cfg)
    dev_rows, gold, attached = (labels[k] for k in ("queries", "gold", "attached"))
    if any(catalog[g]["item_id"] != train[q]["item_id"] for q, g in zip(dev_rows, gold, strict=True)):
        raise ValueError("The current baseline and raw development product IDs disagree")
    settings = read_json(resolve("configs/contriever_maxsim_server.json"))
    source_names = ("catalog", "train_gold", "test_queries")
    processed_hashes = {name+"_sha256": file_sha256(resolve(settings["data_dir"]) / f"{name}.json") for name in source_names}
    split, ((q_rows, q_leaf), (product_rows, product_leaf)), head_hash = reproduce_heads(
        resolve(ARCHIVE), taxonomy, leaf_labels, settings, processed_hashes, dev_rows)
    q_index = np.empty(len(train), dtype=np.int32)
    q_index[q_rows] = np.arange(len(q_rows))
    lookup = {row["item_id"]: i for i, row in enumerate(catalog)}
    all_gold = np.array([lookup[row["item_id"]] for row in train])
    all_labels = np.full(len(catalog), -1, dtype=np.int32)
    all_labels[all_gold] = leaf_labels
    known_preds = np.zeros(len(catalog), dtype=bool)
    known_preds[product_rows] = True
    fit = np.arange(len(dev_rows)) < plan["fit_queries"]
    incumbent_scores = stages["qq"]
    baseline = top_ten(items, incumbent_scores)
    dev_rrf = np.take_along_axis(items, np.argsort(-stages["rrf"], axis=1), axis=1)
    test_ids = [q["query_id"] for q in test]
    item_ids = [p["item_id"] for p in catalog]
    path = resolve("runs/dnew_stage2_rrf_test_top500_20261203/test_candidates.npz")
    with np.load(path, allow_pickle=False) as archive:
        if archive["query_ids"].tolist() != test_ids or archive["catalog_ids"].tolist() != item_ids:
            raise ValueError("Test candidate and raw query IDs differ")
        test_rrf = archive["rows"]
    test_plan = resolve("runs/qq_top30_full_test_20261215")
    plan_record = read_json(test_plan / "plan.json")
    check_hashes(test_plan, {"pilot_plan.npz": plan_record["hashes"]["pilot_plan.npz"]})
    with np.load(test_plan / "pilot_plan.npz", allow_pickle=False) as archive:
        if not np.array_equal(archive["test_rows"], np.arange(len(test))):
            raise ValueError("Test review order does not correspond to the raw queries")
        test_order = archive["orders"][:len(test), :3]
    test_records = [take_reviews(row, idx) for row, idx in zip(test, test_order, strict=True)]
    dev_records = [take_reviews(train[q], orders[q, :3]) for q in dev_rows]
    train_rows = np.asarray(split["train"])
    neighbors, leaf_prior = neighbor_posteriors(train, train_rows, dev_records+test_records, leaf_labels, taxonomy.sizes[-1])
    print("Archived category heads replayed and raw review neighbors scored.", flush=True)
    docs = np.broadcast_to(leaf_prior, (len(catalog), taxonomy.sizes[-1])).copy()
    docs[product_rows] = product_leaf
    histories, trials, test_info = {}, [], {}
    for depth in DEPTHS:
        product_p = parent_probabilities(docs, taxonomy, depth)
        prior = parent_probabilities(leaf_prior[None, :], taxonomy, depth)[0]
        known_query = parent_probabilities(q_leaf[q_index[dev_rows]], taxonomy, depth)
        independent = parent_probabilities(neighbors, taxonomy, depth)
        leaf = taxonomy.leaf_prefix[leaf_labels[dev_rows], depth-1]
        vote, ev = category_evidence(items, dev_rrf, product_p, prior, known_preds)
        histories[str(depth)] = {name: classification(p[~fit], leaf[~fit]) for name, p in (
            ("archived_query_5_reviews", known_query), ("archived_gold_product", product_p[gold]),
            ("ranked_product_vote", vote), ("review_neighbor_3_reviews", independent[:len(dev_rows)]))}
        test_vote, _ = category_evidence(test_rrf[:, :10], test_rrf, product_p, prior, known_preds)
        test_knn = independent[len(dev_rows):]
        test_info[str(depth)] = {"vote_neighbor_top1_agreement": float((test_vote.argmax(1) == test_knn.argmax(1)).mean()),
                                 "vote_median_max_posterior": float(np.median(test_vote.max(1))),
                                 "neighbor_median_max_posterior": float(np.median(test_knn.max(1)))}
        for name, q in (("ranked_product_vote", None), ("review_neighbor_3_reviews", independent[:len(dev_rows)]),
                        ("archived_query_5_reviews", known_query)):
            adjustment = ev if q is None else category_evidence(items, dev_rrf, product_p, prior, known_preds, q)[1]
            for strength in STRENGTHS:
                ranked = top_ten(items, incumbent_scores + strength*adjustment)
                summary, _ = outcomes(baseline, ranked, gold, fit)
                trials.append((name, depth, strength, summary, ranked))
    summary = {}
    for model_name in ("ranked_product_vote", "review_neighbor_3_reviews", "archived_query_5_reviews"):
        family = [trial for trial in trials if trial[0] == model_name]
        best = max(family, key=lambda entry: (entry[3]["hits"], -entry[3]["changed_rows"], -entry[2]))
        active = max((trial for trial in family if trial[2] > 0), key=lambda entry: (entry[3]["hits"], -entry[3]["changed_rows"], -entry[2]))
        report = {}
        for label, (name, depth, strength, tuning, ranked) in (("fit_selected", best), ("best_active_on_fit", active)):
            assessment, delta = outcomes(baseline, ranked, gold, ~fit)
            assessment["paired_ci95_pp"] = bootstrap(delta*100, 10_000, 42)
            assessment["without_reference"], _ = outcomes(baseline, ranked, gold, ~fit & ~attached)
            assessment["with_reference"], _ = outcomes(baseline, ranked, gold, ~fit & attached)
            report[label] = {"depth": depth, "strength": strength, "fit": tuning, "assessment": assessment}
        summary[model_name] = report
    records, names = recorded_submissions()
    submission = names[RUNS["qq_one"]]
    preds, baseline_receipt = load_predictions({submission: records[submission]})
    test_qq = preds[submission]
    for depth in DEPTHS:
        p = parent_probabilities(docs, taxonomy, depth)
        prior = parent_probabilities(leaf_prior[None, :], taxonomy, depth)[0]
        vote, _ = category_evidence(test_qq, test_rrf, p, prior, known_preds)
        top1 = p[test_qq[:, 0]].argmax(1)
        test_info[str(depth)]["vote_agrees_with_qq_top1_head"] = float((vote.argmax(1) == top1).mean())
        test_info[str(depth)]["query_neighbor_agrees_with_qq_top1_head"] = float((parent_probabilities(neighbors[len(dev_rows):], taxonomy, depth).argmax(1) == top1).mean())
    result = {"originals_verified": verified, "head_sha256": head_hash, "archived_product_coverage": int(known_preds.sum()),
              "train_category_tree_sizes": taxonomy.sizes, "dev_queries": len(dev_rows),
              "test_queries": len(test), "test_reviews_in_independent_signal": sum(len(row["reviews"]) for row in test_records),
              "test_qq_top10_missing_product_features": int((~known_preds[test_qq]).sum()),
              "test_qq_baseline": baseline_receipt, "dev_baseline": dev_receipt,
              "development_classification": histories, "category_addition": summary,
              "known_category_limits": structural_checks(items, incumbent_scores, gold, all_labels, ~fit, taxonomy),
              "test_category_signals": test_info}
    save_json(output / "summary.json", result)
    print("Category audit complete.", flush=True)


if __name__ == "__main__":
    main()
