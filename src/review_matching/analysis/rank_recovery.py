"""Fit and verify separate missing-candidate and bare-product interventions."""

import argparse
from collections import Counter
import csv
from dataclasses import replace
import re

import numpy as np

from .r2_qq_errors import load_dev
from ..common.io import check_hashes, file_sha256, fingerprint, read_json, resolve, save_json, verify_originals
from ..common.submission import validate_submission, write_submission
from ..data.loading import load_raw_source
from ..postprocess.calibration import fused
from ..postprocess.column_norm import top_ten
from ..postprocess.meta_evidence import bootstrap
from ..postprocess.overlap_evidence import fit_logistic, YEAR_MS
from ..postprocess.query_top30_full import read_full_plan, read_rotation
from ..postprocess.query_top30_pilot import scores_with_qq
from ..postprocess.review_memory import tfidf_rows, tfidf_vocabulary
from ..reranker.expansion_evaluation import Evidence
from ..reranker.overlap_split import review_orders, take_reviews
from ..retrieval.bm25 import BM25Config, BM25Index, deterministic_top_k


class CatalogSearch:
    """Score full-catalog alternatives independently of the existing RRF pool."""

    def __init__(self, catalog):
        settings = BM25Config.load(resolve("configs/bm25.json"))
        self.index = BM25Index(catalog, replace(settings, query_weighting="binary"))
        bags = [self.characters(row["title"]) for row in catalog]
        self.vocab, self.idf = tfidf_vocabulary(bags, 2, .5)
        self.titles = tfidf_rows(bags, self.vocab, self.idf).T.tocsc()

    def characters(self, text):
        bag = Counter()
        for word in self.index.tokenize(text):
            bounded = "^" + word + "$"
            for n in (3, 4):
                bag.update(bounded[i:i+n] for i in range(len(bounded) - n + 1))
        return bag

    def lengths(self, queries):
        return np.array([np.mean([len(self.index.pattern.findall(r["text"])) for r in q["reviews"]]) for q in queries])

    def short_features(self, queries, base, pool, reference, visible, cfg):
        n = len(queries)
        k = cfg["source_depth"]
        candidates = np.full((n, 10 + 5*k), -1, dtype=np.int32)
        features = np.zeros((*candidates.shape, 8), dtype=np.float64)
        character_queries = tfidf_rows([self.characters(" ".join(r["text"] for r in q["reviews"]))
                                         for q in queries], self.vocab, self.idf)
        bank = np.flatnonzero(visible)
        reference_matrix = reference.bank[bank].T.tocsc()
        catalog_to_reference = np.full(len(self.index.item_ids), -1, dtype=np.int32)
        catalog_to_reference[reference.gold[bank]] = np.arange(len(bank))
        time_scale = cfg["reference_time_days"] / (YEAR_MS / 86_400_000)
        for start in range(0, n, reference.chunk):
            stop = min(n, start + reference.chunk)
            char_block = (character_queries[start:stop] @ self.titles).toarray()
            ref_block = (reference.queries[start:stop] @ reference_matrix).toarray()
            for local, q in enumerate(range(start, stop)):
                scores = np.stack([self.index.score(r["text"])[0] for r in queries[q]["reviews"]])
                normalized = scores / np.maximum(scores.max(axis=1, keepdims=True), 1.)
                mean, peak = normalized.mean(0), normalized.max(0)
                char = char_block[local]
                cosine = ref_block[local]
                dates = np.abs(reference.query_dates[q] - reference.bank_dates[bank])
                time_rank = cosine / np.sqrt(1. + dates / time_scale)
                rows = np.unique(np.concatenate((base[q], deterministic_top_k(mean, k),
                    deterministic_top_k(char, k), deterministic_top_k(mean + char, k),
                    reference.gold[bank[deterministic_top_k(cosine, k)]],
                    reference.gold[bank[deterministic_top_k(time_rank, k)]])))
                loc = catalog_to_reference[rows]
                present = loc >= 0
                candidates[q, :len(rows)] = rows
                features[q, :len(rows)] = np.column_stack((mean[rows], peak[rows], char[rows],
                    np.log1p(scores.max(0)[rows]), np.where(present, cosine[loc], 0.),
                    np.where(present, time_rank[loc], 0.), np.isin(rows, pool[q]), present))
        return candidates, features


class BoundaryText:
    """Independent title and description evidence for a small fixed reranking pool."""

    def __init__(self, catalog):
        self.pattern = re.compile(r"\b\w{2,}\b")
        self.title = [self.words(p["title"]) for p in catalog]
        self.metadata = [self.words(" ".join(p[k] for k in ("title", "features", "description"))) for p in catalog]
        frequency = Counter(w for product in self.metadata for w in product)
        self.weight = {w: np.log1p((len(catalog)-n+.5)/(n+.5)) for w, n in frequency.items() if n < len(catalog)/2}
        self.title_mass = np.array([self.mass(words) for words in self.title])
        self.metadata_mass = np.array([self.mass(words) for words in self.metadata])

    def words(self, text):
        return set(self.pattern.findall(text.casefold()))

    def mass(self, words):
        return sum(self.weight.get(word, 0.) for word in sorted(words))

    def features(self, queries, rows):
        result = np.zeros((*rows.shape, 3), dtype=np.float64)
        for q, record in enumerate(queries):
            reviews = [self.words(review["text"]) for review in record["reviews"]]
            union = set().union(*reviews)
            union_mass = self.mass(union)
            per_review_mass = [self.mass(words) for words in reviews]
            for c, item in enumerate(rows[q]):
                result[q, c, 0] = self.mass(union & self.title[item]) / max(self.title_mass[item], 1.)
                result[q, c, 1] = self.mass(union & self.metadata[item]) / max(np.sqrt(union_mass*self.metadata_mass[item]), 1.)
                result[q, c, 2] = np.mean([self.mass(words & self.metadata[item]) / max(mass, 1.)
                                           for words, mass in zip(reviews, per_review_mass, strict=True)])
        return result


def shortlist(catalog, train, queries, base, pool, train_order, visible, idf_rows, cfg, search=None):
    if search is None:
        search = CatalogSearch(catalog)
    owner = {row["item_id"]: i for i, row in enumerate(catalog)}
    train_gold = np.array([owner[row["item_id"]] for row in train])
    refs = [take_reviews(row, order[3:]) for row, order in zip(train, train_order, strict=True)]
    reference = Evidence(refs, queries, train_gold, idf_rows, cfg["reference_tfidf"])
    return search.short_features(queries, base, pool, reference, visible, cfg)


def boundary_features(items, qq, zero, rrf, attached, depth):
    order = np.argsort(-qq, axis=1, kind="stable")[:, :depth]
    rows = np.take_along_axis(items, order, axis=1)
    ref = np.take_along_axis(attached, order, axis=1)
    qq = np.take_along_axis(qq, order, axis=1)
    zero = np.take_along_axis(zero, order, axis=1)
    rr = np.take_along_axis(rrf, order, axis=1)
    # Candidate columns are already sorted by raw R2 before QQ.
    features = np.stack((qq - qq[:, 9:10], zero - zero[:, 9:10], -np.log1p(order), -np.log1p(rr),
                         ref, -np.log1p(np.arange(depth))[None, :] + np.zeros_like(qq)), axis=-1)
    return rows, features, ref


def proposals(rows, values, eligible, baseline, slots=None):
    if slots is None:
        slots = np.full(len(rows), 9, dtype=np.int32)
    positive = np.where(eligible, values, -np.inf)
    best = positive.argmax(axis=1)
    q = np.arange(len(rows))
    control = rows == baseline[q, slots, None]
    if not np.all(control.sum(1) == 1):
        raise ValueError("Incumbent item missing or duplicated in the scoring pool")
    return rows[q, best], positive[q, best] - values[q, control.argmax(1)], slots


def apply(baseline, proposed, margin):
    out = baseline.copy()
    rows, gain, slots = proposed
    change = (gain > margin) & (rows >= 0)
    out[change, slots[change]] = rows[change]
    return out


def result(before, after, gold, attached, recovered_pool, mask, cfg, ci=False):
    if not mask.any():
        raise ValueError("Cannot score an empty development slice")
    before, after, gold, attached, recovered_pool = [x[mask] for x in (before, after, gold, attached, recovered_pool)]
    old = (before == gold[:, None]).any(1)
    new = (after == gold[:, None]).any(1)
    wins, losses = new & ~old, old & ~new
    result = {"queries": len(gold), "baseline_hits": int(old.sum()), "hits": int(new.sum()),
              "wins": int(wins.sum()), "losses": int(losses.sum()), "delta_pp": float((wins.sum()-losses.sum())*100/len(gold)),
              "changed_rows": int((before != after).any(1).sum()),
              "wins_outside_incumbent_pool": int((wins & ~recovered_pool).sum()),
              "wins_without_reference": int((wins & ~attached).sum()),
              "losses_without_reference": int((losses & ~attached).sum())}
    if ci:
        result["paired_95_ci_pp"] = bootstrap((wins.astype(float)-losses)*100, cfg["bootstrap_samples"], cfg["seed"])
    return result


def select(proposed, baseline, gold, attached, in_pool, fit, target, cfg):
    grid = []
    for family, choice in proposed.items():
        for margin in cfg["insertion_margins"]:
            scores = result(baseline, apply(baseline, choice, margin), gold, attached, in_pool, fit, cfg)
            grid.append({"family": family, "margin": margin, **scores})
    best = max(grid, key=lambda row: (row["delta_pp"], row[target], -row["losses"], -row["changed_rows"]))
    prediction = apply(baseline, proposed[best["family"]], best["margin"])
    assessment = result(baseline, prediction, gold, attached, in_pool, ~fit, cfg, ci=True)
    passed = best["delta_pp"] > 0 and assessment["delta_pp"] > 0 and assessment[target] > 0
    report = {"selected": best, "assessment": assessment, "fit_grid": grid, "exportable": passed}
    return report, prediction


def bare_choices(rows, features, ref, base, cfg, states, lexical=None):
    outside = np.arange(rows.shape[1])[None, :] >= 10
    eligible = ~ref & outside
    values = {"calibrated": fused(features, states["calibrated"]), "matched_qq_zero": features[..., 1]}
    choices = {name: proposals(rows, logits, eligible, base) for name, logits in values.items()}
    if lexical is not None:
        # Preserve all referenced incumbents and the first protected ranks in this comparison.
        allowed = ~ref[:, :10] & (np.arange(10)[None, :] >= cfg["protected_ranks"])
        slots = np.maximum(np.where(allowed, np.arange(10), -1).max(1), 0)
        enriched = np.concatenate((features, lexical), axis=2)
        same_role = eligible & allowed.any(1, keepdims=True)
        values = fused(enriched, states["bare_for_bare"])
        choices["bare_for_bare"] = proposals(rows, values, same_role, base, slots)
    return choices


def dev_bare(items, stages, has_ref, base, fit, gold, attached, in_pool, cfg, matcher, queries):
    rows, features, ref = boundary_features(items, stages["qq"], stages["qq_zero"], -stages["rrf"],
                                            has_ref, cfg["boundary_depth"])
    lexical = matcher.features(queries, rows)
    enriched = np.concatenate((features, lexical), axis=2)
    states = {
        "calibrated": fit_logistic(features[fit], rows[fit], gold[fit], cfg["calibration_l2"]),
        "bare_for_bare": fit_logistic(enriched[fit], np.where(ref, -1, rows)[fit], gold[fit], cfg["calibration_l2"]),
    }
    choices = bare_choices(rows, features, ref, base, cfg, states, lexical)
    report, _ = select(choices, base, gold, attached, in_pool, fit, "wins_without_reference", cfg)
    return report, states


def dev_short(catalog, train, items, base, fit, gold, attached, in_pool, queries, train_order,
              train_rows, dev_rows, cfg):
    search = CatalogSearch(catalog)
    lengths = search.lengths(queries)
    cutoff = float(np.quantile(lengths[fit], cfg["short_fit_quantile"]))
    active = lengths <= cutoff
    rows_all, features_all = [], []
    for half in (fit, ~fit):
        positions = np.flatnonzero(half & active)
        keep = np.zeros(len(train), dtype=bool)
        keep[train_rows] = True
        keep[dev_rows[half & attached]] = True
        rows, features = shortlist(catalog, train, [queries[q] for q in positions], base[positions],
                                   items[positions], train_order, keep, train_rows, cfg, search)
        rows_all.append(rows)
        features_all.append(features)
    train_short = int((fit & active).sum())
    rows, features = np.concatenate(rows_all), np.concatenate(features_all)
    all_features = tuple(range(features.shape[2]))
    state = {name: (columns, fit_logistic(features[:train_short, :, columns], rows[:train_short],
                                         gold[fit & active], cfg["calibration_l2"]))
             for name, columns in (("calibrated_catalog_and_reference", all_features),
                                   ("membership_free", (0, 1, 2, 3, 4, 5, 7)))}
    outsiders = (rows >= 0) & (features[..., 6] == 0)
    choices = {}
    for name, (columns, parameters) in state.items():
        p, gain, slots = proposals(rows, fused(features[:, :, columns], parameters), outsiders, base[active])
        chosen = np.full(len(base), -1, dtype=np.int32)
        confidence = np.full(len(base), -np.inf)
        slot = np.full(len(base), 9, dtype=np.int32)
        chosen[active], confidence[active], slot[active] = p, gain, slots
        choices[name] = (chosen, confidence, slot)
    report, prediction = select(choices, base, gold,
                                attached, in_pool, fit, "wins_outside_incumbent_pool", cfg)
    report["fit_cutoff_words_per_review"] = cutoff
    report["short_assessment"] = result(base, prediction, gold, attached, in_pool, ~fit & active, cfg, ci=True)
    covered = ((rows == gold[active, None]) & outsiders).any(1)
    report["coverage"] = {name: {"short_queries": len(part), "original_pool_hits": int(pool_hits.sum()),
                                 "additional_shortlist_hits": int(part.sum())}
                          for name, part, pool_hits in (("fit", covered[:train_short], in_pool[fit & active]),
                                                       ("assessment", covered[train_short:], in_pool[~fit & active]))}
    return report, state, search


def read_test(catalog, test):
    root = resolve("runs/qq_top30_full_test_20261215")
    plan, data = read_full_plan(root)
    saved = read_json(root / "colab_1rotation/submission_1rotation.json")
    zero_receipt = read_json(root / "qq_zero_control/summary.json")
    if saved["plan_identity"] != fingerprint(plan) or zero_receipt["plan_identity"] != fingerprint(plan):
        raise ValueError("Control CSV and the scoring plan differ")
    if zero_receipt["paired_submission_sha256"] != saved["submission_sha256"]:
        raise ValueError("The zero-control is for a different submission")
    with np.load(root / "submission_ids.npz") as archive:
        queries, products = archive["query_ids"].tolist(), archive["catalog_ids"].tolist()
    if (queries != [q["query_id"] for q in test] or products != [p["item_id"] for p in catalog]
            or not np.array_equal(data["test_rows"], np.arange(len(test)))):
        raise ValueError("QQ plan differs from the raw query and product order")
    rotation = root / "colab_1rotation/rotation_01.npz"
    rotation_receipt = read_json(rotation.with_suffix(".json"))
    if rotation_receipt["identity"]["plan_identity"] != fingerprint(plan) or rotation_receipt["sha256"] != saved["score_cache"][0]["sha256"]:
        raise ValueError("QQ rotation receipt differs from the saved submission")
    logits, _ = read_rotation(rotation, rotation_receipt["identity"], plan["pairs"])
    items = data["candidates"]
    qq = scores_with_qq(plan, data, logits)
    zero = scores_with_qq(plan, data, np.zeros_like(logits))
    position = {item: i for i, item in enumerate(products)}
    for scope, receipt, ranking in (("colab_1rotation", saved, qq), ("qq_zero_control", zero_receipt, zero)):
        path = root / scope / receipt["submission"]
        if file_sha256(path) != receipt["submission_sha256"]:
            raise ValueError("A control CSV differs from its recorded SHA-256")
        validate_submission(path, queries, products)
        with path.open(encoding="utf-8", newline="") as stream:
            reader = csv.reader(stream)
            next(reader)
            ranked = np.array([[position[item] for item in row[1:]] for row in reader], dtype=np.int32)
        if not np.array_equal(ranked, top_ten(items, ranking)):
            raise ValueError("Recomputed scores differ from the original ordered Top-10")
    return plan, data, items, qq, zero, queries, products, saved["submission_sha256"]


def deploy(output, cfg, catalog, train, test, short, short_state, search, bare, bare_states, matcher):
    plan, data, items, qq, zero, query_ids, item_ids, baseline_hash = read_test(catalog, test)
    base = top_ten(items, qq)
    queries = [take_reviews(row, order[:3]) for row, order in zip(test, data["orders"][:len(test)], strict=True)]
    generated = {}
    if short["exportable"]:
        active = search.lengths(queries) <= short["fit_cutoff_words_per_review"]
        visible = np.ones(len(train), dtype=bool)
        rows, features = shortlist(catalog, train, [q for q, keep in zip(queries, active, strict=True) if keep],
                                   base[active], items[active], review_orders(len(train), plan["seed"]), visible,
                                   np.arange(len(train)), cfg, search)
        columns, parameters = short_state[short["selected"]["family"]]
        p = proposals(rows, fused(features[:, :, columns], parameters), (rows >= 0) & (features[..., 6] == 0), base[active])
        ranked = base.copy()
        ranked[active] = apply(base[active], p, short["selected"]["margin"])
        generated["short_outside_pool"] = ranked
    if bare["exportable"]:
        rrf_path = resolve("runs/dnew_stage2_rrf_test_top500_20261203/test_candidates.npz")
        with np.load(rrf_path) as source:
            if source["query_ids"].tolist() != query_ids or source["catalog_ids"].tolist() != item_ids:
                raise ValueError("Raw RRF candidate IDs differ from the QQ plan")
            rrf_rows = source["rows"]
        order = np.argsort(rrf_rows, axis=1)
        rerank_order = np.argsort(items, axis=1)
        if not np.array_equal(np.take_along_axis(rrf_rows, order, axis=1), np.take_along_axis(items, rerank_order, axis=1)):
            raise ValueError("RRF and QQ do not rank the same Top-500")
        rrf = np.empty_like(order)
        np.put_along_axis(rrf, rerank_order, order, axis=1)
        known = {row["item_id"] for row in train}
        attached = np.array([key in known for key in item_ids])[items]
        rows, features, ref = boundary_features(items, qq, zero, rrf, attached, cfg["boundary_depth"])
        family = bare["selected"]["family"]
        lexical = matcher.features(queries, rows) if family == "bare_for_bare" else None
        p = bare_choices(rows, features, ref, base, cfg, bare_states, lexical)[family]
        generated["bare_boundary"] = apply(base, p, bare["selected"]["margin"])
    receipts = {}
    for arm, ranked in generated.items():
        changes = ranked != base
        change = changes.any(1)
        protected = cfg["protected_ranks"] if arm == "bare_boundary" else 9
        if changes[:, :protected].any() or (changes.sum(1) > 1).any():
            raise ValueError("Diagnostic changed a protected rank or multiple ranks")
        in_pool = (items[change] == ranked[changes][:, None]).any(1)
        if not np.all(in_pool == (arm == "bare_boundary")):
            raise ValueError("A diagnostic did not respect its candidate-pool boundary")
        if change.any():
            path = output / f"qq086010_{arm}.csv"
            validity = write_submission(path, query_ids, item_ids, ranked)
            receipts[arm] = {"file": path.name, "sha256": file_sha256(path), "baseline_sha256": baseline_hash,
                             "changed_rows": int(change.sum()), "validation": validity}
    return receipts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/rank_recovery.json")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = resolve(args.output)
    output.mkdir(parents=True, exist_ok=False)
    cfg = read_json(resolve(args.config))
    verified = verify_originals()
    catalog, _ = load_raw_source("catalog")
    train, _ = load_raw_source("train_gold")
    dev_cfg = read_json(resolve("configs/r2_qq_errors.json"))
    plan, dev_receipt, labels, orders, items, has_ref, stages = load_dev(dev_cfg)
    dev_rows, gold, attached = (labels[k] for k in ("queries", "gold", "attached"))
    if any(train[q]["item_id"] != catalog[g]["item_id"] for q, g in zip(dev_rows, gold, strict=True)):
        raise ValueError("Raw development item labels and archived candidate IDs differ")
    fit = np.arange(len(dev_rows)) < plan["fit_queries"]
    base = top_ten(items, stages["qq"])
    in_pool = (items == gold[:, None]).any(1)
    queries = [take_reviews(train[q], orders[q, :3]) for q in dev_rows]
    matcher = BoundaryText(catalog)
    bare, bare_states = dev_bare(items, stages, has_ref, base, fit, gold, attached, in_pool, cfg, matcher, queries)
    print("Bare candidate development comparison complete.", flush=True)
    root = resolve(dev_cfg["development"]) / "packet"
    check_hashes(root, {"training.npz": plan["hashes"]["training.npz"]})
    with np.load(root / "training.npz") as archive:
        train_rows = archive["queries"]
    if np.intersect1d(train_rows, dev_rows).size:
        raise ValueError("Development queries must be held out of the reference-bank training partition")
    short, short_state, search = dev_short(catalog, train, items, base, fit, gold, attached, in_pool, queries,
                                            orders, train_rows, dev_rows, cfg)
    result = {"originals_verified": verified, "development_inputs": dev_receipt, "config": cfg,
              "bare_boundary": bare, "short_outside_pool": short,
              "fit_parameters": {"bare_boundary": {k: [x.tolist() for x in v] for k, v in bare_states.items()},
                                 "short_outside_pool": {k: {"columns": c, "fit": [x.tolist() for x in v]}
                                                        for k, (c, v) in short_state.items()}}}
    save_json(output / "summary.json", result)
    print("Short-query candidate development comparison complete.", flush=True)
    if bare["exportable"] or short["exportable"]:
        test, _ = load_raw_source("test_queries")
        result["submissions"] = deploy(output, cfg, catalog, train, test, short, short_state, search, bare, bare_states, matcher)
    else:
        result["submissions"] = {}
    save_json(output / "summary.json", result)


if __name__ == "__main__":
    main()
