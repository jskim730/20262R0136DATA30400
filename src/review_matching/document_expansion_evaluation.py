"""Fit-only selection, held-out overlap comparisons and test CSVs."""

import numpy as np

from .dense import paired_comparison, rank_metrics
from .encoder_data import file_sha256
from .modernbert_training import array_digest
from .modernbert_ranking import gold_ranks
from .overlap_split import review_orders, take_reviews
from .review_memory import read_json, resolve, review_bags, tfidf_rows, tfidf_vocabulary, write_submission
from .review_overlap_probe import candidate_evidence, fit_logistic, median_years, predict
from .submission_postprocess import checked_file, column_penalty


def read_scores(path, cfg, data, kind, half, retrieval):
    folder = resolve(path)
    receipt, summary = (read_json(folder / name) for name in ("execution.json", "summary.json"))
    if (receipt["mode"] != "score" or receipt["kind"] != kind or receipt["half"] != half
            or receipt["source"] != data.source or receipt["retrieval"] != retrieval.identity
            or receipt["config_sha256"] != cfg["sha256"]):
        raise ValueError(f"Scoring receipt differs from the requested cohort: {folder}")
    with np.load(checked_file(folder, summary, "scores.npz"), allow_pickle=False) as saved:
        scores = {k: saved[k] for k in saved.files}
    if (not np.array_equal(scores["rows"], data.rows) or not np.array_equal(scores["query_rows"], data.indices)
            or scores["scores"].shape != data.rows.shape or scores["scores"].dtype != np.float32
            or not np.isfinite(scores["scores"]).all()):
        raise ValueError(f"Scores do not match the fixed candidate rows: {folder}")
    for name in ("extra", "full", "bare", "wrong"):
        q, c, v = (scores[f"{name}_{k}"] for k in ("query", "column", "scores"))
        if (q.shape != c.shape or q.shape != v.shape or not np.isfinite(v).all()
                or (q < 0).any() or (q >= len(data.rows)).any() or (c < 0).any()
                or (c >= data.rows.shape[1]).any() or len(np.unique(q*data.rows.shape[1]+c)) != len(q)
                or (kind == "train" and len(q))):
            raise ValueError("Invalid sparse scoring coordinates")
    if kind == "train":
        if receipt["attach"] or receipt["settings"]["precision"] != "float32" or summary["pairs"] != data.rows.size:
            raise ValueError("Invalid training score receipt")
        checked_file(folder, summary, "hard_negatives.npz")
    return scores, receipt, summary


def teacher_replacements(rows, retrieval, original_summary):
    """Only candidates with held-out reference reviews need a new D_new score."""
    mask = np.isin(rows, retrieval.gold[retrieval.valid])
    return mask, {
        "reference_bank": "train_split",
        "original_identity": original_summary["identity"],
        "original_sha256": original_summary["artifact_sha256"]["scores.npz"],
        "mask_sha256": array_digest(mask),
        "rescored_pairs": int(mask.sum()),
    }


def verify_teacher_replacements(original, cleaned, mask, expected, receipt, summary):
    if (receipt.get("teacher_cleaning") != expected or summary["pairs"] != expected["rescored_pairs"]
            or any(len(cleaned[f"{variant}_query"]) for variant in ("extra", "full", "bare", "wrong"))
            or not np.array_equal(cleaned["scores"][~mask], original["scores"][~mask])):
        raise ValueError("Teacher must replace exactly the held-out reference pairs")


def logits_for(scores, visible=None, variant="extra"):
    logit = scores["scores"].copy()
    if f"{variant}_query" in scores:
        q, c, values = (scores[f"{variant}_{k}"] for k in ("query", "column", "scores"))
        use = np.ones(len(q), bool) if visible is None else visible[scores["rows"][q, c]]
        logit[q[use], c[use]] = values[use]
    return logit


def rank(rows, scores):
    order = np.argsort(-scores, axis=1, kind="stable")
    return np.take_along_axis(rows, order, axis=1), order


class Evidence:
    def __init__(self, references, queries, gold, idf_training_rows, options, *, include_queries=False):
        pattern = options["token_pattern"]
        bags = review_bags(references, pattern)
        query_bags = review_bags(queries, pattern)
        fit_bags = [bags[i] for i in idf_training_rows]
        if include_queries:
            fit_bags += query_bags
        vocab, idf = tfidf_vocabulary(fit_bags, options["min_df"], options["max_df_fraction"])
        self.vocab_size = len(vocab)
        self.bank = tfidf_rows(bags, vocab, idf)
        self.queries = tfidf_rows(query_bags, vocab, idf)
        self.bank_dates, self.query_dates = median_years(references), median_years(queries)
        self.gold, self.chunk = gold, options["chunk"]

    def features(self, positions, rows, keep, catalog_size):
        bank = np.flatnonzero(keep)
        lookup = np.full(catalog_size, -1, dtype=np.int32)
        lookup[self.gold[bank]] = np.arange(len(bank))
        vectors = self.bank[bank].T.tocsc()
        reference = lookup[rows]
        features = np.zeros((*rows.shape, 3))
        features[..., 0] = reference >= 0
        for start in range(0, len(positions), self.chunk):
            sl = slice(start, start+self.chunk)
            p = positions[sl]
            scores = (self.queries[p] @ vectors).toarray()
            gaps = np.abs(self.query_dates[p, None] - self.bank_dates[bank][None, :])
            _, features[sl, :, 1], features[sl, :, 2] = candidate_evidence(scores, gaps, reference[sl])
        return features


FUSION_METHODS = ("ce_time", "ce_text_time", "ce_text_time_rrf")


def fusion_method(cfg, method=None):
    """Resolve the submission fusion method. The RRF feature needs candidate columns in Stage 2 RRF order."""
    method = method or cfg.get("fusion_method", "ce_text_time")
    if method not in FUSION_METHODS:
        raise ValueError(f"Unknown fusion method: {method}")
    if method.endswith("_rrf") and not cfg.get("stage2_rrf"):
        raise ValueError("The RRF-rank feature needs Stage 2 RRF candidates, whose columns are in RRF order")
    return method


def fusion_inputs(rows, logits, evidence, temperature, method):
    """Sort candidates by CE logit and build per-candidate fusion features.

    `ce_text_time_rrf` adds -log1p(original column). Stage 2 candidate rows are stored in descending
    RRF score (`stage2_candidates`), so the original column is the candidate's RRF position.
    """
    ranked, order = rank(rows, logits)
    values = np.take_along_axis(logits, order, axis=1).astype(np.float64) / temperature
    evidence = np.take_along_axis(evidence, order[..., None], axis=1)
    ranks = np.broadcast_to(-np.log(np.arange(1, rows.shape[1]+1)), rows.shape)
    features = np.concatenate((ranks[..., None], (values-values[:, :1])[..., None], evidence), axis=-1)
    if method == "ce_time":
        features = features[..., [0, 1, 2, 4]]
    elif method == "ce_text_time_rrf":
        features = np.concatenate((features, -np.log1p(order.astype(np.float64))[..., None]), axis=-1)
    return ranked, features


def logit_scale(logits, attachable, depth=30):
    """Mean per-query std of the top `depth` logits among candidates that never carry a reference.

    Training products and disclosed development products are attachable. They are excluded, so the
    sibling boosts of a reference-reading CE do not inflate its scale relative to epoch 2.
    """
    values = np.where(attachable, -np.inf, np.asarray(logits, dtype=np.float64))
    top = -np.sort(-values, axis=1)[:, :depth]
    valid = np.isfinite(top)
    counts = valid.sum(axis=1)
    use = counts >= 2
    if not use.any():
        raise ValueError("Need two unattachable candidates in some query to measure the logit scale")
    mean = np.where(valid, top, 0.0).sum(axis=1) / np.maximum(counts, 1)
    variance = (np.where(valid, top - mean[:, None], 0.0) ** 2).sum(axis=1) / np.maximum(counts, 1)
    return float(np.sqrt(variance[use]).mean())


def temperature_for(logits, reference, attachable):
    """Column-norm temperature: new logit scale over epoch 2's, on the same queries and unattachable candidates."""
    reference = np.asarray(reference, dtype=np.float64)
    if reference.shape != np.shape(logits) or not np.isfinite(reference).all():
        raise ValueError("Temperature needs aligned finite epoch 2 logits for the same candidates")
    scale, base = logit_scale(logits, attachable), logit_scale(reference, attachable)
    if not (np.isfinite(scale) and np.isfinite(base)) or min(scale, base) <= 0:
        raise ValueError("Need a finite positive fit logit scale")
    return scale / base


def dev_evidence(cfg, retrieval, data, kind="probe", legacy_keep=None):
    train = retrieval.data.train
    order = review_orders(len(train), cfg["probe"]["seed"])
    refs = ([take_reviews(row, indices[3:]) for row, indices in zip(train, order, strict=True)]
            if kind == "probe" else train)
    queries = ([take_reviews(train[q], order[q, :3]) for q in data.indices]
               if kind == "probe" else [train[q] for q in data.indices])
    fit_rows = retrieval.train if legacy_keep is None else np.flatnonzero(legacy_keep)
    return Evidence(refs, queries, retrieval.gold, fit_rows, cfg["tfidf"], include_queries=legacy_keep is not None)


def join_probe_scores(fit_scores, confirm_scores, rows):
    joined = {"scores": np.concatenate((fit_scores["scores"], confirm_scores["scores"])), "rows": rows}
    for suffix in ("query", "column", "scores"):
        key = f"extra_{suffix}"
        tail = confirm_scores[key] + len(fit_scores["scores"]) if suffix == "query" else confirm_scores[key]
        joined[key] = np.concatenate((fit_scores[key], tail))
    return joined


def legacy_comparison(cfg, retrieval, dev, scores, temperature):
    rate = cfg["probe"]["fit_overlap"]
    present = dev.present[str(rate)]
    keep = np.zeros(len(retrieval.gold), bool)
    keep[retrieval.train] = True
    keep[dev.indices[present]] = True
    visible = np.zeros(len(retrieval.data.catalog), bool)
    visible[retrieval.gold[keep]] = True
    evidence = dev_evidence(cfg, retrieval, dev, legacy_keep=keep)
    values = evidence.features(np.arange(len(dev.rows)), dev.rows, keep, len(visible))
    gold = retrieval.gold[dev.indices]
    result = {}
    for name, source, t in (("B0", baseline(dev), 1.), ("D_new", scores, temperature)):
        items, features = fusion_inputs(dev.rows, logits_for(source, visible), values, t, "ce_text_time")
        fit = fit_fusion(cfg, (items[dev.fit], features[dev.fit], t), gold[dev.fit])
        result[name] = gold_ranks(predict(features[~dev.fit], items[~dev.fit], fit), gold[~dev.fit])
    return paired(cfg, result["D_new"], result["B0"], present[~dev.fit])


def scenario(retrieval, data, evidence, positions, rate):
    keep = np.zeros(len(retrieval.gold), dtype=bool)
    keep[retrieval.train] = True
    if rate is not None:
        keep[data.indices[positions][data.present[str(rate)][positions]]] = True
    visible = np.zeros(len(retrieval.data.catalog), bool)
    visible[retrieval.gold[keep]] = True
    return visible, evidence.features(positions, data.rows[positions], keep, len(visible))


def model_inputs(cfg, data, scores, positions, view, method, temperature=None):
    visible, features = view
    values = logits_for(scores, visible)[positions]
    if temperature is None:
        temperature = 1.0 if scores.get("epoch2") else temperature_for(
            values, data.baseline[positions], visible[data.rows[positions]])
    rows, inputs = fusion_inputs(data.rows[positions], values, features, temperature, method)
    return rows, inputs, temperature


def baseline(data):
    return {"scores": data.baseline, "rows": data.rows, "epoch2": True}


def subgroup_masks(present):
    return {"overall": np.ones(len(present), bool), "overlap": present, "no_overlap": ~present}


def metrics(ranks, present):
    return {k: rank_metrics(ranks[mask], max_cutoff=10)
            for k, mask in subgroup_masks(present).items() if mask.any()}


def paired(cfg, ranks, before, present):
    return {k: paired_comparison(ranks[mask], before[mask], cfg["probe"]["seed"], cfg["probe"]["bootstrap_samples"])
            for k, mask in subgroup_masks(present).items() if mask.any()}


def fit_fusion(cfg, inputs, gold):
    rows, features, _ = inputs
    return fit_logistic(features, rows, gold, cfg["probe"]["logistic_l2"])


def select(cfg, retrieval, data, runs, *, d_only=False):
    rate = cfg["probe"]["fit_overlap"]
    gold, present = retrieval.gold[data.indices], data.present[str(rate)]
    models = {None: (baseline(data), {"arm": "B0", "epoch": 2})}
    for path in runs:
        scores, receipt, _ = read_scores(path, cfg, data, "probe", "fit", retrieval)
        if d_only and receipt["arm"] != "D_new":
            raise ValueError("--d-only accepts only D_new fit scores")
        if receipt["arm"] not in ("C_new", "D_new", "T_new") and not receipt["smoke"]:
            raise ValueError("Only main-experiment checkpoints can enter selection")
        models[path] = scores, receipt
    required = {"D_new"} if d_only else {"C_new", "D_new"}
    if not required <= {receipt["arm"] for _, receipt in models.values()}:
        raise ValueError("Selection needs D_new" if d_only else "Selection needs C_new and D_new")
    evidence = dev_evidence(cfg, retrieval, data)
    oof = {}
    rng = np.random.default_rng(cfg["probe"]["seed"])
    for held in np.array_split(rng.permutation(len(gold)), cfg["folds"]):
        train = np.setdiff1d(np.arange(len(gold)), held)
        fit_view, held_view = (scenario(retrieval, data, evidence, pos, rate) for pos in (train, held))
        for path, (scores, _) in models.items():
            for method in (("ce_time", "ce_text_time") if path is None else ("ce_text_time", "pure")):
                fit = model_inputs(cfg, data, scores, train, fit_view, method)
                rows, features, _ = model_inputs(cfg, data, scores, held, held_view, method, fit[2])
                ranked = rows[:, :10] if method == "pure" else predict(features, rows, fit_fusion(cfg, fit, gold[train]))
                oof.setdefault((path, method), np.zeros(len(gold), dtype=np.int32))[held] = gold_ranks(ranked, gold[held])
    results = [{"run": path, "arm": models[path][1]["arm"], "epoch": models[path][1]["epoch"],
                "method": method, "metrics": metrics(ranks, present),
                "checkpoint_sha256": models[path][1].get("checkpoint_sha256")}
               for (path, method), ranks in oof.items()]
    def quality(entry):
        m = entry["metrics"]
        return (m["overall"]["recall@10"], m["no_overlap"]["recall@10"], m["overall"]["mrr@10"],
                entry["method"] in ("pure", "ce_time"), -entry["epoch"])
    selected = {}
    for arm in ("C_new", "D_new", "T_new", "B0"):
        candidates = [r for r in results if r["arm"] == arm and r["method"] != "pure"]
        if candidates:
            selected[arm] = max(candidates, key=quality)
    winner = max((r for r in results if r["arm"] != "B0"), key=quality)
    stop = False
    if not d_only and winner["arm"] == "C_new":
        control = selected["C_new"]["metrics"]["overall"]["recall@10"]
        stop = all(control - r["metrics"]["overall"]["recall@10"] >= .01
                   for r in results if r["arm"] in ("T_new", "D_new") and r["method"] != "pure")
    controls = {}
    view = scenario(retrieval, data, evidence, np.arange(len(gold)), rate)
    for path, (scores, _) in models.items():
        if not len(scores.get("wrong_query", ())):
            continue
        actual = logits_for(scores, view[0])
        bare_scores = {**scores, "scores": actual}
        controls[path] = {
            key: metrics(gold_ranks(rank(data.rows, logit)[0], gold), present)
            for key, logit in (("correct", actual), ("no_attachment", logits_for(bare_scores, view[0], "bare")),
                               ("wrong_reference", logits_for(bare_scores, view[0], "wrong")))}
    return {"fit_scores": results, "selected_fused": selected, "selected_by_fit": winner, "stop_before_test": stop,
            "attachment_controls": controls, "comparison_mode": "d_only" if d_only else "matched_control"}


def fitted_models(cfg, retrieval, fit_data, selection):
    rate = cfg["probe"]["fit_overlap"]
    fit_pos = np.arange(len(fit_data.indices))
    fit_view = scenario(retrieval, fit_data, dev_evidence(cfg, retrieval, fit_data), fit_pos, rate)
    gold = retrieval.gold[fit_data.indices]
    output = {}
    for arm, entry in selection["selected_fused"].items():
        scores = (baseline(fit_data) if arm == "B0" else
                  read_scores(entry["run"], cfg, fit_data, "probe", "fit", retrieval)[0])
        inputs = model_inputs(cfg, fit_data, scores, fit_pos, fit_view, entry["method"])
        output[arm] = fit_fusion(cfg, inputs, gold), inputs[2], entry["method"]
    return output


def verdict(comparison, margin, five_loss):
    """Pass, inconclusive or a loss confirmed by both the 3-review stratum and the five-review diagnostic.

    The five-review R@10 change is required. Without it, a no-overlap loss could never be confirmed
    and every failing comparison would fall through to "inconclusive" and the test step.
    """
    if five_loss is None or not np.isfinite(five_loss):
        raise ValueError("The verdict needs the five-review D_new versus B0 R@10 change")
    overall = comparison["overall"]["paired_bootstrap_95_interval"]
    no_overlap = comparison["no_overlap"]["paired_bootstrap_95_interval"]
    if no_overlap[1] < -margin and five_loss < -margin:
        return "confirmed_no_overlap_loss"
    return "pass" if overall[0] > 0 and no_overlap[0] >= -margin else "inconclusive"


def selected_scores(cfg, retrieval, data, kind, half, selection, runs, *, required=True):
    scores = {"B0": baseline(data)}
    if not np.isfinite(data.baseline).all():
        scores.pop("B0")
    for arm, entry in selection["selected_fused"].items():
        if arm == "B0" or (not required and arm not in runs):
            continue
        if arm not in runs:
            raise ValueError(f"Missing {kind} {half} scores for {arm}")
        values, receipt, _ = read_scores(runs[arm], cfg, data, kind, half, retrieval)
        if (receipt["arm"] != arm or receipt["epoch"] != entry["epoch"]
                or receipt["checkpoint_sha256"] != entry["checkpoint_sha256"]):
            raise ValueError(f"{arm} scoring checkpoint differs from fit selection")
        scores[arm] = values
    return scores


def assess(cfg, retrieval, fit_data, data, selection, runs, five=None):
    fits = fitted_models(cfg, retrieval, fit_data, selection)
    evidence = dev_evidence(cfg, retrieval, data)
    gold, pos = retrieval.gold[data.indices], np.arange(len(data.indices))
    scores = selected_scores(cfg, retrieval, data, "probe", "assessment", selection, runs)
    if fits["B0"][2] != "ce_text_time":
        positions = np.arange(len(fit_data.rows))
        fit_view = scenario(retrieval, fit_data, dev_evidence(cfg, retrieval, fit_data),
                            positions, cfg["probe"]["fit_overlap"])
        inputs = model_inputs(cfg, fit_data, baseline(fit_data), positions, fit_view, "ce_text_time")
        fits["B0_same_features"] = fit_fusion(cfg, inputs, retrieval.gold[fit_data.indices]), 1., "ce_text_time"
        scores["B0_same_features"] = scores["B0"]
    report = {"rates": {}, "temperatures": {arm: values[1] for arm, values in fits.items()},
              "comparison_mode": selection.get("comparison_mode", "matched_control")}
    for rate in cfg["probe"]["overlap_rates"]:
        view = scenario(retrieval, data, evidence, pos, rate)
        present = data.present[str(rate)]
        ranks = {}
        for arm, (fit, t, method) in fits.items():
            rows, features, _ = model_inputs(cfg, data, scores[arm], pos, view, method, t)
            ranks[arm] = gold_ranks(predict(features, rows, fit), gold)
            ranks[f"{arm}_pure"] = gold_ranks(rows, gold)
        comparisons = [(a, b) for a, b in (("D_new", "C_new"), ("D_new", "B0"),
                                              ("D_new", "B0_same_features"), ("T_new", "C_new"),
                                              ("D_new", "T_new"), ("T_new_pure", "C_new_pure"),
                                              ("D_new_pure", "T_new_pure"), ("D_new_pure", "C_new_pure"),
                                              ("D_new_pure", "B0_pure"))
                       if a in ranks and b in ranks]
        comparisons.extend((arm, f"{arm}_pure") for arm in fits)
        measured = {name: metrics(r, present) for name, r in ranks.items()}
        candidate_hits = (data.rows == gold[:, None]).any(1)
        for result in measured.values():
            for name, mask in subgroup_masks(present).items():
                if name in result:
                    result[name]["recall@200"] = float(candidate_hits[mask].mean())
        report["rates"][str(rate)] = {"metrics": measured,
                                     "comparisons": {f"{a}_vs_{b}": paired(cfg, ranks[a], ranks[b], present)
                                                     for a, b in comparisons},
                                     "candidate_recall": float((data.rows == gold[:, None]).any(1).mean())}
    main = report["rates"][str(cfg["probe"]["fit_overlap"])]["comparisons"]
    if five is None or "D_new_vs_B0" not in five["comparisons"]:
        raise ValueError("Assessment requires the five-review diagnostic with aligned B0 and D_new scores")
    five_loss = five["comparisons"]["D_new_vs_B0"]["overall"]["delta_recall@10"]
    report["five_review"] = five
    report["status"] = ("fit_stop" if selection["stop_before_test"] else
                        verdict(main["D_new_vs_B0"], cfg["noninferiority_margin"], five_loss))
    return report


def submissions(cfg, retrieval, dev, dev_scores, test, test_scores, output, full_review=False, method=None):
    method = fusion_method(cfg, method)
    memory = dev_evidence(cfg, retrieval, dev)
    parts, temperatures = [], []
    for positions in (np.flatnonzero(dev.fit), np.flatnonzero(~dev.fit)):
        view = scenario(retrieval, dev, memory, positions, cfg["probe"]["fit_overlap"])
        inputs = model_inputs(cfg, dev, dev_scores, positions, view, method,
                              temperatures[0] if temperatures else None)
        parts.append(inputs)
        temperatures.append(inputs[2])
    temperature = temperatures[0]
    rows, features = (np.concatenate([p[i] for p in parts]) for i in (0, 1))
    fit = fit_fusion(cfg, (rows, features, temperature), retrieval.gold[dev.indices])
    sources = retrieval.data
    memory = Evidence(sources.train, [sources.queries[i] for i in test.indices], retrieval.gold,
                      np.arange(len(sources.train)), cfg["tfidf"])
    rows = test.rows
    evidence = memory.features(np.arange(len(rows)), rows, np.ones(len(sources.train), bool), len(sources.catalog))
    if full_review and not len(test_scores["full_query"]):
        raise ValueError("The requested full-review score variant is absent")
    raw = logits_for(test_scores, variant="full") if full_review else test_scores["scores"]
    scaled, penalty, _ = column_penalty(rows, raw, len(sources.catalog), temperature)
    hashes, quantiles = {}, {}
    for variant, logit, t in (("raw", raw, temperature), ("column_norm", scaled-cfg["column_strength"]*penalty, 1.)):
        items, inputs = fusion_inputs(rows, logit, evidence, t, method)
        quantiles[variant] = np.quantile(inputs[..., 1], [.1, .5, .9]).tolist()
        for suffix, ranked in (("", items[:, :10]), ("_fusion", predict(inputs, items, fit))):
            path = output / f"{variant}{suffix}.csv"
            write_submission(path, [sources.query_ids[i] for i in test.indices], sources.catalog_ids, ranked)
            hashes[path.name] = file_sha256(path)
    def tails(x):
        return np.quantile(x, [.1, .5, .9], axis=0).tolist() if len(x) else []
    return {"temperature": temperature, "fusion_method": method, "idf_source": "references",
            "vocab_size": memory.vocab_size,
            "full_review": full_review, "fit": [x.tolist() for x in fit], "gap_quantiles": quantiles,
            "text_time_tail_quantiles": {"dev": tails(features[..., 3:5][features[..., 2] > 0]),
                                         "test": tails(evidence[..., 1:][evidence[..., 0] > 0])},
            "artifact_sha256": hashes}


def transition(cfg, retrieval, dev, dev_scores, test, test_scores):
    def summarize(values):
        return {"pairs": len(values), "q10_q50_q90": np.quantile(values, [.1, .5, .9]).tolist() if len(values) else []}

    def top_margin(data):
        order = np.argsort(-data.baseline, axis=1, kind="stable")[:, :2]
        top = order[:, 0]
        pair = np.take_along_axis(data.baseline, order, axis=1)
        return top, pair[:, 0]-pair[:, 1] >= cfg["transition_margin"]

    pos = np.arange(len(dev.rows))
    gold = retrieval.gold[dev.indices]
    present = dev.present[str(cfg["probe"]["fit_overlap"])]
    appearing = np.isin(dev.rows, retrieval.gold[dev.indices[present]])
    references = np.zeros(len(retrieval.data.catalog), dtype=bool)
    references[retrieval.gold[retrieval.train]] = True
    train_candidate = references[dev.rows]
    references[gold[present]] = True
    attached = logits_for(dev_scores, references)
    detached = logits_for(dev_scores, variant="bare")
    top, high = top_margin(dev)
    matching = high & (train_candidate | appearing)[pos, top]
    dev_matched = attached[pos[matching], top[matching]] - detached[pos[matching], top[matching]]
    hits = present[:, None] & (dev.rows == gold[:, None])
    dev_gold = (attached - dev_scores["scores"])[hits]

    test_top, test_high = top_margin(test)
    test_pos = np.arange(len(test.rows))
    known = np.zeros(len(retrieval.data.catalog), dtype=bool)
    known[retrieval.gold] = True
    choose = test_high & known[test.rows[test_pos, test_top]]
    bare_q, bare_col = test_scores["bare_query"], test_scores["bare_column"]
    if not np.array_equal(bare_q, test_pos[choose]) or not np.array_equal(bare_col, test_top[choose]):
        raise ValueError("Missing attachment-off scores for test transition diagnostic")
    return {"dev_matched": {**summarize(dev_matched),
                            "known_correct": int((dev.rows[pos[matching], top[matching]] == gold[matching]).sum())},
            "dev_gold_in_pool": summarize(dev_gold),
            "test_pseudo_pairs": summarize(test_scores["scores"][bare_q, bare_col] - test_scores["bare_scores"])}
