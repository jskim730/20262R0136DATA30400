"""Audit whether same-leaf score changes identify correct bare challengers."""

import argparse

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from .qq_category_probe import adjustments
from .qq_postprocess import protect_bare
from .qq_transfer import column, support
from .r2_qq_errors import load_dev
from ..common.io import check_hashes, file_sha256, read_json, resolve, save_json
from ..data.loading import load_raw_source
from ..postprocess.column_norm import top_ten
from ..postprocess.meta_evidence import bootstrap


DEPTHS = (20, 30, 50)
SCALES = (.25, .5, 1., 2., 3., 4.)
LOG_ODDS = (0., .5, 1., 1.5, 2.)


def paired_ranks(items, scores, submitted):
    order = np.argsort(-scores, axis=1, kind="stable")
    if not np.array_equal(np.take_along_axis(items, order[:, :10], axis=1), submitted):
        # The protected QQ variant fixes membership before ordering the remaining candidates.
        ordered_items = np.take_along_axis(items, order, axis=1)
        q, c, top = np.where(items[:, :, None] == submitted[:, None, :])
        positions = np.empty_like(submitted)
        positions[q, top] = c
        present = (ordered_items[:, :, None] == submitted[:, None, :]).any(axis=2)
        order = np.column_stack((positions, order[~present].reshape(len(items), -1)))
    if not np.array_equal(np.take_along_axis(items, order[:, :10], axis=1), submitted):
        raise ValueError("Failed to replay the submitted member order")
    rank = np.empty_like(order)
    np.put_along_axis(rank, order, np.arange(1, items.shape[1]+1)[None, :], axis=1)
    return rank


def replays(data, plan, labels, items, ref, stages, *, include_column_input=False):
    base = top_ten(items, stages["qq"])
    if not np.array_equal(base, data["top10"]):
        raise ValueError("Archived QQ and pilot packet Top-10 differ")
    cfg = read_json(resolve("configs/qq_postprocess_086514.json"))
    archive = read_json(resolve("runs/qq_postprocess_final_20261218/summary.json"))
    catalog, _ = load_raw_source("catalog")
    train, _ = load_raw_source("train_gold")
    ids = {row["item_id"]: i for i, row in enumerate(catalog)}
    labeled = np.array([ids[row["item_id"]] for row in train])
    if not np.array_equal(labeled[labels["queries"]], labels["gold"]):
        raise ValueError("Development labels differ from the current catalog")
    leaf = [row["category_path"] for row in train]
    groups = support(len(catalog), labeled, leaf)
    offsets = adjustments(groups, cfg["category"])["incumbent"][items] * ref
    pre, zero = stages["qq_precolumn"], stages["qq_zero_precolumn"]
    strength = plan["column_strength"]
    column_input = (items, pre+offsets, len(catalog), strength)
    control = column(*column_input)
    corrected = pre+offsets+(cfg["qq_signed_weight"]-1.)*np.maximum(pre-zero, 0.)
    final = column(items, corrected, len(catalog), strength)
    protected = protect_bare(items, control, final, ref)
    hit = (protected == labels["gold"][:, None]).any(1)
    published = archive["development"]["qq_positive_keep_bare"]
    fit = data["fit"]
    if (int(hit[fit].sum()) != published["fit_hits"]
            or int(hit[~fit].sum()) != published["assessment"]["hits"]):
        raise ValueError("Development analogue of 0.86524 failed to replay")
    result = {
        "qq_086010": (base, stages["qq"], stages["qq"]),
        # Protected bare membership originally comes from the parent control scores.
        "qq_086524": (protected, final, control),
    }
    return (result, column_input) if include_column_input else result


def load_scores(folder, data, prior):
    q, c = np.where(data["eligible"])
    score = []
    hashes = {}
    for name in ("old", "new"):
        path = folder / f"dev_{name}_0.npz"
        hashes[name] = file_sha256(path)
        if hashes[name] != prior["checks"]["input_hashes"][name]:
            raise ValueError("Input logits differ from the verified pilot scores")
        with np.load(path, allow_pickle=False) as archive:
            values = archive["scores"]
            if values.shape != q.shape or values.dtype != np.float32 or not np.isfinite(values).all():
                raise ValueError("Incomplete or invalid archived logits")
        matrix = np.zeros_like(data["precolumn"])
        matrix[q, c] = values
        score.append(matrix)
    return score[0], score[1] - score[0], hashes


def center(values, mask):
    result = np.zeros_like(values)
    for i in np.flatnonzero(mask.any(1)):
        where = mask[i]
        result[i, where] = values[i, where] - np.median(values[i, where])
    return result


def distribution(values):
    if not len(values):
        return {"n": 0}
    return {"n": len(values), "median": float(np.median(values)), "mean": float(np.mean(values)),
            "p10_p90": np.quantile(values, [.1, .9]).tolist(), "positive": int((values > 0).sum())}


def gold_positions(rank, match, scored, correction, residual, score, old, fit, attached, depth):
    rows = np.arange(len(rank))
    gc = match.argmax(1)
    rg = np.where(match.any(1), rank[rows, gc], rank.shape[1]+1)
    correct = correction[rows, gc]
    target = ~fit & ~attached & (rg >= 11) & (rg <= depth)
    measurable = target & scored[rows, gc]
    earlier = scored & (rank <= 10)
    result = {"bare_gold_inside_band": int(target.sum()), "with_cached_gold_logit": int(measurable.sum()),
              "gold_centered_correction": distribution(correct[measurable])}
    for name, contenders in (("all_scored_bare", scored), ("outside_top10_bare", scored & (rank > 10))):
        ranks = 1+((correction > correct[:, None]) & contenders).sum(1)
        ties = ((correction == correct[:, None]) & contenders).sum(1)
        result[name] = {"tied_or_unique_highest": int((measurable & (ranks == 1)).sum()),
                        "unique_highest": int((measurable & (ranks == 1) & (ties == 1)).sum()),
                        "top3": int((measurable & (ranks <= 3)).sum()),
                        "median_position": float(np.median(ranks[measurable])) if measurable.any() else None,
                        "expected_first_by_uniform_choice": float(np.sum(1./contenders.sum(1)[measurable]))}
    # Compare the gold with challengers from the same query, weighting each query equally.
    pairwise_win = {}
    outsiders = scored & (rank > 10) & ~match
    for name, signal in (("baseline_bare_score",score),("old_R2_logit",old),
                         ("new_correction",correction),("old_score_residualized_correction",residual)):
        values = []
        for q in np.flatnonzero(measurable & outsiders.any(1)):
            gold_value = signal[q,gc[q]]
            other = signal[q,outsiders[q]]
            values.append(float(((gold_value>other)+.5*(gold_value==other)).mean()))
        pairwise_win[name] = distribution(np.asarray(values))
    result["per_query_gold_pairwise_win_fraction_among_outsiders"] = pairwise_win
    relative, needed, gaps = [], [], []
    for q in np.flatnonzero(measurable & earlier.any(1)):
        relative.append(correct[q]-np.median(correction[q, earlier[q]]))
        gap = np.min(score[q, earlier[q]])-score[q, gc[q]]
        gaps.append(gap)
        if correct[q] > 0:
            needed.append(max(0., gap)/correct[q])
    result["relative_to_bare_top10_median"] = distribution(np.asarray(relative))
    result["baseline_gap_to_last_scored_bare_top10_member"] = distribution(np.asarray(gaps))
    result["oracle_crossing_strength_for_positive_gold_only"] = distribution(np.asarray(needed))
    result["oracle_positive_gold_crossings"] = {str(w): int((np.asarray(needed) < w).sum()) for w in SCALES}
    return result


def fit_pair_score(features, candidate, anchors, fit, items, gold, prior_strength=.2):
    challenger_gold = items == gold[:, None]
    anchor_gold = items[np.arange(len(items)), anchors] == gold
    used = fit[:, None] & candidate & (challenger_gold | anchor_gold[:, None])
    q, c = np.where(used)
    if len(q) == 0 or len(np.unique(challenger_gold[q,c])) != 2:
        raise ValueError("Both classes are needed to fit the pairwise comparator")
    weight = 1 / used.sum(1)[q]
    weight /= weight.sum()
    matrix = features[q,c]
    mean, scale = matrix.mean(0), matrix.std(0)
    scale[scale == 0.] = 1.
    x = (matrix-mean)/scale
    target = challenger_gold[q,c]

    def objective(w):
        logits = x @ w[:-1] + w[-1]
        reg = prior_strength/len(np.unique(q))
        loss = weight @ (np.logaddexp(0., logits)-target*logits) + reg*(w[:-1] @ w[:-1])/2
        residual = weight*(expit(logits)-target)
        grad = np.r_[x.T @ residual + reg*w[:-1], residual.sum()]
        return loss, grad

    fit_out = minimize(objective, np.zeros(x.shape[1]+1), method="L-BFGS-B", jac=True)
    if not fit_out.success:
        raise RuntimeError(f"Pairwise fit failed: {fit_out.message}")
    pred = ((features-mean)/scale) @ fit_out.x[:-1] + fit_out.x[-1]
    return pred, {"labeled_fit_queries": len(np.unique(q)), "labeled_fit_pairs": len(q),
                  "gold_challenger_pairs": int(target.sum()), "coefficient": (fit_out.x[:-1]/scale).tolist()}


def swap_trials(rank, items, reference, scored, score, old, new, correction, residual, rrf, base, gold, fit, attached):
    q = np.arange(len(items))
    allowed = (rank >= 8) & (rank <= 10) & scored
    anchor = np.where(allowed, rank, 0).argmax(1)
    anchor_rank = rank[q, anchor]
    has_anchor = allowed.any(1)
    candidate = scored & (rank > 10) & has_anchor[:, None]
    gap = score-score[q,anchor,None]
    if (gap[candidate] > 1e-10).any() or reference[candidate].any() or reference[q[has_anchor],anchor[has_anchor]].any():
        raise ValueError("Protected bare swap has invalid original membership or score order")
    old_relative = old-old[q,anchor,None]
    relative = correction-correction[q,anchor,None]
    residue_relative = residual-residual[q,anchor,None]
    retrieval_relative = np.log1p(rrf[q,anchor,None])-np.log1p(rrf)
    features = np.stack((gap, old_relative, retrieval_relative, relative, residue_relative), axis=-1)
    raw_score, raw_fit = fit_pair_score(features[..., :3], candidate, anchor, fit, items, gold)
    changed_score, changed_fit = fit_pair_score(features, candidate, anchor, fit, items, gold)
    base_hit = (base == gold[:, None]).any(1)
    trace, choices = [], {}

    def evaluate(name, scale, values, threshold, available=None):
        use = candidate if available is None else candidate & available
        proposals = np.where(use, values, -np.inf)
        best = proposals.argmax(1)
        change = proposals[q, best] > threshold
        predicted = base.copy()
        predicted[q[change],anchor_rank[change]-1] = items[q[change],best[change]]
        assert np.array_equal(base[:, :7], predicted[:, :7])
        hit = (predicted == gold[:, None]).any(1)
        trace.append({"family":name,"parameter":scale,"fit_hits":int(hit[fit].sum()),"fit_swaps":int(change[fit].sum())})
        choices[name,scale] = change,hit

    evaluate("unchanged", 0., np.zeros_like(gap), 0.)
    # Keep slots 1-9 and only challenge slot 10 when the adapted bare logits agree.
    rank10 = (anchor_rank[:,None] == 10) & (correction > 0)
    old_confirmation = rank10 & (old > old[q,anchor,None])
    new_confirmation = rank10 & (new > new[q,anchor,None])
    for scale in SCALES:
        evaluate("positive_outsider_only", scale, gap + scale*np.maximum(correction,0.), 0.)
        evaluate("positive_outsider_and_protected_anchor", scale,
                 gap + scale*(np.maximum(correction,0.)-np.maximum(correction[q,anchor,None],0.)), 0.)
        evaluate("residual_outsider_and_protected_anchor", scale,
                 gap + scale*(np.maximum(residual,0.)-np.maximum(residual[q,anchor,None],0.)), 0.)
        slot_score = gap + scale*np.maximum(correction,0.)
        evaluate("rank10_positive_only", scale, slot_score, 0., rank10)
        evaluate("rank10_and_old_R2_confirmation", scale, slot_score, 0., old_confirmation)
        evaluate("rank10_and_new_R2_confirmation", scale, slot_score, 0., new_confirmation)
    for threshold in LOG_ODDS:
        evaluate("fit_pair_without_new_logits", threshold, raw_score, threshold)
        evaluate("fit_pair_with_new_logits", threshold, changed_score, threshold)

    def record(row):
        change, hit = choices[row["family"],row["parameter"]]
        result = {**row}
        for label, mask in (("all",~fit),("bare",~fit & ~attached),("attached",~fit & attached)):
            delta = hit[mask].astype(int)-base_hit[mask]
            result[label] = {"queries":int(mask.sum()),"baseline_hits":int(base_hit[mask].sum()),
                             "hits":int(hit[mask].sum()),"wins":int((delta>0).sum()),"losses":int((delta<0).sum()),
                             "swaps":int(change[mask].sum()),"delta_pp":float(delta.mean()*100),
                             "paired_ci95_pp":bootstrap(delta*100,10_000,42)}
        return result

    choose = lambda row: (row["fit_hits"],-row["fit_swaps"])
    families = {name:record(max((t for t in trace if t["family"]==name),key=choose))
                for name in sorted({t["family"] for t in trace})}
    nonzero = [t for t in trace if t["fit_swaps"] > 0]
    fixed_rank10 = [record(t) for t in trace if t["family"].startswith("rank10_") and t["parameter"] in (1., 3.)]
    return {"control_fit_hits":int(base_hit[fit].sum()),"fit_selected":record(max(trace,key=choose)),
            "best_active_on_fit":record(max(nonzero,key=choose)) if nonzero else None,
            "family_fit_selected":families,"fit_grid":trace,"rank10_matched_strengths":fixed_rank10,
            "paired_model_inputs": {"features":["baseline_bare_score_gap","old_R2_logit_gap","RRF_rank_gap",
                                               "centered_R2_change_gap","residual_R2_change_gap"],
                                    "without_new_logits":raw_fit,"with_new_logits":changed_fit}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    run = resolve("runs/r2_same_leaf_colab_20261217")
    packet = run / "packet"
    packet_plan = read_json(packet / "plan.json")
    check_hashes(packet, {"evaluate.npz":packet_plan["hashes"]["evaluate.npz"]})
    with np.load(packet / "evaluate.npz",allow_pickle=False) as source:
        data = dict(source.items())
    prior = read_json(run / "dev_delta_diagnostic.json")
    old, delta, hashes = load_scores(resolve(args.scores), data, prior)
    plan, receipt, labels, _, items, ref, stages = load_dev(read_json(resolve("configs/r2_qq_errors.json")))
    if not np.array_equal(items,data["items"]) or not np.array_equal(labels["queries"],data["queries"]):
        raise ValueError("Candidate coordinates differ from the archived base")
    fit, attached, gold = (data[k] for k in ("fit","attached","gold"))
    match = items == gold[:,None]
    experiments = {}
    for name,(base, rank_score, bare_score) in replays(data, plan, labels, items, ref, stages).items():
        rank = paired_ranks(items,rank_score,base)
        depth_results = {}
        for depth in DEPTHS:
            scored = data["eligible"] & (rank <= depth)
            centered = center(delta,scored)
            correction = centered * data["slope"]
            old_centered = center(old,scored)
            fit_pairs = scored & fit[:,None]
            x,y = old_centered[fit_pairs], centered[fit_pairs]
            slope = float(x @ y / (x @ x))
            residual = (centered - slope*old_centered) * data["slope"]
            stats = gold_positions(rank,match,scored,correction,residual,bare_score,old,fit,attached,depth)
            bins = {}
            for lo,hi in ((1,5),(6,10),(11,15),(16,20),(21,30),(31,50)):
                mask = scored & ~fit[:,None] & (rank >= lo) & (rank <= hi)
                bins[f"{lo}-{hi}"] = {"gold":distribution(correction[mask & match]),
                                     "other":distribution(correction[mask & ~match])}
            depth_results[str(depth)] = {"scored_pairs":int(scored.sum()),"prediction_scope_bare_pairs":int(((rank<=depth)&~ref).sum()),
                                         "fit_old_logit_to_delta_slope":slope,"correction_by_baseline_rank":bins,
                                         "gold_correction_order":stats,
                                         "rank10_swap":swap_trials(rank,items,ref,scored,bare_score,old,old+delta,correction,
                                                                  residual,-stages["rrf"],base,gold,fit,attached)}
        experiments[name] = {"fit_baseline_hits":int((base[fit] == gold[fit,None]).any(1).sum()),
                             "assessment_baseline_hits":int((base[~fit] == gold[~fit,None]).any(1).sum()),
                             "depths":depth_results}
        print(f"Audited {name} at {DEPTHS}.",flush=True)
    output = resolve(args.output)
    if output.exists():
        raise FileExistsError(output)
    save_json(output,{"score_sha256":hashes,"development_replay":receipt,"experiments":experiments})


if __name__ == "__main__":
    main()
