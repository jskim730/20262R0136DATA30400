"""Prepare a fixed development pool, fit on fit only, and compare on assessment."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from ..common.io import atomic_npz, check_hashes, file_sha256, fingerprint, read_json, resolve, save_json, verify_originals
from ..common.runs import lock_run, log
from ..reranker.candidates import Retrieval
from ..reranker.expansion import config_at
from ..reranker.expansion_evaluation import dev_evidence, fusion_inputs
from ..reranker.overlap_split import review_orders
from ..reranker.query_eval_plan import read_plan
from ..retrieval.stage2_rrf import load_policy
from .calibration import METHOD, fit_states, fused, probe_view
from .column_norm import column_penalty, top_ten
from .meta_evidence import bootstrap, load_dev
from .overlap_evidence import fit_logistic


def tag(half, rate):
    return f"{half}_{round(rate*100)}"


def top_lexical(similarities, depth):
    cutoff = np.partition(similarities, -depth)[-depth]
    high = np.flatnonzero(similarities > cutoff)
    return np.r_[high, np.flatnonzero(similarities == cutoff)[:depth-len(high)]]


def shortlist(memory, positions, bank, row_products, owners, depth):
    vectors = memory.bank[bank].T.tocsc()
    in_bank = np.zeros(memory.bank.shape[0], dtype=bool)
    in_bank[bank] = True
    product_owners = owners[row_products]
    refs, values = [], []
    for start in range(0, len(positions), 128):
        end = min(start+128, len(positions))
        scores = (memory.queries[positions[start:end]] @ vectors).toarray()
        for i, sims in enumerate(scores, start):
            own = product_owners[i]
            owned = own[(own >= 0) & in_bank[np.maximum(own, 0)]]
            rows = np.union1d(owned, bank[top_lexical(sims, depth)]).astype(np.int32)
            refs.append(rows)
            values.append(sims[np.searchsorted(bank, rows)])
    return refs, values


def prepare(args):
    options = read_json(resolve(args.config))
    cfg = config_at(options["document_expansion_config"])
    cfg.update(stage2_rrf=load_policy(options["stage2_rrf_config"]),
               stage2_probe_run=options["stage2_probe_run"], stage2_five_run=options["stage2_five_run"])
    verify_originals()
    retrieval = Retrieval(cfg["base"])
    dev, cached = load_dev(cfg, retrieval, options)
    r2_hashes = {}
    for half, path in options["proxy_runs"].items():
        path = resolve(path)
        if read_json(path / "execution.json")["checkpoint_sha256"] != options["r2_dev_checkpoint_sha256"]:
            raise ValueError("The R2 development checkpoint differs from the fixed control")
        r2_hashes[half] = read_json(path / "summary.json")["artifact_sha256"]["scores.npz"]

    halves = {"fit": np.flatnonzero(dev.fit), "assessment": np.flatnonzero(~dev.fit)}
    positions = {half: p[:options["smoke_queries_per_half"]] if args.smoke else p for half, p in halves.items()}
    used = np.concatenate(list(positions.values()))
    rates = {"fit": [options["fit_overlap"]], "assessment": options["assessment_overlaps"]}
    ref_gold = retrieval.gold
    owners = np.full(len(retrieval.data.catalog), -1, dtype=np.int32)
    owners[ref_gold] = np.arange(len(ref_gold))
    memory = dev_evidence(cfg, retrieval, dev)
    cases, local = {}, {}
    unions = [[] for _ in used]
    base = 0
    for half in halves:
        p, whole = positions[half], halves[half]
        for rate in rates[half]:
            name = tag(half, rate)
            attached = dev.present[str(rate)]
            bank = np.union1d(retrieval.train, dev.indices[whole[attached[whole]]])
            refs, tfidf = shortlist(memory, p, bank, dev.rows[p], owners, options["tfidf_depth"])
            values, visible = probe_view(cfg, retrieval, dev, cached, memory, whole, rate)
            for key, value in zip(("rows", "raw", "evidence", "b0", "gold", "visible"), (*values, visible), strict=True):
                local[f"{name}_{key}"] = value[:len(p)]
            local[f"{name}_attached"] = attached[p]
            cases[name] = (base, refs, tfidf)
            for i, rows in enumerate(refs, base):
                unions[i].append(rows)
            log("qq_plan_scenario", half=half, overlap=rate, queries=len(p), pairs=sum(map(len, refs)))
        base += len(p)
    unique = [np.unique(np.concatenate(rows)) for rows in unions]
    offsets = np.r_[0, np.cumsum([len(row) for row in unique])]
    similarities = np.zeros(int(offsets[-1]), dtype=np.float32)
    for name, (base, refs, scores) in cases.items():
        selected = np.concatenate([offsets[i] + np.searchsorted(unique[i], r)
                                   for i, r in enumerate(refs, base)])
        local[f"{name}_indices"] = selected
        similarities[selected] = np.concatenate(scores)
    local.update(ref_gold=ref_gold, similarities=similarities)
    split_config = read_json(resolve(options["training_config"]))["split_config"]
    plan_root = resolve(args.output)
    with lock_run(plan_root):
        plan_root.mkdir(parents=True, exist_ok=False)
        gpu = plan_root / "gpu_plan"
        gpu.mkdir()
        atomic_npz(gpu / "pairs.npz", query_rows=dev.indices[used], references=np.concatenate(unique),
                   offsets=offsets, review_order=review_orders(len(ref_gold), cfg["probe"]["seed"]))
        plan = {"schema": 1, "split_config": split_config, "source_rows": len(ref_gold),
                "source_sha256": retrieval.data.hashes["train_gold_sha256"],
                "training_rows": len(retrieval.train), "training_rows_sha256": fingerprint(retrieval.train.tolist()),
                "queries": len(used), "fit_queries": len(positions["fit"]), "pairs": int(offsets[-1]),
                "smoke": args.smoke, "pairs_sha256": file_sha256(gpu / "pairs.npz")}
        save_json(gpu / "plan.json", plan)
        atomic_npz(plan_root / "local_eval.npz", **local)
        save_json(plan_root / "local_eval.json", {"schema": 1, "plan_identity": fingerprint(plan),
                  "input_sha256": file_sha256(plan_root / "local_eval.npz"), "r2_score_sha256": r2_hashes,
                  "catalog_size": len(owners), "logistic_l2": cfg["probe"]["logistic_l2"], "options": options})
        log("qq_plan_complete", output=str(plan_root), queries=len(used), pairs=int(offsets[-1]))


def evaluate_inputs(plan_root, scores_root):
    plan, _, refs, offsets, _ = read_plan(plan_root / "gpu_plan")
    local = read_json(plan_root / "local_eval.json")
    if local["schema"] != 1 or local["plan_identity"] != fingerprint(plan):
        raise ValueError("Local evaluation inputs do not match the GPU plan")
    check_hashes(plan_root, {"local_eval.npz": local["input_sha256"]})
    scores = read_json(scores_root / "score_summary.json")
    scoring = scores["scoring"]
    if (scoring["schema"] != 1 or scoring["plan_identity"] != fingerprint(plan)
            or scoring["pairs_sha256"] != plan["pairs_sha256"] or scores["pairs"] != len(refs)):
        raise ValueError("Returned scores do not match the prepared pairs")
    check_hashes(scores_root, {"qq_scores.npz": scores["score_sha256"]})
    with np.load(scores_root / "qq_scores.npz", allow_pickle=False) as saved:
        logits = saved["logits"]
        if (saved["identity"].item() != fingerprint(scoring) or logits.shape != refs.shape
                or logits.dtype != np.float32 or not np.isfinite(logits).all()):
            raise ValueError("Incomplete or misaligned QQ scores")
    return plan, local, scores, refs, offsets, logits


def variant(data, name, offsets, refs, logits):
    keys = ("rows", "raw", "evidence", "b0", "gold", "visible", "attached", "indices")
    rows, raw, evidence, b0, gold, visible, attached, selected = (data[f"{name}_{k}"] for k in keys)
    width = int(np.diff(offsets).max())
    indices = offsets[:-1, None] + np.arange(width)
    valid = indices < offsets[1:, None]
    safe = np.minimum(indices, len(refs)-1)
    active = np.zeros(len(refs), dtype=bool)
    if (selected < offsets[0]).any() or (selected >= offsets[-1]).any():
        raise ValueError("Scenario references cross fit/assessment boundaries")
    active[selected] = True
    mask = valid & active[safe]
    items = np.where(mask, data["ref_gold"][refs[safe]], -1)
    return ((rows, raw, evidence, b0, gold), visible, attached, items, mask,
            logits[safe].astype(np.float64), data["similarities"][safe].astype(np.float64))


def probabilities(z, active, a, b, *, include_null=True):
    values = np.where(active, a*z+b if include_null else a*z, -np.inf)
    normalizer = logsumexp(values, axis=1)
    if include_null:
        normalizer = np.logaddexp(normalizer, 0)
    safe = np.where(np.isfinite(normalizer), normalizer, 0)
    return np.exp(values - safe[:, None]), np.exp(-normalizer) if include_null else None


def fit_match(z, active, correct):
    if (correct & ~active).any() or (correct.sum(1) > 1).any() or not 0 < correct.any(1).sum() < len(z):
        raise ValueError("No-match calibration needs both outcomes and unique matching references")
    targets = correct.any(1)
    hit_z = np.where(correct, z, 0.0).sum(1)

    def loss(theta):
        a, b = theta
        values = np.where(active, a*z+b, -np.inf)
        norm = np.logaddexp(logsumexp(values, axis=1), 0)
        probs = np.exp(values - norm[:, None])
        dx = ((probs*z).sum(1)-hit_z).mean()
        db = (probs.sum(1)-targets).mean()
        return float((norm - a*hit_z - b*targets).mean()), np.array([dx, db])

    fitted = minimize(loss, [1., -np.log(max(active.sum(1).mean(), 1))], jac=True, method="L-BFGS-B",
                      bounds=[(0., None), (None, None)], options={"ftol": 1e-12})
    if not fitted.success or not np.isfinite(fitted.x).all():
        raise ValueError(f"Could not calibrate the match model: {fitted.message}")
    return fitted.x.tolist()


def transfer(candidates, references, probabilities_by_reference):
    scores = np.zeros(candidates.shape, dtype=np.float64)
    for i, (items, weights) in enumerate(zip(references, probabilities_by_reference, strict=True)):
        lookup = {int(item): weight for item, weight in zip(items, weights, strict=True) if item >= 0}
        scores[i] = [lookup.get(int(item), 0.) for item in candidates[i]]
    return scores


def baseline(view, state):
    rows, logits, evidence, _, _ = view
    items, features = fusion_inputs(rows, logits, evidence, state[1], METHOD)
    return items, fused(features, state[0]) / state[2]


def hit(items, scores, gold, size, strength):
    logits, penalty, _ = column_penalty(items, scores, size, 1.)
    final = top_ten(items, logits-strength*penalty)
    return (final == gold[:, None]).any(1)


def signals(candidates, refs, mask, qq, lexical, settings):
    p1, _ = probabilities(lexical, mask, *settings["lexical"])
    p2, _ = probabilities(qq, mask, *settings["qq"], include_null=False)
    p3, null = probabilities(qq, mask, *settings["qq"])
    return {name: transfer(candidates, refs, p) for name, p in (("P1", p1), ("P2", p2), ("P3", p3))}, p3, null


def calibrate(args):
    plan_root, scores_root, output = (resolve(getattr(args, name)) for name in ("plan", "scores", "output"))
    plan, local, scores, refs, offsets, logits = evaluate_inputs(plan_root, scores_root)
    options = local["options"]
    split = plan["fit_queries"]
    with np.load(plan_root / "local_eval.npz", allow_pickle=False) as data:
        view, visible, _, items, mask, qq, lex = variant(data, tag("fit", options["fit_overlap"]),
                                                       offsets[:split+1], refs, logits)
    state = fit_states(view, np.arange(split), visible, fit_logistic, local["logistic_l2"])
    gold = view[-1]
    correct = items == gold[:, None]
    fitted = {"qq": fit_match(qq, mask, correct), "lexical": fit_match(lex, mask, correct)}
    candidates, base = baseline(view, state)
    additions, _, _ = signals(candidates, items, mask, qq, lex, fitted)
    size, column = local["catalog_size"], options["column_strength"]
    chosen, sweep = {}, {}
    for arm, update in additions.items():
        counts = [(float(s), int(hit(candidates, base+s*update, gold, size, column).sum()))
                  for s in sorted(options["strengths"])]
        chosen[arm] = max(counts, key=lambda row: row[1])[0]
        sweep[arm] = {str(s): hits for s, hits in counts}
    result = {"schema": 1, "plan_identity": fingerprint(plan), "local_identity": fingerprint(local),
              "score_identity": fingerprint(scores), "fit_queries": split, "fit_match_count": int(correct.sum()),
              "fitted": fitted, "strengths": chosen, "fit_hits_grid": sweep,
              "r2_fusion": [v.tolist() for v in state[0]], "r2_temperature": state[1], "fusion_temperature": state[2]}
    with lock_run(output):
        output.mkdir(parents=True, exist_ok=True)
        path = output / "calibration.json"
        if path.exists():
            if read_json(path) != result:
                raise ValueError("A different calibration already exists in this run directory")
        else:
            save_json(path, result)
    log("qq_fit_complete", output=str(output), queries=split, strengths=chosen)


def metrics(baseline_hits, hits, attached, samples, seed):
    delta = hits.astype(float) - baseline_hits
    return {"r10": float(hits.mean()), "delta_pp": float(delta.mean()*100),
            "ci95_pp": bootstrap(delta*100, samples, seed),
            "overlap_r10": float(hits[attached].mean()) if attached.any() else None,
            "overlap_delta_pp": float(delta[attached].mean()*100) if attached.any() else None,
            "nonoverlap_r10": float(hits[~attached].mean()) if (~attached).any() else None,
            "nonoverlap_delta_pp": float(delta[~attached].mean()*100) if (~attached).any() else None,
            "wins": int((delta > 0).sum()), "losses": int((delta < 0).sum())}


def assess(args):
    plan_root, scores_root, output = (resolve(getattr(args, name)) for name in ("plan", "scores", "output"))
    plan, local, scores, refs, offsets, logits = evaluate_inputs(plan_root, scores_root)
    path = output / "calibration.json"
    calibration = read_json(path)
    if (calibration["schema"] != 1 or calibration["fit_queries"] != plan["fit_queries"]
            or calibration["plan_identity"] != fingerprint(plan) or calibration["local_identity"] != fingerprint(local)
            or calibration["score_identity"] != fingerprint(scores)):
        raise ValueError("Calibration must come from fit on this exact scoring run")
    state = (tuple(map(np.asarray, calibration["r2_fusion"])),
             calibration["r2_temperature"], calibration["fusion_temperature"])
    options, size = local["options"], local["catalog_size"]
    cases = {}
    with np.load(plan_root / "local_eval.npz", allow_pickle=False) as data:
        for rate in options["assessment_overlaps"]:
            view, _, attached, items, mask, qq, lex = variant(
                data, tag("assessment", rate), offsets[plan["fit_queries"]:], refs, logits)
            gold = view[-1]
            candidates, base = baseline(view, state)
            additions, probabilities_by_ref, null = signals(candidates, items, mask, qq, lex, calibration["fitted"])
            values = {"P0": base, **{k: base + calibration["strengths"][k]*v for k, v in additions.items()}}
            values["P2_same_strength_as_P3"] = base + calibration["strengths"]["P3"]*additions["P2"]
            entry = {}
            for label, strength in (("before_column", 0.), ("after_column", options["column_strength"])):
                control = hit(candidates, base, gold, size, strength)
                entry[label] = {arm: metrics(control, hit(candidates, vec, gold, size, strength), attached,
                                           options["bootstrap_samples"], options["seed"]) for arm, vec in values.items()}
            in_search = (items == gold[:, None]).any(1)
            matches = np.concatenate((probabilities_by_ref, null[:, None]), axis=1).argmax(1)
            is_reference = matches < items.shape[1]
            guessed = np.where(is_reference, items[np.arange(len(items)), np.minimum(matches, items.shape[1]-1)], -1)
            entry.update(overlap_queries=int(attached.sum()), no_overlap_queries=int((~attached).sum()),
                         true_reference_in_search=int(in_search.sum()), predicted_reference=int(is_reference.sum()),
                         true_reference_top1=int((guessed == gold).sum()),
                         no_overlap_false_matches=int((is_reference & ~attached).sum()),
                         match_brier=float(np.mean(((1-null) - in_search)**2)))
            cases[str(rate)] = entry
            main = entry["after_column"]["P3"]
            log("qq_assessment", overlap=rate, r2_r10=entry["after_column"]["P0"]["r10"], qq_r10=main["r10"],
                delta_pp=main["delta_pp"], wins=main["wins"], losses=main["losses"])
    with lock_run(output):
        save_json(output / "assessment.json", {"schema": 1, "smoke": plan["smoke"],
                  "calibration_sha256": file_sha256(path), "score_sha256": scores["score_sha256"],
                  "r2_score_sha256": local["r2_score_sha256"], "checkpoint_sha256": scores["scoring"]["checkpoint_sha256"],
                  "assessment_queries": plan["queries"] - plan["fit_queries"], "rates": cases})
