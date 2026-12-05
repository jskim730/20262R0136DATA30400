"""CPU post-processing for the recorded ModernBERT submission."""

import argparse
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np

from .encoder_data import file_sha256, load_source
from .dense import paired_comparison
from .paths import project_path
from .review_memory import (
    fit_tfidf, insert_memory, load_memory_config, nearest_rows, project_relative,
    read_json, read_ranking_csv, resolve, review_bags, verify_originals, write_json, write_submission,
)


def checked_file(folder, summary, name):
    path = folder / name
    if file_sha256(path) != summary["artifact_sha256"][name]:
        raise ValueError(f"Artifact hash mismatch: {path}")
    return path


def margin(scores):
    return scores[:, 0] - scores[:, 1]


def review_matrix(rows, cfg):
    bags = review_bags(rows, cfg["token_pattern"])
    return fit_tfidf(bags, cfg["min_df"], cfg["max_df_fraction"])[0]


def distinct_review_votes(bank, probes, neighbor, active, exclude, cfg, depth):
    """Count distinct probe reviews independently retrieving the proposed labeled query."""
    singles, owners = [], []
    for i in np.flatnonzero(active):
        seen = set()
        for review in probes[i]["reviews"]:
            text = " ".join(review["text"].casefold().split())
            if text and text not in seen:
                singles.append({"reviews": [review]})
                owners.append(i)
                seen.add(text)
    votes = np.zeros(len(probes), dtype=np.int32)
    if singles:
        owners = np.asarray(owners)
        matrix = review_matrix(bank + singles, cfg)
        score, pos = nearest_rows(matrix[len(bank):], matrix[:len(bank)], depth, cfg["chunk"], exclude[owners])
        agree = ((pos == neighbor[owners, None]) & (score > 0)).any(axis=1)
        np.add.at(votes, owners, agree.astype(np.int32))
    return votes


def memory_experiment(train, test, gold, base, options):
    cfg = load_memory_config(resolve(options["memory_config"]))
    rate = options["null_acceptance_rate"]
    if not 0 < rate < 1:
        raise ValueError("Invalid null acceptance rate")
    rng = np.random.default_rng(options["seed"])
    n = len(train)
    ordered = rng.permutation(n)
    calibration, assessment = np.array_split(ordered, 2)
    matrix = review_matrix(train + test, cfg)
    # All other full five-review training queries are known negatives.
    null, null_rows = nearest_rows(matrix[:n], matrix[:n], 2, cfg["chunk"], exclude=np.arange(n))
    scores, neighbors = nearest_rows(matrix[n:], matrix[:n], 2, cfg["chunk"])
    del matrix
    threshold = float(np.quantile(margin(null)[calibration], 1 - rate, method="higher"))
    gap = margin(scores)
    product = gold[neighbors[:, 0]]
    depth, required = options["single_review_neighbors"], options["min_distinct_review_votes"]
    if not 1 <= depth < n or not 1 <= required <= 2:
        raise ValueError("Review vote settings must support the two-review proxy")
    active = np.r_[margin(null), gap] >= threshold
    votes = distinct_review_votes(train, train + test, np.r_[null_rows[:, 0], neighbors[:, 0]], active,
                                  np.r_[np.arange(n), np.full(len(test), -1)], cfg, depth)
    null_pass, test_pass = np.split(active & (votes >= required), [n])
    ranked, changed = insert_memory(base, product[:, None], test_pass[:, None], 1)

    # Synthetic open-set assessment, using disjoint reviews within each labeled product.
    # Every bank entry has three reviews. For half the probes its own product is excluded.
    bank, probes, assessed, absent = [], [], [], []
    for row in train:
        if len(row["reviews"]) != 5:
            raise ValueError("Expected five reviews per training query")
        order = rng.permutation(5)
        bank.append({"reviews": [row["reviews"][i] for i in order[:3]]})
        probes.append({"reviews": [row["reviews"][i] for i in order[3:]]})
    for offset, i in enumerate(assessment):
        texts = {" ".join(r["text"].casefold().split()) for r in train[i]["reviews"]}
        if len(texts) == 5 and "" not in texts:
            assessed.append(i)
            absent.append(offset % 2 == 0)
    assessed, absent = np.asarray(assessed), np.asarray(absent)
    probe_rows = [probes[i] for i in assessed]
    proxy = review_matrix(bank + probe_rows, cfg)
    exclude = np.where(absent, assessed, -1)
    sim, pred = nearest_rows(proxy[n:], proxy[:n], 2, cfg["chunk"], exclude=exclude)
    del proxy
    proxy_gap = margin(sim) >= threshold
    proxy_votes = distinct_review_votes(bank, probe_rows, pred[:, 0], proxy_gap, exclude, cfg, depth)
    accepted = proxy_gap & (proxy_votes >= required)
    correct = pred[:, 0] == assessed
    if np.any(correct & absent):
        raise AssertionError("Masked own product returned in proxy")
    evidence = {"query_rows": np.arange(len(test)), "product": product, "gap": gap, "cosine": scores[:, 0],
                "review_votes": votes[n:], "accepted": test_pass, "changed": changed}
    report = {
        "threshold": threshold, "selection": "1 - null_acceptance_rate quantile of 5-vs-5 negative-only margins",
        "calibration_queries": len(calibration), "null_check_queries": len(assessment),
        "null_check_accepted": int(null_pass[assessment].sum()),
        "proxy_queries": len(assessed), "proxy_absent": int(absent.sum()), "proxy_accepted": int(accepted.sum()),
        "proxy_correct_accepted": int((correct & accepted).sum()), "proxy_false_accepted": int((~correct & accepted).sum()),
        "proxy_precision": float(correct[accepted].mean()) if accepted.any() else None,
        "proxy_margin_only": {"accepted": int(proxy_gap.sum()), "correct": int((correct & proxy_gap).sum())},
        "proxy_positive_recall": float((correct & accepted)[~absent].mean()),
        "proxy_design": "Seeded 2-review queries vs 3-review bank, half with own item masked. Test prevalence unknown.",
        "test_accepted": int(evidence["accepted"].sum()), "test_changed": int(changed.sum()),
        "accepted_already_in_top10": int((evidence["accepted"] & ~changed).sum()),
        "unconditional_missing": int((~(base == product[:, None]).any(axis=1)).sum()),
    }
    return ranked, evidence, report, (gold[null_rows[:, 0]], null_pass, assessment)


def paired(before, after, gold):
    hit = (before == gold[:, None]).any(axis=1)
    new = (after == gold[:, None]).any(axis=1)
    return {"queries": len(hit), "before": float(hit.mean()), "after": float(new.mean()),
            "gains": int((new & ~hit).sum()), "losses": int((hit & ~new).sum())}


def read_scores(folder, summary, name, rows, size):
    if (summary["status"] != "complete" or rows.ndim != 2 or rows.dtype.kind not in "iu"
            or len(rows) != summary["queries"] or rows.shape[1] < 10 or rows.min() < 0
            or rows.max() >= size or (np.diff(np.sort(rows, axis=1), axis=1) == 0).any()):
        raise ValueError("Incomplete run or invalid candidate pool")
    with np.load(checked_file(folder, summary, name)) as saved:
        scores = saved["scores"]
        if int(saved["completed"]) != len(rows) or scores.shape != rows.shape or not np.isfinite(scores).all():
            raise ValueError("Incomplete or invalid logits")
    return scores


def top_ten(rows, values):
    indices = np.argsort(-values, axis=1, kind="stable")[:, :10]
    return np.take_along_axis(rows, indices, axis=1)


def column_penalty(rows, scores, size, temperature, extra_mass=None):
    """Sparse [Q,K] softmax mass per item. Remove the current query's vote from its penalty."""
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be positive and finite")
    logits = scores.astype(np.float64) / temperature
    weights = np.exp(logits - logits.max(axis=1, keepdims=True))
    weights /= weights.sum(axis=1, keepdims=True)
    mass = np.bincount(rows.ravel(), weights=weights.ravel(), minlength=size)
    bank = mass if extra_mass is None else mass + extra_mass
    return logits, np.log1p(np.maximum(bank[rows] - weights, 0.0)), mass


def dev_scores(options, checkpoint, size, train_gold, summary):
    folder = resolve(options["dev_score_run"])
    if not (folder / "initial_scores.npz").is_file():
        return None
    candidates = resolve(options["dev_candidate_run"])
    dev, receipt, pools = (read_json(folder / "summary.json"), read_json(folder / "execution.json"),
                           read_json(candidates / "summary.json"))
    pool_path = checked_file(candidates, pools, "rrf_rows.npz")
    inputs = {f"{k}_sha256": v for k, v in summary["input_sha256"].items()}
    initial = next(entry for entry in dev["checkpoints"] if entry["label"] == "initial")
    if (initial["sha256"] != checkpoint or receipt["source"]["rrf_rows.npz"] != file_sha256(pool_path)
            or pools["retrieval"]["inputs"] != inputs or receipt["split"] != "select"):
        raise ValueError("Development checkpoint or retrieval provenance mismatch")
    which = np.asarray(receipt["query_rows"])
    with np.load(pool_path) as saved:
        pos = {q: i for i, q in enumerate(saved["query_rows"])}
        rows = saved["rows"][[pos[q] for q in which]]
    logits = read_scores(folder, dev, "initial_scores.npz", rows, size)
    ref = top_ten(rows, logits)
    if int((ref == train_gold[which, None]).any(axis=1).sum()) != dev["metrics"]["initial"]["hits@10"]:
        raise ValueError("Could not reproduce development baseline")
    summary["dev_inputs"] = {"scores": dev["artifact_sha256"]["initial_scores.npz"], "rrf_rows": file_sha256(pool_path),
                             "execution": file_sha256(folder / "execution.json")}
    return which, rows, logits, ref


def normalization_run(args, options, record, train, gold, ids, catalog, base, summary):
    checkpoint = record["method"]["checkpoint_sha256"]
    size = len(catalog)
    train_dir, test_dir = resolve(options["train_score_run"]), resolve(args.test_score_run)
    taught, unseen = read_json(train_dir / "summary.json"), read_json(test_dir / "summary.json")
    if (any(s["checkpoint_sha256"] != checkpoint for s in (taught, unseen))
            or unseen["artifact_sha256"][unseen["csv"]] != summary["base_sha256"]):
        raise ValueError("Score checkpoint or scored submission mismatch")
    with np.load(checked_file(train_dir, taught, "train_candidates.npz")) as candidates:
        tq, tr = candidates["query_rows"], candidates["rows"]
        if (list(candidates["query_ids"]) != [train[i]["query_id"] for i in tq]
                or list(candidates["catalog_ids"]) != catalog or not np.array_equal(gold[tq], tr[:, 0])
                or len(np.unique(tq)) != len(tq)):
            raise ValueError("Training candidate order mismatch")
    with np.load(checked_file(test_dir, unseen, "test_candidates.npz")) as candidates:
        xr = candidates["rows"]
        if list(candidates["query_ids"]) != ids or list(candidates["catalog_ids"]) != catalog:
            raise ValueError("Test candidate order mismatch")
    ts = read_scores(train_dir, taught, "train_epoch_02_logits.npz", tr, size)
    xs = read_scores(test_dir, unseen, "test_epoch_02_logits.npz", xr, size)
    if not np.array_equal(top_ten(xr, xs), base):
        raise ValueError("Test logits do not reproduce every rank in the scored CSV")
    summary["score_inputs"] = {"train": taught["artifact_sha256"], "test": unseen["artifact_sha256"]}
    summary["baseline_reproduced"] = True
    ref = top_ten(tr, ts)
    gold_train = gold[tq]
    grid = []
    for temperature in options["temperatures"]:
        logits, penalty, _ = column_penalty(tr, ts, size, temperature)
        for strength in options["strengths"]:
            if not np.isfinite(strength) or strength < 0:
                raise ValueError("Strength must be nonnegative and finite")
            ranked = top_ten(tr, logits - strength * penalty)
            grid.append({"temperature": temperature, "strength": strength, **paired(ref, ranked, gold_train)})
    # Choose solely on the 18k training diagnostic. Ties favor the weaker penalty.
    chosen = max(grid, key=lambda r: (r["after"], -r["strength"]))
    temp, strength = chosen["temperature"], chosen["strength"]
    summary["selection"] = {"setting": chosen, "training_grid": grid, "gold_forced_in_training_pool": True}
    dev = dev_scores(options, checkpoint, size, gold, summary)
    if dev is not None:
        q, dr, ds, baseline = dev
        if np.intersect1d(tq, q).size:
            raise ValueError("Development overlaps the training score run")
        _, _, train_mass = column_penalty(tr, ts, size, temp)
        summary["development"] = {}
        for label, extra in [("dev_only", None), ("dev_plus_train_bank", train_mass)]:
            logits, penalty, _ = column_penalty(dr, ds, size, temp, extra)
            predicted = top_ten(dr, logits - strength * penalty)
            stats = paired(baseline, predicted, gold[q])
            hit = (predicted == gold[q, None]).any(axis=1)
            previous = (baseline == gold[q, None]).any(axis=1)
            stats["paired_interval"] = paired_comparison(np.where(hit, 1, 11), np.where(previous, 1, 11),
                                                        options["seed"], 10000)["paired_bootstrap_95_interval"]
            summary["development"][label] = stats
    logits, penalty, _ = column_penalty(xr, xs, size, temp)
    values = logits - strength * penalty
    norm = top_ten(xr, values)
    results = {"column_norm": norm}
    if args.memory_run:
        folder = resolve(args.memory_run)
        mem = read_json(folder / "summary.json")
        if mem["input_sha256"] != summary["input_sha256"] or mem["base_sha256"] != summary["base_sha256"]:
            raise ValueError("Memory and score inputs differ")
        signal = checked_file(folder, mem, "memory_signal.npz")
        with np.load(signal) as data:
            if not np.array_equal(data["query_rows"], np.arange(len(ids))):
                raise ValueError("Memory query order mismatch")
            product, accepted = data["product"], data["accepted"]
        # Require independent support from the reranker's top 30 after normalization.
        depth = options["memory_support_depth"]
        if not 10 <= depth <= xr.shape[1]:
            raise ValueError("Invalid memory support depth")
        summary["memory_support"] = {"depth": depth, "signal_sha256": file_sha256(signal)}
        for name, ranks, score in [("memory_supported", base, xs), ("column_norm_memory", norm, values)]:
            support = np.take_along_axis(xr, np.argsort(-score, axis=1, kind="stable")[:, :depth], axis=1)
            eligible = accepted & (support == product[:, None]).any(axis=1)
            results[name], changed = insert_memory(ranks, product[:, None], eligible[:, None], 1)
            summary["memory_support"][name] = {"changed_vs_input": int(changed.sum())}
        if dev is not None:
            with np.load(checked_file(folder, mem, "memory_null.npz")) as null:
                which = np.intersect1d(q, null["assessment"])
                mask = np.isin(q, which)
                products, accepted = null["product"][q], null["accepted"][q]
                ranked, changed = insert_memory(baseline, products[:, None], accepted[:, None], 1)
                summary["development"]["memory_null_control"] = {
                    **paired(baseline[mask], ranked[mask], gold[q][mask]), "changed": int(changed[mask].sum()),
                    "interpretation": "Held-out negative-only queries. This control measures displacement cost."}
    return results


def run(args, output):
    options = read_json(resolve(args.config))
    record = read_json(resolve(options["score_record"]))
    base_path = resolve(record["submission_file"])
    if file_sha256(base_path) != record["submission_sha256"]:
        raise ValueError("Base CSV differs from the scored submission")
    summary = {"originals_verified": verify_originals(), "options": options, "mode": args.mode,
               "base_sha256": record["submission_sha256"], "base_csv": project_relative(base_path),
               "input_sha256": {}, "csv_validation": {}}
    source = {}
    for name in ("catalog", "train_gold", "test_queries"):
        rows, digest = load_source(name)
        summary["input_sha256"][name] = digest
        if name == "catalog":
            catalog = [r["item_id"] for r in rows]
        else:
            source[name] = rows
    train, test = source["train_gold"], source["test_queries"]
    pos = {v: i for i, v in enumerate(catalog)}
    ids = [r["query_id"] for r in test]
    gold = np.array([pos[r["item_id"]] for r in train])
    if len(np.unique(gold)) != len(gold):
        raise ValueError("The negative-only memory control requires unique training products")
    base = read_ranking_csv(base_path, ids, pos)
    summary["base"] = {"train_products": len(np.unique(gold)), "test_queries": len(base),
                       "unique_first_choices": len(np.unique(base[:, 0])), "distinct_items_top10": len(np.unique(base))}
    results = {}
    if args.mode == "memory":
        ranked, signal, report, null = memory_experiment(train, test, gold, base, options)
        results["memory"] = ranked
        summary["memory"] = report
        summary["memory_config"] = load_memory_config(resolve(options["memory_config"]))
        np.savez_compressed(output / "memory_signal.npz", **signal)
        np.savez_compressed(output / "memory_null.npz", product=null[0], accepted=null[1], assessment=null[2])
    else:
        results.update(normalization_run(args, options, record, train, gold, ids, catalog, base, summary))
    for label, ranked in results.items():
        name = f"{label}.csv"
        summary["csv_validation"][name] = write_submission(output / name, ids, catalog, ranked)
        summary["csv_validation"][name]["changed_sets"] = int(np.any(
            np.sort(base, axis=1) != np.sort(ranked, axis=1), axis=1).sum())
    summary["artifact_sha256"] = {p.name: file_sha256(p) for p in output.iterdir()}
    summary["code_sha256"] = file_sha256(Path(__file__))
    write_json(output / "summary.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["memory", "normalize"])
    parser.add_argument("--config", default="configs/modernbert_postprocess.json")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--test-score-run")
    parser.add_argument("--memory-run")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.run_id):
        parser.error("Invalid run ID")
    if args.mode == "normalize" and not args.test_score_run:
        parser.error("normalize requires --test-score-run")
    output = project_path("runs_dir") / args.run_id
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as staging:
        work = Path(staging) / "result"
        work.mkdir()
        run(args, work)
        work.rename(output)
    print(json.dumps({"run": project_relative(output), "outputs": sorted(p.name for p in output.glob("*.csv"))}))
