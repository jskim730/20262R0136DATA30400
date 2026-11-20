"""Run the pinned ModernBERT experiment through mining, training, evaluation and export."""

import argparse
from copy import deepcopy
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import transformers

from .category_hierarchy import seed_runtime
from .contriever_hybrid_kaggle import predict_lambda
from .contriever_maxsim_data import fingerprint
from .contriever_maxsim_training import log
from .dense import paired_comparison, rank_metrics
from .dense_experiment import check_hashes, read_json, resolve
from .dense_submission import write_submission
from .encoder_data import file_sha256, product_text, query_texts
from .lora_training import run_directory
from .maxsim_experiment import atomic_npz
from .modernbert_candidates import Retrieval, lock_run, run_folder, save_json
from .modernbert_ranking import (Features, append_logits, cv_union, evaluate_grid, fit_ltr, gold_ranks,
                                 oof_ltr, order_fusion, predict_ltr, ranked_ltr, rrf_values, union_rows)
from .modernbert_training import (PairScorer, ScoreLookup, TrainingPairs, amp, array_digest, calibrate_microbatch,
                                  load_model, optimization, train_model, truncation_profile, update_batch)
from .reranker_zero_shot import score_block
from .review_memory import verify_originals


def settings_for(config, args):
    settings = deepcopy(config)
    training, scoring = settings["training"], settings["scoring"]
    if args.precision:
        for section in (training, scoring):
            section["precision"] = args.precision
    if args.microbatch_queries:
        training["microbatch_queries"] = args.microbatch_queries
    if args.batch_size:
        scoring["batch_size"] = args.batch_size
    if args.include_union:
        scoring["include_union"] = True
    buckets = training["negative_buckets"]
    ends = [0, *(bucket[1] for bucket in buckets)]
    if (training["group_size"] < 2 or sum(bucket[2] for bucket in buckets) + 1 != training["group_size"]
            or any(not (left < first <= last and 0 < count <= last - first + 1)
                   for left, (first, last, count) in zip(ends, buckets))
            or not (ends[-1] < training["deep_fallback"][0] <= training["deep_fallback"][1] <= 500)
            or min(training["microbatch_queries"], training["effective_batch_queries"]) < 1
            or training["effective_batch_queries"] % training["microbatch_queries"]
            or any(training[key] < 1 for key in ("epochs", "checkpoint_every", "log_every"))
            or not (0 < training["learning_rate"] and 0 <= training["warmup_fraction"] < 1)):
        raise ValueError("Invalid training group, batch or optimizer settings")
    if (scoring["select_depth"] not in scoring["submission_depths"]
            or set(scoring["submission_depths"]) - set(scoring["depths"])
            or not all(10 <= k <= 500 for k in scoring["depths"])
            or not scoring["weights"] or not all(0 < w <= 1 for w in scoring["weights"])
            or min(scoring[key] for key in ("batch_size", "query_block", "save_every_queries",
                                           "rank_constant", "bootstrap_samples")) < 1):
        raise ValueError("Invalid scoring settings")
    benchmark = settings["benchmark"]
    if (benchmark["updates"] < 1 or benchmark["warmup_updates"] < 0 or benchmark["queries"] < 1
            or not benchmark["microbatches"] or min(benchmark["microbatches"]) < 1
            or not benchmark["group_sizes"] or set(benchmark["group_sizes"]) - {4, 8, training["group_size"]}):
        raise ValueError("Invalid benchmark group or timing settings")
    if args.auto_microbatch:
        options = settings.get("auto_microbatch")
        if (not options or not options["candidates"] or min(options["candidates"]) < 1
                or len(set(options["candidates"])) != len(options["candidates"])
                or options["warmup_updates"] < 1 or options["timed_updates"] < 1
                or not 0 < options["max_memory_fraction"] <= 1):
            raise ValueError("Invalid automatic microbatch settings")
    return settings


def model_settings(config):
    zero = read_json(resolve(config["zero_shot_config"]))
    return zero["models"]["modernbert"], zero["cache_dir"]


def tokenizer_files(tokenizer):
    snapshot = Path(tokenizer.name_or_path)
    return {name: file_sha256(snapshot / name) for name in
            ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json") if (snapshot / name).is_file()}


def dev_halves(count, config, smoke):
    indices = np.random.default_rng(config["seed"]).permutation(count)
    first, second = np.split(indices, [count // 2])
    if smoke:
        n = config["smoke"]["development_per_half"]
        first, second = first[:n], second[:n]
    return np.sort(first), np.sort(second)


def prepare_train(config, args, retrieval, spec, cache, device):
    train, negatives, mining_hash = retrieval.load_mining(config, resolve(args.mining_run), args.smoke)
    model, tokenizer = load_model(spec, cache, device, args.offline, config["training"]["gradient_checkpointing"])
    pairs = TrainingPairs(retrieval, train, negatives, tokenizer, spec["max_length"])
    return model, tokenizer, pairs, mining_hash


def train(config, args, retrieval, spec, cache, device, output, runtime):
    settings = config["training"].copy()
    amp(device, settings["precision"])
    if not args.resume and output.exists():
        raise FileExistsError(f"Run already exists: {output.name}. Use --resume or a new run ID")
    options = config["auto_microbatch"] if args.auto_microbatch else None
    if options is not None and args.resume:
        previous = read_json(output / "execution.json")
        if previous.get("auto_microbatch") != options:
            raise ValueError("Automatic microbatch settings differ from the interrupted run")
        settings["microbatch_queries"] = previous["training"]["microbatch_queries"]
    model, _, pairs, mining_hash = prepare_train(config, args, retrieval, spec, cache, device)
    calibration = None
    if options is not None and not args.resume:
        calibration = calibrate_microbatch(model, pairs, settings, options, config["seed"], device)
        settings["microbatch_queries"] = calibration["microbatch_queries"]
    receipt = {"model": spec, "training": settings, "seed": config["seed"], "retrieval": retrieval.identity,
               "smoke": args.smoke, "mining_sha256": mining_hash, "runtime": runtime}
    if options is not None:
        receipt["auto_microbatch"] = options
    run_folder(output, receipt, args.resume)
    if calibration is not None:
        save_json(output / "microbatch_calibration.json", calibration)
        log("modernbert_microbatch_selected", microbatch_queries=settings["microbatch_queries"])
    if (output / "summary.json").is_file():
        summary = read_json(output / "summary.json")
        if summary["identity"] != fingerprint(receipt) or len(summary["epochs"]) != settings["epochs"]:
            raise ValueError("Training summary differs from the requested schedule")
        check_hashes(output, {row["file"]: row["sha256"] for row in summary["epochs"]})
        return
    train_model(model, pairs, settings, config["seed"], device, output, fingerprint(receipt), args.resume)


def overlap_at_10(first, second):
    a, b = (np.argsort(-values, axis=1, kind="stable")[:, :10] for values in (first, second))
    return float(np.mean([len(np.intersect1d(x, y)) / x.size for x, y in zip(a, b, strict=True)]))


def benchmark(config, args, retrieval, spec, cache, device, output, runtime):
    model, tokenizer, pairs, mining_hash = prepare_train(config, args, retrieval, spec, cache, device)
    settings, scoring, options = (config[key] for key in ("training", "scoring", "benchmark"))
    run_folder(output, {"model": spec, "runtime": runtime, "scoring": scoring, "training": settings,
                        "mining": mining_hash, "benchmark": options, "smoke": args.smoke}, False)
    candidates, _, _, _ = retrieval.development(scoring["select_depth"])
    indices, _ = dev_halves(len(candidates), config, args.smoke)
    indices = indices[:options["queries"]]
    queries = query_texts([retrieval.data.train[retrieval.valid[i]] for i in indices], "concat")
    products = pairs.products
    fp32 = PairScorer(model, tokenizer, queries, products, device, spec["max_length"],
                     {**scoring, "precision": "float32"})
    sample = candidates[indices[:4]]
    legacy = np.stack([score_block(model, tokenizer, [queries[i]] * len(items),
                                   [products[j] for j in items], spec["max_length"], 8, device)
                       for i, items in enumerate(sample)])
    current = fp32.score(np.repeat(np.arange(len(sample)), sample.shape[1]), sample.ravel()).reshape(sample.shape)
    fp32_check = {"max_absolute_error": float(np.max(np.abs(legacy - current))),
                  "mean_top10_overlap": overlap_at_10(legacy, current)}
    if args.reference_scores:
        ids = [retrieval.data.train[retrieval.valid[i]]["query_id"] for i in indices[:len(sample)]]
        with np.load(resolve(args.reference_scores), allow_pickle=False) as saved:
            other = saved["scores"]
            if (saved["query_ids"].tolist() != ids or not np.array_equal(saved["rows"], sample)
                    or other.shape != current.shape or not np.isfinite(other).all()):
                raise ValueError("Reference FP32 logits must match the benchmark query and candidate rows")
        fp32_check["external"] = {"max_absolute_error": float(np.max(np.abs(other - current))),
                                  "mean_top10_overlap": overlap_at_10(other, current)}
    scorer = PairScorer(model, tokenizer, queries, products, device, spec["max_length"], scoring)
    active = scorer.score(np.repeat(np.arange(len(sample)), sample.shape[1]), sample.ravel()).reshape(sample.shape)
    bf16_check = {"max_absolute_error": float(np.max(np.abs(current - active))),
                  "mean_top10_overlap": overlap_at_10(current, active)}
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    rows = candidates[indices]
    started = perf_counter()
    scorer.matrix(rows, output / "evaluation_scores.npz", [spec, runtime, indices.tolist()])
    throughput = rows.size / (perf_counter() - started)
    report = {"fp32": fp32_check, "scoring_precision_check": bf16_check, "scoring_pairs_per_second": throughput,
              "scoring_peak_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
              "training": []}
    checks = [fp32_check] + ([fp32_check["external"]] if args.reference_scores else [])
    if any(check["max_absolute_error"] > options["max_fp32_error"]
           or check["mean_top10_overlap"] < options["min_top10_overlap"] for check in checks):
        save_json(output / "summary.json", report)
        raise ValueError("FP32 score or ranking parity exceeded the configured tolerance")
    del fp32, scorer
    model.train()
    updates = min(2, options["updates"]) if args.smoke else options["updates"]
    for group in options["group_sizes"]:
        buckets = settings["negative_buckets"] if group == settings["group_size"] else (
            [[1, 10, 1], [11, 30, 1], [31, 100, 1]] if group == 4 else [[1, 10, 3], [11, 30, 2], [31, 100, 1], [101, 200, 1]])
        for micro in options["microbatches"]:
            if settings["effective_batch_queries"] % micro:
                continue
            trial = {**settings, "group_size": group, "negative_buckets": buckets, "microbatch_queries": micro}
            optimizer, scheduler = optimization(model, trial, updates + options["warmup_updates"])
            batch = min(len(pairs.train), trial["effective_batch_queries"])
            result = {"group_size": group, "microbatch_queries": micro}
            rng = np.random.default_rng(config["seed"])
            try:
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                for step in range(options["warmup_updates"] + updates):
                    if step == options["warmup_updates"]:
                        if device.type == "cuda":
                            torch.cuda.synchronize(device)
                        started = perf_counter()
                    batch_rows = rng.choice(len(pairs.train), batch, replace=False)
                    _, _, norms = update_batch(model, optimizer, scheduler, pairs, batch_rows, trial,
                                               1, config["seed"], device, diagnose=step == 0)
                    if norms:
                        result["gradient_norms"] = norms
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                result.update(pairs_per_second=batch * group * updates / (perf_counter() - started),
                              peak_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None)
            except torch.cuda.OutOfMemoryError:
                result["oom"] = True
            finally:
                del optimizer, scheduler
                model.zero_grad(set_to_none=True)
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            report["training"].append(result)
            save_json(output / "summary.json", report)


def scorer_for(model, tokenizer, rows, retrieval, spec, device, scoring):
    queries = query_texts(rows, "concat")
    products = [product_text(row, retrieval.stage1["product_fields"]) for row in retrieval.data.catalog]
    return PairScorer(model, tokenizer, queries, products, device, spec["max_length"], scoring)


def select_sources(sources, indices):
    return tuple((rows[indices], scores[indices]) for rows, scores in sources)


def training_run(config, args, retrieval, spec):
    folder = resolve(args.train_run)
    receipt = read_json(folder / "execution.json")
    summary = read_json(folder / "summary.json")
    if (receipt["model"] != spec or receipt["retrieval"] != retrieval.identity or receipt["smoke"] != args.smoke
            or summary["identity"] != fingerprint(receipt)
            or [row["epoch"] for row in summary["epochs"]] != list(range(1, receipt["training"]["epochs"] + 1))):
        raise ValueError("Use a completed ModernBERT train run with matching inputs")
    check_hashes(folder, {row["file"]: row["sha256"] for row in summary["epochs"]})
    return folder, summary


def load_epoch(model, folder, train_summary, epoch):
    checkpoint = train_summary["epochs"][epoch - 1]
    saved = torch.load(folder / checkpoint["file"], map_location="cpu", weights_only=True)
    if saved["identity"] != train_summary["identity"] or saved["epoch"] != epoch:
        raise ValueError("Epoch weights differ from the training receipt")
    model.load_state_dict(saved["model"])
    return checkpoint["sha256"]


def selection_key(row):
    return (row["recall@10"], row["mrr@10"], -(row["weight"] or 0), -row["epoch"])


def save_model(model, path):
    temp = path.with_suffix(".tmp")
    model.save_model(str(temp))
    temp.replace(path)
    return file_sha256(path)


def evaluate(config, args, retrieval, spec, cache, device, output, runtime):
    scoring = config["scoring"]
    amp(device, scoring["precision"])
    options, threads = retrieval.hybrid["evaluation"]["lambdamart"], args.cpu_threads
    folder, train_summary = training_run(config, args, retrieval, spec)
    rrf, lexical, sources, source_id = retrieval.development(max(scoring["depths"]))
    select, confirm = dev_halves(len(rrf), config, args.smoke)
    if (args.max_test_pairs and min(scoring["submission_depths"]) * len(retrieval.data.queries) > args.max_test_pairs):
        raise ValueError("Pair budget cannot cover any configured submission depth")
    model, tokenizer = load_model(spec, cache, device, args.offline)
    receipt = {"model": spec, "tokenizer_sha256": tokenizer_files(tokenizer),
               "source": source_id, "training": train_summary["identity"],
               "epochs": [row["sha256"] for row in train_summary["epochs"]], "scoring": scoring,
               "select": retrieval.valid[select].tolist(), "confirm": retrieval.valid[confirm].tolist(),
               "lambda_options": options, "pair_budget": args.max_test_pairs, "runtime": runtime, "smoke": args.smoke}
    run_folder(output, receipt, args.resume)
    completed = output / "summary.json"
    if completed.is_file():
        summary = read_json(completed)
        if summary["identity"] != fingerprint(receipt):
            raise ValueError("Evaluation summary differs from the run")
        check_hashes(output, summary["artifact_sha256"])
        return
    identity = fingerprint(receipt)
    depth = scoring["select_depth"]
    rows = rrf[select, :depth]
    selected_sources = select_sources(sources, select)
    feature_builder = Features(selected_sources, len(retrieval.data.catalog))
    all_select = np.arange(len(select))
    select_gold = retrieval.gold[retrieval.valid[select]]
    base_rows, base_features = feature_builder.batch(all_select)
    base_oof = oof_ltr(base_rows, base_features, select_gold, options, threads)
    reference = gold_ranks(ranked_ltr(base_rows, base_oof), select_gold)
    _, x = feature_builder.batch(all_select, rows)
    rrf_prior = rrf_values(rows, selected_sources[0][0], lexical[select], retrieval.fusion)
    scorer = scorer_for(model, tokenizer, [retrieval.data.train[i] for i in retrieval.valid[select]],
                        retrieval, spec, device, scoring)
    grid, logits_by_epoch = [], {}
    for epoch in range(len(train_summary["epochs"]) + 1):
        sha = load_epoch(model, folder, train_summary, epoch) if epoch else spec["revision"]
        logits = scorer.matrix(rows, output / f"select_epoch_{epoch:02d}.npz", [identity, sha])
        logits_by_epoch[epoch] = logits
        grid.extend(evaluate_grid(rows, logits, x, rrf_prior, select_gold, epoch, scoring, options, threads, depth))
    eligible = [row for row in grid if row["epoch"] and row["method"] not in ("rrf", "lambda_16")]
    epoch = max(eligible, key=selection_key)["epoch"]
    sha = load_epoch(model, folder, train_summary, epoch)
    deeper = rrf[select]
    logits = logits_by_epoch[epoch]
    if deeper.shape[1] > depth:
        tail = scorer.matrix(deeper[:, depth:], output / "select_tail.npz", [identity, sha])
        logits = np.concatenate((logits, tail), axis=1)
    for k in scoring["depths"]:
        if k == depth:
            continue
        pool = deeper[:, :k]
        _, features = feature_builder.batch(all_select, pool)
        prior = rrf_values(pool, selected_sources[0][0], lexical[select], retrieval.fusion)
        grid.extend(evaluate_grid(pool, logits[:, :k], features, prior, select_gold, epoch, scoring, options, threads, k))
    lookup, unions = None, None
    if scoring["include_union"]:
        lookup = ScoreLookup(scorer, deeper, logits)
        unions, ranks = cv_union(base_rows, base_features, select_gold, rows, feature_builder, lookup, options, threads)
        grid.append({"epoch": epoch, "depth": depth, "method": "lambda_union", "weight": None,
                     "mean_candidates": float(np.mean([len(items) for items in unions])),
                     "candidate_recall": float(np.mean([g in u for g, u in zip(select_gold, unions, strict=True)])),
                     **rank_metrics(ranks, max_cutoff=10)})
    allowed = []
    for row in grid:
        if row["epoch"] != epoch or row["method"] in ("rrf", "lambda_16") or row["depth"] not in scoring["submission_depths"]:
            continue
        row["estimated_test_pairs"] = int(np.ceil(len(retrieval.data.queries) * row.get("mean_candidates", row["depth"])))
        if args.max_test_pairs is None or row["estimated_test_pairs"] <= args.max_test_pairs:
            allowed.append(row)
    winner = max(allowed, key=lambda r: (r["recall@10"], -r["estimated_test_pairs"], *selection_key(r)[1:]))
    selection = {"identity": identity, "winner": winner, "lambda_full_oof": rank_metrics(reference, max_cutoff=10),
                 "grid": grid}
    selection_file = output / "selection.json"
    if selection_file.exists() and read_json(selection_file) != selection:
        raise ValueError("Existing selection differs. Use a fresh run before examining confirmation scores")
    save_json(selection_file, selection)
    baseline = fit_ltr(base_rows, base_features, select_gold, all_select, options, threads)
    hashes = {"baseline_lambda.txt": save_model(baseline, output / "baseline_lambda.txt")}
    method, k = winner["method"], winner["depth"]
    fit_rows = unions if method == "lambda_union" else deeper[:, :k]
    _, fit_features = feature_builder.batch(all_select, fit_rows)
    fit_logits = lookup.get(all_select, fit_rows) if method == "lambda_union" else logits[:, :k]
    matched = fit_ltr(fit_rows, fit_features, select_gold, all_select, options, threads)
    ltr_ce = fit_ltr(fit_rows, append_logits(fit_features, fit_logits), select_gold, all_select, options, threads)
    hashes["lambda_same_pool.txt"] = save_model(matched, output / "lambda_same_pool.txt")
    hashes["lambda_ce.txt"] = save_model(ltr_ce, output / "lambda_ce.txt")
    confirmation = confirm_once(config, retrieval, spec, device, output, identity, winner, model, tokenizer,
                                confirm, rrf, lexical, sources, baseline, matched, ltr_ce, threads, len(select))
    hashes["selection.json"] = file_sha256(selection_file)
    hashes["confirmation_scores.npz"] = file_sha256(output / "confirmation_scores.npz")
    if method == "lambda_union":
        hashes["confirmation_extra.npz"] = file_sha256(output / "confirmation_extra.npz")
    save_json(completed, {"identity": identity, "winner": winner, "confirmation": confirmation,
                           "train_summary_sha256": file_sha256(folder / "summary.json"),
                           "checkpoint_sha256": sha, "reference_queries": len(select), "artifact_sha256": hashes})


def confirm_once(config, retrieval, spec, device, output, identity, winner, model, tokenizer, confirm,
                 rrf, lexical, sources, baseline, matched, ltr_ce, threads, reference_queries):
    scoring = config["scoring"]
    sources = select_sources(sources, confirm)
    features = Features(sources, len(retrieval.data.catalog), reference_queries)
    query_rows = retrieval.valid[confirm]
    indices = np.arange(len(query_rows))
    gold = retrieval.gold[query_rows]
    base_rows, base_x = features.batch(indices)
    base_scores = predict_ltr(baseline, base_x, threads)
    k, method = winner["depth"], winner["method"]
    rrf_rows = rrf[confirm, :k]
    scorer = scorer_for(model, tokenizer, [retrieval.data.train[i] for i in query_rows], retrieval, spec, device, scoring)
    logits = scorer.matrix(rrf_rows, output / "confirmation_scores.npz", identity)
    chosen_rows = rrf_rows
    if method == "lambda_union":
        chosen_rows, logits = extend_pool(scorer, rrf_rows, ranked_ltr(base_rows, base_scores, k), logits,
                                          output / "confirmation_extra.npz", identity)
    _, x = features.batch(indices, chosen_rows)
    restricted = ranked_ltr(chosen_rows, predict_ltr(matched, x, threads))
    ce_ltr = ranked_ltr(chosen_rows, predict_ltr(ltr_ce, append_logits(x, logits), threads))
    if method in ("lambda_ce", "lambda_union"):
        ranked = ce_ltr
    else:
        prior = rrf_values(chosen_rows, sources[0][0], lexical[confirm], retrieval.fusion)
        ranked = [order_fusion(items, score, original, method, winner["weight"], scoring["rank_constant"])
                  for items, score, original in zip(chosen_rows, logits, prior, strict=True)]
    metrics = {name: gold_ranks(rows, gold) for name, rows in
               (("rrf", rrf_rows), ("lambda_full", ranked_ltr(base_rows, base_scores)),
                ("lambda_same_pool", restricted), ("lambda_ce_same_pool", ce_ltr), ("selected", ranked))}
    return {"metrics": {name: rank_metrics(values, max_cutoff=10) for name, values in metrics.items()},
            "candidate_recall": float(np.mean([target in row for target, row in zip(gold, chosen_rows, strict=True)])),
            "truncation": truncation_profile(tokenizer, scorer.queries, scorer.products, chosen_rows, gold,
                                             spec["max_length"]),
            "vs_lambda_full": paired_comparison(metrics["selected"], metrics["lambda_full"], config["seed"],
                                                 scoring["bootstrap_samples"]),
            "improves_over_lambda": bool((metrics["selected"] <= 10).sum() > (metrics["lambda_full"] <= 10).sum())}


def extend_pool(scorer, rrf, ltr, logits, path, identity):
    combined = union_rows(rrf, ltr)
    extra = [items[rrf.shape[1]:] for items in combined]
    extra_logits = scorer.ragged(extra, path, identity)
    return combined, [np.concatenate((r, l)) for r, l in zip(logits, extra_logits, strict=True)]


def submit(config, args, retrieval, spec, cache, device, output, runtime):
    import lightgbm as lgb

    scoring = config["scoring"]
    amp(device, scoring["precision"])
    folder, train_summary = training_run(config, args, retrieval, spec)
    evaluation = resolve(args.eval_run)
    summary = read_json(evaluation / "summary.json")
    previous = read_json(evaluation / "execution.json")
    check_hashes(evaluation, summary["artifact_sha256"])
    if (summary["identity"] != fingerprint(previous) or summary["train_summary_sha256"] != file_sha256(folder / "summary.json")
            or previous["model"] != spec or previous["smoke"] or previous["source"]["inputs"] != retrieval.data.hashes
            or previous["source"]["epoch5"] != retrieval.identity["epoch5"]
            or previous["source"]["fusion"] != retrieval.fusion or previous["source"]["policy"] != retrieval.policy
            or any(previous["scoring"][key] != scoring[key] for key in ("precision", "rank_constant"))):
        raise ValueError("Evaluation and submission artifacts differ")
    winner = summary["winner"]
    depth, method = winner["depth"], winner["method"]
    receipt = {"model": spec, "retrieval": retrieval.identity, "scoring": scoring, "winner": winner,
               "evaluation_sha256": file_sha256(evaluation / "summary.json"), "runtime": runtime,
               "test_source_run": args.test_source_run}
    run_folder(output, receipt, args.resume)
    if (output / "summary.json").is_file():
        previous_submit = read_json(output / "summary.json")
        if previous_submit["identity"] != fingerprint(receipt):
            raise ValueError("Existing submission differs from the run")
        check_hashes(output, previous_submit["artifact_sha256"])
        return
    rrf, lexical, sources, source_identity = retrieval.test_sources(args, device, output, depth, previous["source"]["stage2"])
    source_checksums = [[array_digest(rows), array_digest(values)] for rows, values in sources]
    source_checksums.append([array_digest(lexical)])
    identity = fingerprint([receipt, source_identity, source_checksums])
    baseline = lgb.Booster(model_file=str(evaluation / "baseline_lambda.txt"))
    ltr = lgb.Booster(model_file=str(evaluation / "lambda_ce.txt"))
    if method == "lambda_union":
        top = predict_lambda(baseline, sources, len(retrieval.data.catalog), summary["reference_queries"],
                             retrieval.kaggle["prediction_batch"], args.cpu_threads, top_k=depth)
    model, tokenizer = load_model(spec, cache, device, args.offline)
    if tokenizer_files(tokenizer) != previous["tokenizer_sha256"]:
        raise ValueError("Selected tokenizer differs from the evaluation")
    if load_epoch(model, folder, train_summary, winner["epoch"]) != summary["checkpoint_sha256"]:
        raise ValueError("Selected checkpoint differs from the evaluation")
    scorer = scorer_for(model, tokenizer, retrieval.data.queries, retrieval, spec, device, scoring)
    scores = scorer.matrix(rrf, output / "test_rrf_logits.npz", identity)
    rows = rrf
    if method == "lambda_union":
        rows, scores = extend_pool(scorer, rrf, top, scores, output / "test_union_extra.npz", identity)
    artifact = write_test_results(output, config, retrieval, source_identity, source_checksums, identity,
                                  rows, scores, lexical, sources, baseline, ltr, winner, summary, args.cpu_threads)
    save_json(output / "summary.json", {"identity": fingerprint(receipt), "score_identity": identity,
                                         "tokenizer_sha256": previous["tokenizer_sha256"], **artifact})


def write_test_results(output, config, retrieval, source_identity, source_checksums, identity, rows, scores,
                       lexical, sources, baseline, ltr, winner, summary, threads):
    feature_builder = Features(sources, len(retrieval.data.catalog), summary["reference_queries"])
    counts = [len(items) for items in rows]
    offsets = np.r_[0, np.cumsum(counts)]
    use_union = winner["method"] == "lambda_union"
    shape = (int(offsets[-1]),) if use_union else rows.shape
    flat_features = np.empty((int(offsets[-1]), 16), dtype=np.float32)
    flat_rrf = np.empty(int(offsets[-1]), dtype=np.float64)
    flat_ltr = np.empty_like(flat_rrf)
    flat_final = np.empty_like(flat_rrf)
    rankings = []
    batch = retrieval.kaggle["prediction_batch"]
    for start in range(0, len(rows), batch):
        end = min(start + batch, len(rows))
        _, x = feature_builder.batch(np.arange(start, end), rows[start:end])
        span = slice(offsets[start], offsets[end])
        original = rrf_values(rows[start:end], sources[0][0][start:end], lexical[start:end], retrieval.fusion)
        flat_features[span] = np.concatenate(x)
        flat_rrf[span] = np.concatenate(original)
        flat_ltr[span] = np.concatenate(predict_ltr(baseline, x, threads))
        result = predict_ltr(ltr, append_logits(x, scores[start:end]), threads)
        flat_final[span] = np.concatenate(result)
        if winner["method"] in ("lambda_ce", "lambda_union"):
            rankings.extend(ranked_ltr(rows[start:end], result))
        else:
            rankings.extend(order_fusion(items, values, prior, winner["method"], winner["weight"],
                                         config["scoring"]["rank_constant"])[:10]
                            for items, values, prior in zip(rows[start:end], scores[start:end], original, strict=True))
    arrays = {
        "rows": np.concatenate(rows) if use_union else rows, "offsets": offsets,
        "logits": np.concatenate(scores) if use_union else scores,
        "rrf_scores": flat_rrf.reshape(shape), "lambda_scores": flat_ltr.reshape(shape),
        "lambda_features": flat_features.reshape((*shape, 16)),
        "completed": len(rows), "identity": identity,
        "catalog_ids": np.asarray(retrieval.data.catalog_ids), "query_ids": np.asarray(retrieval.data.query_ids),
    }
    arrays["lambda_ce_scores"] = flat_final.reshape(shape)
    scores_path = output / "test_scores.npz"
    atomic_npz(scores_path, **arrays)
    csv = output / "modernbert_submission.csv"
    tmp = csv.with_suffix(".tmp.csv")
    tmp.unlink(missing_ok=True)
    validation = write_submission(tmp, retrieval.data.query_ids, retrieval.data.catalog_ids, np.stack(rankings))
    tmp.replace(csv)
    return {"status": "complete", "queries": len(rows), "pairs": int(offsets[-1]), "winner": winner,
            "improves_over_lambda": summary["confirmation"]["improves_over_lambda"], "validation": validation,
            "checkpoint_sha256": summary["checkpoint_sha256"], "source_identity": source_identity,
            "source_array_sha256": source_checksums,
            "artifact_sha256": {p.name: file_sha256(p) for p in (scores_path, csv)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("mine", "benchmark", "train", "evaluate", "submit"))
    parser.add_argument("--config", default="configs/modernbert_finetune.json")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--mining-run")
    parser.add_argument("--mine-limit", type=int, help="Profile mining on this many queries against the full catalog")
    parser.add_argument("--train-run")
    parser.add_argument("--eval-run")
    parser.add_argument("--test-source-run", help="Reuse a completed matching hybrid Kaggle --variant both run")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--precision", choices=("float32", "bfloat16"))
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--encode-batch", type=int)
    parser.add_argument("--catalog-device", choices=("gpu", "cpu"))
    parser.add_argument("--contriever-cache-dir")
    microbatch = parser.add_mutually_exclusive_group()
    microbatch.add_argument("--microbatch-queries", type=int)
    microbatch.add_argument("--auto-microbatch", action="store_true",
                            help="Select the fastest fitting training microbatch with brief CUDA trials")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--reference-scores", help="Aligned external FP32 NPZ with query_ids, rows and scores")
    parser.add_argument("--include-union", action="store_true")
    parser.add_argument("--max-test-pairs", type=int, help="Candidate-depth budget during selection")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    required = {"benchmark": ("mining_run",), "train": ("mining_run",), "evaluate": ("train_run",),
                "submit": ("train_run", "eval_run")}
    if any(not getattr(args, key) for key in required.get(args.mode, ())):
        parser.error(f"{args.mode} requires " + " and ".join("--" + key.replace("_", "-")
                                                            for key in required[args.mode]))
    if args.smoke and args.mode == "submit" or args.resume and args.mode == "benchmark":
        parser.error("submit uses the full test set and benchmark always starts a new run")
    if args.mine_limit is not None and (args.mode != "mine" or args.smoke):
        parser.error("--mine-limit is a separate mining pilot using the full catalog")
    if any(value is not None and value < 1 for value in
           (args.cpu_threads, args.encode_batch, args.microbatch_queries, args.batch_size, args.max_test_pairs,
            args.mine_limit)):
        parser.error("Batch sizes, threads and pair budget must be positive")
    device = torch.device(args.device)
    if (device.type not in ("cpu", "cuda") or device.type == "cuda" and not torch.cuda.is_available()
            or device.type == "cpu" and args.catalog_device == "gpu"):
        parser.error("Choose an available CPU/CUDA device and compatible catalog placement")
    if args.auto_microbatch and (args.mode != "train" or device.type != "cuda"):
        parser.error("--auto-microbatch requires train on CUDA")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    if args.offline:
        # Contriever uses the shared Transformers loader without an offline argument.
        import huggingface_hub.constants
        huggingface_hub.constants.HF_HUB_OFFLINE = True
    os.environ["DISABLE_SAFETENSORS_CONVERSION"] = "true"
    config = settings_for(read_json(resolve(args.config)), args)
    device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    runtime = {"device": str(device), "name": device_name, "torch": str(torch.__version__),
               "transformers": transformers.__version__, "threads": args.cpu_threads}
    seed_runtime(config["seed"], args.cpu_threads)
    verify_originals()
    output = run_directory(args.run_id)
    retrieval = Retrieval(config)
    log("modernbert_inputs_verified", mode=args.mode, catalog=len(retrieval.data.catalog),
        train_queries=len(retrieval.train), development_queries=len(retrieval.valid))
    if args.encode_batch:
        retrieval.stage1["evaluation"]["encode_batch"] = args.encode_batch
    if args.contriever_cache_dir:
        retrieval.stage1["cache_dir"] = args.contriever_cache_dir
    with lock_run(output):
        if args.mode == "mine":
            retrieval.mine(config, args, device, output, runtime)
        else:
            spec, cache = model_settings(config)
            actions = {"train": train, "evaluate": evaluate, "submit": submit, "benchmark": benchmark}
            actions[args.mode](config, args, retrieval, spec, cache, device, output, runtime)
