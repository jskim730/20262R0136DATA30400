"""Reuse pinned RRF candidates and score resumable query shards."""

from dataclasses import dataclass
from functools import lru_cache
from multiprocessing import get_context
from multiprocessing.connection import wait
import json
from time import perf_counter

import numpy as np
import torch

from .category_hierarchy import seed_runtime
from .contriever_maxsim_data import fingerprint
from .contriever_maxsim_training import log
from .document_expansion_inputs import PairEncoder, record_profile, review_bundles
from .encoder_data import file_sha256, product_text, query_texts
from .maxsim_experiment import atomic_npz
from .modernbert_candidates import save_json, valid_rows
from .modernbert_experiment import load_epoch, tokenizer_files
from .modernbert_training import amp, array_digest, load_model
from .reranker_zero_shot import score_block as legacy_score_block
from .review_memory import read_json, read_ranking_csv, resolve
from .overlap_split import review_orders
from .submission_postprocess import checked_file


TRAIN_NEGATIVE_DEPTH = 50


@dataclass
class Cohort:
    indices: np.ndarray
    rows: np.ndarray
    baseline: np.ndarray | None
    source: str
    present: dict
    fit: np.ndarray


def subset(data, positions):
    return Cohort(data.indices[positions], data.rows[positions],
                  None if data.baseline is None else data.baseline[positions], data.source,
                  {rate: mask[positions] for rate, mask in data.present.items()}, data.fit[positions])


def train_cohort(cfg, retrieval, smoke, mining_run=None):
    indices, negatives, mining_sha = retrieval.load_mining(
        cfg["base"], resolve(mining_run or cfg["mining_run"]), smoke)
    depth = min(TRAIN_NEGATIVE_DEPTH, cfg["smoke_depth"] - 1) if smoke else TRAIN_NEGATIVE_DEPTH
    rows = np.column_stack((retrieval.gold[indices], negatives[:, :depth])).astype(np.int32, copy=False)
    if not valid_rows(rows, len(indices), 1 + depth, len(retrieval.data.catalog)):
        raise ValueError("Invalid training candidates: expected own gold followed by distinct mining negatives")
    source = fingerprint(["train", mining_sha, array_digest(indices), array_digest(rows)])
    return Cohort(indices, rows, None, source, {}, np.zeros(len(rows), bool)), mining_sha


def write_train_negatives(score_path, output):
    with np.load(score_path, allow_pickle=False) as saved:
        rows, scores = saved["rows"], saved["scores"]
        negative_order = np.argsort(-scores[:, 1:], axis=1, kind="stable")[:, :10]
        negative_rows = np.take_along_axis(rows[:, 1:], negative_order, axis=1)
        atomic_npz(output, query_rows=saved["query_rows"], rows=negative_rows)
    top = np.argsort(-scores, axis=1, kind="stable")[:, :10]
    hits = np.any(top == 0, axis=1)
    return {"queries": len(rows), "depth": rows.shape[1], "negative_depth": negative_rows.shape[1],
            "gold_forced": True, "gold_hits_at_10": int(hits.sum()), "in_sample_recall_at_10": float(hits.mean()),
            "mean_top10_negatives": float(top.shape[1] - hits.mean())}


def stage2_test_cohort(cfg, retrieval, smoke):
    folder = resolve(cfg["stage2_test_run"])
    summary = read_json(folder / "summary.json")
    if (summary["schema"] != 1 or summary["status"] != "complete"
            or summary["retrieval"] != retrieval.identity or summary["stage2_rrf"] != cfg["stage2_rrf"]
            or summary["depth"] != cfg["probe"]["depth"] or summary["queries"] != len(retrieval.data.query_ids)):
        raise ValueError("Stage 2 test candidate receipt differs from the requested inputs or policy")
    path = checked_file(folder, summary, "test_candidates.npz")
    with np.load(path, allow_pickle=False) as saved:
        rows = saved["rows"]
        if (saved["query_ids"].tolist() != retrieval.data.query_ids
                or saved["catalog_ids"].tolist() != retrieval.data.catalog_ids
                or not valid_rows(rows, summary["queries"], summary["depth"], len(retrieval.data.catalog))):
            raise ValueError("Stage 2 test candidates differ from the pinned query or catalog order")
    if smoke:
        rows = rows[:24, :cfg["smoke_depth"]]
    source = fingerprint([summary["stage2_rrf"], summary["artifact_sha256"][path.name], smoke])
    return Cohort(np.arange(len(rows)), rows, None, source, {}, np.zeros(len(rows), bool))


def verify_archived_test(cfg, retrieval, summary, rows, baseline, run_identity):
    """Authenticate a historical candidate export against its original baseline CSV."""
    data = retrieval.direct_test_data(False)
    probe = read_json(resolve(cfg["probe_run"]) / "summary.json")
    csv = resolve(cfg["archived_test_baseline_csv"])
    csv_sha = file_sha256(csv)
    if (summary["epoch"] != 2 or summary["identity"] != run_identity
            or summary["checkpoint_sha256"] != probe["checkpoint_sha256"]
            or summary["tokenizer_sha256"] != probe["tokenizer_sha256"]
            or summary["queries"] != len(data.query_ids) or summary["depth"] != cfg["probe"]["depth"]
            or summary["pairs"] != rows.size
            or not valid_rows(rows, len(data.query_ids), summary["depth"], len(data.catalog_ids))
            or csv_sha != summary["artifact_sha256"][summary["csv"]]):
        raise ValueError("Archived test candidates differ from the recorded baseline run")
    position = {item: i for i, item in enumerate(data.catalog_ids)}
    expected = read_ranking_csv(csv, data.query_ids, position)
    order = np.argsort(-baseline, axis=1, kind="stable")[:, :10]
    if not np.array_equal(np.take_along_axis(rows, order, axis=1), expected):
        raise ValueError("Archived test scores do not reproduce the recorded baseline ranking")
    return csv_sha


def cohort(cfg, retrieval, kind, smoke):
    if kind == "test":
        if "stage2_test_run" in cfg:
            return stage2_test_cohort(cfg, retrieval, smoke)
        folder = resolve(cfg["test_candidate_run"])
        summary = read_json(folder / "summary.json")
        candidate = checked_file(folder, summary, "test_candidates.npz")
        with np.load(candidate, allow_pickle=False) as saved:
            rows = saved["rows"]
            if (summary["status"] != "complete"
                    or ("identity" in saved and summary["identity"] != saved["identity"].item())
                    or saved["catalog_ids"].tolist() != retrieval.data.catalog_ids
                    or saved["query_ids"].tolist() != retrieval.data.query_ids):
                raise ValueError("Test candidate order or receipt mismatch")
        archived = "archived_test_baseline_csv" in cfg
        if not smoke and not archived:
            _, verified, _ = retrieval.load_test_candidate_run(folder, 200, False)
            if not np.array_equal(rows, verified):
                raise ValueError("Test candidates differ from the verified retrieval run")
        with np.load(checked_file(folder, summary, "test_epoch_02_logits.npz"), allow_pickle=False) as saved:
            baseline = saved["scores"]
            if (baseline.shape != rows.shape or not np.isfinite(baseline).all()
                    or int(saved["completed"]) != len(rows)):
                raise ValueError("Baseline test scores are incomplete")
            source_files = [summary["artifact_sha256"][candidate.name],
                            summary["artifact_sha256"]["test_epoch_02_logits.npz"]]
            if archived:
                csv_sha = verify_archived_test(cfg, retrieval, summary, rows, baseline, saved["identity"].item())
                source_files.extend(["archived_baseline_csv", csv_sha])
        indices = np.arange(len(rows))
        if smoke:
            indices = indices[:24]
            rows = rows[:24, :cfg["smoke_depth"]]
            baseline = baseline[:24, :cfg["smoke_depth"]]
        source = fingerprint(source_files)
        result = Cohort(indices, rows, baseline, source, {}, np.zeros(len(indices), bool))
    else:
        stage2 = cfg.get("stage2_rrf")
        original_probe = resolve(cfg["probe_run"])
        original_summary = read_json(original_probe / "summary.json")
        probe = resolve(cfg["stage2_probe_run"]) if stage2 else original_probe
        summary = read_json(probe / "summary.json")
        receipt = read_json(probe / "execution.json")
        if receipt.get("stage2_rrf") != stage2 or (stage2 and (
                summary["epoch"] != original_summary["epoch"]
                or summary["checkpoint_sha256"] != original_summary["checkpoint_sha256"]
                or summary["tokenizer_sha256"] != original_summary["tokenizer_sha256"])):
            raise ValueError("Probe uses a different RRF policy or epoch 2 baseline")
        candidate = checked_file(probe, summary, "probe_candidates.npz")
        with np.load(candidate, allow_pickle=False) as saved:
            natural_rows, ids, chosen = saved["rows"], saved["query_rows"], saved["probe_reviews"]
            if (receipt["mode"] != "score-overlap-probes" or receipt["retrieval"] != retrieval.identity
                    or fingerprint(receipt) != summary["identity"] or saved["identity"].item() != summary["identity"]
                    or summary["status"] != "complete" or not np.array_equal(ids, retrieval.valid)
                    or not np.array_equal(chosen, review_orders(len(retrieval.gold), cfg["probe"]["seed"])[ids, :3])):
                raise ValueError("Development candidates do not match the pinned probe")
        fusion = resolve(cfg["fusion_run"])
        fusion_summary = read_json(fusion / "summary.json")
        mask_file = checked_file(fusion, fusion_summary, "fusion.npz")
        if fusion_summary["score_identity"] != original_summary["identity"]:
            raise ValueError("Overlap masks do not match the original probe run")
        with np.load(mask_file, allow_pickle=False) as saved:
            indices = saved["query_rows"]
            present = {str(rate): saved[f"present_{round(rate*100)}"] for rate in cfg["probe"]["overlap_rates"]}
            if (not np.array_equal(np.sort(indices), ids)
                    or not np.array_equal(saved["gold"], retrieval.gold[indices])):
                raise ValueError("Overlap masks and held-out development IDs differ")
        fit = np.arange(len(indices)) < fusion_summary["fit_queries"]
        order = np.searchsorted(ids, indices)
        source = [file_sha256(candidate), file_sha256(mask_file)]
        if kind == "probe":
            logits = checked_file(probe, summary, f"probe_epoch_{summary['epoch']:02d}_logits.npz")
            with np.load(logits, allow_pickle=False) as saved:
                baseline = saved["scores"][order]
                if (int(saved["completed"]) != len(ids) or baseline.shape != natural_rows.shape
                        or not np.isfinite(baseline).all()):
                    raise ValueError("Baseline probe logits are incomplete")
            rows = natural_rows[order]
            source.append(file_sha256(logits))
        elif stage2:
            folder = resolve(cfg["stage2_five_run"])
            summary = read_json(folder / "summary.json")
            if summary.get("stage2_rrf") != stage2 or summary["source"]["stage2"] != stage2["stage2_sha256"]:
                raise ValueError("Five-review snapshot uses a different Stage 2 RRF policy")
            rows, provenance = retrieval.load_development_rrf(folder, cfg["probe"]["depth"])
            rows = rows[order]
            baseline = np.full(rows.shape, np.nan, dtype=np.float32)
            source = [file_sha256(mask_file), provenance]
        else:
            folder = resolve(cfg["probe"]["cohort_run"])
            summary = read_json(folder / "summary.json")
            candidate = checked_file(folder, summary, "rrf_rows.npz")
            with np.load(candidate, allow_pickle=False) as saved:
                lookup = {int(q): i for i, q in enumerate(saved["query_rows"])}
                rows = saved["rows"][[lookup[int(q)] for q in indices]]
            if summary["retrieval"] != retrieval.identity:
                raise ValueError("Five-review RRF cache has different retrieval inputs")
            baseline = np.full(rows.shape, np.nan, dtype=np.float32)
            baseline_run = resolve(cfg["five_review_baseline"])
            execution = read_json(baseline_run / "execution.json")
            baseline_summary = read_json(baseline_run / "summary.json")
            if execution["source"]["rrf_rows.npz"] != file_sha256(candidate):
                raise ValueError("Five-review baseline uses different candidates")
            logits = checked_file(baseline_run, baseline_summary, "initial_scores.npz")
            position = {int(q): i for i, q in enumerate(indices)}
            with np.load(logits, allow_pickle=False) as saved:
                baseline[[position[q] for q in execution["query_rows"]]] = saved["scores"]
            source.extend((file_sha256(candidate), file_sha256(logits)))
        if smoke:
            keep = np.r_[np.flatnonzero(fit)[:12], np.flatnonzero(~fit)[:12]]
            indices, fit = indices[keep], fit[keep]
            rows, baseline = rows[keep, :cfg["smoke_depth"]], baseline[keep, :cfg["smoke_depth"]]
            present = {rate: mask[keep] for rate, mask in present.items()}
        result = Cohort(indices, rows, baseline, fingerprint(source), present, fit)
    if not valid_rows(result.rows, len(result.indices), cfg["smoke_depth"] if smoke else 200,
                      len(retrieval.data.catalog)):
        raise ValueError("Candidate pool has an unexpected depth, duplicate or invalid rows")
    return result


def attachment_plan(row, indices, items, bank, orders, bundles_for, kind, attach, full_review,
                    diagnostic_column, wrong_owners):
    variants = {"base": [], "extra": [], "full": [], "bare": [], "wrong": []}
    for column, item in enumerate(items.tolist()):
        owner = int(bank[item])
        bare = (int(row), item, indices, -1, ())
        if not attach or owner == -1:
            variants["base"].append((column, (bare,)))
            continue
        reference_owner = owner if owner >= 0 else -2 - owner
        if kind == "probe":
            with_ref = (int(row), item, indices, reference_owner, tuple(orders[reference_owner, 3:]))
            if owner >= 0:
                variants["base"].append((column, (with_ref,)))
            else:
                variants["base"].append((column, (bare,)))
                variants["extra"].append((column, (with_ref,)))
            if wrong_owners is not None and wrong_owners[reference_owner] >= 0:
                donor = int(wrong_owners[reference_owner])
                variants["wrong"].append((column, ((int(row), item, indices, donor, tuple(orders[donor, 3:])),)))
        else:
            if owner < 0:
                raise ValueError("Five-review bank contains an invalid owner")
            bundles = bundles_for(item)
            specs = tuple((int(row), item, indices, owner, bundle) for bundle in bundles)
            variants["base"].append((column, specs))
            if full_review:
                variants["full"].append((column, ((int(row), item, indices, owner, tuple(range(5))),)))
        if diagnostic_column == column or (wrong_owners is not None and wrong_owners[reference_owner] >= 0):
            variants["bare"].append((column, (bare,)))
    return variants


def score_block(model, encoder, device, settings, specs, profile, gold):
    encoded = []
    for spec, (tokens, segments) in zip(specs, encoder.encode(specs), strict=True):
        encoded.append(tokens)
        label = "unlabeled" if gold is None else ("positive" if gold[spec[0]] == spec[1] else "negative")
        record_profile(profile, [(label, len(spec[-1]), segments)])
    scores = np.empty(len(specs), dtype=np.float32)
    order = np.argsort([len(x["input_ids"]) for x in encoded], kind="stable")
    with torch.inference_mode(), amp(device, settings["precision"]):
        for start in range(0, len(order), settings["batch_size"]):
            batch = order[start:start+settings["batch_size"]]
            if not len(batch):
                continue
            tensors = encoder.tokenizer.pad([encoded[i] for i in batch], padding=True, return_tensors="pt").to(device)
            values = model(**tensors).logits
            if values.shape != (len(batch), 1):
                raise ValueError("Expected one scalar score per pair")
            scores[batch] = values[:, 0].float().cpu().numpy()
    if not np.isfinite(scores).all():
        raise ValueError("A scoring batch returned nonfinite values")
    return scores


def attachment_bank(retrieval, kind):
    bank = np.full(len(retrieval.data.catalog), -1, dtype=np.int32)
    if kind == "train":
        return bank
    permitted = np.arange(len(retrieval.gold)) if kind == "test" else retrieval.train
    bank[retrieval.gold[permitted]] = permitted
    if kind == "probe":
        bank[retrieval.gold[retrieval.valid]] = -2 - retrieval.valid
    return bank


def score_shard(job, indices, rows, diagnostic, reference_rows, query_rows, catalog, catalog_ids, fields,
                bank, gold, path, device_name, replacement=None):
    device = torch.device(device_name)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)
    amp(device, job["settings"]["precision"])
    count = len(rows)
    identity = fingerprint([job["identity"], array_digest(indices), array_digest(rows), job["weight_sha"]])
    names = ("base", "extra", "full", "bare", "wrong")
    values = {name: np.full(rows.shape, np.nan, dtype=np.float32) for name in names}
    replace_mask = None
    if replacement is not None:
        inherited, replace_mask = replacement
        values["base"][~replace_mask] = inherited[~replace_mask]
    done, seconds, pairs, profile = 0, 0., 0, {}
    allocated, reserved = 0, 0
    if path.is_file():
        with np.load(path, allow_pickle=False) as saved:
            done, seconds, pairs = int(saved["completed"]), float(saved["seconds"]), int(saved["pairs"])
            allocated, reserved = int(saved["allocated"]), int(saved["reserved"])
            if (saved["identity"].item() != identity or not 0 <= done <= count
                    or any(saved[name].shape != rows.shape or saved[name].dtype != np.float32 for name in names)
                    or not np.isfinite(saved["base"][:done]).all()):
                raise ValueError(f"Invalid score checkpoint {path.name}")
            values = {name: saved[name] for name in names}
            profile = json.loads(saved["profile"].item())
        if done == count:
            return
    seed_runtime(job["seed"], job["threads"])
    model, tokenizer = load_model(job["spec"], job["cache"], device, job["offline"])
    if tokenizer_files(tokenizer) != job["tokenizer_sha"]:
        raise ValueError("Scoring tokenizer differs from training")
    if load_epoch(model, job["train_path"], job["train_summary"], job["epoch"]) != job["weight_sha"]:
        raise ValueError("Scoring weights differ from the checkpoint receipt")
    encoder = PairEncoder(tokenizer, query_rows, catalog, fields, reference_rows, job["spec"]["max_length"],
                          job["review_limit"], job["dates"])
    orders = review_orders(len(reference_rows), job["probe_seed"]) if job["kind"] == "probe" else None
    bundles_for = lru_cache(maxsize=None)(lambda item: review_bundles(catalog_ids[item], job["seed"]))
    wrong_owners = job["wrong_owners"]
    legacy = job["arm"] == "B0"
    settings = job["settings"]
    last = done
    for start in range(done, count, settings["query_block"]):
        end = min(start+settings["query_block"], count)
        started = perf_counter()
        work = {name: [] for name in names}
        for at in range(start, end):
            q = indices[at]
            q_reviews = tuple(orders[q, :3]) if orders is not None else tuple(range(5))
            if replace_mask is not None:
                for column in np.flatnonzero(replace_mask[at]):
                    bare = (int(q), int(rows[at, column]), q_reviews, -1, ())
                    work["base"].append((at, column, (bare,)))
                continue
            plans = attachment_plan(q, q_reviews, rows[at], bank, orders, bundles_for, job["kind"], job["attach"],
                                    job["full_review"], diagnostic[at], wrong_owners)
            for name in names:
                work[name].extend((at, column, specs) for column, specs in plans[name])
        for name, slots in work.items():
            flat = [spec for _, _, specs in slots for spec in specs]
            if legacy and flat:
                queries = query_texts([{"reviews": [query_rows[q]["reviews"][i] for i in reviews]}
                                       for q, _, reviews, _, _ in flat], "concat")
                products = [product_text(catalog[item], fields) for _, item, *_ in flat]
                with amp(device, settings["precision"]):
                    logits = legacy_score_block(model, tokenizer, queries, products, job["spec"]["max_length"],
                                                settings["batch_size"], device)
            else:
                logits = score_block(model, encoder, device, settings, flat, profile, gold)
            first = 0
            for at, column, specs in slots:
                stop = first + len(specs)
                values[name][at, column] = np.mean(logits[first:stop], dtype=np.float64)
                first = stop
            pairs += len(flat)
        seconds += perf_counter() - started
        if end == count or end - last >= settings["save_every_queries"]:
            if device.type == "cuda":
                allocated = max(allocated, torch.cuda.max_memory_allocated(device))
                reserved = max(reserved, torch.cuda.max_memory_reserved(device))
            atomic_npz(path, **values, completed=end, seconds=seconds, pairs=pairs, allocated=allocated,
                       reserved=reserved, identity=identity, profile=json.dumps(profile))
            last = end
            log("document_expansion_scoring", file=path.name, rows=end, total=count, pairs=pairs, seconds=seconds)


def score_all(job, cohort, retrieval, output, devices, replacement=None):
    n = len(cohort.indices)
    if len(devices) > n:
        raise ValueError("Need one scoring row per GPU")
    bank = attachment_bank(retrieval, job["kind"])
    dataset = retrieval.data
    is_test = job["kind"] == "test"
    sources = (dataset.train, dataset.queries if is_test else dataset.train, dataset.catalog, dataset.catalog_ids,
               retrieval.stage1["product_fields"], bank, None if is_test else retrieval.gold)
    diagnostic = np.full(n, -1, dtype=np.int32)
    if job["kind"] in ("probe", "test") and job["attach"] and cohort.baseline is not None:
        order = np.argsort(-cohort.baseline, axis=1, kind="stable")[:, :2]
        top = cohort.rows[np.arange(n), order[:, 0]]
        pair = np.take_along_axis(cohort.baseline, order, axis=1)
        use = (pair[:, 0]-pair[:, 1] >= job["transition_margin"]) & (bank[top] != -1)
        diagnostic[use] = order[use, 0]
    ctx = get_context("spawn")
    workers, parts = [], []
    for shard, (positions, device) in enumerate(zip(np.array_split(np.arange(n), len(devices)), devices, strict=True)):
        path = output / f"shard_{shard:02d}.npz"
        indices, rows = cohort.indices[positions], cohort.rows[positions]
        replacements = None if replacement is None else tuple(values[positions] for values in replacement)
        args = (job, indices, rows, diagnostic[positions], *sources, path, device, replacements)
        parts.append((positions, path))
        if len(devices) == 1:
            score_shard(*args)
        else:
            workers.append(ctx.Process(target=score_shard, args=args, name=f"docexp-{shard}"))
    started = []
    try:
        for worker in workers:
            worker.start()
            started.append(worker)
        pending = {worker.sentinel: worker for worker in started}
        while pending:
            for sentinel in wait(list(pending)):
                worker = pending.pop(sentinel)
                worker.join()
                if worker.exitcode:
                    raise RuntimeError(f"{worker.name} failed with exit code {worker.exitcode}")
    finally:
        for worker in started:
            if worker.is_alive():
                worker.terminate()
            worker.join()
    base = np.empty(cohort.rows.shape, dtype=np.float32)
    sparse = {"extra": [], "full": [], "bare": [], "wrong": []}
    times, pairs, profiles = [], 0, []
    for positions, path in parts:
        with np.load(path, allow_pickle=False) as saved:
            expected = fingerprint([job["identity"], array_digest(cohort.indices[positions]),
                                    array_digest(cohort.rows[positions]), job["weight_sha"]])
            if (saved["identity"].item() != expected or int(saved["completed"]) != len(positions)
                    or not np.isfinite(saved["base"]).all()):
                raise ValueError(f"Incomplete shard {path.name}")
            base[positions] = saved["base"]
            for name in sparse:
                i, j = np.where(np.isfinite(saved[name]))
                sparse[name].append((positions[i], j, saved[name][i, j]))
            times.append(float(saved["seconds"]))
            pairs += int(saved["pairs"])
            profiles.append({"shard": path.name, "peak_allocated_bytes": int(saved["allocated"]),
                             "peak_reserved_bytes": int(saved["reserved"]), "input_profile": json.loads(saved["profile"].item())})
    owners = bank[cohort.rows]
    expected_extra = int((owners < -1).sum()) if job["attach"] and job["kind"] == "probe" else 0
    expected_full = int((owners >= 0).sum()) if job["attach"] and job["full_review"] else 0
    for name, count in (("extra", expected_extra), ("full", expected_full)):
        if sum(len(q) for q, _, _ in sparse[name]) != count:
            raise ValueError(f"Missing or unexpected {name} scores")
    arrays = {"rows": cohort.rows, "query_rows": cohort.indices, "scores": base}
    for name, parts in sparse.items():
        for suffix, values in zip(("query", "column", "scores"), zip(*parts, strict=True), strict=True):
            arrays[f"{name}_{suffix}"] = np.concatenate(values)
    if job["kind"] == "train" and (pairs != cohort.rows.size or any(arrays[f"{name}_query"].size for name in sparse)):
        raise ValueError("Training scoring must emit exactly one unexpanded score per pair")
    if replacement is not None:
        inherited, mask = replacement
        if pairs != mask.sum() or not np.array_equal(base[~mask], inherited[~mask]):
            raise ValueError("Sparse teacher scoring must preserve every unreplaced score")
    atomic_npz(output / "scores.npz", **arrays)
    return {"pairs": pairs, "seconds": max(times), "pairs_per_second": pairs/max(times), "shards": profiles}
