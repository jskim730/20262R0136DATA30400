"""Prepare, score and compare a fixed 500-query QQ Top-30 test pilot."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory, gettempdir
from time import perf_counter
from types import SimpleNamespace
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from ..common.io import atomic_npz, check_hashes, file_sha256, fingerprint, read_json, resolve, save_json, verify_originals
from ..common.runs import lock_run, log, seed_runtime
from .column_norm import column_penalty, top_ten


ROTATIONS = 5
TOP_DEPTH = 30
CENTER_REFS = 16
LEXICAL_DEPTH = 64
SEED = 42


def pack_reviews(pairs, path):
    tokens = [review for row in pairs.tokens for review in row]
    offsets = np.r_[0, np.cumsum([len(review) for review in tokens], dtype=np.int64)]
    atomic_npz(path, ids=np.concatenate([np.asarray(review, dtype=np.int32) for review in tokens]), offsets=offsets)


def prepare(folder, archive, *, full=False):
    from transformers import AutoTokenizer

    from ..common.paths import PROJECT_ROOT
    from ..common.submission import write_submission
    from ..reranker.candidates import Retrieval
    from ..reranker.expansion import config_at
    from ..reranker.expansion_evaluation import Evidence, fusion_inputs
    from ..reranker.overlap_split import review_orders
    from ..reranker.query_eval_scoring import ProbePairs
    from ..reranker.test_expansion import load_expansion, read_part
    from ..retrieval.stage2_rrf import load_policy
    from .calibration import METHOD, frozen_logistic, fused, test_evidence
    from .query_propagation import top_lexical

    if folder.exists() or archive.exists():
        raise FileExistsError("Choose new paths for the pilot plan and Colab archive")
    originals = verify_originals()
    options = read_json(resolve("configs/final_submission.json"))
    record = read_json(resolve(options["result_record"]))
    reference = record["submissions"][options["result_id"]]
    cfg = config_at(options["document_expansion_config"])
    cfg["stage2_rrf"] = load_policy(options["stage2_rrf_config"])
    seed_runtime(SEED, 4)
    retrieval = Retrieval(cfg["base"])
    base, wide, tail, base_cfg, tail_cfg = load_expansion(cfg, retrieval, SimpleNamespace(**options))
    if (wide.rows.shape != (record["queries"], 500)
            or wide.source != record["score_inputs"]["top500_candidate_source"]):
        raise ValueError("The candidate pool differs from the archived Top-500")
    head, h_receipt, h_sha = read_part(options["base_scores"], base_cfg, base, retrieval)
    extra, t_receipt, t_sha = read_part(options["tail_scores"], tail_cfg, tail, retrieval)
    if ((h_sha, t_sha) != tuple(record["score_inputs"][key]["sha256"] for key in ("top200", "201_500"))
            or any(receipt["checkpoint_sha256"] != record["checkpoint_sha256"]
                   for receipt in (h_receipt, t_receipt))):
        raise ValueError("The archived R2_FULL scores differ")
    calibration_folder = resolve(options["calibration_run"])
    check_hashes(calibration_folder, {"r2full_dev.json": options["calibration_sha256"]})
    base_fit, ce_t, fusion_t = frozen_logistic(calibration_folder)
    strength = reference["column_norm_strength"]

    log("qq_pilot_replaying_baseline", rows=len(wide.rows))
    query_ids, evidence = test_evidence(cfg, retrieval, wide)
    rows, features = fusion_inputs(wide.rows, np.concatenate((head, extra), axis=1), evidence, ce_t, METHOD)
    del head, extra, evidence
    baseline = fused(features, base_fit) / fusion_t
    size = len(retrieval.data.catalog_ids)
    _, penalty, _ = column_penalty(rows, baseline, size, 1.)
    original_top10 = top_ten(rows, baseline - strength * penalty)
    del penalty
    with TemporaryDirectory(dir=folder.parent) as temp:
        csv_path = Path(temp) / "baseline.csv"
        write_submission(csv_path, query_ids, retrieval.data.catalog_ids, original_top10)
        if file_sha256(csv_path) != reference["submission_sha256"]:
            raise ValueError("Baseline CSV does not reproduce the selected submission")

    if full:
        selected = np.arange(len(rows))
        other_mass = np.zeros(size)
        candidates, feat = rows, features
    else:
        selected = np.sort(np.random.default_rng(SEED).choice(len(rows), 500, replace=False))
        other = np.ones(len(rows), dtype=bool)
        other[selected] = False
        _, _, other_mass = column_penalty(rows[other], baseline[other], size, 1.)
        candidates, baseline, feat = rows[selected], baseline[selected], features[selected]
    del rows, features
    top = np.argsort(-baseline, axis=1, kind="stable")[:, :TOP_DEPTH]
    bare = feat[..., 2] == 0
    if not bare.any(axis=1).all():
        raise ValueError("A query has no bare candidate to align the two fusion scores")
    weight_file = resolve("runs/qq_graph_probe_20261215/weights.json")
    prev = read_json(resolve("runs/r2full_top500_qq_fusion_weights_20261215/summary.json"))
    if file_sha256(weight_file) != prev["qq_fit_sha256"]:
        raise ValueError("The QQ fit differs from the weights-only experiment")
    fit = read_json(weight_file)
    mean, scale, coef = map(np.asarray, fit["augmented"]["fusion"])
    new_t = fit["augmented"]["temperature"]
    zero_fit = (mean[:6], scale[:6], np.r_[coef[:6], coef[-1] - mean[-1]*coef[-2]/scale[-1]])
    zero = fused(feat, zero_fit) / new_t
    pivot = bare.argmax(axis=1)[:, None]
    aligned = zero - np.take_along_axis(zero - baseline, pivot, axis=1)
    replacement = np.take_along_axis(aligned, top, axis=1)
    del feat, zero, aligned, bare
    qq_slope = float(coef[-2] / scale[-1] / new_t)
    log("qq_pilot_selecting_references", queries=len(selected))

    test_rows = wide.indices[selected]
    query_records = [retrieval.data.queries[i] for i in test_rows]
    reference_records = retrieval.data.train
    n_ref = len(reference_records)
    memory = Evidence(reference_records, query_records, retrieval.gold, np.arange(n_ref), cfg["tfidf"])
    bank = memory.bank.T
    owner = np.full(size, -1, dtype=np.int32)
    owner[retrieval.gold] = np.arange(n_ref, dtype=np.int32)
    top_refs = owner[np.take_along_axis(candidates, top, axis=1)]
    positions = np.full(top.shape, -1, dtype=np.int32)
    centers = np.full((len(selected), CENTER_REFS), -1, dtype=np.int32)
    flat_refs, flat_queries = [], []
    for start in range(0, len(selected), memory.chunk):
        lexical = (memory.queries[start:start+memory.chunk] @ bank).toarray()
        for i, sims in enumerate(lexical, start):
            targets = top_refs[i]
            attached = targets >= 0
            if not attached.any():
                continue
            retrieved_refs = owner[base.rows[selected[i]]]
            shortlist = np.union1d(retrieved_refs[retrieved_refs >= 0], top_lexical(sims, LEXICAL_DEPTH))
            order = shortlist[np.argsort(-sims[shortlist], kind="stable")]
            sample = order[((np.arange(CENTER_REFS) + .5)*len(order)/CENTER_REFS).astype(int)]
            refs = np.union1d(targets[attached], sample)
            positions[i, attached] = len(flat_refs) + np.searchsorted(refs, targets[attached])
            centers[i] = len(flat_refs) + np.searchsorted(refs, sample)
            flat_refs.extend(refs)
            flat_queries.extend([i]*len(refs))
    del memory, bank, lexical

    unique_refs, mapped_refs = np.unique(flat_refs, return_inverse=True)
    encoded_rows = query_records + [reference_records[i] for i in unique_refs]
    settings = read_json(resolve("configs/reranker_zero_shot.json"))
    spec = settings["models"]["modernbert"]
    repo = "models--" + spec["id"].replace("/", "--")
    snapshot = resolve(settings["cache_dir"]) / repo / "snapshots" / spec["revision"]
    tokenizer = AutoTokenizer.from_pretrained(str(snapshot), use_fast=True, local_files_only=True)
    tokenizer_sha = file_sha256(snapshot / "tokenizer.json")
    ref_order = review_orders(n_ref, SEED)[unique_refs]
    query_order = np.stack([np.random.default_rng([SEED, 3, int(i)]).permutation(5) for i in test_rows])
    orders = np.concatenate((query_order, ref_order)).astype(np.int8)
    pairs = ProbePairs(encoded_rows, np.arange(len(encoded_rows)), orders[None],
                       np.empty((1, 0, 8), dtype=np.int32), tokenizer, spec["max_length"])
    dev_plan = read_json(resolve("runs/qq_development_eval/gpu_plan/plan.json"))
    qq = read_json(resolve("runs/qq_development_eval/colab_scores/score_summary.json"))["scoring"]
    if (dev_plan["source_sha256"] != retrieval.data.hashes["train_gold_sha256"]
            or dev_plan["training_rows"] != len(retrieval.train)
            or dev_plan["training_rows_sha256"] != fingerprint(retrieval.train.tolist())
            or qq["plan_identity"] != fingerprint(dev_plan)):
        raise ValueError("QQ development provenance differs from the test reference bank")

    with lock_run(folder), TemporaryDirectory(dir=folder.parent) as temp:
        staged = Path(temp) / folder.name
        staged.mkdir()
        pack_reviews(pairs, staged / "review_tokens.npz")
        atomic_npz(staged / "pilot_plan.npz", candidates=candidates, baseline=baseline, top=top,
                   replacement=replacement, other_mass=other_mass, centers=centers, targets=positions,
                   pair_query=np.asarray(flat_queries, dtype=np.int32),
                   pair_ref=(mapped_refs + len(selected)).astype(np.int32), orders=orders,
                   test_rows=test_rows, baseline_top10=original_top10[selected])
        if full:
            atomic_npz(staged / "submission_ids.npz", query_ids=np.asarray(query_ids),
                       catalog_ids=np.asarray(retrieval.data.catalog_ids))
        plan = {
            "schema": 1, "seed": SEED, "smoke": False, "queries": len(selected),
            "candidate_depth": 500, "top_depth": TOP_DEPTH, "centering_references": CENTER_REFS,
            "pairs": len(flat_refs), "rotations": ROTATIONS, "qq_slope": qq_slope,
            "column_strength": strength, "r2_fusion_temperature": fusion_t, "qq_fusion_temperature": new_t,
            "source_sha256": dev_plan["source_sha256"], "training_rows": dev_plan["training_rows"],
            "training_rows_sha256": dev_plan["training_rows_sha256"], "qq_checkpoint_sha256": qq["checkpoint_sha256"],
            "qq_epoch": qq["epoch"], "qq_train_identity": qq["train_identity"],
            "tokenizer_sha256": tokenizer_sha, "tokenized_max_length": spec["max_length"],
            "qq_model_id": spec["id"], "qq_model_revision": spec["revision"],
            "test_sha256": retrieval.data.hashes["test_queries_sha256"], "candidate_source": wide.source,
            "weights_sha256": prev["qq_fit_sha256"], "baseline_csv_sha256": reference["submission_sha256"],
            "original_files_verified": originals,
        }
        if full:
            plan["scope"] = "full_test"
        plan["hashes"] = {path.name: file_sha256(path) for path in staged.glob("*.npz")}
        save_json(staged / "plan.json", plan)
        with TemporaryDirectory(dir=archive.parent) as zip_temp:
            temp_archive = Path(zip_temp) / archive.name
            package(staged, temp_archive, PROJECT_ROOT, full)
            staged.rename(folder)
            temp_archive.rename(archive)
    log("qq_pilot_prepared", queries=len(selected), pairs=len(flat_refs), total_for_five=len(flat_refs)*ROTATIONS,
        archive=str(archive))


def package(staged, archive, project_root, full):
    prefix = "qq_full" if full else "qq_pilot"
    script = "scripts/qq_top30_full.py" if full else "scripts/qq_top30_pilot.py"
    with ZipFile(archive, "x", compression=ZIP_DEFLATED, compresslevel=5) as bundle:
        for path in staged.iterdir():
            bundle.write(path, prefix + "/" + path.name)
        for path in (project_root / "src/review_matching").rglob("*.py"):
            bundle.write(path, path.relative_to(project_root).as_posix())
        for name in (script, "environment/requirements-query-colab.txt"):
            bundle.write(project_root / name, name)


def load_plan(folder):
    plan = read_json(folder / "plan.json")
    if plan["schema"] != 1 or plan["rotations"] != ROTATIONS:
        raise ValueError("Unsupported pilot plan")
    check_hashes(folder, plan["hashes"])
    with np.load(folder / "pilot_plan.npz", allow_pickle=False) as data:
        arrays = dict(data.items())
    q, k, p = plan["queries"], plan["candidate_depth"], plan["pairs"]
    expected_shapes = {"candidates": (q,k), "baseline": (q,k), "top": (q,TOP_DEPTH),
                       "replacement": (q,TOP_DEPTH), "targets": (q,TOP_DEPTH), "centers": (q,CENTER_REFS),
                       "pair_query": (p,), "pair_ref": (p,), "test_rows": (q,), "baseline_top10": (q,10)}
    if any(arrays[key].shape != shape for key, shape in expected_shapes.items()):
        raise ValueError("Invalid pilot array dimensions")
    orders = arrays["orders"]
    if (p <= 0 or orders.ndim != 2 or orders.shape[1] != 5
            or not np.all(np.sort(orders, axis=1) == np.arange(5))
            or not np.all((0 <= arrays["pair_query"]) & (arrays["pair_query"] < q))
            or not np.all((q <= arrays["pair_ref"]) & (arrays["pair_ref"] < len(orders)))):
        raise ValueError("Invalid review orders or pair coordinates")
    for key in ("centers", "targets"):
        indexes = arrays[key]
        active = indexes >= 0
        if (indexes < -1).any() or (indexes >= p).any() or not np.array_equal(
            np.where(active)[0], arrays["pair_query"][indexes[active]]
        ):
            raise ValueError("Reference indexes do not match query rows")
    if not np.array_equal((arrays["targets"] >= 0).any(1), (arrays["centers"] >= 0).all(1)):
        raise ValueError("Some target queries have no centering references")
    return plan, arrays


def scores_with_qq(plan, arrays, logits):
    """Replace the Top-30 scores, then recompute item masses with other queries frozen."""
    if logits.shape != (plan["pairs"],) or not np.isfinite(logits).all():
        raise ValueError("Expected one finite logit per planned QQ pair")
    a = arrays
    has_targets = (a["targets"] >= 0)
    bias = logits[a["centers"]].mean(axis=1, dtype=np.float64)
    centered = np.where(has_targets, logits[a["targets"]] - bias[:, None], 0.)
    values = a["baseline"].copy()
    np.put_along_axis(values, a["top"], a["replacement"] + plan["qq_slope"] * centered, axis=1)
    _, penalty, _ = column_penalty(a["candidates"], values, len(a["other_mass"]), 1., a["other_mass"])
    return values - plan["column_strength"] * penalty


def apply_logits(plan, arrays, logits):
    return top_ten(arrays["candidates"], scores_with_qq(plan, arrays, logits))


def difference(a, b):
    overlap = (a[:, :, None] == b[:, None, :]).any(axis=2).sum(axis=1)
    return {"same_top1": int((a[:, 0] == b[:, 0]).sum()),
            "same_top10_set": int((overlap == 10).sum()),
            "same_top10_order": int((a == b).all(axis=1).sum()),
            "mean_shared_top10": float(overlap.mean()),
            "shared_top10_histogram": np.bincount(overlap, minlength=11).tolist()}


def compare(folder, output):
    plan, arrays = load_plan(folder)
    receipt = read_json(output / "score_summary.json")
    check_hashes(output, {"qq_scores.npz": receipt["score_sha256"]})
    if (receipt["plan_identity"] != fingerprint(plan) or receipt["qq_checkpoint_sha256"] != plan["qq_checkpoint_sha256"]
            or receipt["qq_train_identity"] != plan["qq_train_identity"]):
        raise ValueError("Score receipt has a different plan or checkpoint")
    with np.load(output / "qq_scores.npz", allow_pickle=False) as stored:
        logits = stored["logits"]
        if stored["identity"].item() != fingerprint({k: v for k, v in receipt.items() if k != "score_sha256"}):
            raise ValueError("Score identity does not match the receipt")
    if logits.shape != (ROTATIONS, plan["pairs"]) or logits.dtype != np.float32:
        raise ValueError("Incomplete QQ array, expected five rotations")
    original = arrays["baseline_top10"]
    _, penalty, _ = column_penalty(arrays["candidates"], arrays["baseline"], len(arrays["other_mass"]),
                                  1., arrays["other_mass"])
    if not np.array_equal(original, top_ten(arrays["candidates"], arrays["baseline"]-plan["column_strength"]*penalty)):
        raise ValueError("Pilot column normalization does not reproduce the baseline")
    one = apply_logits(plan, arrays, logits[0])
    five = apply_logits(plan, arrays, logits.mean(axis=0, dtype=np.float64))
    result = {"queries": len(one), "pairs_per_rotation": plan["pairs"],
              "first_vs_five": difference(one, five),
              "first_vs_r2_full": difference(one, original),
              "five_vs_r2_full": difference(five, original),
              "primary_rotation": 0, "seconds_per_rotation": receipt["seconds_per_rotation"],
              "score_sha256": receipt["score_sha256"]}
    save_json(output / "comparison.json", result)
    log("qq_pilot_compared", **result)


def scoring_checkpoint(train_run, plan):
    from ..reranker.query_eval_scoring import checkpoint

    execution, train_id, epoch, path = checkpoint(train_run, plan)
    spec = execution["model"]
    if (epoch["sha256"] != plan["qq_checkpoint_sha256"] or train_id != plan["qq_train_identity"]
            or epoch["epoch"] != plan["qq_epoch"] or execution["tokenizer_sha256"] != plan["tokenizer_sha256"]
            or spec["id"] != plan["qq_model_id"] or spec["revision"] != plan["qq_model_revision"]
            or spec["max_length"] > plan["tokenized_max_length"]):
        raise ValueError("Use the exact QQ epoch and tokenizer from the development run")
    return spec, train_id, epoch, path


def load_scorer(folder, orders, plan, args, device, verified_checkpoint):
    import torch

    from ..reranker.query_eval_scoring import ProbePairs
    from ..reranker.training import load_model

    spec, train_id, epoch, path = verified_checkpoint
    seed_runtime(SEED, 2)
    model, tokenizer = load_model(spec, args.cache_dir, device, args.offline)
    if file_sha256(Path(tokenizer.name_or_path) / "tokenizer.json") != plan["tokenizer_sha256"]:
        raise ValueError("Cached tokenizer differs")
    weights = torch.load(path, map_location="cpu", weights_only=True)
    if weights["identity"] != train_id or weights["epoch"] != epoch["epoch"]:
        raise ValueError("Incorrect checkpoint payload")
    model.load_state_dict(weights["model"])
    del weights
    model.eval()
    pairs = ProbePairs([], np.empty(0, dtype=np.int32), orders[None],
                       np.empty((1, 0, 8), dtype=np.int32), tokenizer, spec["max_length"])
    with np.load(folder / "review_tokens.npz", allow_pickle=False) as tokens:
        ids, offsets = tokens["ids"], tokens["offsets"]
    if (offsets.shape != (len(orders)*5 + 1,) or offsets[0] != 0 or offsets[-1] != len(ids)
            or (np.diff(offsets) < 0).any() or (ids < 0).any() or (ids >= len(tokenizer)).any()):
        raise ValueError("Invalid packed review tokens")
    reviews = [ids[i:min(j, i+pairs.review_budget+1)].tolist() for i,j in zip(offsets[:-1], offsets[1:], strict=True)]
    pairs.tokens = [tuple(reviews[i:i+5]) for i in range(0, len(reviews), 5)]
    return model, pairs


def score(folder, output, args):
    import torch

    from ..reranker.query_eval_scoring import score_block

    plan, a = load_plan(folder)
    verified = scoring_checkpoint(Path(args.train_run), plan)
    _, train_id, epoch, _ = verified
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Select a GPU runtime in Colab")
    if device.type == "cpu" and args.precision != "float32":
        raise ValueError("CPU scoring requires float32")
    identity = {"plan_identity": fingerprint(plan), "qq_checkpoint_sha256": epoch["sha256"],
                "qq_train_identity": train_id, "precision": args.precision, "device": args.device,
                "batch_size": args.batch_size, "max_batch_tokens": args.max_batch_tokens,
                "block_size": args.block_size}
    progress = output / "progress.npz"
    local_lock = Path(gettempdir()) / "qq-top30-pilot-locks" / fingerprint(str(output.resolve()))
    with lock_run(local_lock):
        output.mkdir(parents=True, exist_ok=True)
        if (output / "score_summary.json").exists():
            receipt = read_json(output / "score_summary.json")
            if any(receipt[k] != v for k, v in identity.items()):
                raise ValueError("Completed score folder belongs to another run")
            compare(folder, output)
            return
        values = np.full((ROTATIONS, plan["pairs"]), np.nan, dtype=np.float32)
        done, seconds = 0, np.zeros(ROTATIONS)
        if progress.exists():
            with np.load(progress, allow_pickle=False) as saved:
                done, values, seconds = int(saved["done"]), saved["logits"], saved["seconds"]
                if (saved["identity"].item() != fingerprint(identity) or not 0 <= done <= values.size
                        or values.shape != (ROTATIONS, plan["pairs"]) or values.dtype != np.float32
                        or not np.isfinite(values.ravel()[:done]).all() or seconds.shape != (ROTATIONS,)
                        or not np.isfinite(seconds).all()):
                    raise ValueError("Pilot progress belongs to another run")
        model, pairs = load_scorer(folder, a["orders"], plan, args, device, verified)
        n = plan["pairs"]
        for rotation in range(done//n, ROTATIONS):
            order = np.roll(a["orders"], -rotation, axis=1)
            for start in range(max(0, done-rotation*n), n, args.block_size):
                stop = min(start+args.block_size, n)
                started = perf_counter()
                values[rotation, start:stop] = score_block(
                    model, pairs, a["pair_query"][start:stop], a["pair_ref"][start:stop], order,
                    args.batch_size, args.max_batch_tokens, device, args.precision,
                )
                seconds[rotation] += perf_counter() - started
                atomic_npz(progress, logits=values, seconds=seconds, done=rotation*n+stop,
                           identity=fingerprint(identity))
            log("qq_pilot_rotation_done", rotation=rotation+1, pairs=n, seconds=round(seconds[rotation], 1))
        receipt = {**identity, "seconds_per_rotation": seconds.tolist()}
        atomic_npz(output / "qq_scores.npz", logits=values, identity=fingerprint(receipt))
        save_json(output / "score_summary.json", {**receipt, "score_sha256": file_sha256(output / "qq_scores.npz")})
        compare(folder, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--archive", required=True)
    for mode in ("score", "compare"):
        p = sub.add_parser(mode)
        p.add_argument("--output", required=True)
        if mode == "score":
            p.add_argument("--train-run", required=True)
            p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
            p.add_argument("--precision", choices=["float16", "float32"], default="float16")
            p.add_argument("--cache-dir", default="cache/huggingface/hub")
            p.add_argument("--batch-size", type=int, default=16)
            p.add_argument("--max-batch-tokens", type=int, default=8192)
            p.add_argument("--block-size", type=int, default=2048)
            p.add_argument("--offline", action="store_true")
    for p in (prep, *[sub.choices[key] for key in ("score", "compare")]):
        p.add_argument("--plan", required=True)
    args = parser.parse_args()
    folder = resolve(args.plan)
    if args.mode == "prepare":
        prepare(folder, resolve(args.archive))
    elif args.mode == "score":
        if min(args.block_size, args.max_batch_tokens, args.batch_size) < 1:
            parser.error("Scoring sizes must be positive")
        score(folder, resolve(args.output), args)
    else:
        compare(folder, resolve(args.output))

