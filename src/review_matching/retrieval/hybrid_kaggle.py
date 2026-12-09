"""Fit the candidate-stage LambdaMART manifest and cache full-test Contriever/BM25 rankings.

`fit` also extracts the Stage 2 Contriever weights used by the Stage 2 RRF. `generate` writes the
epoch 5, epoch 8 and Stage 2 MaxSim test rankings that the Top-200/Top-500 candidate snapshots read."""

import argparse
import os
from pathlib import PurePosixPath
from types import SimpleNamespace

import numpy as np
import tarfile
import torch

from ..common.io import check_hashes, file_sha256, fingerprint, read_json, resolve, verify_originals, write_json
from ..common.runs import log, run_directory, seed_runtime
from ..common.submission import write_submission
from ..data.split import stratified_split
from .archives import load_contriever_data, load_stage1, rank_maxsim
from .hybrid import hybrid_candidates, rank_bm25
from .hybrid_evaluation import archived_validation, lambda_parameters, score_features
from .stage2_training import initial_weights, model_contract


MODEL = "lambda.txt"


FIT = "lambda_fit.json"


def load_member(archive_path, name):
    payload = None
    with tarfile.open(archive_path, "r|*") as archive:
        for member in archive:
            if member.isfile() and PurePosixPath(member.name).name == name:
                if payload is not None:
                    raise ValueError(f"Duplicate checkpoint named {name}")
                with archive.extractfile(member) as stream:
                    payload = stream.read()
    if payload is None:
        raise ValueError(f"Missing checkpoint named {name}")
    return payload


def popularity_counts(sources, catalog_size):
    return [np.bincount(rows[:, :100].ravel(), minlength=catalog_size) for rows, _ in sources]


def fit_lambda(config, hybrid, submission, stage1, expected, data, checkpoints, assets, threads):
    import lightgbm as lgb

    if lgb.__version__ != "4.6.0":
        raise ValueError("Expected LightGBM 4.6.0, as in the validation experiment")
    split = stratified_split(data.taxonomy.leaf_ids([row["category_path"] for row in data.train]),
                             stage1["validation_count"], stage1["seed"])
    if fingerprint(split) != expected["split_sha256"]:
        raise ValueError("LambdaMART refit must use the original Contriever validation split")
    query_rows = np.asarray(split["valid"])
    valid = [data.train[i] for i in query_rows]
    lookup = {item: i for i, item in enumerate(data.catalog_ids)}
    gold = [lookup[row["item_id"]] for row in valid]
    evaluation = hybrid["evaluation"]
    stage2_path = resolve(evaluation["stage2_archive"])
    dense, final = archived_validation(stage2_path, evaluation["stage2_archive_sha256"],
        ["validation_initial.npz", evaluation["stage2_final_saved"]], expected, data, query_rows)
    (epoch8,) = archived_validation(resolve(submission["stage1_archive"]), submission["stage1_archive_sha256"],
                                    ["validation_08.npz"], expected, data, query_rows)
    stage2_member = config["stage2_member"]
    if evaluation["stage2_final_saved"] != stage2_member.replace("weights_", "validation_").replace(".pt", ".npz"):
        raise ValueError("The Stage 2 checkpoint name must match the evaluated checkpoint")
    previous = resolve(config["validation_run"])
    summary = read_json(previous / "summary.json")
    check_hashes(previous, summary["artifact_sha256"])
    if (summary["inputs"] != data.hashes or summary["config"]["fusion"] != hybrid["fusion"]
            or read_json(previous / "catalog_ids.json") != data.catalog_ids
            or read_json(previous / "query_ids.json") != [row["query_id"] for row in valid]):
        raise ValueError("Saved BM25 validation order or provenance differs")
    with np.load(previous / "bm25_ranks.npz", allow_pickle=False) as bm:
        if (bm["done"].item() != len(valid)
                or bm["identity"].item() != fingerprint(read_json(previous / "execution.json"))):
            raise ValueError("Incomplete or mismatched validation BM25 ranks")
        width = config["ltr_bm25_depth"]
        bm25 = (bm["rows"][:, :width], bm["scores"][:, :width])
    gold_folder = resolve(stage1["bm25_run"])
    check_hashes(gold_folder, expected["bm25_sha256"])
    bm_reference = np.load(gold_folder / "train_gold/top_indices.npy", allow_pickle=False)
    np.testing.assert_array_equal(bm25[0], bm_reference[query_rows, :width])
    sources = tuple((source["top_rows"], source["top_scores"]) for source in (dense, epoch8, final)) + (bm25,)
    depths = [hybrid["fusion"]["dense_depth"], config["epoch8_depth"],
              hybrid["fusion"]["dense_depth"], width]
    if depths != [rows.shape[1] for rows, _ in sources]:
        raise ValueError("Expected the evaluated source depths")
    weights = assets / stage2_member
    weight_temp = weights.with_suffix(".tmp.pt")
    weight_temp.write_bytes(load_member(stage2_path, stage2_member))
    _, stage2 = initial_weights(weight_temp, model_contract(stage1, expected))
    weight_temp.replace(weights)
    popularity = popularity_counts(sources, len(data.catalog_ids))
    features, labels = [], []
    for i, target in enumerate(gold):
        items, values = score_features(sources, i, popularity)
        hit = items == target
        if hit.any():
            features.append(values)
            labels.append(hit.astype(np.int8))
    options = evaluation["lambdamart"]
    params = lambda_parameters({**options, "cpu_threads": threads}, options["seed"])
    dataset = lgb.Dataset(np.concatenate(features), label=np.concatenate(labels),
                          group=[len(row) for row in labels])
    model = lgb.train(params, dataset, num_boost_round=options["rounds"])
    if model.num_feature() != 16 or not np.isfinite(model.predict(features[0], num_threads=threads)).all():
        raise RuntimeError("Unexpected LambdaMART features or non-finite predictions")

    model_temp = assets / "lambda.tmp"
    model.save_model(str(model_temp))
    model_temp.replace(assets / MODEL)
    receipt = {
        "inputs": data.hashes, "validation_split": expected["split_sha256"], "reference_queries": len(valid),
        "covered_training_queries": len(labels), "source_depths": depths, "features": 16,
        "checkpoint_sha256": {"epoch5": checkpoints[5][1]["sha256"], "epoch8": checkpoints[8][1]["sha256"],
                              "stage2": stage2["sha256"]},
        "artifact_sha256": {MODEL: file_sha256(assets / MODEL), stage2_member: stage2["sha256"]},
        "training": options, "lightgbm": lgb.__version__, "refit_validation_sha256": file_sha256(previous / "summary.json"),
    }
    write_json(assets / FIT, receipt)
    log("kaggle_lambda_fit", queries=len(valid), covered=len(labels), output=str(assets))


def test_lexical(data, config, policy, depth, assets, output, identity, smoke):
    width = config["ltr_bm25_depth"]
    path = assets / "bm25_test.npz"
    if smoke or not path.is_file():
        rows, scores = rank_bm25(data.catalog, data.queries, policy, depth, output / "bm25_ranks.npz", identity)
        return rows, scores[:, :width]
    cache = read_json(assets / "bm25_test.json")
    expected = fingerprint({"inputs": data.hashes, "policy": policy, "depth": depth, "queries": len(data.queries)})
    if cache["identity"] != expected or file_sha256(path) != cache["sha256"]:
        raise ValueError("Precomputed BM25 differs from the pinned test input or policy")
    with np.load(path, allow_pickle=False) as saved:
        rows, scores = saved["rows"], saved["scores"]
        if (saved["identity"].item() != expected or rows.shape != (len(data.queries), depth)
                or scores.shape != (len(data.queries), width)
                or not np.issubdtype(rows.dtype, np.integer)
                or np.any((rows < 0) | (rows >= len(data.catalog)))
                or np.any(np.diff(np.sort(rows, axis=1), axis=1) == 0) or not np.isfinite(scores).all()):
            raise ValueError("Invalid precomputed BM25 rankings or scores")
    log("kaggle_bm25_cache", queries=len(rows), depth=depth)
    return rows, scores


def predict_lambda(model, sources, catalog_size, reference_queries, batch_size, threads, *, top_k=10):
    n = len(sources[0][0])
    scale = (reference_queries - 1) / max(1, n - 1)
    popularity = popularity_counts(sources, catalog_size)
    ranked = np.empty((n, top_k), dtype=np.int32)
    for start in range(0, n, batch_size):
        ids, features = zip(*(score_features(sources, i, popularity, popularity_scale=scale)
                              for i in range(start, min(n, start + batch_size))))
        values = model.predict(np.concatenate(features), num_threads=threads)
        if not np.isfinite(values).all():
            raise ValueError("Non-finite LambdaMART scores")
        for i, (items, scores) in enumerate(zip(ids, np.split(values, np.cumsum([len(row) for row in ids])[:-1])), start):
            ranked[i] = items[np.lexsort((items, -scores))[:top_k]]
    return ranked


def export(output, name, data, ranked, smoke):
    path = output / f"contriever_hybrid_{name}_{'preview' if smoke else 'submission'}.csv"
    temp = path.with_suffix(".tmp")
    temp.unlink(missing_ok=True)
    verified = write_submission(temp, data.query_ids, data.catalog_ids, ranked)
    temp.replace(path)
    result = {"csv": path.name, "sha256": file_sha256(path), "validation": verified}
    log("kaggle_csv_verified", **result)
    return result


def generate(config, hybrid, stage1, expected, data, checkpoints, assets, originals, args):
    device = torch.device(args.device)
    if (device.type not in {"cpu", "cuda"} or (device.type == "cpu" and args.catalog_device == "gpu")
            or (device.type == "cuda" and not torch.cuda.is_available())):
        raise ValueError("Choose an available CPU/CUDA device and compatible catalog placement")
    if (len(data.queries), len(data.catalog)) != (config["test_queries"], config["catalog_size"]):
        raise ValueError("Processed inputs differ from the full Kaggle query and catalog sizes")
    stage1["cache_dir"] = str(resolve(args.cache_dir or stage1["cache_dir"]))
    if args.encode_batch is not None:
        stage1["evaluation"]["encode_batch"] = args.encode_batch
    if args.smoke:
        sizes = hybrid["smoke"]
        data = SimpleNamespace(
            catalog=data.catalog[:sizes["catalog"]], catalog_ids=data.catalog_ids[:sizes["catalog"]],
            queries=data.queries[:sizes["queries"]], query_ids=data.query_ids[:sizes["queries"]],
            taxonomy=data.taxonomy, hashes=data.hashes,
        )
    fusion = hybrid["fusion"]
    depth = min(len(data.catalog), fusion["dense_depth"])
    policy = read_json(resolve(hybrid["bm25_config"]))
    fit, stage2, weights = None, None, None
    if args.variant == "both":
        import lightgbm as lgb

        fit = read_json(assets / FIT)
        check_hashes(assets, fit["artifact_sha256"])
        if (fit["inputs"] != data.hashes or fit["validation_split"] != expected["split_sha256"]
                or fit["lightgbm"] != lgb.__version__ or fit["training"] != hybrid["evaluation"]["lambdamart"]
                or fit["source_depths"] != [fusion["dense_depth"], config["epoch8_depth"], fusion["dense_depth"],
                                           config["ltr_bm25_depth"]]
                or any(fit["checkpoint_sha256"][f"epoch{epoch}"] != checkpoints[epoch][1]["sha256"] for epoch in (5, 8))):
            raise ValueError("Refitted LambdaMART differs from the scoring checkpoints or inputs")
        weights, stage2 = initial_weights(assets / config["stage2_member"], model_contract(stage1, expected),
                                          fit["checkpoint_sha256"]["stage2"])
        model = lgb.Booster(model_file=str(assets / MODEL))
        if model.num_feature() != fit["features"]:
            raise ValueError("LambdaMART feature count differs from the refit receipt")

    execution = {
        "inputs": data.hashes, "originals_verified": originals, "config": config,
        "variant": args.variant, "smoke": args.smoke, "fusion": fusion, "bm25_policy": policy,
        "fit_sha256": file_sha256(assets / FIT) if fit is not None else None,
        "checkpoint_sha256": {str(epoch): checkpoints[epoch][1]["sha256"] for epoch in (5, 8)},
        "queries": len(data.queries), "catalog": len(data.catalog), "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "catalog_device": args.catalog_device, "torch": str(torch.__version__), "cpu_threads": args.cpu_threads,
        "evaluation": stage1["evaluation"],
    }
    output = run_directory(args.run_id)
    if args.resume:
        if read_json(output / "execution.json") != execution:
            raise ValueError("Resume arguments or input hashes differ")
    else:
        output.mkdir(parents=True, exist_ok=False)
        write_json(output / "execution.json", execution)
    identity = fingerprint(execution)
    seed_runtime(stage1["seed"], args.cpu_threads)
    torch.set_float32_matmul_precision("highest")
    os.environ["DISABLE_SAFETENSORS_CONVERSION"] = "true"
    lexical, lexical_scores = test_lexical(data, config, policy, min(len(data.catalog), fusion["bm25_depth"]),
                                          assets, output, identity, args.smoke)

    def dense_rank(name, checkpoint, width, *, full=False, scores=True):
        return rank_maxsim(args, data, device, stage1, checkpoint, min(len(data.catalog), width),
                           output / f"{name}_ranks.npz", identity, full_finetuning=full, with_scores=scores)

    both = args.variant == "both"
    epoch5 = dense_rank("epoch5", checkpoints[5][0], depth, scores=both)
    ranked_rrf = hybrid_candidates(epoch5[0] if both else epoch5, lexical, 10,
                                   fusion["constant"], fusion["bm25_weight"])
    outputs = {"rrf": export(output, "rrf", data, ranked_rrf[:, :10], args.smoke)}
    write_json(output / "summary.json", {**execution, "status": "in_progress", "outputs": outputs})
    if both:
        epoch8 = dense_rank("epoch8", checkpoints[8][0], config["epoch8_depth"])
        stage2_scores = dense_rank("stage2", weights, depth, full=stage2.get("encoder_mode") == "full")
        sources = (epoch5, epoch8, stage2_scores, (lexical[:, :lexical_scores.shape[1]], lexical_scores))
        ranked = predict_lambda(model, sources, len(data.catalog), fit["reference_queries"],
                                config["prediction_batch"], args.cpu_threads)
        outputs["lambda"] = export(output, "lambda", data, ranked, args.smoke)
    write_json(output / "summary.json", {**execution, "status": "complete", "outputs": outputs})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("fit", "generate"))
    parser.add_argument("--config", default="configs/contriever_hybrid_kaggle.json")
    parser.add_argument("--run-id")
    parser.add_argument("--variant", choices=("both", "rrf"), default="both")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--catalog-device", choices=("cpu", "gpu"))
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--encode-batch", type=int)
    parser.add_argument("--cache-dir")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.mode == "generate" and not args.run_id:
        parser.error("generate requires --run-id")
    if args.cpu_threads <= 0 or (args.encode_batch is not None and args.encode_batch <= 0):
        parser.error("Threads and encoding batch size must be positive")
    torch.set_num_threads(args.cpu_threads)
    originals = verify_originals()
    config = read_json(resolve(args.config))
    hybrid = read_json(resolve(config["hybrid_config"]))
    submission = read_json(resolve(hybrid["submission_config"]))
    stage1, expected, ids, checkpoints = load_stage1(submission)
    data = load_contriever_data(stage1, expected, ids)
    assets = resolve(config["assets"])
    if args.mode == "fit":
        assets.mkdir(parents=True, exist_ok=True)
        fit_lambda(config, hybrid, submission, stage1, expected, data, checkpoints, assets, args.cpu_threads)
    else:
        generate(config, hybrid, stage1, expected, data, checkpoints, assets, originals, args)
