"""Prepare checked training negatives from a completed ModernBERT score run."""

import numpy as np

from .contriever_maxsim_data import fingerprint
from .dense_experiment import check_hashes, read_json, resolve
from .encoder_data import file_sha256
from .maxsim_experiment import atomic_npz
from .modernbert_candidates import run_folder, save_json, valid_rows


def prepare_hard_negatives(config, args, retrieval, spec, cache, device, output, runtime):
    source = resolve(args.score_run)
    execution = read_json(source / "execution.json")
    summary = read_json(source / "summary.json")
    score_id = fingerprint(execution)
    if (execution["mode"] != "score-train-epoch" or execution["retrieval"] != retrieval.identity
            or execution["model"] != spec or execution["smoke"] != args.smoke
            or summary["status"] != "complete" or summary["identity"] != score_id
            or summary["epoch"] != execution["epoch"] or summary["depth"] != execution["depth"]
            or summary["checkpoint_sha256"] != execution["checkpoint_sha256"] or summary["gold_column"] != 0):
        raise ValueError("Use a completed ModernBERT training score run with matching inputs")
    score_file = f"train_epoch_{execution['epoch']:02d}_logits.npz"
    source_hashes = {name: summary["artifact_sha256"][name] for name in ("train_candidates.npz", score_file)}
    check_hashes(source, source_hashes)
    train_rows, _ = retrieval.mining_selection(config, args.smoke)
    count = config["training"]["group_size"] - 1
    width = execution["depth"] + 1
    expected_query_ids = [retrieval.data.train[i]["query_id"] for i in train_rows]
    with np.load(source / "train_candidates.npz", allow_pickle=False) as candidates:
        rows = candidates["rows"]
        if (candidates["identity"].item() != score_id
                or not valid_rows(rows, len(train_rows), width, len(retrieval.data.catalog))
                or not np.array_equal(candidates["query_rows"], train_rows)
                or not np.array_equal(candidates["query_ids"], expected_query_ids)
                or not np.array_equal(candidates["catalog_ids"], retrieval.data.catalog_ids)
                or not np.array_equal(rows[:, 0], retrieval.gold[train_rows])):
            raise ValueError("Training score candidates do not align with the query and gold IDs")
    with np.load(source / score_file, allow_pickle=False) as archive:
        scores = archive["scores"]
        if (archive["identity"].item() != score_id or archive["completed"].item() != len(train_rows)
                or scores.shape != rows.shape or scores.dtype != np.float32 or not np.isfinite(scores).all()
                or count >= width or summary["queries"] != len(train_rows) or summary["pairs"] != rows.size):
            raise ValueError("Training scores are incomplete or incompatible with the training group")

    receipt = {"mode": "prepare-hard-negatives", "score_run_identity": score_id, "model": spec,
               "retrieval": retrieval.identity, "smoke": args.smoke, "negatives_per_query": count,
               "selection": "descending_logit_stable_rrf_ties", "mining_sha256": execution["mining_sha256"],
               "checkpoint_sha256": execution["checkpoint_sha256"], "epoch": execution["epoch"],
               "tokenizer_sha256": summary["tokenizer_sha256"], "score_artifact_sha256": source_hashes}
    run_folder(output, receipt, args.resume)
    identity = fingerprint(receipt)
    chosen = np.argsort(-scores[:, 1:], axis=1, kind="stable")[:, :count]
    negatives = np.take_along_axis(rows[:, 1:], chosen, axis=1).astype(np.int32, copy=False)
    above_gold = np.take_along_axis(scores[:, 1:], chosen, axis=1) > scores[:, :1]
    path = output / "hard_negatives.npz"
    atomic_npz(path, identity=identity, query_rows=train_rows, rows=negatives)
    save_json(output / "summary.json", {
        "identity": identity, "status": "complete", "queries": len(train_rows),
        "negatives": int(negatives.size), "above_gold": int(above_gold.sum()),
        "queries_with_above_gold": int(above_gold.any(axis=1).sum()),
        "queries_with_all_above_gold": int(above_gold.all(axis=1).sum()),
        "artifact_sha256": {path.name: file_sha256(path)},
    })


def load_hard_negatives(config, retrieval, folder, spec, smoke):
    receipt = read_json(folder / "execution.json")
    summary = read_json(folder / "summary.json")
    train_rows, _ = retrieval.mining_selection(config, smoke)
    count = config["training"]["group_size"] - 1
    identity = fingerprint(receipt)
    if (receipt["mode"] != "prepare-hard-negatives" or receipt["retrieval"] != retrieval.identity
            or receipt["model"] != spec or receipt["smoke"] != smoke or receipt["negatives_per_query"] != count
            or summary["status"] != "complete" or summary["identity"] != identity):
        raise ValueError("Use hard negatives prepared for these inputs and group size")
    digest = summary["artifact_sha256"]["hard_negatives.npz"]
    check_hashes(folder, {"hard_negatives.npz": digest})
    with np.load(folder / "hard_negatives.npz", allow_pickle=False) as archive:
        rows = archive["rows"]
        if (archive["identity"].item() != identity or not np.array_equal(archive["query_rows"], train_rows)
                or not valid_rows(rows, len(train_rows), count, len(retrieval.data.catalog))
                or np.any(rows == retrieval.gold[train_rows, None])):
            raise ValueError("Invalid prepared training negatives")
    return train_rows, rows, receipt, digest
