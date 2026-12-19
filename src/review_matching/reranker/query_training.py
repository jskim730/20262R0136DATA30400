"""Prepare reproducible query pairs and train independently of the product reranker."""

import argparse
from pathlib import Path
from tempfile import gettempdir

import numpy as np
import torch

from ..common.io import atomic_npz, check_hashes, file_sha256, fingerprint, read_json, resolve, save_json
from ..common.runs import lock_run, log, run_directory, run_folder, seed_runtime
from ..data.processed import ProcessedSource
from ..data.split import PathTaxonomy, stratified_split
from .query_checkpoint import QueryCheckpointStore
from .query_pairs import QueryPairs, mine_epoch, review_split
from .training import load_model, train_model


def training_input(config, smoke, full):
    split_config = read_json(resolve(config["split_config"]))
    source = ProcessedSource(split_config["data_dir"], split_config["data_manifest_sha256"])
    records, digest = source("train_gold")
    if len({record["item_id"] for record in records}) != len(records):
        raise ValueError("Expected one reference query per product")
    paths = [record["category_path"] for record in records]
    taxonomy = PathTaxonomy([path.split(" > ") for path in paths])
    split = stratified_split(taxonomy.leaf_ids(paths), split_config["validation_count"], split_config["seed"])
    if fingerprint(split) != split_config["split_sha256"]:
        raise ValueError("Training and development rows differ from the canonical split")
    rows = np.arange(len(records)) if full else np.asarray(split["train"])
    if smoke:
        rows = rows[:max(101, config["smoke"]["groups"])]
    return [records[i] for i in rows], rows, digest


def mining_identity(args, config, rows, digest, tfidf):
    return {"source_sha256": digest, "rows_sha256": fingerprint(rows.tolist()),
            "mode": "smoke" if args.smoke else "full" if args.full_data else "development",
            "tfidf": tfidf, "seed": config["seed"], "epochs": config["training"]["epochs"],
            "mining_code_sha256": file_sha256(Path(__file__).with_name("query_pairs.py"))}


def prepare(config, records, rows, tfidf, folder, identity, smoke):
    folder.mkdir(parents=True, exist_ok=True)
    plan = folder / "mining.npz"
    summary = folder / "summary.json"
    if summary.exists():
        receipt = read_json(summary)
        if receipt["input"] != identity:
            raise ValueError("Prepared input differs. Use a new mining directory.")
        check_hashes(folder, {"mining.npz": receipt["sha256"]})
        log("query_mining_ready", path=str(plan), reused=True)
        return
    orders, groups = [], []
    for epoch in range(1, config["training"]["epochs"] + 1):
        order = review_split(rows, epoch, config["seed"])
        group, fallback = mine_epoch(records, rows, order, config["seed"], epoch, tfidf, config["mining_block"])
        orders.append(order)
        groups.append(group)
        log("query_mining_epoch", epoch=epoch, rows=len(rows), category_fallbacks=fallback)
    active = config["smoke"]["groups"] if smoke else len(rows)
    atomic_npz(plan, rows=rows, order=np.stack(orders), groups=np.stack(groups)[:, :active])
    save_json(summary, {"input": identity, "sha256": file_sha256(plan)})
    log("query_mining_ready", path=str(plan), reused=False)


def load_plan(folder, identity, rows, epochs, active):
    receipt = read_json(folder / "summary.json")
    if receipt["input"] != identity:
        raise ValueError("Training and mining inputs differ")
    check_hashes(folder, {"mining.npz": receipt["sha256"]})
    with np.load(folder / "mining.npz", allow_pickle=False) as plan:
        if not np.array_equal(plan["rows"], rows):
            raise ValueError("Mining uses a different product row order")
        groups, order = plan["groups"], plan["order"]
    if (groups.shape != (epochs, active, 8) or order.shape != (epochs, len(rows), 5)
            or groups.dtype.kind not in "iu" or order.dtype.kind not in "iu"
            or (groups < 0).any() or (groups >= len(rows)).any()
            or (np.diff(np.sort(groups, axis=-1), axis=-1) == 0).any()
            or not np.all((groups == np.arange(active)[None, :, None]).sum(-1) == 1)
            or not np.all(np.sort(order, axis=-1) == np.arange(5))):
        raise ValueError("Mined groups or review ownership are invalid")
    return order, groups, receipt["sha256"]


def train(args, config, records, rows, folder, identity, output):
    settings = config["training"].copy()
    model_config = read_json(resolve(config["model_config"]))
    spec = {**model_config["models"]["modernbert"], "attn_implementation": "sdpa", "reference_compile": False}
    active = len(rows)
    device = torch.device(args.device)
    if args.smoke:
        active = config["smoke"]["groups"]
        if device.type == "cpu":
            spec["max_length"] = config["smoke"]["max_length"]
        settings["effective_batch_queries"] = config["smoke"]["effective_batch_queries"]
        settings.update(checkpoint_every=1, log_every=1)
    if args.precision is not None:
        settings["precision"] = args.precision
    if settings["group_size"] != 8 or not 1 <= settings["microbatch_queries"] <= settings["effective_batch_queries"]:
        raise ValueError("Expected eight pairs and a valid query microbatch")
    if settings["pair_forward_batch_size"] < 1:
        raise ValueError("The number of pairs per forward pass must be positive")
    if device.type == "cpu" and settings["precision"] != "float32":
        raise ValueError("Select --precision float32 for CPU training")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Select a GPU runtime in Colab.")
    order, groups, mining_sha = load_plan(folder, identity, rows, settings["epochs"], active)
    model, tokenizer = load_model(spec, model_config["cache_dir"], device, args.offline,
                                  settings["gradient_checkpointing"])
    source_dir = Path(__file__).parent
    receipt = {"input": identity, "mining_sha256": mining_sha, "model": spec, "settings": settings,
               "device": device.type, "cuda_device_count": torch.cuda.device_count(),
               "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
               "threads": args.cpu_threads,
               "tokenizer_sha256": file_sha256(Path(tokenizer.name_or_path) / "tokenizer.json"),
               "code_sha256": {name: file_sha256(source_dir / name) for name in
                               ("query_training.py", "query_pairs.py", "query_checkpoint.py", "expansion_inputs.py",
                                "training.py", "model.py")}}
    if args.resume or (output / "execution.json").exists():
        run_folder(output, receipt, args.resume)
    else:
        # A runtime can stop between the initial mkdir and publishing the execution receipt.
        output.mkdir(parents=True, exist_ok=True)
        if any(entry.name != "execution.tmp.json" for entry in output.iterdir()):
            raise ValueError("Run directory has artifacts but no execution receipt")
        save_json(output / "execution.json", receipt)
    run_identity = fingerprint(receipt)
    summary = output / "summary.json"
    if not summary.exists():
        pairs = QueryPairs(records, rows, order, groups, tokenizer, spec["max_length"],
                           stress_padding=args.smoke and device.type == "cuda")
        train_model(model, pairs, settings, config["seed"], device, output, run_identity, args.resume,
                    checkpoint_store=QueryCheckpointStore(output, run_identity))
    result = read_json(summary)
    if result["identity"] != run_identity or len(result["epochs"]) != settings["epochs"]:
        raise ValueError("Completed training summary differs from this run")
    check_hashes(output, {epoch["file"]: epoch["sha256"] for epoch in result["epochs"]})
    log("query_training_complete", steps=result["steps"], weights=result["epochs"][-1]["file"], output=str(output))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "train"])
    parser.add_argument("--config", default="configs/query_label_propagation.json")
    parser.add_argument("--mining-dir", required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--full-data", action="store_true")
    parser.add_argument("--run-id")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--precision", choices=["float16", "float32", "bfloat16"])
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--cpu-threads", type=int, default=2)
    args = parser.parse_args()
    if args.stage == "train" and not args.run_id:
        parser.error("train requires --run-id")
    config = read_json(resolve(args.config))
    tfidf = read_json(resolve(config["tfidf_config"]))
    folder = resolve(args.mining_dir)
    seed_runtime(config["seed"], args.cpu_threads)
    records, rows, digest = training_input(config, args.smoke, args.full_data)
    identity = mining_identity(args, config, rows, digest, tfidf)
    location = folder if args.stage == "prepare" else run_directory(args.run_id)
    # The lock is per runtime. Colab Drive is shared storage and is not a distributed mutex.
    lock = Path(gettempdir()) / "query-label-propagation-locks" / fingerprint(str(location.resolve()))
    with lock_run(lock):
        if args.stage == "prepare":
            prepare(config, records, rows, tfidf, folder, identity, args.smoke)
        else:
            train(args, config, records, rows, folder, identity, location)
