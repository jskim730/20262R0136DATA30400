"""Refit the Stage 1 category heads and compare fixed-budget candidate pools."""

import argparse
import copy
import os
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .category_hierarchy import PathHead, save_checkpoint, seed_runtime, stratified_split, write_json
from .contriever_hybrid_evaluation import archived_validation, candidate_gold_ranks, lambdamart_scores, score_features
from .contriever_maxsim_data import Tokens, fingerprint
from .contriever_maxsim_model import Retriever, frozen_encoder
from .contriever_maxsim_training import log
from .contriever_submission import load_contriever_data, load_stage1
from .dense_experiment import check_hashes, read_json, resolve
from .encoder_data import file_sha256
from .lora_training import run_directory
from .ltr_lambdamart import lambda_parameters
from .maxsim_experiment import atomic_npz
from .review_memory import verify_originals


def ltr_candidates(sources, gold, catalog_size, options, threads, tail_depth):
    """Fit the same Stage 1-only LambdaMART on other development folds."""
    popularity = [np.bincount(rows[:, :100].ravel(), minlength=catalog_size) for rows, _ in sources]
    ids, features, labels = [], [], []
    for i, target in enumerate(gold):
        items, values = score_features(sources, i, popularity)
        ids.append(items)
        features.append(values)
        labels.append((items == target).astype(np.int8))
    if min(map(len, ids)) < tail_depth:
        raise ValueError("Available LambdaMART source union is smaller than the requested tail")
    params = lambda_parameters({**options, "cpu_threads": threads}, options["seed"])
    scores = lambdamart_scores(features, labels, slice(None), params, options)
    if any(not np.isfinite(row).all() for row in scores):
        raise ValueError("Non-finite LambdaMART scores")
    return np.stack([items[np.lexsort((items, -row))[:tail_depth]] for items, row in zip(ids, scores)])


@torch.inference_mode()
def pooled_features(model, tokens, rows, batch_size, device, kind):
    width = model.encoder.backbone.config.hidden_size
    # Sort by token length to reduce padding, then scatter back to the original row order.
    order = sorted(range(len(rows)), key=lambda i: len(rows[i][0]))
    result = np.empty((len(rows), width), dtype=np.float32)
    for start in range(0, len(order), batch_size):
        selection = order[start:start + batch_size]
        batch = tokens.batch([rows[i] for i in selection], device)
        _, _, mean = model.encode(batch, torch.float32)
        result[selection] = mean.cpu().numpy()
        if (start // batch_size + 1) % 100 == 0 or start + batch_size >= len(order):
            log("category_encode", kind=kind, done=min(start + batch_size, len(order)), total=len(order))
    return result


def frozen_features(path, identity, rows, count, compute):
    if path.is_file():
        with np.load(path, allow_pickle=False) as saved:
            if saved["identity"].item() != identity or not np.array_equal(saved["rows"], rows):
                raise ValueError(f"Feature cache provenance differs for {path.name}")
            values = saved["values"]
    else:
        values = compute()
        atomic_npz(path, identity=identity, rows=rows, values=values)
    if values.ndim != 2 or len(values) != count or values.dtype != np.float32 or not np.isfinite(values).all():
        raise ValueError(f"Invalid frozen feature array for {path.name}")
    return torch.from_numpy(values)


def fit_heads(heads, query_x, product_x, targets, options, depth, device, seed):
    heads.train()
    prefix = heads[0].leaf_prefix[:, depth - 1]
    prefix_target = prefix[targets.to(device)]
    weight = options["prefix_loss_weight"]
    optimizer = torch.optim.AdamW(heads.parameters(), lr=options["learning_rate"],
                                  weight_decay=options["weight_decay"])
    random = torch.Generator().manual_seed(seed)
    history = []
    for epoch in range(options["epochs"]):
        total = torch.zeros(2, device=device)
        indices = torch.randperm(len(targets), generator=random)
        for batch in indices.split(options["batch_size"]):
            leaf_y = targets[batch].to(device)
            losses = []
            for head, features in zip(heads, (query_x, product_x)):
                log_p = head(features[batch].to(device))
                leaf_nll = F.nll_loss(log_p, leaf_y)
                prefix_nll = F.nll_loss(head.prefix_log_probs(log_p, depth - 1), prefix_target[batch.to(device)])
                losses.append((leaf_nll + weight * prefix_nll) / (1 + weight))
            values = torch.stack(losses)
            if not torch.isfinite(values).all():
                raise ValueError("Non-finite head loss")
            optimizer.zero_grad(set_to_none=True)
            values.sum().backward()
            optimizer.step()
            total += values.detach() * len(batch)
        history.append((total / len(targets)).tolist())
        log("category_head_epoch", epoch=epoch + 1, query_loss=history[-1][0], doc_loss=history[-1][1])
    return history


@torch.inference_mode()
def prefix_probs(head, features, depth, batch_size, device):
    head.eval()
    values = torch.cat([head.prefix_log_probs(head(chunk.to(device)), depth - 1).exp().cpu()
                        for chunk in features.split(batch_size)]).numpy()
    if not np.isfinite(values).all() or not np.allclose(values.sum(1), 1, atol=1e-5, rtol=0):
        raise ValueError("Invalid category probabilities")
    return values


def category_candidates(candidates, query_probs, doc_probs, sizes, spec):
    """Keep high LambdaMART ranks and replace only the last occupied slots."""
    vote_depth = spec["vote_depth"]
    vote_weights = 1 / np.log2(np.arange(vote_depth, dtype=np.float64) + 2)
    vote_weights /= vote_weights.sum()
    vote = np.einsum("r,qrd->qd", vote_weights, doc_probs[candidates[:, :vote_depth]])
    policies = {"query": query_probs, "vote": vote, "combined": (query_probs + vote) / 2}
    pools = {}
    for k, reserve in sizes.items():
        pools[f"baseline_{k}"] = candidates[:, :k]
        for name, probabilities in policies.items():
            selected = candidates[:, :k].copy()
            for i, probability in enumerate(probabilities):
                prefixes = np.argsort(-probability, kind="stable")[:spec["top_prefixes"]]
                if probability[prefixes].sum() < spec["min_parent_mass"]:
                    continue
                tail = candidates[i, k:]
                # Keep LambdaMART order among eligible items and retain original slots when no item qualifies.
                eligible = doc_probs[tail][:, prefixes].sum(axis=1) >= spec["min_product_mass"]
                added = tail[eligible][:reserve]
                if len(added):
                    selected[i, -len(added):] = added
            pools[f"{name}_{k}"] = selected
    return pools


def evaluate_heads(heads, query_x, doc_x, target, doc_gold, rows, gold, sizes, spec, batch_size, device):
    depth = spec["prefix_depth"]
    query = prefix_probs(heads[0], query_x, depth, batch_size, device)
    products = prefix_probs(heads[1], doc_x, depth, batch_size, device)
    truth = heads[0].leaf_prefix[target.to(device), depth - 1].cpu().numpy()
    classification = {}
    for name, p in (("query", query), ("gold_doc", products[doc_gold])):
        best = np.argsort(-p, axis=1, kind="stable")[:, :spec["top_prefixes"]]
        classification[name] = {"top1": float(np.mean(best[:, 0] == truth)),
                                "top_prefixes": float(np.mean(np.any(best == truth[:, None], axis=1)))}
    pools = category_candidates(rows, query, products, sizes, spec)
    metrics = {}
    for k in sizes:
        baseline = candidate_gold_ranks(pools[f"baseline_{k}"], gold) <= k
        for method in ("baseline", "query", "vote", "combined"):
            key = f"{method}_{k}"
            hit = candidate_gold_ranks(pools[key], gold) <= k
            metrics[key] = {"recall": float(hit.mean()), "new_hits": int((hit & ~baseline).sum()),
                            "lost_hits": int((~hit & baseline).sum()),
                            "mean_inserted": float(np.mean((pools[key] != rows[:, :k]).sum(axis=1)))}
    return {"classification": classification, "candidates": metrics}, pools


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/contriever_category_head.json")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--encode-batch", type=int, default=16)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    device = torch.device(args.device)
    if (device.type not in {"cpu", "cuda"} or (device.type == "cuda" and not torch.cuda.is_available())
            or min(args.cpu_threads, args.encode_batch) < 1):
        parser.error("Choose an available CPU/CUDA device and positive batch/thread counts")
    run(args, device)


def run(args, device):
    originals = verify_originals()
    config = read_json(resolve(args.config))
    hybrid = read_json(resolve(config["hybrid_config"]))
    submission = read_json(resolve(hybrid["submission_config"]))
    options = hybrid["evaluation"]["lambdamart"].copy()
    fit = config["training"].copy()
    spec = config["candidates"].copy()
    depths = config["source_depths"]
    if args.smoke:
        smoke = config["smoke"]
        depths = smoke["source_depths"]
        options["rounds"] = smoke["ltr_rounds"]
        fit.update(epochs=smoke["epochs"], batch_size=smoke["batch_size"])
        spec.update({key: smoke[key] for key in ("tail_depth", "budgets", "vote_depth")})
    sizes = {int(k): value for k, value in spec["budgets"].items()}
    if (len(depths) != 3 or min(depths) < 1 or not sizes or spec["prefix_depth"] not in (1, 2, 3)
            or not all(0 < spec["vote_depth"] <= k < spec["tail_depth"] and 0 < n < k for k, n in sizes.items())
            or not all(0 <= spec[key] <= 1 for key in ("min_parent_mass", "min_product_mass"))
            or min(fit["epochs"], fit["batch_size"], fit["learning_rate"]) <= 0 or fit["prefix_loss_weight"] < 0):
        raise ValueError("Invalid category-head experiment options")

    seed_runtime(config["seed"], args.cpu_threads)
    stage1, expected, ids, checkpoints = load_stage1(submission)
    data = load_contriever_data(stage1, expected, ids)
    taxonomy = data.taxonomy
    if not 0 < spec["top_prefixes"] <= taxonomy.sizes[spec["prefix_depth"] - 1]:
        raise ValueError("Invalid number of supported prefixes")
    labels = taxonomy.leaf_ids([q["category_path"] for q in data.train])
    split = stratified_split(labels, stage1["validation_count"], stage1["seed"])
    if fingerprint(split) != expected["split_sha256"]:
        raise ValueError("Category fitting must use the checkpoint's original split")
    train, valid = np.asarray(split["train"]), np.asarray(split["valid"])
    lookup = {item: i for i, item in enumerate(ids)}
    gold = np.array([lookup[row["item_id"]] for row in data.train])
    if len(np.unique(gold)) != len(gold):
        raise ValueError("Expected disjoint train and validation gold products")
    previous = resolve(config["validation_run"])
    receipt = read_json(previous / "summary.json")
    check_hashes(previous, receipt["artifact_sha256"])
    if (receipt["inputs"] != data.hashes or read_json(previous / "catalog_ids.json") != ids
            or receipt["config"]["bm25_policy"] != read_json(resolve(hybrid["bm25_config"]))
            or read_json(previous / "query_ids.json") != [data.train[i]["query_id"] for i in valid]):
        raise ValueError("Cached validation candidates use a different dataset or order")
    bm25_path = previous / "bm25_ranks.npz"
    identity_config = {"config": config, "smoke": args.smoke, "device": str(device), "torch": str(torch.__version__),
                       "cpu_threads": args.cpu_threads, "encode_batch": args.encode_batch, "inputs": data.hashes,
                       "originals_verified": originals, "split": expected["split_sha256"],
                       "archive": submission["stage1_archive_sha256"], "bm25": file_sha256(bm25_path),
                       "ltr": options}
    identity = fingerprint(identity_config)
    output = run_directory(args.run_id)
    if args.resume:
        if read_json(output / "execution.json") != identity_config:
            raise ValueError("Resume identity mismatch")
    else:
        output.mkdir(parents=True, exist_ok=False)
        write_json(output / "execution.json", identity_config)
    rng = np.random.default_rng(config["seed"])
    selected = np.arange(len(valid))
    if args.smoke:
        train = np.sort(rng.choice(train, smoke["train_queries"], replace=False))
        selected = np.sort(rng.choice(selected, smoke["development_pool"], replace=False))
    ranked_path = output / "ltr_candidates.npz"
    if ranked_path.is_file():
        with np.load(ranked_path, allow_pickle=False) as saved:
            if saved["identity"].item() != identity or not np.array_equal(saved["query_rows"], valid[selected]):
                raise ValueError("Cached LambdaMART candidate identity mismatch")
            ranked = saved["rows"]
    else:
        epochs = archived_validation(resolve(submission["stage1_archive"]), submission["stage1_archive_sha256"],
                                     ["validation_05.npz", "validation_08.npz"], expected, data, valid)
        with np.load(bm25_path, allow_pickle=False) as saved:
            if (saved["done"].item() != len(valid)
                    or saved["identity"].item() != fingerprint(read_json(previous / "execution.json"))):
                raise ValueError("Validation BM25 progress or input identity differs")
            bm25 = {"top_rows": saved["rows"], "top_scores": saved["scores"]}
        sources = tuple((item["top_rows"][selected, :depth], item["top_scores"][selected, :depth])
                        for item, depth in zip((*epochs, bm25), depths))
        if any(rows.shape != (len(selected), depth) or scores.shape != rows.shape or rows.dtype.kind not in "iu"
               or not np.isfinite(scores).all() or np.any((rows < 0) | (rows >= len(ids)))
               or np.any(np.diff(np.sort(rows, axis=1), axis=1) == 0)
               for (rows, scores), depth in zip(sources, depths)):
            raise ValueError("Source rankings or scores do not cover requested LambdaMART depths")
        ranked = ltr_candidates(sources, gold[valid[selected]], len(ids), options, args.cpu_threads, spec["tail_depth"])
        atomic_npz(ranked_path, identity=identity, query_rows=valid[selected], rows=ranked)
    if (ranked.shape != (len(selected), spec["tail_depth"]) or ranked.dtype.kind not in "iu"
            or np.any((ranked < 0) | (ranked >= len(ids))) or np.any(np.diff(np.sort(ranked, axis=1), axis=1) == 0)):
        raise ValueError("Invalid cached LambdaMART candidates")
    limit = smoke["validation_queries"] if args.smoke else len(selected)
    valid = valid[selected[:limit]]
    ranked = ranked[:limit]
    query_rows = np.r_[train, valid]
    product_rows = np.unique(np.r_[gold[query_rows], ranked.ravel()])

    # The heads were trained on the masked mean before the MaxSim projection.
    weights = checkpoints[5][0]
    width = weights["query_category.trunk.0.weight"].shape[1]
    query_path, doc_path = output / "query_features.npz", output / "product_features.npz"
    model = encoder = tokens = None
    if not (query_path.is_file() and doc_path.is_file()):
        os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "true")
        encoder = frozen_encoder(stage1, device)
        if encoder.resolved_revision != stage1["revision"]:
            raise ValueError("Unexpected frozen encoder revision")
        model = Retriever(encoder, taxonomy, stage1).to(device)
        model.restore_trainable(weights)
        model.requires_grad_(False).eval()
        small = SimpleNamespace(queries=data.train, catalog=[data.catalog[i] for i in product_rows])
        tokens = Tokens(encoder.tokenizer, small, stage1, selected=query_rows)
    query_x = frozen_features(query_path, identity, query_rows, len(query_rows),
        lambda: pooled_features(model, tokens, tokens.reviews, args.encode_batch, device, "reviews")
        .reshape(len(query_rows), 5, width).mean(axis=1))
    doc_x = frozen_features(doc_path, identity, product_rows, len(product_rows),
        lambda: pooled_features(model, tokens, tokens.products, args.encode_batch, device, "products"))
    if query_x.shape[1] != width or doc_x.shape[1] != width:
        raise ValueError("Frozen feature width differs from the checkpoint heads")
    del model, encoder, tokens
    heads = nn.ModuleList([PathHead(width, taxonomy, stage1["category"], "conditional") for _ in range(2)]).to(device)
    for head, name in zip(heads, ("query_category", "doc_category")):
        head.load_state_dict({key.split(".", 1)[1]: value for key, value in weights.items()
                              if key.startswith(name + ".")})
    updated = copy.deepcopy(heads)
    target = torch.from_numpy(labels)
    train_docs = np.searchsorted(product_rows, gold[train])
    valid_docs = np.searchsorted(product_rows, gold[valid])
    local_ranked = np.searchsorted(product_rows, ranked)
    seed_runtime(config["seed"], args.cpu_threads)
    history = fit_heads(updated, query_x[:len(train)], doc_x[train_docs], target[train], fit,
                        spec["prefix_depth"], device, config["seed"])
    if not all(any(not torch.equal(a, b) for a, b in zip(old.parameters(), new.parameters()))
               for old, new in zip(heads, updated)):
        raise RuntimeError("Expected both category heads to update")
    common = (query_x[len(train):], doc_x, target[valid], valid_docs, local_ranked, valid_docs,
              sizes, spec, fit["batch_size"], device)
    before, baseline_pools = evaluate_heads(heads, *common)
    after, updated_pools = evaluate_heads(updated, *common)
    atomic_npz(output / "candidate_comparison.npz", query_rows=valid,
               **{f"before_{key}": product_rows[value] for key, value in baseline_pools.items()},
               **{f"after_{key}": product_rows[value] for key, value in updated_pools.items()})
    save_checkpoint(output / "heads.pt", {"identity": identity, "stage1": checkpoints[5][1],
                    "state": {key: value.cpu() for key, value in updated.state_dict().items()}})
    write_json(output / "metrics.json", {"train_queries": len(train), "validation_queries": len(valid),
               "products_encoded": len(product_rows), "training_loss_query_doc": history,
               "before": before, "after": after})
    log("category_head_complete", output=str(output), validation_queries=len(valid), smoke=args.smoke)
