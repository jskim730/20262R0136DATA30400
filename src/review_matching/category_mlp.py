"""Product-only path classification and a fixed-pool category filter diagnostic."""

import random
import re
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .category_graph.boundary import cached_candidates
from .data_contract import current_data_identity
from .dense import validate_vectors
from .dense_experiment import check_hashes, read_json, resolve, write_json
from .encoder_data import file_sha256
from .lora_data import load_training_sources
from .ltr_data import resolve_encoder_config
from .ltr_training import atomic_checkpoint, seed_runtime
from .paths import project_path


class ProductCategoryMLP(nn.Module):
    """[B,D] frozen product vectors -> [B,leaf_count] log probabilities."""

    def __init__(self, dim, tree, hidden_dims, dropout, loss):
        super().__init__()
        if loss not in {"flat", "hierarchical"}:
            raise ValueError("Unknown category loss")
        widths = [dim, *hidden_dims]
        layers = []
        for input_dim, output_dim in zip(widths, widths[1:]):
            layers.extend([nn.Linear(input_dim, output_dim), nn.GELU(), nn.Dropout(dropout)])
        self.trunk = nn.Sequential(*layers)
        self.hierarchical = loss == "hierarchical"
        self.sizes = [len(level) for level in tree.levels]
        self.heads = nn.ModuleList(nn.Linear(widths[-1], size)
                                   for size in (self.sizes if self.hierarchical else self.sizes[-1:]))
        if self.hierarchical:
            for depth, mask in enumerate(tree.masks):
                self.register_buffer(f"parents_{depth}", mask.long().argmax(dim=0), persistent=False)

    def forward(self, products):
        hidden = self.trunk(products)
        if not self.hierarchical:
            return F.log_softmax(self.heads[0](hidden), dim=1)
        joint = hidden.new_zeros((len(hidden), 1))
        for depth, head in enumerate(self.heads):
            logits = head(hidden)
            parents = getattr(self, f"parents_{depth}").expand(len(hidden), -1)
            # Normalize each sibling group with its own log-sum-exp.
            maxima = torch.full_like(joint, -torch.inf)
            maxima.scatter_reduce_(1, parents, logits.detach(), reduce="amax")
            centered = logits - maxima.gather(1, parents)
            totals = torch.zeros_like(joint).scatter_add(1, parents, centered.exp())
            conditional = centered - totals.log().gather(1, parents)
            joint = joint.gather(1, parents) + conditional
        return joint


@torch.inference_mode()
def predict(model, products, batch_size):
    model.eval()
    return torch.cat([model(batch) for batch in products.split(batch_size)])


def fit_variant(name, spec, config, tree, train_x, train_y, valid_x, valid_y, path):
    random.seed(config["seed"])
    seed_runtime(config["seed"], config["threads"])
    generator = torch.Generator().manual_seed(config["seed"])
    model = ProductCategoryMLP(train_x.shape[1], tree, dropout=config["dropout"], **spec)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"],
                                  weight_decay=config["weight_decay"])
    batch_size = config["batch_size"]
    best_key = (-1, -np.inf)
    history = []
    started = time.perf_counter()
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        train_loss = 0.
        order = torch.randperm(len(train_x), generator=generator)
        for step, rows in enumerate(order.split(batch_size)):
            optimizer.zero_grad(set_to_none=True)
            loss = F.nll_loss(model(train_x[rows]), train_y[rows])
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite {name} training loss")
            loss.backward()
            if epoch == 1 and step == 0:
                grads = [param.grad for param in model.parameters()]
                if any(g is None or not torch.isfinite(g).all() for g in grads) or not any(g.any() for g in grads):
                    raise FloatingPointError(f"Invalid {name} gradients")
            optimizer.step()
            train_loss += loss.item() * len(rows)
        log_probs = predict(model, valid_x, batch_size)
        nll = F.nll_loss(log_probs, valid_y).item()
        if not np.isfinite(nll):
            raise FloatingPointError(f"Non-finite {name} validation loss")
        hits = int((log_probs.argmax(1) == valid_y).sum())
        history.append({"epoch": epoch, "train_nll": train_loss / len(train_x),
                        "valid_top1": hits / len(valid_y), "valid_nll": nll})
        if (hits, -nll) > best_key:
            best_key = (hits, -nll)
            best_epoch, best_log_probs = epoch, log_probs
            atomic_checkpoint(path, {"model": model.state_dict(), "variant": spec,
                                     "dim": train_x.shape[1], "dropout": config["dropout"],
                                     "paths": [list(category) for category in tree.paths], "epoch": epoch})
        if epoch % 5 == 0:
            print(f"{name} epoch {epoch}: valid Top-1 {hits / len(valid_y):.2%}, NLL {nll:.3f}", flush=True)
        if epoch - best_epoch >= config["patience"]:
            break
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model"], strict=True)
    torch.testing.assert_close(predict(model, valid_x, batch_size), best_log_probs, rtol=0, atol=0)
    return model, {"best_epoch": best_epoch, "history": history, "gradient_verified": True,
                   "fit_seconds": time.perf_counter() - started,
                   "parameters": sum(param.numel() for param in model.parameters())}


def prefix_probabilities(probabilities, leaf_prefix, sizes):
    """Each depth is a marginal of the same leaf distribution, including for 16-NN."""
    for depth, size in enumerate(sizes[:-1]):
        indices = leaf_prefix[:, depth].expand(len(probabilities), -1)
        yield probabilities.new_zeros((len(probabilities), size)).scatter_add(1, indices, probabilities)
    yield probabilities


def classification_metrics(probabilities, labels, predicted_prefixes):
    targets = labels[:, -1]
    top = probabilities.argsort(dim=1, descending=True, stable=True)[:, :3]
    correct = top[:, 0] == targets
    confidence = probabilities.gather(1, top[:, :1]).squeeze(1)
    count = torch.bincount(targets, minlength=probabilities.shape[1])
    correct_count = torch.bincount(targets[correct], minlength=len(count))
    gold_prob = probabilities.gather(1, targets[:, None]).squeeze(1)
    zero_count = int((gold_prob == 0).sum())
    calibration = []
    ece = 0.
    confidence_bins = (confidence * 10).long().clamp(max=9)
    for bin_id in range(10):
        rows = confidence_bins == bin_id
        if rows.any():
            accuracy = correct[rows].float().mean().item()
            mean_confidence = confidence[rows].mean().item()
            queries = int(rows.sum())
            ece += queries / len(labels) * abs(accuracy - mean_confidence)
            calibration.append({"lower_bound": bin_id / 10, "count": queries,
                                "accuracy": accuracy, "confidence": mean_confidence})
    return {"top1": correct.double().mean().item(),
            "top3": (top == targets[:, None]).any(1).double().mean().item(),
            "macro_top1": (correct_count[count > 0].double() / count[count > 0]).mean().item(),
            "prefix_top1": (predicted_prefixes == labels).double().mean(0).tolist(),
            "nll": None if zero_count else -gold_prob.log().mean().item(),
            "zero_probability_targets": zero_count, "ece_10_bins": ece, "confidence_bins": calibration}


def filter_metrics(predictions, candidates, targets, sizes, thresholds):
    """Retain the modal predicted prefix at each depth and keep baseline order."""
    present = targets >= 0
    rows = np.arange(len(targets))
    gold_col = targets.clip(min=0)
    result = []
    for depth, size in enumerate(sizes):
        labels = predictions[candidates, depth]
        counts = np.zeros((len(rows), size), dtype=np.int32)
        np.add.at(counts, (rows[:, None], labels), 1)
        modes = counts.argmax(1)
        share = counts[rows, modes] / candidates.shape[1]
        in_mode = labels == modes[:, None]
        for threshold in thresholds:
            active = share >= threshold
            keep = in_mode | ~active[:, None]
            survives = present & keep[rows, gold_col]
            ranks = keep.cumsum(1)[rows, gold_col]
            result.append({"depth": depth + 1, "min_dominance": threshold,
                           "filter_fraction": float(active.mean()),
                           "mean_candidates": float(keep.sum(1).mean()),
                           "candidate_recall": float(survives.mean()),
                           "gold_retention": float(survives[present].mean()) if present.any() else None,
                           "gold_removed": int((present & ~survives).sum()),
                           "recall@10": float((survives & (ranks <= 10)).mean())})
    return result


def evaluate(probabilities, tree, gold, labels, split, candidates, targets, thresholds):
    if not torch.isfinite(probabilities).all():
        raise FloatingPointError("Non-finite category probabilities")
    torch.testing.assert_close(probabilities.sum(1), torch.ones(len(probabilities)), rtol=1e-5, atol=1e-5)
    sizes = [len(level) for level in tree.levels]
    prefix_ids = tree.labels(tree.paths)
    predictions = torch.stack([probs.argmax(1) for probs in
                               prefix_probabilities(probabilities, prefix_ids, sizes)], dim=1)
    result = {}
    for split_name, ids in (("validation", split["valid"]), ("outer", split["test"])):
        result[split_name] = {
            "classification": classification_metrics(probabilities[gold[ids]], labels[ids], predictions[gold[ids]]),
            "filters": filter_metrics(predictions.numpy(), candidates[ids], targets[ids], sizes, thresholds),
        }
    return result


def run_category_mlp(config, run_id, smoke=False):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", run_id):
        raise ValueError("Invalid run ID")
    started = time.perf_counter()
    config = {**config, "epochs": 1} if smoke else config
    torch.set_num_threads(config["threads"])
    reference = resolve(config["reference_run"])
    report = read_json(reference / "summary.json")
    if report["status"] != "complete" or report["smoke"]:
        raise ValueError("Expected a complete full category graph reference")
    check_hashes(reference, {name: report["artifact_sha256"][name] for name in
                             ("sources.json", "config.json", "candidates.npz", "product_neighbors.npy")})
    graph_sources = read_json(reference / "sources.json")
    graph_config = resolve_encoder_config(read_json(reference / "config.json"))
    encoder = resolve(graph_config["encoder_run"])
    lora = resolve(graph_config["lora_run"])
    check_hashes(encoder, {graph_config["encoder_manifest"]: graph_sources["encoder_manifest_sha256"]})
    check_hashes(encoder, {name: graph_config["encoder_sha256"][name] for name in
                           ("summary.json", "catalog/ids.json", "catalog/products.npy", "train_gold/ids.json")})
    check_hashes(lora, {"splits.json": graph_sources["lora_artifact_sha256"]["splits.json"]})
    metadata = read_json(encoder / "summary.json")
    identity = current_data_identity(verify_files=True)
    if (identity != graph_sources["input_data"] or identity != metadata["input_data"]
            or metadata["status"] != "complete" or not metadata["config"]["normalize"]
            or metadata["training_run"] != lora.name
            or metadata["adapter_best_sha256"] != graph_sources["lora_artifact_sha256"]["best.pt"]):
        raise ValueError("Expected the same canonical inputs and adapter as the cached graph")
    catalog, queries, tree, gold, sources = load_training_sources()
    if (read_json(encoder / "catalog/ids.json") != [row["item_id"] for row in catalog]
            or read_json(encoder / "train_gold/ids.json") != [row["query_id"] for row in queries]
            or len(np.unique(gold)) != len(gold)):
        raise ValueError("Embedding row order or unique gold products do not match")
    labels = tree.labels([row["category_path"] for row in queries])
    del queries, catalog
    split = {name: np.asarray(ids) for name, ids in read_json(lora / "splits.json").items()}
    if set(split) != {"train", "valid", "test"}:
        raise ValueError("Expected train, valid and test splits")
    np.testing.assert_array_equal(np.sort(np.concatenate(list(split.values()))), np.arange(len(gold)))
    products = np.load(encoder / "catalog/products.npy", allow_pickle=False)
    validate_vectors(products, (metadata["datasets"]["catalog"]["encoded_rows"], 1024),
                     graph_config["unit_norm_atol"])
    products = torch.from_numpy(products)
    candidates, _, targets = cached_candidates(reference, gold)
    neighbors = np.load(reference / "product_neighbors.npy", allow_pickle=False)
    if (neighbors.shape != (len(products), graph_config["neighbors"])
            or (neighbors == np.arange(len(products))[:, None]).any()
            or not np.isin(neighbors, gold[split["train"]]).all()):
        raise ValueError("16-NN baseline must use other training products")

    output = project_path("runs_dir") / run_id
    output.mkdir(parents=True, exist_ok=False)
    print("Verified canonical inputs, LoRA split, embeddings and fixed candidates", flush=True)
    train, valid = split["train"], split["valid"]
    train_x, valid_x = products[gold[train]], products[gold[valid]]
    train_y, valid_y = labels[train, -1], labels[valid, -1]
    leaf_by_product = torch.full((len(products),), -1, dtype=torch.long)
    leaf_by_product[gold[train]] = train_y
    votes = torch.ones(neighbors.shape, dtype=torch.float32)
    knn = votes.new_zeros((len(products), len(tree.paths)))
    knn.scatter_add_(1, leaf_by_product[neighbors], votes).div_(neighbors.shape[1])
    methods = {"16-NN": evaluate(knn, tree, gold, labels, split, candidates, targets,
                                 config["dominance_thresholds"])}
    del knn
    for name, spec in config["variants"].items():
        if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
            raise ValueError("Invalid variant name")
        path = output / f"{name}.pt"
        model, fit = fit_variant(name, spec, config, tree, train_x, train_y, valid_x, valid_y, path)
        with torch.inference_mode():
            probs = predict(model, products, config["batch_size"]).exp_()
        metrics = evaluate(probs, tree, gold, labels, split, candidates, targets, config["dominance_thresholds"])
        del probs
        methods[name] = {**metrics, "fit": fit, "checkpoint_sha256": file_sha256(path)}
        print(f"{name}: outer Top-1 {metrics['outer']['classification']['top1']:.2%}; "
              f"fit {fit['fit_seconds']:.1f}s", flush=True)

    def validation_key(name):
        fit = methods[name]["fit"]
        metrics = fit["history"][fit["best_epoch"] - 1]
        return metrics["valid_top1"], -metrics["valid_nll"]

    result = {"status": "complete", "smoke": smoke, "device": "cpu", "torch": torch.__version__,
              "config": config, "split_sizes": {key: len(ids) for key, ids in split.items()},
              "scope": "Fixed LoRA fold 0, outer reused for development. No probability calibration fitted.",
              "baseline_candidate_recall": {key: float((targets[ids] >= 0).mean())
                                            for key, ids in split.items()},
              "baseline_recall_at_10": {key: float(((targets[ids] >= 0) & (targets[ids] < 10)).mean())
                                        for key, ids in split.items()},
              "selected_on_validation": max(config["variants"], key=validation_key),
              "methods": methods, "seconds": time.perf_counter() - started,
              "sources": {**sources, "reference_summary": file_sha256(reference / "summary.json"),
                          "encoder_manifest": graph_sources["encoder_manifest_sha256"],
                          "split": graph_sources["lora_artifact_sha256"]["splits.json"],
                          "implementation": file_sha256(__file__)}}
    write_json(output / "summary.json", result)
    return result
