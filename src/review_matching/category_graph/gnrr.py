"""Query-induced candidate graphs for sparse GNN reranking."""

import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..dense import paired_comparison, rank_metrics
from ..dense_experiment import check_hashes, read_json, write_json
from ..encoder_data import file_sha256
from ..ltr_training import atomic_checkpoint, seed_runtime
from .boundary import cached_candidates, load_graph, ranking_data, restore_model
from .model import candidate_ranks, predict


class CandidateGraphs:
    """Local symmetric edges with self loops and GCN degree normalization."""

    def __init__(self, candidates, neighbors):
        self.depth = candidates.shape[1]
        self.edges = []
        self.weights = []
        positions = np.arange(self.depth)
        origins = np.repeat(positions, neighbors.shape[1])
        for ids in candidates:
            order = ids.argsort()
            ordered_ids = ids[order]
            adjacent = neighbors[ids].ravel()
            offsets = np.minimum(np.searchsorted(ordered_ids, adjacent), self.depth - 1)
            inside = ordered_ids[offsets] == adjacent
            left, right = origins[inside], order[offsets[inside]]
            encoded = np.unique(np.r_[left * self.depth + right, right * self.depth + left,
                                      positions * (self.depth + 1)])
            source, target = np.divmod(encoded, self.depth)
            degree = np.bincount(source, minlength=self.depth)
            self.edges.append(np.stack((source, target)).astype(np.int16))
            self.weights.append(((degree[source] * degree[target]) ** -0.5).astype(np.float32))

    def batch(self, rows):
        edges = [self.edges[q] for q in rows.tolist()]
        offsets = np.repeat(np.arange(len(edges)) * self.depth, [e.shape[1] for e in edges])
        indices = torch.from_numpy(np.concatenate(edges, axis=1) + offsets)
        weights = torch.from_numpy(np.concatenate([self.weights[q] for q in rows.tolist()]))
        return indices, weights

    def stats(self, rows):
        degrees = np.concatenate([np.bincount(self.edges[q][0], minlength=self.depth) - 1 for q in rows.tolist()])
        return {"mean_nonself_degree": float(degrees.mean()), "isolated_fraction": float((degrees == 0).mean())}


def aggregate(messages, graph):
    if graph is None:
        return messages  # identity adjacency for the matched MLP
    indices, weights = graph
    flat = messages.flatten(0, 1)
    source, target = indices
    weighted = flat[target] * weights[:, None]
    return torch.zeros_like(flat).index_add(0, source, weighted).view_as(messages)


class InducedRanker(nn.Module):
    """Build query-product node features, then rerank with shared local and graph layers."""

    def __init__(self, dimensions, hidden):
        super().__init__()
        self.projection = nn.Linear(dimensions, hidden, bias=False)
        self.node = nn.Linear(hidden + 10, hidden)
        self.message = nn.Linear(hidden, hidden, bias=False)
        self.scorer = nn.Linear(2 * hidden, 1)
        nn.init.zeros_(self.scorer.weight)
        nn.init.zeros_(self.scorer.bias)

    def forward(self, reviews, products, cosine, category, hybrid, graph):
        # [B,5,D] and [B,K,D] -> query-conditioned node features [B,K,H+10].
        query = F.normalize(self.projection(reviews), dim=-1).mean(1)
        item = F.normalize(self.projection(products), dim=-1)
        interaction = query[:, None, :] * item
        nodes = F.gelu(self.node(torch.cat((interaction, cosine, category, hybrid[..., None]), dim=-1)))
        context = F.gelu(aggregate(self.message(nodes), graph))
        return self.scorer(torch.cat((nodes, context), dim=-1)).squeeze(-1)


@torch.inference_mode()
def review_cosines(reviews, products, candidates, batch_size):
    blocks = []
    for start in range(0, len(candidates), batch_size):
        stop = min(start + batch_size, len(candidates))
        vectors = products[candidates[start:stop]]
        scores = reviews[start:stop] @ vectors.transpose(1, 2)
        blocks.append(scores.sort(dim=1, descending=True).values.transpose(1, 2))
    return torch.cat(blocks).contiguous()


@torch.inference_mode()
def catalog_neighbors(products, count, batch_size):
    """Exact cosine kNN on the known catalog, independent of label availability."""
    if not 0 < count < len(products):
        raise ValueError("Invalid catalog neighbor count")
    neighbors = torch.empty((len(products), count), dtype=torch.int32)
    started = time.perf_counter()
    for start in range(0, len(products), batch_size):
        stop = min(start + batch_size, len(products))
        scores = products[start:stop] @ products.T
        scores[torch.arange(stop - start), torch.arange(start, stop)] = -torch.inf
        neighbors[start:stop] = scores.topk(count, dim=1).indices.to(torch.int32)
        if stop % 8192 == 0 or stop == len(products):
            print(f"Catalog graph {stop}/{len(products)}, {time.perf_counter() - started:.1f}s", flush=True)
    return neighbors.numpy()


def rank_delta(model, data, products, graph, rows):
    return model(data["reviews"][rows], products[data["candidates"][rows]], data["cosines"][rows],
                 data["matches"][rows], data["base"][rows].float(), None if graph is None else graph.batch(rows))


@torch.inference_mode()
def evaluate(model, data, products, graph, rows, settings):
    model.eval()
    ranks = []
    for block in rows.split(settings["batch_size"]):
        delta = rank_delta(model, data, products, graph, block)
        scores = data["prior"][block] + settings["temperature"] * delta.double()
        if not torch.isfinite(scores).all():
            raise FloatingPointError("Non-finite GNRR scores")
        ranks.append(candidate_ranks(scores, data["candidates"][block], data["targets"][block]))
    return np.concatenate(ranks)


def fit(name, data, products, graph, split, settings, seed, output):
    seed_runtime(seed, settings["threads"])
    model = InducedRanker(products.shape[1], settings["hidden"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"])
    train = split["train"][data["targets"][split["train"]] >= 0]
    if len(train) < 2:
        raise ValueError("At least two retrieved training positives are required")
    rng = np.random.default_rng(seed)
    checkpoint = output / f"{name}.pt"
    best_key = (-1, -1.)
    history = []
    checked = False
    for epoch in range(settings["epochs"] + 1):
        started = time.perf_counter()
        model.train()
        losses = []
        if epoch:
            order = torch.from_numpy(rng.permutation(train.numpy()))
            for rows in order.split(settings["batch_size"]):
                delta = rank_delta(model, data, products, graph, rows)
                logits = data["prior"][rows].float() / settings["temperature"] + delta
                loss = F.cross_entropy(logits, data["targets"][rows])
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite full-pool ranking loss")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if not checked and len(losses) == 1:
                    weights = (model.projection.weight, model.node.weight, model.message.weight)
                    if not all(w.grad is not None and torch.isfinite(w.grad).all() and w.grad.norm() > 0 for w in weights):
                        raise FloatingPointError("Invalid node or message-layer gradient")
                    checked = True
                optimizer.step()
                losses.append(loss.item())
        valid = rank_metrics(evaluate(model, data, products, graph, split["valid"], settings), max_cutoff=10)
        key = (valid["hits@10"], valid["mrr@10"])
        if key > best_key:
            best_key = key
            atomic_checkpoint(checkpoint, {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                                           "epoch": epoch, "valid": valid})
        record = {"epoch": epoch, "loss": float(np.mean(losses)) if losses else None,
                  "inner": valid, "seconds": time.perf_counter() - started}
        history.append(record)
        print(name, record, flush=True)
    best = torch.load(checkpoint, weights_only=True, map_location="cpu")
    model.load_state_dict(best["model"])
    valid = evaluate(model, data, products, graph, split["valid"], settings)
    if rank_metrics(valid, max_cutoff=10) != best["valid"]:
        raise ValueError("Checkpoint replay differs from validation")
    outer = evaluate(model, data, products, graph, split["test"], settings)
    return valid, outer, {"best_epoch": best["epoch"], "train_queries_with_positive": len(train),
                          "gradient_verified": checked, "parameters": sum(p.numel() for p in model.parameters()),
                          "history": history}


def run_gnrr(reference, output, settings, smoke=False, graph_scope="anchors", mlp_run=None):
    started = time.perf_counter()
    settings = {**settings, "epochs": 1} if smoke else settings
    torch.set_num_threads(settings["threads"])
    torch.set_float32_matmul_precision("highest")
    config, report, catalog, rows, features, reviews, ids, gold, split, tree, head, labels = load_graph(reference)
    del catalog, rows, ids
    candidates, base, targets = cached_candidates(reference, gold)
    if smoke:
        split = {name: values[:128] for name, values in split.items()}
    query_rows = torch.cat(list(split.values())).sort().values
    subset = query_rows.numpy()
    split = {name: torch.searchsorted(query_rows, values) for name, values in split.items()}
    data = ranking_data(config, report, candidates[subset], base[subset], reviews[subset], tree, head, labels, targets[subset])
    data["base"] = torch.from_numpy(base[subset])
    del candidates, base, reviews, targets, labels
    control_settings = config["ranking"]
    control = restore_model(reference / "product_gnn.pt", control_settings, features)
    inner, outer = split["valid"], split["test"]
    controls = (predict(control, features, data, inner, control_settings["batch_size"], control_settings["temperature"]),
                predict(control, features, data, outer, control_settings["batch_size"], control_settings["temperature"]))
    with np.load(reference / "ranks.npz", allow_pickle=False) as archived:
        np.testing.assert_array_equal(controls[0], archived["inner_product_gnn"][:len(inner)])
        np.testing.assert_array_equal(controls[1], archived["outer_product_gnn"][:len(outer)])
        baseline = (archived["inner_baseline"][:len(inner)], archived["outer_baseline"][:len(outer)])
    print("Replayed the frozen product GNN control ranks exactly", flush=True)
    products = features[0]
    del features
    data["cosines"] = review_cosines(data["reviews"], products, data["candidates"], settings["batch_size"])
    if graph_scope == "catalog":
        neighbors = catalog_neighbors(products, config["neighbors"], config["graph_batch_size"])
        np.save(output / "catalog_neighbors.npy", neighbors, allow_pickle=False)
    else:
        neighbors = np.load(reference / "product_neighbors.npy", allow_pickle=False)
    graphs = CandidateGraphs(data["candidates"].numpy(), neighbors)
    graph_stats = {name: graphs.stats(values) for name, values in split.items()}
    print("Built the candidate graphs", graph_stats, flush=True)
    # Compare sparse aggregation with its dense definition on two real queries.
    edges, weights = graphs.batch(torch.arange(2))
    sample = torch.arange(2 * graphs.depth, dtype=torch.float32).reshape(2, graphs.depth, 1)
    adjacency = torch.zeros(2 * graphs.depth, 2 * graphs.depth)
    adjacency[edges[0], edges[1]] = weights
    torch.testing.assert_close(aggregate(sample, (edges, weights)).flatten(), adjacency @ sample.flatten())

    ranks = {"hybrid_80_20": baseline, "fixed_product_gnn": controls}
    training = {}
    reused_mlp = None
    if mlp_run is None:
        valid, test, training["matched_mlp"] = fit("matched_mlp", data, products, None, split, settings, config["seed"], output)
        ranks["matched_mlp"] = (valid, test)
    else:
        receipt = read_json(mlp_run / "summary.json")
        if (receipt["status"] != "complete" or receipt["smoke"] != smoke or receipt["settings"] != settings
                or receipt["reference_summary_sha256"] != file_sha256(reference / "summary.json")):
            raise ValueError("MLP control must match the current pools, graph inputs, and training settings")
        check_hashes(mlp_run, receipt["artifact_sha256"])
        with np.load(mlp_run / "ranks.npz", allow_pickle=False) as previous:
            np.testing.assert_array_equal(previous["inner_queries"], query_rows[inner].numpy())
            np.testing.assert_array_equal(previous["outer_queries"], query_rows[outer].numpy())
            ranks["matched_mlp"] = (previous["inner_matched_mlp"], previous["outer_matched_mlp"])
        training["matched_mlp"] = receipt["training"]["matched_mlp"]
        reused_mlp = {"run_id": mlp_run.name, "summary_sha256": file_sha256(mlp_run / "summary.json")}
    valid, test, training["induced_gcn"] = fit("induced_gcn", data, products, graphs, split, settings, config["seed"], output)
    ranks["induced_gcn"] = (valid, test)
    np.savez_compressed(output / "ranks.npz", inner_queries=query_rows[inner].numpy(), outer_queries=query_rows[outer].numpy(),
                        **{f"{label}_{name}": values for name, pair in ranks.items()
                           for label, values in zip(("inner", "outer"), pair, strict=True)})
    result = {"status": "complete", "smoke": smoke, "device": "cpu", "reference_run": reference.name,
              "reference_summary_sha256": file_sha256(reference / "summary.json"), "graph_stats": graph_stats,
              "graph_scope": graph_scope, "reused_mlp": reused_mlp,
              "candidate_depth": int(data["candidates"].shape[1]), "settings": settings,
              "scope": "Fixed LoRA fold, category prior, and 200 candidates. Matched MLP/GCN share full-pool CE and all inputs. Fixed product GNN is an archived reference with sampled CE. The outer fold has been used in earlier development analysis.",
              "metrics": {name: {"inner": rank_metrics(valid, max_cutoff=10), "outer": rank_metrics(test, max_cutoff=10)}
                          for name, (valid, test) in ranks.items()}, "training": training,
              "outer_paired_induced_gcn": {name: paired_comparison(ranks["induced_gcn"][1], test, config["seed"], 10000)
                                           for name, (_, test) in ranks.items() if name != "induced_gcn"},
              "seconds": time.perf_counter() - started,
              "artifact_sha256": {path.name: file_sha256(path) for path in output.iterdir() if path.is_file()}}
    write_json(output / "summary.json", result)
    return result
