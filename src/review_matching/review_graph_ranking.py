"""Rerank identical Top-200 pools with graph features and trainable two-hop messages."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .contriever_maxsim_data import fingerprint
from .dense_experiment import read_json, resolve
from .document_expansion_evaluation import fusion_inputs, logits_for, metrics, paired, temperature_for
from .encoder_data import file_sha256
from .maxsim_experiment import atomic_npz
from .modernbert_candidates import save_json
from .modernbert_ranking import gold_ranks
from .review_graph import keep_references, memory, propagate, split_positions
from .review_overlap_probe import fit_logistic
from .submission_postprocess import checked_file


def ce_cache(cfg, data):
    pools = data.base[:, :200]
    values = {"rows": pools, "scores": np.empty(pools.shape, dtype=np.float32)}
    extras, receipts = [], []
    for name, path, select in zip(("fit", "assessment"), cfg["ce_runs"], split_positions(data), strict=True):
        folder = resolve(path)
        run = read_json(folder / "execution.json")
        summary = read_json(folder / "summary.json")
        if (run["half"] != name or run["mode"] != "score" or run["kind"] != "probe" or run["smoke"]
                or run["arm"] != "R3_RAW" or run["epoch"] != 1 or run["retrieval"]["inputs"] != data.source["inputs"]
                or fingerprint(run) != summary["identity"]):
            raise ValueError(f"Unexpected CE score provenance for {name}")
        score_path = checked_file(folder, summary, "scores.npz")
        receipts.append((run["checkpoint_sha256"], run["tokenizer_sha256"], file_sha256(score_path)))
        with np.load(score_path, allow_pickle=False) as saved:
            mapping = {int(q): i for i, q in enumerate(saved["query_rows"])}
            at = np.array([mapping[int(q)] for q in data.queries[select]])
            scores, rows = saved["scores"], saved["rows"]
            query, column, score = (saved[f"extra_{key}"] for key in ("query", "column", "scores"))
            if (not np.array_equal(rows[at], pools[select]) or scores.dtype != np.float32
                    or not np.isfinite(scores).all() or not np.isfinite(score).all()
                    or query.shape != column.shape or column.shape != score.shape
                    or np.any((query < 0) | (query >= len(rows)) | (column < 0) | (column >= rows.shape[1]))
                    or len(np.unique(query * rows.shape[1] + column)) != len(query)):
                raise ValueError(f"CE logits do not align with canonical candidates for {name}")
            values["scores"][select] = scores[at]
            position = np.full(len(rows), -1, dtype=np.int32)
            position[at] = select
            include = position[query] >= 0
            extras.append((position[query[include]], column[include], score[include]))
    if receipts[0][:2] != receipts[1][:2]:
        raise ValueError("Fit and assessment CE weights/tokenizers differ")
    for name, parts in zip(("extra_query", "extra_column", "extra_scores"), zip(*extras, strict=True), strict=True):
        values[name] = np.concatenate(parts)
    return values, receipts


def category_ids(data, keep):
    category = np.full(len(data.catalog), -1, dtype=np.int32)
    leaf_paths = {}
    for ref in np.flatnonzero(keep):
        label = data.train[ref]["category_path"]
        path = tuple(label) if isinstance(label, list) else label
        category[data.products[ref]] = leaf_paths.setdefault(path, len(leaf_paths))
    return category


def graph_features(cfg, data, pools, refs, similarities, owners, reference_ranks, categories):
    """[Q,K] candidates -> [Q,K,2] propagation stats and [Q,K,N,5] ordered edge slots."""
    n_queries, width = pools.shape
    edges = np.zeros((n_queries, width, refs.shape[1], 5), dtype=np.float32)
    feature = np.zeros((n_queries, width, 2), dtype=np.float64)
    for q, (items, ref, sim) in enumerate(zip(pools, refs, similarities, strict=True)):
        valid = ref >= 0
        owner_items = data.products[ref[valid]]
        ranked = reference_ranks[np.searchsorted(owners, ref[valid])]
        b, _, support = propagate(sim[valid], ranked, cfg["rrf_constant"])
        slots = edges[q]
        slots[:, valid, 0] = 1. / (1 + np.flatnonzero(valid))
        slots[:, valid, 1] = items[:, None] == owner_items
        matches = items[:, None, None] == ranked[None]
        slots[:, valid, 2] = (matches / np.arange(1., ranked.shape[1] + 1)).sum(axis=-1)
        slots[:, valid, 3] = 1.
        slots[:, valid, 4] = ((categories[items, None] >= 0)
                              & (categories[items, None] == categories[owner_items][None]))
        catalog_index = {int(item): i for i, item in enumerate(items)}
        for rank, (item, count) in enumerate(zip(b, support, strict=True), 1):
            if int(item) in catalog_index:
                feature[q, catalog_index[int(item)]] = 1. / rank, count
    return feature, edges


def make_inputs(cfg, data, evidence, cache, pair, owners, reference_ranks, rate, temperature=None):
    pools, similarity, inputs, slots = cache["rows"], pair[1], [], []
    for positions in split_positions(data):
        keep = keep_references(data, positions, rate)
        visible = np.zeros(len(data.catalog), dtype=bool)
        visible[data.products[keep]] = True
        rows = pools[positions]
        scores = logits_for(cache, visible)[positions]
        if temperature is None:
            temperature = temperature_for(scores, data.baseline[positions], visible[rows])
        old = evidence.features(positions, rows, keep, len(data.catalog))
        ranked, f0 = fusion_inputs(rows, scores, old, temperature, "ce_text_time_rrf")
        f1, edges = graph_features(cfg, data, ranked, pair[0][positions], similarity[positions], owners,
                                   reference_ranks, category_ids(data, keep))
        inputs.append((ranked, f0, np.concatenate((f0, f1), axis=-1)))
        slots.append(edges)
    rows, base, extended = (np.concatenate(parts) for parts in zip(*inputs, strict=True))
    return rows, base, extended, np.concatenate(slots), temperature


class CandidateMLP(nn.Module):
    def __init__(self, neighbors, features, width, category):
        super().__init__()
        self.category = category
        inputs = features + neighbors * (4 + int(category))
        self.network = nn.Sequential(nn.Linear(inputs, width), nn.ReLU(), nn.Linear(width, 1))

    def forward(self, features, edges):
        slots = edges if self.category else edges[..., :4]
        return self.network(torch.cat((features, slots.flatten(-2)), dim=-1)).squeeze(-1)


class CandidateGNN(nn.Module):
    def __init__(self, features, width, category):
        super().__init__()
        self.query_to_reference = nn.Linear(2, width)
        self.reference_to_item = nn.ModuleList(nn.Linear(width + 1, width) for _ in range(2 + int(category)))
        self.readout = nn.Sequential(nn.Linear(features + width, width), nn.ReLU(), nn.Linear(width, 1))

    def forward(self, features, edges):
        # Each query-to-reference edge is shared across candidates. Gather only real
        # reference-to-item edges before applying each relation's message transform.
        batch, candidates, _ = features.shape
        reference = F.relu(self.query_to_reference(edges[:, 0][..., (0, 3)]))
        messages = features.new_zeros((batch * candidates, reference.shape[-1]))
        for relation, transform in zip((1, 2, 4), self.reference_to_item):
            matrix = edges[..., relation]
            q, item, neighbor = (matrix > 0).nonzero(as_tuple=True)
            weight = matrix[q, item, neighbor, None]
            message = F.relu(transform(torch.cat((reference[q, neighbor], weight), dim=-1)))
            messages = messages.index_add(0, q * candidates + item, message * weight)
        aggregated = messages.view(batch, candidates, -1)
        return self.readout(torch.cat((features, aggregated), dim=-1)).squeeze(-1)


def linear_logits(features, fit):
    mean, scale, coefficients = fit
    return ((features - mean) / scale) @ coefficients[:-1] + coefficients[-1]


def category_features(features, edges, category):
    if category:
        support = edges[..., 4].sum(axis=-1, keepdims=True)
        return np.concatenate((features, support), axis=-1)
    return features


def train_model(method, features, edges, base_logits, labels, fit_count, options, seed, category):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    features = category_features(features, edges, category)
    mean = features[:fit_count].mean(axis=(0, 1))
    scale = features[:fit_count].std(axis=(0, 1))
    scale[scale == 0] = 1.
    tensors = tuple(torch.tensor(array, dtype=torch.float32)
                    for array in ((features - mean) / scale, edges, base_logits, labels))
    if method == "MLP":
        model = CandidateMLP(edges.shape[-2], features.shape[-1], options["mlp_width"], category)
    else:
        model = CandidateGNN(features.shape[-1], options["gnn_width"], category)
    optimizer = torch.optim.AdamW(model.parameters(), lr=options["learning_rate"],
                                  weight_decay=options["weight_decay"])
    batch = options["batch_queries"]
    loss_history = []
    for _ in range(options["epochs"]):
        losses = []
        for ids in np.array_split(rng.permutation(fit_count), (fit_count + batch - 1) // batch):
            x, e, offset, target = (part[ids] for part in tensors)
            optimizer.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(offset + model(x, e), target)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite ranking loss")
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        loss_history.append(float(np.mean(losses)))
    model.eval()
    settings = {"mean": mean, "scale": scale, "category": category}
    return model, settings, {"loss": loss_history, "parameters": sum(p.numel() for p in model.parameters())}


@torch.inference_mode()
def neural_logits(model, settings, features, edges, offset):
    features = category_features(features, edges, settings["category"])
    x = torch.tensor((features - settings["mean"]) / settings["scale"], dtype=torch.float32)
    blocks = [model(x[start:start+16], torch.from_numpy(edges[start:start+16])).numpy()
              for start in range(0, len(edges), 16)]
    return offset + np.concatenate(blocks)


def evaluate_top200(cfg, data, output, graph, owners, reference_ranks, *, variant):
    cache, receipts = ce_cache(cfg, data)
    evidence = memory(data)
    primary = str(data.options["fit_overlap"])
    fit, assess = split_positions(data)
    pairs = [("F1", "F0"), ("MLP", "F1"), ("GNN", "MLP"),
             ("GNN_category", "GNN"), ("MLP_category", "MLP"), ("GNN_category", "MLP_category")]
    results, ranks_artifact, state = {}, {}, {}
    fits, trained, temperature = None, {}, None
    for rate in (primary, *(key for key in graph if key != primary)):
        rows, f0, f1, edges, temperature = make_inputs(cfg, data, evidence, cache, graph[rate], owners,
                                                       reference_ranks, rate, temperature)
        labels = rows == data.label[:, None]
        if fits is None:
            fits = [fit_logistic(features[fit], rows[fit], data.label[fit], data.options["logistic_l2"])
                    for features in (f0, f1)]
        scores = {"F0": linear_logits(f0, fits[0]), "F1": linear_logits(f1, fits[1])}
        training = {}
        for method in ("MLP", "GNN"):
            for category in (False, True):
                name = f"{method}_category" if category else method
                if name not in trained:
                    model, settings, report = train_model(method, f1, edges, scores["F0"], labels, len(fit),
                                                          cfg["training"], data.options["seed"], category)
                    trained[name] = model, settings
                    training[name] = report
                    print(f"Trained {name}: {report['parameters']} parameters, "
                          f"loss {report['loss'][0]:.6f} -> {report['loss'][-1]:.6f}", flush=True)
                    state[f"{name}_mean"] = settings["mean"]
                    state[f"{name}_scale"] = settings["scale"]
                    state.update({f"{name}_{key}": value.detach().numpy() for key, value in model.state_dict().items()})
                model, settings = trained[name]
                scores[name] = neural_logits(model, settings, f1[assess], edges[assess], scores["F0"][assess])
        ranks = {"raw_ce": gold_ranks(rows[assess], data.label[assess])}
        for name, logits in scores.items():
            actual = logits[assess] if name in ("F0", "F1") else logits
            if not np.isfinite(actual).all():
                raise ValueError(f"Nonfinite predictions for {name}")
            order = np.argsort(-actual, axis=1, kind="stable")
            ranks[name] = gold_ranks(np.take_along_axis(rows[assess], order, axis=1), data.label[assess])
        present = data.present[rate][assess]
        opts = {"probe": data.options}
        results[rate] = {"training": training, "metrics": {k: metrics(v, present) for k, v in ranks.items()},
                         "comparisons": {f"{a}_vs_{b}": paired(opts, ranks[a], ranks[b], present) for a, b in pairs}}
        ranks_artifact.update({f"{rate}_{k}": v for k, v in ranks.items()})
        print(f"Fixed Top-200 evaluation: overlap {rate}", flush=True)
    stem = "fixed200" if variant == "full" else "fixed200_bm25"
    atomic_npz(output / f"{stem}_ranks.npz", query_rows=data.queries[assess], **ranks_artifact)
    atomic_npz(output / f"{stem}_models.npz", **state)
    save_json(output / f"{stem}_metrics.json",
              {"rates": results, "temperature": temperature, "ce_receipts": receipts,
               "fits": [[x.tolist() for x in record] for record in fits], "graph_source": variant,
               "assessment_queries": len(assess)})
