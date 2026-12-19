"""Category leaves of catalog products: training labels where known, otherwise the archived
Contriever category head's prediction over cached product features."""

import numpy as np
import torch

from ..common.io import check_hashes, read_json, resolve
from ..data.split import PathTaxonomy
from ..retrieval.stage1_model import PathHead


def prefix(leaf, taxonomy, depth):
    return np.where(leaf >= 0, taxonomy.leaf_prefix[leaf, depth-1], -1)


@torch.inference_mode()
def predicted_leaves(cfg, taxonomy, catalog_size):
    folder = resolve(cfg["category_head"])
    check_hashes(folder, cfg["category_head_sha256"])
    settings = read_json(resolve(cfg["category_head_settings"]))
    saved = torch.load(folder / "heads.pt", map_location="cpu", weights_only=True)
    # The archive holds a query head and a product head; only the product head is applied here.
    heads = torch.nn.ModuleList([PathHead(768, taxonomy, settings["category"], "conditional") for _ in range(2)])
    heads.load_state_dict(saved["state"], strict=True)
    heads.eval()
    with np.load(folder / "product_features.npz", allow_pickle=False) as archive:
        values, rows = archive["values"], archive["rows"]
        if archive["identity"].item() != saved["identity"] or len(values) != len(np.unique(rows)):
            raise ValueError("Mismatched feature cache, row IDs or head identity")
    probs = torch.cat([heads[1](t).exp().cpu() for t in torch.from_numpy(values).split(256)]).numpy()
    if not np.isfinite(probs).all() or not np.allclose(probs.sum(1), 1, atol=2e-5):
        raise ValueError("Category paths do not form valid posterior distributions")
    predictions = np.full(catalog_size, -1, dtype=np.int32)
    predictions[rows] = probs.argmax(1)
    return predictions


def category_leaves(cfg, catalog, train):
    """Return the taxonomy, known training leaves (-1 elsewhere) and predicted leaves."""
    routes = resolve("data/raw/category_taxonomy.txt").read_text(encoding="utf-8-sig").splitlines()
    taxonomy = PathTaxonomy([row.split(" > ") for row in routes if row.strip()])
    train_leaf = taxonomy.leaf_ids([row["category_path"] for row in train])
    if len(np.unique(train_leaf)) != len(taxonomy.paths):
        raise ValueError("Training category labels differ from the supplied taxonomy")
    rows = {p["item_id"]: i for i, p in enumerate(catalog)}
    truth = np.full(len(catalog), -1, dtype=np.int32)
    truth[np.asarray([rows[r["item_id"]] for r in train])] = train_leaf
    return taxonomy, truth, predicted_leaves(cfg, taxonomy, len(catalog))
