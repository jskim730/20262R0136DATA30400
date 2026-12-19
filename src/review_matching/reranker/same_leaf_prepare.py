"""Prepare verified token-only inputs for the single-GPU same-leaf Colab run."""

import argparse
import re
from shutil import copyfile

import numpy as np

from ..analysis.r2_qq_errors import load_dev
from ..common.io import atomic_npz, check_hashes, file_sha256, read_json, resolve, save_json, verify_originals
from ..data.loading import load_raw_source
from ..data.split import PathTaxonomy
from ..postprocess.column_norm import top_ten
from .bare_kaggle_prepare import archive_packet


def title_key(row):
    return tuple(re.findall(r"\w+", row["title"].casefold()))


def candidates_for_mining(catalog, train, data, scores, budget):
    query = data["queries"]
    score_rows, values = scores["rows"], scores["scores"]
    if (not np.array_equal(query, scores["query_rows"]) or not np.array_equal(data["gold"], score_rows[:, 0])
            or values.shape != score_rows.shape or not np.isfinite(values).all()):
        raise ValueError("D_new scoring rows do not match the training packet")
    paths = [row["category_path"] for row in train]
    taxonomy = PathTaxonomy([path.split(" > ") for path in paths])
    leaf = taxonomy.leaf_ids(paths)
    catalog_leaf = np.full(len(catalog), -1, dtype=np.int32)
    item_row = {row["item_id"]: i for i, row in enumerate(catalog)}
    if not np.array_equal(data["gold"], [item_row[train[q]["item_id"]] for q in query]):
        raise ValueError("Raw catalog and training packet gold rows differ")
    # Development labels do not enter training selection, even for candidate metadata.
    catalog_leaf[data["gold"]] = leaf[query]
    titles = [title_key(row) for row in catalog]
    result = np.full((len(query), budget), -1, dtype=np.int32)
    excluded = 0
    for i, (q, gold) in enumerate(zip(query, data["gold"], strict=True)):
        ranks = np.argsort(-values[i, 1:], kind="stable")
        proposals = score_rows[i, 1:][ranks]
        shortlist = []
        seen = {titles[gold]}
        for item in proposals[catalog_leaf[proposals] == leaf[q]]:
            title = titles[item]
            if title in seen or not title:
                excluded += 1
                continue
            shortlist.append(item)
            seen.add(title)
            if len(shortlist) == budget:
                break
        result[i, :len(shortlist)] = shortlist
    return result, excluded


def prepare(packet, archive, method_path):
    originals = verify_originals()
    method = read_json(method_path)
    if (not 1 <= method["replacements_per_group"] <= min(7, method["proposals_per_query"])
            or not 0 < method["focused_fraction"] < 1 or method["auxiliary_weight"] <= 0
            or method["assessment_depth"] < 10 or 0 not in method["delta_strengths"]):
        raise ValueError("Invalid same-leaf experiment settings")
    source = resolve("runs/r2_bare_kaggle_20261217/packet")
    base = read_json(source / "plan.json")
    check_hashes(source, base["hashes"])
    packet.mkdir(parents=True)
    inherited = {name: sha for name, sha in base["hashes"].items()
                 if name.startswith("model/") or name in {"training.npz", "r2_tokens.npz", "products.npz"}}
    for name in inherited:
        (packet / name).parent.mkdir(exist_ok=True)
        copyfile(source / name, packet / name)
    catalog, _ = load_raw_source("catalog")
    train, _ = load_raw_source("train_gold")
    train_cache = resolve("runs/dnew_step1_train_e3_20261128_gpu12")
    score_sha = read_json(train_cache / "summary.json")["artifact_sha256"]["scores.npz"]
    check_hashes(train_cache, {"scores.npz": score_sha})
    with np.load(packet / "training.npz", allow_pickle=False) as data, np.load(train_cache / "scores.npz", allow_pickle=False) as scores:
        proposals, excluded = candidates_for_mining(catalog, train, data, scores, method["proposals_per_query"])
        queries = data["queries"]
    cfg = read_json(resolve("configs/r2_qq_errors.json"))
    dev, receipt, labels, orders, items, reference, stages = load_dev(cfg)
    if dev["r2_sha256"] != base["r2_sha256"] or np.intersect1d(queries, labels["queries"]).size:
        raise ValueError("Development split or R2 checkpoint differs from the training packet")
    with np.load(resolve(cfg["development"]) / "packet/development.npz", allow_pickle=False) as data:
        r2_evidence_rows = data["candidates"]
    if not np.array_equal(np.sort(r2_evidence_rows, axis=1), np.sort(items, axis=1)):
        raise ValueError("QQ replay and archived development candidate sets differ")
    atomic_npz(packet / "proposals.npz", candidates=proposals, queries=queries, reviews=orders[queries, :3])
    fit = np.arange(len(items)) < dev["fit_queries"]
    order = np.argsort(-stages["qq"], axis=1, kind="stable")[:, :method["assessment_depth"]]
    eligible = np.zeros(items.shape, dtype=bool)
    np.put_along_axis(eligible, order, True, axis=1)
    eligible &= ~reference
    # The archived fusion replaces pre-QQ Top-30 with separately scaled QQ fusion values.
    chosen = np.argsort(-stages["fusion"], axis=1, kind="stable")[:, :dev["settings"]["qq_depth"]]
    r2_fit = dev["r2_fusion"]
    qq_fit = dev["qq_fusion"]["fusion"]
    r2_slope = r2_fit[2][1] / r2_fit[1][1] / dev["r2_temperature"] / dev["fusion_temperature"]
    qq_slope = qq_fit[2][1] / qq_fit[1][1] / dev["r2_temperature"] / dev["qq_fusion"]["temperature"]
    slope = np.full(items.shape, r2_slope, dtype=np.float64)
    np.put_along_axis(slope, chosen, qq_slope, axis=1)
    atomic_npz(packet / "evaluate.npz", items=items, precolumn=stages["qq_precolumn"], slope=slope,
               eligible=eligible, top10=top_ten(items, stages["qq"]), gold=labels["gold"],
               queries=labels["queries"], reviews=orders[labels["queries"], :3], fit=fit, attached=labels["attached"])
    full = read_json(resolve("runs/dnew_e3_continuation_matched_R2_FULL/summary.json"))["epochs"][-1]["sha256"]
    new_hashes = {name: file_sha256(packet / name) for name in ("proposals.npz", "evaluate.npz")}
    current = {key: base[key] for key in ("schema", "r2_max_length", "r2_review_limit", "training", "probabilities",
                                         "seed", "catalog_size")}
    plan = {**current, "method": method, "hashes": inherited | new_hashes, "labeled_queries": len(train),
            "initializers": {"pilot": base["r2_sha256"], "production": full},
            "originals_verified": originals, "sources": {"base_training": base["sources"], "D_new_scores": score_sha,
                                                         "development": receipt},
            "mining": {"queries": len(queries), "qualified_queries": int((proposals >= 0).any(1).sum()),
                       "candidate_pairs": int((proposals >= 0).sum()), "duplicate_title_exclusions": excluded},
            "evaluation": {"column_strength": dev["column_strength"], "n": len(items),
                           "pairs_per_checkpoint": int(eligible.sum()), "fit_queries": int(fit.sum())}}
    save_json(packet / "plan.json", plan)
    archive_packet(packet, archive)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet", required=True)
    parser.add_argument("--archive", required=True)
    parser.add_argument("--config", default="configs/r2_same_leaf_colab.json")
    args = parser.parse_args()
    packet, archive = resolve(args.packet), resolve(args.archive)
    if packet.exists() or archive.exists():
        raise FileExistsError("Choose a fresh packet and archive path")
    prepare(packet, archive, resolve(args.config))


if __name__ == "__main__":
    main()
