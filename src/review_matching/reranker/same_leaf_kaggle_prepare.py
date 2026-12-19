"""Freeze the 0.86524 Top-30 scope and pack numeric inputs for paired R2 inference."""

import argparse
import csv
from shutil import copyfile

import numpy as np

from ..analysis.qq_category_probe import adjustments
from ..analysis.qq_postprocess import protect_bare
from ..analysis.qq_transfer import column, replay_precolumn, support
from ..common.io import atomic_npz, check_hashes, file_sha256, read_json, resolve, save_json, verify_originals
from ..common.submission import validate_submission
from ..data.loading import load_raw_source
from ..data.processed import ProcessedSource
from ..postprocess.query_top30_full import read_full_plan
from .bare_kaggle_prepare import archive_packet
from .expansion_inputs import review_month
from .qq_boundary import pack, tokenize
from .qq_boundary_kaggle import tokenizer_at


BASELINE = "runs/qq_postprocess_final_20261218/qq_positive_keep_bare.csv"
BASELINE_SHA256 = "c17ee8c6693af8f3804adcc54963f479d1edf8015c93555efc10c5f2d7a0104a"
DEPTH = 30


def selected_top30(items, submitted, sorted_by_score):
    """Preserve submitted slots 1-10 and fill 11-30 from the final score ordering."""
    tail = np.take_along_axis(items, sorted_by_score[:, :DEPTH], axis=1)
    excluded = (tail[:, :, None] == submitted[:, None, :]).any(axis=2)
    keep = ~excluded & (np.cumsum(~excluded, axis=1) <= DEPTH - 10)
    if not (keep.sum(1) == DEPTH - 10).all():
        raise ValueError("The score cache cannot fill the remaining Top-30 slots")
    return np.column_stack((submitted, tail[keep].reshape(len(items), DEPTH - 10)))


def candidate_scope(*, include_scores=False, include_column_input=False):
    cfg = read_json(resolve("configs/qq_postprocess_086514.json"))
    root = resolve(cfg["test_root"])
    plan, data = read_full_plan(root)
    with np.load(root / "submission_ids.npz", allow_pickle=False) as ids:
        queries, products = ids["query_ids"], ids["catalog_ids"]
    catalog, catalog_sha = load_raw_source("catalog")
    train, train_sha = load_raw_source("train_gold")
    if not np.array_equal(products, [row["item_id"] for row in catalog]):
        raise ValueError("Raw catalog and archived catalog positions differ")
    product_rows = {item: row for row, item in enumerate(products)}
    sizes = support(len(products), np.asarray([product_rows[row["item_id"]] for row in train]),
                    [row["category_path"] for row in train])
    items = data["candidates"]
    pre = replay_precolumn(cfg["test_root"], plan, data)
    zero = replay_precolumn(cfg["test_root"], plan, data, qq_weight=0.)
    prior = adjustments(sizes, cfg["category"])["incumbent"][items]
    strength = plan["column_strength"]
    column_input = (items, pre + prior, len(products), strength)
    control = column(*column_input)
    boosted = pre + prior + (cfg["qq_signed_weight"] - 1.) * np.maximum(pre - zero, 0.)
    final_scores = column(items, boosted, len(products), strength)
    submitted = protect_bare(items, control, final_scores, sizes[items] > 0)
    baseline = resolve(BASELINE)
    check_hashes(baseline.parent, {baseline.name: BASELINE_SHA256})
    validate_submission(baseline, queries.tolist(), products.tolist())
    with baseline.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        next(reader)
        for stored, replayed in zip(reader, submitted, strict=True):
            if stored[1:] != products[replayed].tolist():
                raise ValueError("Failed to reproduce the 0.86524 ordered Top-10")
    scope = selected_top30(items, submitted, np.argsort(-final_scores, axis=1, kind="stable"))
    if not np.array_equal(data["test_rows"], np.arange(len(queries))):
        raise ValueError("QQ review orders and raw test-query positions differ")
    result = (queries, products, data["orders"][:len(queries), :3], scope, sizes[scope] == 0,
              {"catalog_raw": catalog_sha, "train_gold_raw": train_sha, "qq_candidate_source": plan["candidate_source"],
               "processed_test_queries": plan["test_sha256"]})
    if not (include_scores or include_column_input):
        return result
    columns = np.empty_like(scope)
    qq_fusion = np.zeros(scope.shape, dtype=bool)
    for q, row in enumerate(items):
        lookup = {item: j for j, item in enumerate(row)}
        columns[q] = [lookup[item] for item in scope[q]]
        qq_fusion[q] = np.isin(columns[q], data["top"][q])
    result = result, np.take_along_axis(control, columns, axis=1), columns, qq_fusion, plan
    return (*result, column_input) if include_column_input else result


def build_packet(packet, output_zip, training_summary, assessment):
    originals = verify_originals()
    pilot_root = resolve("runs/r2_same_leaf_colab_20261217/packet")
    pilot = read_json(pilot_root / "plan.json")
    training = read_json(training_summary)
    evaluation = read_json(assessment)
    new_sha = training["epochs"][-1]["sha256"]
    if (training["steps"] != 1125 or training["epochs"][-1]["epoch"] != 1
            or evaluation["smoke"] or evaluation["mode"] != "pilot" or evaluation["checkpoint_sha256"] != new_sha):
        raise ValueError("Expected matching completed single-GPU pilot training and evaluation receipts")
    qids, pids, reviews, top30, bare, sources = candidate_scope()
    q, rank0 = np.where(bare)
    if len(q) != 463360 or len(qids) != 19858:
        raise ValueError("Replayed Top-30 scope differs from the measured comparison")
    source = ProcessedSource()
    test, test_sha = source("test_queries")
    if test_sha != sources["processed_test_queries"] or not np.array_equal(qids, [row["query_id"] for row in test]):
        raise ValueError("Token input differs from the archived test-query order or processed reviews")
    packet.mkdir(parents=True)
    inherited = {name: sha for name, sha in pilot["hashes"].items()
                 if name.startswith("model/") or name == "products.npz"}
    check_hashes(pilot_root, inherited)
    for filename in inherited:
        (packet / filename).parent.mkdir(exist_ok=True)
        copyfile(pilot_root / filename, packet / filename)
    tokenizer = tokenizer_at(packet)
    available = pilot["r2_max_length"] - tokenizer.num_special_tokens_to_add(pair=True)
    review_limit = max(available // 2, pilot["r2_review_limit"])
    texts = [""] * (5 * len(test))
    positions = []
    for i, order in enumerate(reviews):
        for index in map(int, order):
            review = test[i]["reviews"][index]
            month = review_month(review)
            flat = 5*i+index
            texts[flat] = f"[{month}] {review['text']}" if month else review["text"]
            positions.append(flat)
    tokens = [[] for _ in texts]
    for index, result in zip(positions, tokenize(tokenizer, [texts[i] for i in positions], review_limit), strict=True):
        tokens[index] = result
    pack(tokens, packet / "r2_tokens.npz")
    atomic_npz(packet / "coordinates.npz", query=q.astype(np.int32), rank=(rank0+1).astype(np.int8),
               item=top30[q,rank0].astype(np.int32), top30=top30, bare=bare,
               query_ids=qids, catalog_ids=pids, reviews=reviews.astype(np.int8))
    hashes = inherited | {name: file_sha256(packet / name) for name in ("coordinates.npz", "r2_tokens.npz")}
    plan = {"schema": 1, "baseline_sha256": BASELINE_SHA256, "baseline_reported_score": .86524,
            "queries": len(qids), "depth": DEPTH, "pairs_per_checkpoint": len(q), "already_top10_pairs": int((rank0 < 10).sum()),
            "r2_max_length": pilot["r2_max_length"], "r2_review_limit": pilot["r2_review_limit"],
            "scoring": pilot["method"]["scoring"], "block_pairs": pilot["method"]["scoring_block"],
            "weights": {"old": pilot["initializers"]["pilot"], "new": new_sha}, "hashes": hashes,
            "sources": sources | {"pilot_training_receipt_sha256": file_sha256(training_summary),
                                 "pilot_assessment_receipt_sha256": file_sha256(assessment)},
            "original_files_verified": originals}
    save_json(packet / "plan.json", plan)
    archive_packet(packet, output_zip)
    print(f"Scope verified: {len(qids):,} queries, {len(q):,} pairs per model.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet", required=True)
    parser.add_argument("--archive", required=True)
    parser.add_argument("--training-summary", required=True)
    parser.add_argument("--assessment", required=True)
    args = parser.parse_args()
    packet, archive = resolve(args.packet), resolve(args.archive)
    if packet.exists() or archive.exists():
        raise FileExistsError("Use fresh output paths")
    build_packet(packet, archive, resolve(args.training_summary), resolve(args.assessment))


if __name__ == "__main__":
    main()
