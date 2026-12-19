"""Stage 3d: Top-10 post-processing of the R2_FULL ranking, written as the final CSV.

Starts from the R2_FULL Top-500 fused scores with QQ logits on the Top-30 and paired same-leaf
scores (see test_scores). One listwise linear rescorer (unified_rescorer) reorders the Top-30 of
the post-QQ score using the same-leaf residual, the product-era gap, review-metadata evidence for
reference candidates and review-profile evidence for bare candidates. Its Top-10 is the CSV,
checked against the SHA-256 in the config.
"""

import argparse
from shutil import copyfile
from types import SimpleNamespace

import numpy as np
import torch

from ..common.io import file_sha256, read_json, resolve, save_json, verify_originals
from ..common.runs import lock_run, run_directory
from ..common.submission import write_submission
from ..data.loading import load_raw_source
from ..reranker.overlap_split import review_orders
from .boundary import membership, selected_items
from .category_head import category_leaves, prefix
from .metadata_exchange import (fit_matcher, metadata, profile_predictions, profile_scores, score_edges,
                                statistics, store_residual)
from .overlap_evidence import median_years
from .product_era import item_vectors, predict_year
from .test_scores import gather, test_inputs
from .unified_rescorer import FEATURES, Rescorer, Signals, candidate_columns, feature_tensor, top_ten


def features(cfg, catalog, train, test, data):
    """[queries, depth, features] on the Top-D columns of the post-QQ score."""
    taxonomy, truth, predicted = category_leaves(cfg, catalog, train)
    roots = prefix(np.where(data.linked, truth[data.items], predicted[data.items]), taxonomy, 1)
    rows = {p["item_id"]: i for i, p in enumerate(catalog)}
    ids = np.array([rows[p["item_id"]] for p in train])
    x = item_vectors(catalog, cfg["era"])
    p_year, q_year = predict_year(x, ids, median_years(train), cfg["era"]), median_years(test)
    scores = data.scores
    signals = Signals(base=scores.global_score+scores.qq_bonus, qq_bonus=scores.qq_bonus,
                      correction=data.correction, era_gap=np.abs(q_year[:, None]-p_year[data.items]),
                      linked=data.linked, roots=roots)
    columns = candidate_columns(signals.base, cfg["rescorer"]["depth"])

    seed = cfg["review_order_seed"]
    meta = metadata(train, review_orders(len(train), seed))
    test_meta = metadata(test, np.stack([np.random.default_rng([seed, 3, i]).permutation(5) for i in range(len(test))]))
    # Reference candidates: review-metadata matcher on full 5:5 bags, in development (3:2) units.
    owners = np.full(len(catalog), -1, dtype=np.int64)
    owners[ids] = np.arange(len(train))
    weights, priors = fit_matcher(meta, np.arange(len(train)), [p["category_path"] for p in train],
                                  cfg["reference_metadata"])
    visible = gather(data.linked, columns)
    endpoints = SimpleNamespace(owners=np.where(visible, owners[gather(data.items, columns)], -1))
    reference = cfg["rescorer"]["reference_scale"]*score_edges(endpoints, test_meta, meta, weights, priors,
                                                                cfg["reference_metadata"])
    # Bare candidates: text-predicted, seller-adjusted review profiles.
    profile_cfg = cfg["review_profile"]
    target = statistics(meta)
    prediction = profile_predictions(x, ids, target, profile_cfg)
    adjusted = prediction+store_residual(catalog, ids, target-prediction[ids], profile_cfg["store_shrinkage"])
    profile = profile_scores(SimpleNamespace(columns=columns), data.items, statistics(test_meta), adjusted,
                             target-adjusted[ids], np.arange(1, 7), profile_cfg["profile_degrees_of_freedom"])
    return columns, feature_tensor(signals, columns, reference, profile)


def export(output, cfg):
    originals = verify_originals()
    catalog, train, test = (load_raw_source(k)[0] for k in ("catalog", "train_gold", "test_queries"))
    data = test_inputs(cfg, catalog, train, test)
    columns, x = features(cfg, catalog, train, test, data)
    chosen = top_ten(columns, Rescorer.from_config(cfg["rescorer"]).score(x))

    output.mkdir(parents=True, exist_ok=False)
    path = output / "submission.csv"
    validation = write_submission(path, data.queries, data.products, selected_items(data.items, chosen))
    digest = file_sha256(path)
    report = {"config": cfg, "originals_verified": originals, "features": list(FEATURES),
              "submission": {"sha256": digest, "matches_reference": digest == cfg["expected_sha256"],
                             "changed_vs_base_top10": membership(columns[:, :10], chosen, data.linked),
                             "validation": validation}}
    save_json(output / "summary.json", report)
    print(f"submission: SHA-256 {digest} ({'matches' if digest == cfg['expected_sha256'] else 'DIFFERS'})", flush=True)
    if digest != cfg["expected_sha256"]:
        raise ValueError("The CSV differs from the reference SHA-256 (see summary.json)")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/boundary_postprocess.json")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--student-id", help="Also write <student-id>_final.csv")
    parser.add_argument("--cpu-threads", type=int, default=4)
    args = parser.parse_args()
    if args.cpu_threads < 1 or args.student_id is not None and not args.student_id.isalnum():
        parser.error("Use positive CPU threads and an alphanumeric student ID")
    torch.set_num_threads(args.cpu_threads)
    output = run_directory(args.run_id)
    with lock_run(output):
        if output.exists():
            raise FileExistsError(output)
        export(output, read_json(resolve(args.config)))
        if args.student_id:
            copyfile(output / "submission.csv", output / f"{args.student_id}_final.csv")


if __name__ == "__main__":
    main()
