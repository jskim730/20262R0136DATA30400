"""Stage 3d: Top-10 boundary post-processing of the R2_FULL ranking, written as the final CSV.

Starts from the R2_FULL Top-500 fused scores with QQ logits on the Top-30 and paired same-leaf
scores (see test_scores), then applies four steps, each changing at most one slot per query:
  1. same-leaf / QQ / root-category decision with the product-era term   (boundary.era_swap)
  2. one CE-confirmed bare exchange with updated column competition        (boundary.bare_exchange)
  3. one reference-for-reference exchange from review metadata              (metadata_exchange)
  4. one bare-for-bare exchange from seller-adjusted review profiles        (metadata_exchange)
The CSV of each step is checked against the SHA-256 values in the config.
"""

import argparse
from shutil import copyfile

import numpy as np
import torch

from ..common.io import file_sha256, read_json, resolve, save_json, verify_originals
from ..common.runs import lock_run, run_directory
from ..common.submission import write_submission
from ..data.loading import load_raw_source
from ..reranker.overlap_split import review_orders
from .boundary import bare_exchange, era_swap, selected_items
from .category_head import category_leaves, prefix
from .metadata_exchange import metadata, profile_exchange, reference_exchange
from .overlap_evidence import median_years
from .product_era import item_vectors, predict_year
from .test_scores import gather, test_inputs


def export(output, cfg):
    originals = verify_originals()
    catalog, train, test = (load_raw_source(k)[0] for k in ("catalog", "train_gold", "test_queries"))
    data = test_inputs(cfg, catalog, train, test)
    taxonomy, truth, predicted = category_leaves(cfg, catalog, train)
    roots = prefix(np.where(data.linked, truth[data.items], predicted[data.items]), taxonomy, 1)
    rows = {p["item_id"]: i for i, p in enumerate(catalog)}
    ids = np.array([rows[p["item_id"]] for p in train])
    x = item_vectors(catalog, cfg["era"])
    p_year, q_year = predict_year(x, ids, median_years(train), cfg["era"]), median_years(test)
    boundary = cfg["boundary"]

    step1 = era_swap(data, roots, taxonomy.sizes[0], q_year, p_year, boundary)
    step2, pairs, utility_delta = bare_exchange(data, step1, q_year, p_year, boundary, len(catalog))

    owners = np.full(len(catalog), -1, dtype=np.int32)
    owners[ids] = np.arange(len(train))
    meta = metadata(train, review_orders(len(train), cfg["review_order_seed"]))
    seed = cfg["review_order_seed"]
    test_meta = metadata(test, np.stack([np.random.default_rng([seed, 3, i]).permutation(5) for i in range(len(test))]))
    step3 = reference_exchange(data, step2, meta, test_meta, [p["category_path"] for p in train], owners,
                               cfg["reference_exchange"])

    scores = data.scores
    bare_base = (scores.global_score + boundary["leaf_strength"]*data.correction
                 - boundary["era_weight"]*np.abs(q_year[:, None]-p_year[data.items]))
    np.put_along_axis(bare_base, pairs.order, gather(bare_base, pairs.order)+utility_delta, axis=1)
    step4 = profile_exchange(data, step3, bare_base, meta, test_meta, x, ids, catalog, cfg["profile_exchange"])

    output.mkdir(parents=True, exist_ok=False)
    report = {"config": cfg, "originals_verified": originals, "steps": {}}
    for name, columns in (("step2", step2), ("step3", step3), ("submission", step4)):
        path = output / f"{name}.csv"
        validation = write_submission(path, data.queries, data.products, selected_items(data.items, columns))
        digest = file_sha256(path)
        report["steps"][name] = {"sha256": digest, "changed_queries": int((columns != step1).any(1).sum()),
                                 "matches_reference": digest == cfg["expected_sha256"][name],
                                 "validation": validation}
    save_json(output / "summary.json", report)
    for name, step in report["steps"].items():
        print(f"{name}: SHA-256 {step['sha256']} ({'matches' if step['matches_reference'] else 'DIFFERS'})",
              flush=True)
    if not all(step["matches_reference"] for step in report["steps"].values()):
        raise ValueError("A step's CSV differs from the reference SHA-256 (see summary.json)")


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
