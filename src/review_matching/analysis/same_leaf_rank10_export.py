"""Replay and export the fit-evaluated rank-10 rules from paired Kaggle logits."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from zipfile import ZipFile

import numpy as np

from .same_leaf_challenger_audit import center
from ..common.io import check_hashes, file_sha256, fingerprint, read_json, resolve, save_json
from ..common.submission import write_submission
from ..postprocess.calibration import frozen_logistic
from ..reranker import same_leaf_kaggle
from ..reranker.same_leaf_kaggle_prepare import BASELINE_SHA256, candidate_scope


def load_result(path, packet):
    plan = read_json(packet / "plan.json")
    check_hashes(packet, {"coordinates.npz": plan["hashes"]["coordinates.npz"]})
    if plan["baseline_sha256"] != BASELINE_SHA256:
        raise ValueError("Prepared scoring packet belongs to another incumbent")
    with ZipFile(path) as bundle:
        if sorted(bundle.namelist()) != ["coordinates.npz", "plan.json", "score_receipt.json", "test_scores.npz"]:
            raise ValueError("Unexpected files in the return archive")
        recorded = json.loads(bundle.read("plan.json"))
        receipt = json.loads(bundle.read("score_receipt.json"))
        coords = bundle.read("coordinates.npz")
        scores = bundle.read("test_scores.npz")
    identity = fingerprint(plan)
    coord_sha = sha256(coords).hexdigest()
    scorer_sha = file_sha256(resolve("src/review_matching/reranker/same_leaf_kaggle.py"))
    run_id = fingerprint([identity, False, 2, receipt["torch"], "cuda", plan["scoring"], scorer_sha])
    pairs = plan["pairs_per_checkpoint"]
    if (recorded != plan or receipt["smoke"] or receipt["world_size"] != 2
            or receipt["baseline_sha256"] != BASELINE_SHA256 or receipt["checkpoint_sha256"] != plan["weights"]
            or receipt["pairs_per_checkpoint"] != pairs or receipt["queries_in_plan"] != plan["queries"]
            or receipt["depth"] != plan["depth"] or receipt["plan_sha256"] != identity
            or receipt["run_identity"] != run_id or receipt["scores_sha256"] != sha256(scores).hexdigest()
            or receipt["coordinates_sha256"] != coord_sha or coord_sha != plan["hashes"]["coordinates.npz"]
            or set(receipt["stages"]) != {"old", "new"}
            or any(s["pairs"] != pairs for s in receipt["stages"].values())):
        raise ValueError("Scoring receipt does not match the full verified test packet")
    with np.load(BytesIO(scores), allow_pickle=False) as data:
        if (data["smoke"].item() or data["plan_sha256"].item() != identity
                or data["coordinates_sha256"].item() != coord_sha or data["identity"].item() != run_id):
            raise ValueError("Scores do not belong to this plan or execution")
        old, new = data["old"], data["new"]
    if any(s.shape != (pairs,) or s.dtype != np.float32 or not np.isfinite(s).all() for s in (old, new)):
        raise ValueError("Invalid or incomplete paired GPU scores")
    coordinates = same_leaf_kaggle.verified_coordinates(packet, plan)
    return coordinates, old, new, receipt


def logit_slopes(qq_plan, qq_fusion):
    cfg = read_json(resolve("configs/final_submission.json"))
    folder = resolve(cfg["calibration_run"])
    check_hashes(folder, {"r2full_dev.json": cfg["calibration_sha256"]})
    base, r2_temperature, base_temperature = frozen_logistic(folder)
    graph = resolve("runs/qq_graph_probe_20261215/weights.json")
    check_hashes(graph.parent, {graph.name: qq_plan["weights_sha256"]})
    augmented = read_json(graph)["augmented"]
    qq = augmented["fusion"]
    if (base_temperature != qq_plan["r2_fusion_temperature"]
            or augmented["temperature"] != qq_plan["qq_fusion_temperature"]):
        raise ValueError("Temperature differs from the replayed submission calibration")
    base_slope = base[2][1]/base[1][1]/r2_temperature/base_temperature
    qq_slope = qq[2][1]/qq[1][1]/r2_temperature/augmented["temperature"]
    return np.where(qq_fusion, qq_slope, base_slope)


def rank10_rule(top, bare, verification_logits, correction, bare_scores, columns, strength):
    # The parent controlled bare membership. Keep its score and normalization fixed.
    gap = bare_scores[:, 10:] - bare_scores[:, 9:10]
    allowed = (bare[:, 9:10] & bare[:, 10:] & (correction[:, 10:] > 0)
               & (verification_logits[:, 10:] > verification_logits[:, 9:10]))
    if (gap[bare[:, 9:10] & bare[:, 10:]] > 1e-10).any():
        raise ValueError("Archived bare membership is inconsistent with the parent score ordering")
    margin = np.where(allowed, gap + strength*correction[:, 10:], -np.inf)
    # The development comparator breaks ties by the original Top-500 column order.
    order = np.lexsort((columns[:, 10:], -margin), axis=1)
    chosen = order[:, 0]
    q = np.arange(len(top))
    active = margin[q, chosen] > 0
    result = top[:, :10].copy()
    winner_rank = chosen+10
    result[active, 9] = top[q[active], winner_rank[active]]
    if not np.array_equal(result[:, :9], top[:, :9]) or (active & ~(bare[:, 9] & bare[q, winner_rank])).any():
        raise ValueError("Only a bare-for-bare change to rank 10 is allowed")
    original_ranks = winner_rank[active]+1
    return result, {"changed_rows": int(active.sum()),
                    "from_11_to_20": int((original_ranks<=20).sum()),
                    "from_21_to_30": int((original_ranks>20).sum()),
                    "median_promoted_from_rank": float(np.median(original_ranks)) if active.any() else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--returned", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    packet = resolve("runs/r2_same_leaf_top30_kaggle_20261218/packet")
    returned = resolve(args.returned)
    coords, old, new, receipt = load_result(returned, packet)
    print(f"Verified {len(old):,} score pairs per checkpoint.", flush=True)
    scope, bare_scores, columns, qq_fusion, qq_plan = candidate_scope(include_scores=True)
    qids, pids, reviews, top, bare, _ = scope
    for key, values in (("query_ids", qids), ("catalog_ids", pids), ("reviews", reviews), ("top30", top), ("bare", bare)):
        if not np.array_equal(coords[key], values):
            raise ValueError(f"Returned coordinates differ from the replayed incumbent: {key}")
    q, c = coords["query"], coords["rank"].astype(int)-1
    new_logits = np.zeros(top.shape, dtype=np.float64)
    raw_delta = np.zeros_like(new_logits)
    new_logits[q,c] = new
    raw_delta[q,c] = new.astype(np.float64)-old
    correction = center(raw_delta, bare)*logit_slopes(qq_plan, qq_fusion)
    output = resolve(args.output)
    output.mkdir(parents=True, exist_ok=False)
    variants = {}
    predictions = []
    dev = read_json(resolve("runs/r2_same_leaf_colab_20261217/dev_challenger_audit_final.json"))
    matched = dev["experiments"]["qq_086524"]["depths"]["30"]["rank10_swap"]["rank10_matched_strengths"]
    for strength in (1., 3.):
        prediction, stats = rank10_rule(top, bare, new_logits, correction, bare_scores, columns, strength)
        filename = f"same_leaf_086524_rank10_x{int(strength)}.csv"
        validation = write_submission(output / filename, qids.tolist(), pids.tolist(), prediction)
        report = next(r for r in matched if r["family"] == "rank10_and_new_R2_confirmation" and r["parameter"] == strength)
        variants[str(int(strength))] = {**stats, "file": filename, "sha256": file_sha256(output / filename),
                                       "validation": validation, "development": report["all"]}
        predictions.append(prediction)
    active = [v[:,9] != top[:,9] for v in predictions]
    compare = {"changed_at_both_strengths": int((active[0]&active[1]).sum()),
               "same_replacement_at_both_strengths": int((active[0]&active[1]&(predictions[0][:,9]==predictions[1][:,9])).sum()),
               "rank10_differs_between_variants": int((predictions[0][:,9]!=predictions[1][:,9]).sum())}
    summary = {"return_archive_sha256": file_sha256(returned), "score_receipt": receipt,
               "rule": "Keep ranks 1-9. Replace a bare rank 10 with a bare rank 11-30 only if positive centered logit change times strength clears the fixed parent score gap and the adapted R2 ranks the challenger higher.",
               "variants": variants, "comparison": compare}
    save_json(output / "summary.json", summary)
    for strength, stats in variants.items():
        print(f"{strength}x: {stats['changed_rows']:,} rank-10 changes, {stats['file']}", flush=True)


if __name__ == "__main__":
    main()
