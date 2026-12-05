"""Export R2_FULL test rankings with fusion and column norm fitted on the matched R2 dev scores.

R2_FULL trains on the 2,000 dev queries, so its own dev scores are in-sample and cannot fit the
fusion F or the column-norm temperature. This pre-registered export reuses the R2 dev scores
(same recipe on the 18,000 training queries, out of sample) as a proxy and applies the result to
R2_FULL test logits. Nothing is refitted on public scores.
"""

import argparse
import os

import numpy as np

from .category_hierarchy import seed_runtime
from .contriever_maxsim_data import fingerprint
from .contriever_stage2_rrf import load_policy
from .dense_experiment import read_json, resolve
from .document_expansion import config_at, dataset, verify_originals
from .document_expansion_evaluation import FUSION_METHODS, join_probe_scores, read_scores, submissions
from .document_expansion_scoring import stage2_test_cohort
from .lora_training import run_directory
from .modernbert_candidates import Retrieval, lock_run, run_folder, save_json
from .stage2_test_expansion import load_expansion, read_part


def full_checkpoint(train_run, options):
    """Return the epoch-1 SHA of a completed, non-smoke R2_FULL training run."""
    folder = resolve(train_run)
    receipt, summary = (read_json(folder / name) for name in ("execution.json", "summary.json"))
    if (receipt["arm"] != "R2_FULL" or receipt["smoke"] or summary["identity"] != fingerprint(receipt)
            or receipt["plan"]["groups"] != options["queries"] or summary["steps"] != options["updates"]
            or receipt["reference_bank"] != "train_and_dev" or len(summary["epochs"]) != 1):
        raise ValueError("Pass the completed full-data training run")
    return summary["epochs"][0]["sha256"]


def check_proxy(receipts, options):
    for receipt in receipts:
        if (receipt["arm"] != options["proxy_dev_arm"] or receipt["epoch"] != 1
                or receipt["checkpoint_sha256"] != options["proxy_dev_checkpoint_sha256"]):
            raise ValueError("Proxy dev scores must come from the registered R2 checkpoint")


def export(cfg, retrieval, args, output, options):
    checkpoint = full_checkpoint(args.train_run, options)
    if args.expansion:
        base, test, tail, base_cfg, tail_cfg = load_expansion(cfg, retrieval, args)
        head, first, head_hash = read_part(args.base_scores, base_cfg, base, retrieval)
        rest, second, tail_hash = read_part(args.tail_scores, tail_cfg, tail, retrieval)
        keys = ("arm", "epoch", "checkpoint_sha256", "tokenizer_sha256", "settings", "code_sha256")
        if any(first[key] != second[key] for key in keys):
            raise ValueError("Base and tail were scored with different checkpoints or settings")
        logits, hashes = np.concatenate((head, rest), axis=1), {"base": head_hash, "tail": tail_hash}
    else:
        test = stage2_test_cohort({**cfg, "stage2_test_run": args.base_candidates}, retrieval, False)
        logits, first, head_hash = read_part(args.base_scores, cfg, test, retrieval)
        hashes = {"base": head_hash}
    if first["arm"] != "R2_FULL" or first["epoch"] != 1 or first["checkpoint_sha256"] != checkpoint:
        raise ValueError("Test scores do not come from the full-data checkpoint")
    cfg.update(stage2_probe_run=args.stage2_probe_run, stage2_five_run=args.stage2_five_run)
    fit = dataset(cfg, retrieval, "probe", "fit", False)
    assessment = dataset(cfg, retrieval, "probe", "assessment", False)
    dev = dataset(cfg, retrieval, "probe", "all", False)
    fit_scores, fit_receipt, _ = read_scores(args.fit_scores, cfg, fit, "probe", "fit", retrieval)
    confirm_scores, confirm_receipt, _ = read_scores(args.assessment_scores, cfg, assessment,
                                                     "probe", "assessment", retrieval)
    check_proxy((fit_receipt, confirm_receipt), options)
    run_folder(output, {"test_scores_sha256": hashes, "test_source": test.source, "checkpoint_sha256": checkpoint,
                        "proxy_dev": {"arm": options["proxy_dev_arm"],
                                      "checkpoint_sha256": options["proxy_dev_checkpoint_sha256"],
                                      "fit": args.fit_scores, "assessment": args.assessment_scores},
                        "fusion_method": args.fusion_method}, args.resume)
    dev_scores = join_probe_scores(fit_scores, confirm_scores, dev.rows)
    report = submissions(cfg, retrieval, dev, dev_scores, test, {"scores": logits}, output,
                         method=args.fusion_method)
    save_json(output / "summary.json", {**report, "arm": "R2_FULL", "epoch": 1, "checkpoint_sha256": checkpoint,
                                        "depth": test.rows.shape[1], "dev_fit_source": "proxy_R2"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--config", default="configs/modernbert_document_expansion.json")
    parser.add_argument("--continuation-config", default="configs/dnew_continuation_full.json")
    parser.add_argument("--stage2-rrf-config", default="configs/contriever_stage2_rrf.json")
    parser.add_argument("--train-run", required=True, help="Completed R2_FULL training run")
    parser.add_argument("--base-candidates", required=True, help="Stage 2 Top-200 test candidate run")
    parser.add_argument("--base-scores", required=True, help="R2_FULL test scores on the Top-200 candidates")
    parser.add_argument("--expansion", help="Top-300 expansion run; omit for the Top-200 export")
    parser.add_argument("--tail-scores", help="R2_FULL scores on the expansion tail")
    parser.add_argument("--fit-scores", required=True, help="R2 dev fit-half probe scores (proxy)")
    parser.add_argument("--assessment-scores", required=True, help="R2 dev assessment-half probe scores (proxy)")
    parser.add_argument("--stage2-probe-run", required=True)
    parser.add_argument("--stage2-five-run", required=True)
    parser.add_argument("--fusion-method", choices=FUSION_METHODS, default="ce_text_time_rrf")
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if bool(args.expansion) != bool(args.tail_scores):
        parser.error("The Top-300 export needs both --expansion and --tail-scores")
    os.environ["DISABLE_SAFETENSORS_CONVERSION"] = "true"
    cfg = config_at(args.config)
    cfg["stage2_rrf"] = load_policy(args.stage2_rrf_config)
    options = read_json(resolve(args.continuation_config))["full_data"]
    seed_runtime(cfg["base"]["seed"], args.cpu_threads)
    verify_originals()
    retrieval = Retrieval(cfg["base"])
    output = run_directory(args.run_id)
    with lock_run(output):
        export(cfg, retrieval, args, output, options)
    print(output)
