"""Compare the preregistered Stage 1 ablations on aligned validation queries."""

import argparse
import csv
from hashlib import sha256
from pathlib import Path

import numpy as np

from .contriever_maxsim_data import ExperimentData, fingerprint
from .dense_experiment import read_json, resolve, write_json
from .encoder_data import file_sha256
from .preprocessing import verify_originals


DATE = "20261204"
REFERENCE = f"runs/dense_ablation_reference_{DATE}"
REPORT = f"reports/dense_ablation_category_pooled_{DATE}.json"
REGISTRY = "reports/experiments.csv"
INSTRUCTIONS = "docs/Dense_ablation_category_pooled_Codex_지시.md"
ARMS = {"A": "nocat", "B": "pooled"}
EPOCHS = (2, 4, 5)
CUTOFFS = (10, 50, 100, 200, 300)
METRICS = tuple(f"recall@{k}" for k in CUTOFFS) + ("mrr@10",)
BOOTSTRAP_SEED = 42
BOOTSTRAP_REPLICATES = 10_000


def run_id(arm):
    return f"contriever_abl_{arm}_e5_{DATE}"


def metric_rows(ranks):
    return np.column_stack([ranks <= k for k in CUTOFFS] + [np.where(ranks <= 10, 1. / ranks, 0.)])


def metrics(ranks):
    return dict(zip(METRICS, metric_rows(ranks).mean(axis=0).tolist()))


def paired_comparison(ranks, reference):
    if ranks.shape != reference.shape or ranks.ndim != 1 or not len(ranks):
        raise ValueError("Expected aligned per-query rank vectors")
    new, base = metric_rows(ranks), metric_rows(reference)
    differences = new - base
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    estimates = np.empty((BOOTSTRAP_REPLICATES, len(METRICS)))
    # Use the same resampled queries for all metrics, including reciprocal rank.
    for start in range(0, BOOTSTRAP_REPLICATES, 128):
        stop = min(start + 128, BOOTSTRAP_REPLICATES)
        rows = rng.integers(0, len(ranks), size=(stop - start, len(ranks)))
        estimates[start:stop] = differences[rows].mean(axis=1)
    intervals = np.quantile(estimates, (0.025, 0.975), axis=0).T
    result = {}
    for i, name in enumerate(METRICS):
        cutoff = CUTOFFS[i] if i < len(CUTOFFS) else 10
        hits, base_hits = ranks <= cutoff, reference <= cutoff
        wins = int((hits & ~base_hits).sum())
        misses = int((~hits & base_hits).sum())
        delta = ((wins - misses) / len(ranks) if i < len(CUTOFFS) else differences[:, i].mean())
        lo, hi = intervals[i]
        result[name] = {"delta_pp": 100 * delta, "new_hits": wins, "new_misses": misses,
                        "hit_cutoff": cutoff, "paired_bootstrap_95ci_pp": [float(100 * lo), float(100 * hi)],
                        "effect_detected": bool(abs(delta) >= .01 and (lo > 0 or hi < 0))}
    return result


def read_validation(folder, epoch, data, hashes):
    name = f"validation_{epoch:02}.npz"
    checkpoint = f"epoch_{epoch:02}.pt"
    hashes[checkpoint] = file_sha256(folder / checkpoint)
    hashes[name] = file_sha256(folder / name)
    with np.load(folder / name, allow_pickle=False) as saved:
        if (saved["identity"].item() != hashes[checkpoint] or int(saved["done"]) != len(data.valid)
                or not np.array_equal(saved["query_rows"], data.valid)):
            raise ValueError(f"Validation identity or query order differs: {folder / name}")
        ranks, top_rows = saved["gold_ranks"], saved["top_rows"]
    gold = data.gold[data.valid]
    if (ranks.shape != data.valid.shape or ranks.dtype.kind not in "iu"
            or np.any((ranks < 1) | (ranks > len(data.catalog)))
            or top_rows.shape != (len(ranks), 300) or top_rows.dtype.kind not in "iu"
            or np.any((top_rows < 0) | (top_rows >= len(data.catalog)))):
        raise ValueError(f"Invalid ranks or top rows: {folder / name}")
    top_hits = top_rows == gold[:, None]
    if (not np.array_equal(top_hits.sum(1), ranks <= top_rows.shape[1])
            or np.any(top_hits.argmax(1)[ranks <= 300] + 1 != ranks[ranks <= 300])):
        raise ValueError(f"Inconsistent rank membership: {folder / name}")
    return ranks, top_rows[:, 0]


def category_errors(ranks, predictions, data):
    labels = data.label_by_product.copy()
    labels[data.gold[data.valid]] = data.labels[data.valid]
    wrong = ranks != 1
    known = wrong & (labels[predictions] >= 0)
    same = int((known & (labels[predictions] == data.labels[data.valid])).sum())
    count = int(known.sum())
    return {"top1_wrong": int(wrong.sum()), "top1_wrong_with_known_category": count,
            "top1_wrong_same_leaf": same, "top1_wrong_unknown_category": int((wrong & ~known).sum()),
            "same_leaf_fraction_among_known_wrong_top1": same / count if count else None}


def rank_distribution(ranks):
    intervals = ((1, 1), (2, 10), (11, 50), (51, 100), (101, 200), (201, 300), (301, 50_000))
    return {"top200_misses": int((ranks > 200).sum()), "gold_rank_bins": {
        f"{low}-{high}": int(((ranks >= low) & (ranks <= high)).sum()) for low, high in intervals}}


def read_run(folder, data, expected_config):
    if read_json(folder / "config.json") != expected_config or read_json(folder / "inputs.json") != data.identity:
        raise ValueError(f"Run config or inputs differ: {folder}")
    if (read_json(folder / "catalog_ids.json") != data.catalog_ids
            or read_json(folder / "validation_query_ids.json") != [data.query_ids[i] for i in data.valid]):
        raise ValueError(f"Catalog or validation order differs: {folder}")
    filenames = ("config.json", "inputs.json", "catalog_ids.json", "validation_query_ids.json", "frozen.npz")
    hashes = {name: file_sha256(folder / name) for name in filenames}
    epochs = {epoch: read_validation(folder, epoch, data, hashes) for epoch in EPOCHS}
    return epochs, hashes


def read_execution(folder, hashes, baseline_dir, baseline_sha, data):
    summary = read_json(folder / "summary.json")
    if (summary["completed_epochs"] != [1, 2, 3, 4, 5] or summary["updates"] != 2815
            or summary["smoke"] or summary["precision"] != "torch.float32"):
        raise ValueError(f"Incomplete or incompatible run: {folder}")
    receipt = read_json(folder / "execution.json")["frozen_from"]
    if receipt["source_sha256"] != baseline_sha or receipt["copy_sha256"] != hashes["frozen.npz"]:
        raise ValueError(f"Frozen provenance differs: {folder}")
    with (np.load(folder / "frozen.npz", allow_pickle=False) as frozen,
          np.load(baseline_dir / "frozen.npz", allow_pickle=False) as reference):
        if frozen["identity"].item() != receipt["new_identity"]:
            raise ValueError(f"Frozen identity differs: {folder}")
        for key in ("dense", "gold_ranks", "query_rows"):
            saved, original = frozen[key], reference[key]
            if saved.dtype != original.dtype or saved.shape != original.shape or saved.tobytes() != original.tobytes():
                raise ValueError(f"Frozen copy differs in {key}: {folder}")
    with np.load(folder / "maxsim_pool.npz", allow_pickle=False) as pool:
        expected = fingerprint([receipt["new_identity"], hashes["epoch_04.pt"]])
        if pool["identity"].item() != expected or int(pool["done"]) != len(data.train):
            raise ValueError(f"Incompatible epoch 4 mining artifact: {folder}")
    status_files = sorted(folder.glob(f"{folder.name}.*.status.json"))
    timings = [read_json(path) for path in status_files]
    if not timings or not any(entry["exit_status"] == 0 for entry in timings):
        raise ValueError(f"Missing successful runtime receipt: {folder}")
    for name in ("summary.json", "execution.json", "maxsim_pool.npz", f"{folder.name}.log", "remote_sha256.txt",
                 *(path.name for path in status_files)):
        hashes[name] = file_sha256(folder / name)
    return {"frozen_from": receipt, "timings": timings,
            "elapsed_seconds": sum(entry["elapsed_seconds"] for entry in timings)}


def compare(reference_dir, baseline_only=False):
    verify_originals()
    diagnostic = read_json(resolve("reports/contriever_stage2_diagnostics_20261116.json"))
    archive = resolve("runs/contriever_maxsim_chunk8_eval16_epoch8.tar.gz")
    archive_sha = file_sha256(archive)
    if archive_sha != diagnostic["archive_sha256"]:
        raise ValueError("Baseline archive differs from the preregistered one")
    config = diagnostic["config"]
    data = ExperimentData(config)
    if (len(data.train), len(data.valid), len(data.catalog)) != (18_000, 2_000, 50_000):
        raise ValueError("Expected full Stage 1 data")
    baseline, hashes = read_run(reference_dir, data, config)
    if any(value != diagnostic["member_sha256"][name] for name, value in hashes.items()):
        raise ValueError("Reference extracted artifacts differ from the archive")
    known_leaf = category_errors(*baseline[5], data)
    target = diagnostic["category_diagnostics"]["5"]
    if any(value != target[name] for name, value in known_leaf.items()):
        raise ValueError("Baseline category diagnostic could not be reproduced")
    report = {"status": "baseline_verified_arms_pending" if baseline_only else "complete",
              "validation_queries": len(data.valid), "catalog_products": len(data.catalog),
              "primary_metric": "epoch_5 recall@200", "secondary_metric": "epoch_5 recall@10",
              "training_seeds": [42], "bootstrap_seed": BOOTSTRAP_SEED,
              "bootstrap_replicates": BOOTSTRAP_REPLICATES, "effect_rule_delta_pp": 1,
              "inputs": data.identity,
              "source_manifest_sha256": file_sha256(resolve("data/source_manifest.json")),
              "baseline_archive_sha256": archive_sha,
              "baseline": {"hashes": hashes, "epochs": {ep: metrics(baseline[ep][0]) for ep in EPOCHS},
                           "epoch_5_category_errors": known_leaf,
                           "epoch_5_rank_distribution": rank_distribution(baseline[5][0])}, "arms": {}}
    for letter, arm in ARMS.items():
        name = run_id(arm)
        if baseline_only:
            report["arms"][letter] = {"run_id": name, "status": "pending"}
            continue
        folder = resolve(f"runs/{name}")
        expected = ({**config, "category": {**config["category"], "query_weight": 0, "doc_weight": 0}}
                    if arm == "nocat" else {**config, "scoring": "pooled"})
        epochs, hashes = read_run(folder, data, expected)
        execution = read_execution(folder, hashes, reference_dir, report["baseline"]["hashes"]["frozen.npz"], data)
        table = {epoch: {"metrics": metrics(epochs[epoch][0]),
                         "paired_comparison": paired_comparison(epochs[epoch][0], baseline[epoch][0])}
                 for epoch in EPOCHS}
        arm_report = {"run_id": name, "status": "complete", "epochs": table, "hashes": hashes,
                      "execution": execution}
        if arm == "nocat":
            arm_report["epoch_5_category_errors"] = category_errors(*epochs[5], data)
        else:
            arm_report["epoch_5_rank_distribution"] = rank_distribution(epochs[5][0])
        report["arms"][letter] = arm_report
    package = resolve(f"dist/dense_ablation_{DATE}.zip")
    launcher = resolve("scripts/dense_ablation_titan.sh")
    if package.is_file() and launcher.is_file():
        report["deployment"] = {"patch_zip_sha256": file_sha256(package),
                                "launcher_sha256": sha256(launcher.read_bytes().replace(b"\r\n", b"\n")).hexdigest()}
    return report


def publish(report):
    registry = resolve(REGISTRY)
    with registry.open(encoding="utf-8", newline="") as stream:
        header = next(csv.reader(stream))
    original = registry.read_bytes().decode("utf-8")
    # Update just the two run IDs, preserving the existing CSV rows byte for byte.
    results = report["arms"]
    managed_ids = {arm["run_id"] for arm in results.values()}
    retained = "".join(line for line in original.splitlines(keepends=True)
                       if line.partition(",")[0] not in managed_ids)
    if not retained.endswith("\n"):
        retained += "\n"
    staged = registry.with_suffix(".tmp.csv")
    with staged.open("w", encoding="utf-8", newline="") as stream:
        stream.write(retained)
        writer = csv.DictWriter(stream, fieldnames=header, lineterminator="\n")
        for letter, arm in results.items():
            name = arm["run_id"]
            writer.writerow({"run_id": name, "config_path": f"configs/contriever_abl_{ARMS[letter]}.json",
                             "seed": 42, "data_manifest_sha256": report["source_manifest_sha256"],
                             "local_recall_at_10": arm["epochs"][5]["metrics"]["recall@10"],
                             "artifact_location": f"runs/{name}",
                             "notes": f"Stage 1 dense ablation {letter}, TITAN FP32, held-out epoch 5. {REPORT}"})
    staged.replace(registry)

    rows = ["## 결과", "", "검증 쿼리 2,000개, 전체 카탈로그 50,000개. 학습 seed는 42 한 개다.", "",
            "| 조건 | Epoch | R@10 | R@50 | R@100 | R@200 | R@300 | MRR@10 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for epoch in EPOCHS:
        epoch_rows = {"기준": report["baseline"]["epochs"][epoch],
                      **{key: value["epochs"][epoch]["metrics"] for key, value in results.items()}}
        for name, values in epoch_rows.items():
            cells = " | ".join(f"{100 * values[key]:.2f}" for key in METRICS)
            rows.append(f"| {name} | {epoch} | {cells} |")
    rows += ["", "| 팔 | Epoch 5 지표 | Δ pp | 95% 구간 pp | New hits | New misses | 판정 |",
             "|---|---|---:|---|---:|---:|---|"]
    for name, arm in results.items():
        for key in ("recall@200", "recall@10"):
            result = arm["epochs"][5]["paired_comparison"][key]
            low, high = result["paired_bootstrap_95ci_pp"]
            decision = "효과 있음" if result["effect_detected"] else "seed 1개 조건에서 측정 가능한 차이 없음"
            rows.append(f"| {name} | {key} | {result['delta_pp']:+.2f} | [{low:+.2f}, {high:+.2f}] | "
                        f"{result['new_hits']} | {result['new_misses']} | {decision} |")
    category = results["A"]["epoch_5_category_errors"]
    rank_errors = results["B"]["epoch_5_rank_distribution"]["top200_misses"]
    base_errors = report["baseline"]["epoch_5_rank_distribution"]["top200_misses"]
    rows += ["", f"팔 A의 Top-1 오답 중 카테고리가 알려진 {category['top1_wrong_with_known_category']}개에서 "
             f"gold와 같은 leaf는 {category['top1_wrong_same_leaf']}개였다. 기준은 794개 중 557개였다.",
             f"팔 B의 Top-200 누락은 {rank_errors}개였다. 기준은 {base_errors}개였다.", "",
             f"epoch별 paired 비교, gold rank 분포 및 SHA-256은 [비교 결과](../{REPORT})에 기록했다."]
    document = resolve(INSTRUCTIONS)
    text = document.read_bytes().decode("utf-8")
    newline = "\r\n" if "\r\n" in text else "\n"
    prefix = text.split(f"{newline}## 결과{newline}", 1)[0].rstrip()
    staged_doc = document.with_suffix(".tmp.md")
    staged_doc.write_bytes((prefix + newline * 2 + newline.join(rows) + newline).encode("utf-8"))
    staged_doc.replace(document)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", default=REFERENCE, type=Path)
    parser.add_argument("--output", default=REPORT, type=Path)
    parser.add_argument("--baseline-only", action="store_true")
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    if args.baseline_only and args.publish:
        parser.error("Publishing requires both completed full runs")
    report = compare(resolve(args.baseline), args.baseline_only)
    output = resolve(args.output)
    if args.baseline_only and output.exists() and read_json(output).get("status") == "complete":
        parser.error("Specify a separate output for a baseline-only report")
    staged = output.with_suffix(".tmp.json")
    write_json(staged, report)
    staged.replace(output)
    if args.publish:
        publish(report)
    print(f"{report['status']}: {output}")
