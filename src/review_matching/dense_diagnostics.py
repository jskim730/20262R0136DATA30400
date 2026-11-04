"""Offline E5 token retention and labeled rank diagnostics. Never serialize text."""

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import shutil
import time
import uuid

import numpy as np
from transformers import AutoTokenizer

from .dense import rank_metrics
from .dense_experiment import check_hashes, read_json, resolve, write_json
from .encoder_data import file_sha256, load_source, product_text
from .paths import PROJECT_ROOT, load_project_config, project_path


def length_stats(lengths, max_length):
    lengths = np.asarray(lengths)
    return {"texts": int(lengths.size), "tokens_before_truncation": int(lengths.sum()),
            "max_tokens": int(lengths.max()), "median_tokens": float(np.median(lengths)),
            "p95_tokens": float(np.percentile(lengths, 95)),
            "truncated_texts": int((lengths > max_length).sum()),
            "truncated_fraction": float((lengths > max_length).mean()),
            "tokens_removed": int(np.maximum(lengths - max_length, 0).sum())}


def span_token_counts(offsets, spans):
    """Count source-overlapping tokens; exclude special-token (0,0) offsets."""
    offsets = np.asarray(offsets, dtype=np.int32).reshape(-1, 2)
    valid = offsets[:, 1] > offsets[:, 0]
    return np.array([int((valid & (offsets[:, 0] < end) & (offsets[:, 1] > start)).sum()) if end > start else 0
                     for start, end in spans], dtype=np.int32)


def measure_spans(tokenizer, texts, spans, max_length):
    full = tokenizer(texts, truncation=False, padding=False, return_attention_mask=False,
                     return_offsets_mapping=True, verbose=False)
    kept = tokenizer(texts, truncation=True, padding=False, max_length=max_length,
                     return_attention_mask=False, return_offsets_mapping=True, verbose=False)
    lengths = np.array([len(ids) for ids in full["input_ids"]], dtype=np.int32)
    before = np.stack([span_token_counts(offsets, bounds) for offsets, bounds in zip(full["offset_mapping"], spans)])
    after = np.stack([span_token_counts(offsets, bounds) for offsets, bounds in zip(kept["offset_mapping"], spans)])
    if (after > before).any():
        raise ValueError("Truncation unexpectedly introduced field/review tokens")
    return lengths, before, after


def product_with_spans(row, fields, prefix):
    parts, spans, cursor = [], [], len(prefix)
    for field in fields:
        value = row[field].strip()
        if not value:
            spans.append((cursor, cursor))
            continue
        if parts:
            cursor += 1
        part = f"{field}: {value}"
        spans.append((cursor, cursor + len(part)))
        parts.append(part)
        cursor += len(part)
    text = prefix + "\n".join(parts)
    if text != prefix + product_text(row, fields):
        raise ValueError("Product serialization differs from original encoder")
    return text, spans


def reviews_with_spans(row, prefix, separator):
    cursor, spans, parts = len(prefix), [], []
    for review in row["reviews"]:
        if parts:
            cursor += len(separator)
        text = review["text"]
        spans.append((cursor, cursor + len(text)))
        parts.append(text)
        cursor += len(text)
    return prefix + separator.join(parts), spans


def measure_products(tokenizer, rows, settings, batch_size):
    fields, prefix, limit = settings["product_fields"], settings["passage_prefix"], settings["max_length"]
    lengths = np.empty(len(rows), dtype=np.int32)
    before = np.empty((len(rows), len(fields)), dtype=np.int32)
    after = np.empty_like(before)
    for start in range(0, len(rows), batch_size):
        stop = min(start + batch_size, len(rows))
        rendered = [product_with_spans(row, fields, prefix) for row in rows[start:stop]]
        lengths[start:stop], before[start:stop], after[start:stop] = measure_spans(
            tokenizer, [x[0] for x in rendered], [x[1] for x in rendered], limit)
    return {"lengths": lengths, "field_tokens_before": before, "field_tokens_kept": after}


def measure_queries(tokenizer, rows, settings, batch_size):
    n, prefix, limit = len(rows), settings["query_prefix"], settings["max_length"]
    review_lengths = np.empty((n, 5), dtype=np.int32)
    concat_lengths = np.empty(n, dtype=np.int32)
    before, after = np.empty((n, 5), dtype=np.int32), np.empty((n, 5), dtype=np.int32)
    for start in range(0, n, batch_size):
        stop = min(start + batch_size, n)
        batch = rows[start:stop]
        single = tokenizer([prefix + r["text"] for row in batch for r in row["reviews"]],
                           truncation=False, padding=False, return_attention_mask=False, verbose=False)
        review_lengths[start:stop] = np.array([len(ids) for ids in single["input_ids"]]).reshape(-1, 5)
        rendered = [reviews_with_spans(row, prefix, settings["review_separator"]) for row in batch]
        concat_lengths[start:stop], before[start:stop], after[start:stop] = measure_spans(
            tokenizer, [x[0] for x in rendered], [x[1] for x in rendered], limit)
    return {"review_lengths": review_lengths, "concat_lengths": concat_lengths,
            "concat_review_tokens_before": before, "concat_review_tokens_kept": after}


def rank_summary(ranks, mask):
    selected = np.asarray(ranks)[mask]
    if not len(selected):
        return {"queries": 0}
    return {**rank_metrics(selected), "median_rank": float(np.median(selected)),
            "rank_buckets": {"1_to_10": int((selected <= 10).sum()),
                "11_to_100": int(((selected > 10) & (selected <= 100)).sum()),
                "101_to_1000": int(((selected > 100) & (selected <= 1000)).sum()),
                "above_1000": int((selected > 1000).sum())}}


def grouped_metrics(ranks, groups):
    return {label: {name: rank_summary(values, mask) for name, values in ranks.items()}
            for label, mask in groups.items()}


def retention_summary(before, after, names):
    return {name: {"tokens_before": int(before[:, i].sum()), "tokens_kept": int(after[:, i].sum()),
                   "kept_fraction": float(after[:, i].sum() / before[:, i].sum()) if before[:, i].sum() else None,
                   "rows_with_tokens": int((before[:, i] > 0).sum()),
                   "rows_with_loss": int((after[:, i] < before[:, i]).sum()),
                   "rows_fully_lost": int(((before[:, i] > 0) & (after[:, i] == 0)).sum())}
            for i, name in enumerate(names)}


def query_diagnostics(measurement, limit):
    reviews = measurement["review_lengths"]
    concat_before, concat_kept = measurement["concat_review_tokens_before"], measurement["concat_review_tokens_kept"]
    lost_review = (concat_before > 0) & (concat_kept == 0)
    return {"per_review_stats": length_stats(reviews, limit),
            "queries_with_any_review_truncated": int((reviews > limit).any(axis=1).sum()),
            "query_fraction_with_any_review_truncated": float((reviews > limit).any(axis=1).mean()),
            "truncated_review_count_distribution": np.bincount((reviews > limit).sum(axis=1), minlength=6).tolist(),
            "concat_stats": length_stats(measurement["concat_lengths"], limit),
            "concat_queries_losing_at_least_one_review_entirely": int(lost_review.any(axis=1).sum()),
            "concat_retained_review_count_distribution": np.bincount((concat_kept > 0).sum(axis=1), minlength=6).tolist(),
            "concat_retention_by_review_position": retention_summary(concat_before, concat_kept, [str(i + 1) for i in range(5)])}


def write_report(output, report):
    lines = ["# E5 length and rank diagnostics", "", f"Run: `{report['run_id']}`.", "",
             "Offline tokenizer-only analysis; no model update, new embeddings or retrieval.",
             "Full corpus candidates and original development ranks are retained. Associations are not causal truncation effects.", "",
             "## Query input lengths", "", "| Dataset | Any review > limit | Concat > limit | Concat loses a whole review |",
             "|---|---:|---:|---:|"]
    for name, value in report["query_inputs"].items():
        n = value["concat_stats"]["texts"]
        lines.append(f"| {name} | {value['queries_with_any_review_truncated']}/{n} | "
                     f"{value['concat_stats']['truncated_texts']}/{n} | {value['concat_queries_losing_at_least_one_review_entirely']}/{n} |")
    lines += ["", "## Development cross groups", "", "| Review truncation / gold product truncation | N | Mean R@10 | Top2 R@10 | Top2 R@100 | Top2 R@1000 |",
              "|---|---:|---:|---:|---:|---:|"]
    for name, value in report["truncation_cross_groups"].items():
        top, mean = value["top2"], value["mean"]
        values = [f"{v:.3%}" if v is not None else "—" for v in
                  (mean.get("recall@10"), top.get("recall@10"), top.get("recall@100"), top.get("recall@1000"))]
        lines.append(f"| {name} | {top['queries']} | " + " | ".join(values) + " |")
    lines += ["", "Product field counts include field names and values, excluding query/passage prefixes and special tokens.",
              "Actual truncated tokenizer offsets account for the final SEP token; naive first-512 offset slicing is not used.",
              "Test data has length statistics only; no test gold labels are available.",
              "Original aggregate token statistics must exactly match the encoder run before analysis is accepted.", ""]
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")


def run_diagnostics(config_path, run_id=None):
    config = read_json(resolve(config_path))
    if set(config) != {"encoder_run", "encoder_artifact_manifest", "retrieval_run", "retrieval_summary_sha256", "tokenizer_dir", "batch_size"}:
        raise ValueError("Invalid length diagnostics configuration")
    if type(config["batch_size"]) is not int or config["batch_size"] < 1:
        raise ValueError("batch_size must be positive")
    run_id = run_id or "dense_lengths_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
    if not run_id or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in run_id):
        raise ValueError("Invalid run ID")
    output = project_path("runs_dir") / run_id
    output.mkdir(parents=True, exist_ok=False)
    source_names = ["src/review_matching/" + name for name in
                    ("dense_diagnostics.py", "dense.py", "dense_experiment.py", "encoder_data.py", "paths.py", "bm25.py")]
    source_names += ["scripts/check_dense_lengths.py"]
    for name in source_names:
        target = output / "code" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(PROJECT_ROOT / name, target)
    write_json(output / "config.json", config)
    report = {"status": "running", "run_id": run_id, "seed": load_project_config()["seed"],
              "scope": "offline tokenization and existing development-rank analysis; no encoding or fitting",
              "interpretation": "length/truncation associations; not causal evidence or held-out performance"}
    write_json(output / "summary.json", report)
    tick = time.perf_counter()
    try:
        manifest = read_json(PROJECT_ROOT / "data/source_manifest.json")
        for entry in manifest["files"]:
            path = PROJECT_ROOT / entry["path"]
            if path.stat().st_size != entry["bytes"] or file_sha256(path) != entry["sha256"]:
                raise ValueError("Source manifest mismatch")
        encoder, retrieval = resolve(config["encoder_run"]), resolve(config["retrieval_run"])
        meta = read_json(encoder / "summary.json")
        imported = read_json(resolve(config["encoder_artifact_manifest"]))
        check_hashes(encoder, imported["artifact_sha256"])
        if file_sha256(retrieval / "summary.json") != config["retrieval_summary_sha256"]:
            raise ValueError("Retrieval reference changed")
        retrieved = read_json(retrieval / "summary.json")
        if (meta["status"] != "complete" or retrieved["status"] != "complete"
                or resolve(retrieved["config"]["encoder_run"]).resolve() != encoder.resolve()):
            raise ValueError("Encoder/retrieval reference mismatch")
        check_hashes(retrieval, retrieved["artifact_sha256"])
        tokenizer_dir = resolve(config["tokenizer_dir"])
        tokenizer_manifest = read_json(tokenizer_dir / "download_manifest.json")
        if (tokenizer_manifest["revision"] != meta["resolved_model_revision"]
                or tokenizer_manifest["model_id"] != meta["config"]["model_id"]):
            raise ValueError("Tokenizer revision differs from encoder")
        check_hashes(tokenizer_dir, {name: value["sha256"] for name, value in tokenizer_manifest["files"].items()})
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True, trust_remote_code=False)
        if not tokenizer.is_fast or tokenizer.truncation_side != "right":
            raise ValueError("Need the original fast right-truncating tokenizer")
        settings, batch_size = meta["config"], config["batch_size"]
        limit = settings["max_length"]
        runtime = {"python": platform.python_version(), "numpy": np.__version__, "platform": platform.platform(),
                   "tokenizer_class": type(tokenizer).__name__, "tokenizer_manifest": tokenizer_manifest,
                   "offline": True, "code_sha256": {name: file_sha256(PROJECT_ROOT / name) for name in source_names}}
        write_json(output / "runtime.json", runtime)
        measurements, ids, gold, description_present = {}, {}, None, None
        for dataset in ("catalog", "train_gold", "test_queries"):
            rows, digest = load_source(dataset)
            key = "item_id" if dataset == "catalog" else "query_id"
            ids[dataset] = [row[key] for row in rows]
            if (ids[dataset] != read_json(encoder / dataset / "ids.json")
                    or digest != meta["datasets"][dataset]["source_sha256"]):
                raise ValueError("Source/encoder ID order mismatch")
            if dataset == "catalog":
                description_present = np.array([bool(row["description"].strip()) for row in rows])
                measured = measure_products(tokenizer, rows, settings, batch_size)
                observed = length_stats(measured["lengths"], limit)
            else:
                if dataset == "train_gold":
                    lookup = {item: i for i, item in enumerate(ids["catalog"])}
                    gold = np.array([lookup[row["item_id"]] for row in rows], dtype=np.int32)
                measured = measure_queries(tokenizer, rows, settings, batch_size)
                observed = length_stats(measured["review_lengths"], limit)
            if observed != meta["datasets"][dataset]["token_stats"]:
                raise ValueError("Retokenized aggregate statistics differ from original encoder: " + dataset)
            measurements[dataset] = measured
            folder = output / dataset
            folder.mkdir()
            write_json(folder / "ids.json", ids[dataset])
            for name, array in measured.items():
                np.save(folder / (name + ".npy"), array, allow_pickle=False)
            del rows
            print(json.dumps({"stage": "tokenized", "dataset": dataset, "rows": len(ids[dataset]),
                              "original_stats_exact_match": True, "seconds": round(time.perf_counter() - tick, 2)}), flush=True)
        if (ids["catalog"] != read_json(retrieval / "catalog_ids.json")
                or ids["train_gold"] != read_json(retrieval / "query_ids.json")
                or not np.array_equal(gold, np.load(retrieval / "gold_indices.npy", allow_pickle=False))):
            raise ValueError("Retrieval/source ID order mismatch")
        ranks = {name: np.load(retrieval / name / "gold_ranks.npy", allow_pickle=False) for name in retrieved["config"]["methods"]}
        for name, values in ranks.items():
            if rank_metrics(values) != retrieved["evaluations"]["full"]["methods"][name]["metrics"]:
                raise ValueError("Reference metrics failed recomputation")
        train, catalog = measurements["train_gold"], measurements["catalog"]
        qtrunc = (train["review_lengths"] > limit).any(axis=1)
        ptrunc = catalog["lengths"][gold] > limit
        groups = {f"q{int(q)}_p{int(p)}": (qtrunc == q) & (ptrunc == p) for q in (False, True) for p in (False, True)}
        report.update(query_inputs={name: query_diagnostics(measurements[name], limit) for name in ("train_gold", "test_queries")},
            catalog_stats=length_stats(catalog["lengths"], limit),
            catalog_field_retention=retention_summary(catalog["field_tokens_before"], catalog["field_tokens_kept"], settings["product_fields"]),
            truncation_cross_groups=grouped_metrics(ranks, groups),
            overall_ranks={name: rank_summary(values, np.ones(len(gold), dtype=bool)) for name, values in ranks.items()},
            queries_with_gold_product_truncated=int(ptrunc.sum()),
            gold_field_retention=retention_summary(catalog["field_tokens_before"][gold], catalog["field_tokens_kept"][gold], settings["product_fields"]))
        field_groups = {}
        for j, field in enumerate(settings["product_fields"]):
            before, kept = catalog["field_tokens_before"][gold, j], catalog["field_tokens_kept"][gold, j]
            field_groups[field] = grouped_metrics(ranks, {"no_field_tokens": before == 0,
                "all_field_tokens_retained": (before > 0) & (before == kept), "some_field_tokens_removed": before > kept})
        report["gold_field_loss_groups"] = field_groups
        report["gold_description_groups"] = grouped_metrics(ranks, {"present": description_present[gold], "blank": ~description_present[gold]})
        report["concat_truncation_groups"] = grouped_metrics(ranks, {"concat_fits": train["concat_lengths"] <= limit,
                                                                   "concat_would_truncate": train["concat_lengths"] > limit})
        with (output / "per_query.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["query_id", "item_id", "top2_rank", "mean_rank", "any_review_truncated", "truncated_reviews",
                             "gold_product_tokens", "gold_product_truncated", "concat_tokens", "concat_retained_reviews"])
            for i, query_id in enumerate(ids["train_gold"]):
                writer.writerow([query_id, ids["catalog"][gold[i]], int(ranks["top2"][i]), int(ranks["mean"][i]), int(qtrunc[i]),
                    int((train["review_lengths"][i] > limit).sum()), int(catalog["lengths"][gold[i]]), int(ptrunc[i]),
                    int(train["concat_lengths"][i]), int((train["concat_review_tokens_kept"][i] > 0).sum())])
        report.update(status="complete", seconds=time.perf_counter() - tick, max_length=limit,
            validation={"original_files_verified": len(manifest["files"]), "encoder_aggregate_stats_exact_match": True,
                        "retrieval_metrics_recomputed": True, "tokenizer_revision": meta["resolved_model_revision"],
                        "source_manifest_sha256": file_sha256(PROJECT_ROOT / "data/source_manifest.json"),
                        "retrieval_summary_sha256": config["retrieval_summary_sha256"]})
        write_report(output, report)
        report["artifact_sha256"] = {p.relative_to(output).as_posix(): file_sha256(p) for p in sorted(output.rglob("*"))
                                     if p.is_file() and p.name != "summary.json"}
    except BaseException as exc:
        report.update(status="failed", error_type=type(exc).__name__)
        write_json(output / "summary.json", report)
        raise
    write_json(output / "summary.json", report)
    print(json.dumps({"stage": "complete", "run_id": run_id, "seconds": report["seconds"],
                      "queries_with_gold_product_truncated": report["queries_with_gold_product_truncated"]}), flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/dense_length_diagnostics.json")
    parser.add_argument("--run-id")
    args = parser.parse_args()
    print("Artifacts:", run_diagnostics(args.config, args.run_id), flush=True)


if __name__ == "__main__":
    main()
