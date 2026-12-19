"""Prepare the fixed-pool experiment and evaluate its returned numeric predictions."""

import argparse
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from ..common.io import (
    atomic_npz, check_hashes, file_sha256, fingerprint, read_json, resolve, save_json, verify_originals,
)
from ..common.paths import PROJECT_ROOT
from ..common.runs import lock_run, log
from ..data.loading import product_text
from ..postprocess.column_norm import checked_file
from ..postprocess.query_propagation import evaluate_inputs, metrics, tag, variant
from ..retrieval.stage2_rrf import load_policy, stage2_candidates
from .expansion import config_at
from .expansion_evaluation import dev_evidence
from .expansion_inputs import review_month
from .query_eval_plan import read_plan
from .query_pairs import mine_epoch, review_split
from .query_training import training_input


def load_arrays(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data.items())


def pack(tokens, path):
    offsets = np.r_[0, np.cumsum([len(row) for row in tokens], dtype=np.int64)]
    ids = np.fromiter((token for row in tokens for token in row), np.int32, count=int(offsets[-1]))
    atomic_npz(path, ids=ids, offsets=offsets)


def tokenize(tokenizer, texts, limit):
    result = []
    for start in range(0, len(texts), 256):
        result.extend(tokenizer(texts[start:start+256], add_special_tokens=False, truncation=True,
                                max_length=limit)["input_ids"])
    return result


def token_files(data, retrieval, tokenizer, review_limit, qq_limit, folder):
    # In the archive all review IDs are numeric. Review text is read only during local preparation.
    reviews = [review for record in data for review in record["reviews"]]
    pack(tokenize(tokenizer, [review["text"] for review in reviews], qq_limit), folder / "qq_tokens.npz")
    dated = [f"[{month}] {review['text']}" if (month := review_month(review)) else review["text"]
             for review in reviews]
    pack(tokenize(tokenizer, dated, review_limit), folder / "r2_tokens.npz")
    texts = [product_text(record, retrieval.stage1["product_fields"]) for record in retrieval.data.catalog]
    pack(tokenize(tokenizer, texts, review_limit//4), folder / "products.npz")


def select_centers(data, half, count, offsets, refs, old_logits):
    sl = offsets[:count+1] if half == "fit" else offsets[count:]
    _, _, _, _, active, _, lexical = variant(data, tag(half, .45), sl, refs, old_logits)
    order = np.argsort(-np.where(active, lexical, -np.inf), axis=1, kind="stable")
    cols = ((np.arange(16)[None, :]+.5)*active.sum(1, keepdims=True)/16).astype(int)
    chosen = np.take_along_axis(order, cols, axis=1)
    return refs[sl[:-1, None] + chosen]


def prepare(args):
    from transformers import AutoTokenizer
    from ..postprocess.meta_evidence import load_dev
    from .candidates import Retrieval

    config = read_json(resolve(args.config))
    root = resolve(config["development"])
    old, local, receipt, refs, offsets, old_logits = evaluate_inputs(root, root / "colab_scores")
    cal = read_json(root / "result/calibration.json")
    if any(cal[f"{key}_identity"] != fingerprint(value)
           for key, value in (("plan", old), ("local", local), ("score", receipt))):
        raise ValueError("Calibration and archived QQ development inputs differ")
    options = local["options"]
    cfg = config_at(options["document_expansion_config"])
    cfg.update(stage2_rrf=load_policy(options["stage2_rrf_config"]),
               stage2_probe_run=options["stage2_probe_run"], stage2_five_run=options["stage2_five_run"])
    originals = verify_originals()
    retrieval = Retrieval(cfg["base"])
    dev, _ = load_dev(cfg, retrieval, options)
    records = retrieval.data.train
    qq_config = read_json(resolve(config["qq_config"]))
    train_records, train_rows, source = training_input(qq_config, False, False)
    if source != old["source_sha256"] or fingerprint(train_rows.tolist()) != old["training_rows_sha256"]:
        raise ValueError("Expected the original QQ 18k training split")
    _, dev_queries, _, _, dev_orders = read_plan(root / "gpu_plan")
    if not np.array_equal(dev.indices, dev_queries) or np.intersect1d(dev_queries, train_rows).size:
        raise ValueError("Training and held-out development queries must be disjoint")
    probe_dir = resolve(options["stage2_probe_run"])
    diagnostic = read_json(root / "agreement_gate/overlap_failure_breakdown.json")
    check_hashes(probe_dir, diagnostic["candidate_depth_diagnostic"]["rank_source_sha256"])
    query_order = load_arrays(probe_dir / "probe_candidates.npz")["query_rows"]
    loc = {int(q): i for i, q in enumerate(query_order)}
    index = [loc[int(q)] for q in dev_queries]
    ranks = [load_arrays(probe_dir / f"probe_{name}_ranks.npz")["rows"][index]
             for name in ("dense", "bm25", "stage2")]
    rows = stage2_candidates(*ranks, config["candidate_depth"], cfg["stage2_rrf"])
    if not np.array_equal(rows[:, :200], dev.rows):
        raise ValueError("Rebuilt Top-500 differs from the archived Top-200 prefix")
    memory = dev_evidence(cfg, retrieval, dev)
    attached = dev.present["0.45"]
    catalog_size = len(retrieval.data.catalog)
    head, evidence, owners, centers = [], [], [], []
    count = old["fit_queries"]
    with np.load(root / "local_eval.npz", allow_pickle=False) as original:
        for name, idx in (("fit", np.arange(count)), ("assessment", np.arange(count, len(rows)))):
            keep = np.zeros(len(records), bool)
            keep[train_rows] = True
            keep[dev_queries[idx][attached[idx]]] = True
            owner = np.full(catalog_size, -1, dtype=np.int32)
            owner[retrieval.gold[keep]] = np.flatnonzero(keep)
            view = tag(name, .45)
            extended = memory.features(idx, rows[idx], keep, catalog_size)
            if not np.allclose(extended[:, :200], original[view+"_evidence"], atol=1e-10, rtol=0):
                raise ValueError("Top-500 evidence differs from archived head evidence")
            head.append(original[view+"_raw"])
            evidence.append(extended)
            owners.append(owner[rows[idx]])
            centers.append(select_centers(original, name, count, offsets, refs, old_logits))

    mining = resolve(config["mining_pool"])
    mining_summary = read_json(mining / "summary.json")
    mine = load_arrays(checked_file(mining, mining_summary, "scores.npz"))
    mining_order = {int(q): i for i, q in enumerate(mine["query_rows"])}
    if set(mining_order) != set(train_rows):
        raise ValueError("R2 mining pool must contain only the original 18k training queries")
    candidates = mine["rows"][[mining_order[int(q)] for q in train_rows]]
    if not np.all((candidates == retrieval.gold[train_rows, None]).sum(1) == 1):
        raise ValueError("Each mining shortlist must contain its one known training gold")
    train_owner = np.full(catalog_size, -1, dtype=np.int32)
    train_owner[retrieval.gold[train_rows]] = np.arange(len(train_rows))
    orders = review_split(train_rows, config["review_split_epoch"], config["seed"])
    tfidf = read_json(resolve(qq_config["tfidf_config"]))
    groups, _ = mine_epoch(train_records, train_rows, orders, config["seed"],
                           config["review_split_epoch"], tfidf, qq_config["mining_block"])
    r2_run = resolve(config["r2_run"])
    execution, summary = (read_json(r2_run / file) for file in ("execution.json", "summary.json"))
    r2 = summary["epochs"][0]
    if (execution["arm"] != "R2" or execution["smoke"] or summary["identity"] != fingerprint(execution)
            or r2["sha256"] != options["r2_dev_checkpoint_sha256"]
            or set(execution["queries"]) != set(train_rows)):
        raise ValueError("Unexpected R2 mining or fixed-development checkpoint")
    check_hashes(r2_run, {r2["file"]: r2["sha256"]})
    model_cfg = read_json(resolve(qq_config["model_config"]))
    spec = model_cfg["models"]["modernbert"]
    repo = "models--" + spec["id"].replace("/", "--")
    snapshot = resolve(model_cfg["cache_dir"]) / repo / "snapshots" / spec["revision"]
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    qq_fit = read_json(resolve(config["qq_fusion"]))["augmented"]

    folder, archive = resolve(args.output), resolve(args.archive)
    archive.parent.mkdir(parents=True, exist_ok=True)
    folder.parent.mkdir(parents=True, exist_ok=True)
    with lock_run(folder), TemporaryDirectory(dir=folder.parent) as temp:
        if folder.exists() or archive.exists():
            raise FileExistsError("Use a new preparation folder and ZIP")
        staged = Path(temp) / "run"
        packet = staged / "packet"
        model_dir = packet / "model"
        model_dir.mkdir(parents=True)
        for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
            copyfile(snapshot / name, model_dir / name)
        log("qq_boundary_tokenizing", train=len(train_rows), development=len(rows))
        token_files(records, retrieval, tokenizer, execution["model"]["max_length"], spec["max_length"], packet)
        atomic_npz(packet / "training.npz", queries=train_rows, candidates=candidates, item_owner=train_owner,
                   gold=retrieval.gold[train_rows], orders=orders, groups=groups)
        atomic_npz(packet / "development.npz", queries=dev_queries, candidates=rows, orders=dev_orders,
                   owners=np.concatenate(owners), head=np.concatenate(head), evidence=np.concatenate(evidence),
                   centers=np.concatenate(centers))
        atomic_npz(staged / "labels.npz", queries=dev_queries, gold=retrieval.gold[dev_queries], attached=attached)
        plan = {
            "schema": 1, "settings": config, "source_sha256": source, "originals_verified": originals,
            "train_queries": len(train_rows), "train_candidates": candidates.shape[1],
            "fit_queries": count, "development_queries": len(rows), "catalog_size": catalog_size,
            "label_sha256": file_sha256(staged / "labels.npz"),
            "r2_sha256": r2["sha256"], "r2_max_length": execution["model"]["max_length"],
            "r2_review_limit": execution["review_limit"], "qq_max_length": spec["max_length"],
            "old_qq_sha256": receipt["scoring"]["checkpoint_sha256"], "old_qq_epoch": receipt["scoring"]["epoch"],
            "r2_fusion": cal["r2_fusion"], "r2_temperature": cal["r2_temperature"],
            "fusion_temperature": cal["fusion_temperature"], "qq_fusion": qq_fit,
            "column_strength": options["column_strength"],
            "hashes": {path.relative_to(packet).as_posix(): file_sha256(path)
                       for path in sorted(packet.rglob("*")) if path.is_file()},
        }
        save_json(packet / "plan.json", plan)
        temporary_archive = archive.with_name(archive.name + ".partial")
        with ZipFile(temporary_archive, "w", compression=ZIP_DEFLATED, compresslevel=3) as bundle:
            for file in sorted(packet.rglob("*")):
                if file.is_file():
                    bundle.write(file, "packet/" + file.relative_to(packet).as_posix())
            source_dir = PROJECT_ROOT / "src/review_matching"
            for file in sorted(source_dir.rglob("*.py")):
                bundle.write(file, file.relative_to(PROJECT_ROOT).as_posix())
        staged.rename(folder)
        temporary_archive.replace(archive)
    log("qq_boundary_package_ready", archive=str(archive), train=len(train_rows), development=len(rows),
        candidates_per_development_query=rows.shape[1])


def evaluate(args):
    folder, output = resolve(args.input), resolve(args.output)
    returned = resolve(args.returned)
    plan = read_json(folder / "packet/plan.json")
    check_hashes(folder, {"labels.npz": plan["label_sha256"]})
    check_hashes(folder / "packet", {"development.npz": plan["hashes"]["development.npz"]})
    summary = read_json(returned / "predictions.json")
    if summary["plan_identity"] != fingerprint(plan) or summary.get("smoke"):
        raise ValueError("Use completed full development predictions for this plan")
    if (summary["r2_checkpoint_sha256"] != plan["r2_sha256"]
            or summary["qq_checkpoint_sha256"]["old_qq"] != plan["old_qq_sha256"]):
        raise ValueError("Predictions use different comparison checkpoints")
    check_hashes(returned, {"predictions.npz": summary["predictions_sha256"]})
    labels = load_arrays(folder / "labels.npz")
    data = load_arrays(folder / "packet/development.npz")
    pred = load_arrays(returned / "predictions.npz")
    gold, attached = labels["gold"], labels["attached"]
    if not np.array_equal(pred.pop("queries"), labels["queries"]) or not np.array_equal(labels["queries"], data["queries"]):
        raise ValueError("Predictions do not align with held-out development queries")
    expected = {"r2", "old_qq", "boundary_qq"} | ({"lexical_qq"} if summary["lexical_control"] else set())
    if set(pred) != expected:
        raise ValueError("Expected the registered comparison arms")
    for ranked in pred.values():
        if (ranked.shape != (len(gold), 10) or np.any(np.diff(np.sort(ranked, axis=1), axis=1) == 0)
                or any(not np.isin(top, pool).all() for top, pool in zip(ranked, data["candidates"], strict=True))):
            raise ValueError("Ranked predictions must stay in the fixed Top-500")
    hits = {name: (ranked == gold[:, None]).any(1) for name, ranked in pred.items()}
    count = plan["fit_queries"]
    candidate_hits = (data["candidates"] == gold[:, None]).any(1)
    result = {"plan_identity": fingerprint(plan), "predictions_sha256": summary["predictions_sha256"],
              "overlap": .45, "queries": {}, "candidate_hits": {}, "comparisons": {}}
    pairs = [("r2", "old_qq"), ("r2", "boundary_qq"), ("old_qq", "boundary_qq")]
    if "lexical_qq" in hits:
        pairs.extend([("old_qq", "lexical_qq"), ("lexical_qq", "boundary_qq")])
    for half, sl in (("fit_context", slice(0, count)), ("assessment", slice(count, None))):
        result["queries"][half] = len(gold[sl])
        result["candidate_hits"][half] = int(candidate_hits[sl].sum())
        result["comparisons"][half] = {}
        for baseline, arm in pairs:
            before, after = hits[baseline][sl], hits[arm][sl]
            entry = metrics(before, after, attached[sl], 10_000, plan["settings"]["seed"])
            for name, mask in (("with_reference", attached[sl]), ("without_reference", ~attached[sl])):
                entry[name] = {"queries": int(mask.sum()), "baseline_hits": int((before & mask).sum()),
                               "hits": int((after & mask).sum()), "wins": int((after & ~before & mask).sum()),
                               "losses": int((before & ~after & mask).sum())}
            entry["baseline_hits"] = int(before.sum())
            entry["hits"] = int(after.sum())
            result["comparisons"][half][f"{arm}_vs_{baseline}"] = entry
    output.mkdir(parents=True, exist_ok=False)
    save_json(output / "assessment.json", result)
    log("qq_boundary_assessment", comparisons=result["comparisons"]["assessment"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    build = stages.add_parser("prepare")
    build.add_argument("--config", default="configs/qq_boundary.json")
    build.add_argument("--output", required=True)
    build.add_argument("--archive", required=True)
    assess = stages.add_parser("evaluate")
    assess.add_argument("--input", required=True)
    assess.add_argument("--returned", required=True)
    assess.add_argument("--output", required=True)
    args = parser.parse_args()
    (prepare if args.stage == "prepare" else evaluate)(args)


if __name__ == "__main__":
    main()
