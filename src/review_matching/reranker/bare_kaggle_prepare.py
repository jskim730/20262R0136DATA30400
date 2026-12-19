"""Build the offline T4 packet using pinned R2 training and assessment inputs."""

import argparse
from pathlib import Path
from shutil import copyfile
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from transformers import AutoTokenizer

from ..common.io import atomic_npz, file_sha256, read_json, resolve, save_json, verify_originals
from ..common.paths import PROJECT_ROOT
from ..common.runs import log
from ..data.loading import product_text
from ..postprocess.overlap_canary import fit_half_fusion
from ..retrieval.stage2_rrf import load_policy
from .candidates import Retrieval
from .continuation import initialization_checkpoint, parent_checkpoint, train_negatives
from .continuation_pairs import ContinuationPairs
from .expansion import config_at, dataset
from .expansion_evaluation import Evidence, dev_evidence, scenario
from .expansion_inputs import audit_review_boundary, review_bundles, review_month
from .modernbert import model_settings, tokenizer_files
from .overlap_split import review_orders
from .qq_boundary import pack, tokenize


def prepare(packet):
    originals = verify_originals()
    choice = read_json(resolve("configs/r2_bare_continuation.json"))
    options = read_json(resolve(choice["base_config"]))
    evaluation = read_json(resolve("configs/overlap_aware_evaluation.json"))
    cfg = config_at(options["expansion_config"])
    cfg.update(stage2_rrf=load_policy(evaluation["stage2_rrf_config"]),
               stage2_probe_run=evaluation["stage2_probe_run"], stage2_five_run=evaluation["stage2_five_run"])
    retrieval = Retrieval(cfg["base"])
    train, negatives, mining_sha = retrieval.load_mining(cfg["base"], resolve(options["mining_run"]), False)
    if not np.array_equal(train, retrieval.train) or len(train) != options["train_queries"]:
        raise ValueError("Expected original 18k R2 split")
    spec, cache = model_settings(cfg["base"])
    spec = {**spec, "max_length": cfg["max_length"]}
    _, parent, _ = parent_checkpoint(options, cfg, retrieval, spec, train, mining_sha)
    _, initial, _, reference = initialization_checkpoint(
        options, "A0", cfg, retrieval, spec, mining_sha, options["parent_sha256"])
    hard, hard_receipt = train_negatives(options, cfg, retrieval, parent)
    settings = {**cfg["base"]["training"], **options["training"]}
    settings["sampling_epoch_offset"] = initial["training"]["sampling_epoch_offset"] + reference["epoch"]
    seed = cfg["base"]["seed"]
    audit_review_boundary(retrieval)
    groups = ContinuationPairs(retrieval, train, negatives, None, cfg["query_review_probabilities"], hard)
    atomic_npz(packet / "training.npz", queries=train, gold=groups.gold, negatives=negatives,
               hard=hard, bank=groups.bank)

    records = retrieval.data.train
    probe = dataset(cfg, retrieval, "probe", "all", False)
    five = dataset(cfg, retrieval, "five", "all", False)
    if not np.array_equal(five.indices, probe.indices) or np.intersect1d(train, probe.indices).size:
        raise ValueError("Training and development cohorts do not match the intended split")
    pos = np.flatnonzero(~probe.fit)
    queries, five_rows = five.indices[pos], five.rows[pos]
    keep = np.zeros(len(records), bool)
    keep[train] = True
    size = len(retrieval.data.catalog)
    if size != len(groups.bank):
        raise ValueError("Catalog size differs from the training bank")
    five_memory = Evidence(records, [records[q] for q in queries], retrieval.gold, train, cfg["tfidf"])
    five_evidence = five_memory.features(np.arange(len(pos)), five_rows, keep, size)
    bundles = np.asarray([review_bundles(item, seed) if owner >= 0 else np.zeros((3, 2), int)
                          for item, owner in zip(retrieval.data.catalog_ids, groups.bank, strict=True)],
                         dtype=np.int8)
    atomic_npz(packet / "five.npz", queries=queries, candidates=five_rows, gold=retrieval.gold[queries],
               evidence=five_evidence, owners=groups.bank[five_rows], bundles=bundles,
               attached=np.zeros(len(queries), bool))

    rate = cfg["probe"]["fit_overlap"]
    probe_rows = probe.rows[pos]
    visible, evidence = scenario(retrieval, probe, dev_evidence(cfg, retrieval, probe), pos, rate)
    owner = np.full(size, -1, dtype=np.int32)
    owner[retrieval.gold] = np.arange(len(records))
    owner[~visible] = -1
    orders = review_orders(len(records), cfg["probe"]["seed"])
    atomic_npz(packet / "probe.npz", queries=queries, candidates=probe_rows, gold=retrieval.gold[queries],
               evidence=evidence, owners=owner[probe_rows], orders=orders, attached=probe.present[str(rate)][pos])
    fit, ce_t, fusion_t = fit_half_fusion(cfg, retrieval, evaluation)

    snapshot = resolve(cache) / ("models--" + spec["id"].replace("/", "--")) / "snapshots" / spec["revision"]
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    if tokenizer_files(tokenizer) != initial["tokenizer_sha256"]:
        raise ValueError("Expected original R2 tokenizer files")
    model = packet / "model"
    model.mkdir()
    for file in ("config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        copyfile(snapshot / file, model / file)
    # Preserve every token that can survive any of the PairEncoder's segment budgets.
    available = spec["max_length"] - tokenizer.num_special_tokens_to_add(pair=True)
    review_limit = max(available // 2, cfg["reference_token_limit"])
    dated = [f"[{month}] {rv['text']}" if (month := review_month(rv)) else rv["text"]
             for row in records for rv in row["reviews"]]
    pack(tokenize(tokenizer, dated, review_limit), packet / "r2_tokens.npz")
    products = [product_text(item, retrieval.stage1["product_fields"]) for item in retrieval.data.catalog]
    pack(tokenize(tokenizer, products, available // 4), packet / "products.npz")
    hashes = {p.relative_to(packet).as_posix(): file_sha256(p) for p in sorted(packet.rglob("*")) if p.is_file()}
    plan = {"schema": 1, "r2_sha256": reference["sha256"], "r2_max_length": spec["max_length"],
            "r2_review_limit": cfg["reference_token_limit"], "bare_loss": choice["bare_loss"],
            "training": settings, "probabilities": cfg["query_review_probabilities"], "seed": seed,
            "overlap": rate, "ce_temperature": ce_t, "fusion_temperature": fusion_t,
            "fusion": [p.tolist() for p in fit], "catalog_size": size, "originals_verified": originals,
            "train_queries": len(train), "assessment_queries": len(queries), "hashes": hashes,
            "sources": {"mining": mining_sha, "hard": hard_receipt, "five": five.source, "probe": probe.source}}
    save_json(packet / "plan.json", plan)
    log("bare_packet", train=len(train), five_pairs=five_rows.size + 2 * int((groups.bank[five_rows] >= 0).sum()),
        probe_pairs=probe_rows.size)


def archive_packet(packet, archive):
    archive.parent.mkdir(parents=True, exist_ok=True)
    temporary = archive.with_suffix(".partial")
    with ZipFile(temporary, "w", ZIP_DEFLATED, compresslevel=3) as bundle:
        for p in sorted(packet.rglob("*")):
            if p.is_file():
                bundle.write(p, "packet/" + p.relative_to(packet).as_posix())
        for p in sorted((PROJECT_ROOT / "src/review_matching").rglob("*.py")):
            bundle.write(p, p.relative_to(PROJECT_ROOT).as_posix())
    temporary.replace(archive)
    print(archive, file_sha256(archive), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet", required=True)
    parser.add_argument("--archive", required=True)
    args = parser.parse_args()
    packet, archive = resolve(args.packet), resolve(args.archive)
    if packet.exists() or archive.exists():
        raise FileExistsError("Choose fresh packet and archive paths")
    packet.mkdir(parents=True)
    prepare(packet)
    archive_packet(packet, archive)


if __name__ == "__main__":
    main()
