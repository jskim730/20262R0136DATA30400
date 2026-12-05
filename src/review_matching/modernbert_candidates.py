"""Pinned Contriever candidates and aligned LambdaMART source rankings."""

from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from .bm25 import BM25Config
from .category_hierarchy import stratified_split
from .contriever_hybrid import hybrid_candidates, rank_bm25
from .contriever_hybrid_evaluation import archived_validation
from .contriever_hybrid_kaggle import FIT, load_member, test_lexical
from .contriever_maxsim_data import fingerprint
from .contriever_maxsim_training import log
from .contriever_stage2_training import initial_weights, model_contract
from .contriever_submission import load_contriever_data, load_progress, load_stage1, rank_maxsim
from .dense_experiment import check_hashes, read_json, resolve, write_json
from .encoder_data import file_sha256
from .maxsim_experiment import atomic_npz


def valid_rows(rows, count, width, catalog_size):
    return (rows.shape == (count, width) and rows.dtype.kind in "iu"
            and np.all((rows >= 0) & (rows < catalog_size))
            and np.all(np.diff(np.sort(rows, axis=1), axis=1) > 0))


def save_json(path, value):
    temporary = path.with_suffix(".tmp.json")
    write_json(temporary, value)
    temporary.replace(path)


def run_folder(path, identity, resume):
    path = Path(path)
    receipt = path / "execution.json"
    if resume:
        if read_json(receipt) != identity:
            raise ValueError("Resume arguments or inputs differ")
    else:
        path.mkdir(parents=True, exist_ok=False)
        save_json(receipt, identity)


@contextmanager
def lock_run(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".lock").open("a+b") as stream:
        try:
            if os.name == "nt":
                import msvcrt
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError(f"Run is active: {path.name}") from error
        yield


def without_gold(rows, gold, depth):
    cleaned = np.stack([row[row != target][:depth] for row, target in zip(rows, gold, strict=True)])
    if cleaned.shape != (len(gold), depth):
        raise ValueError("Mining needs one spare result per query to remove its gold")
    return cleaned


def rrf_scores(rows, dense, lexical, fusion):
    """Return original weighted RRF scores aligned to each requested candidate row."""
    scores = np.zeros(len(rows), dtype=np.float64)
    order = np.argsort(rows)
    sorted_rows = rows[order]
    for source, weight in ((dense, 1 - fusion["bm25_weight"]), (lexical, fusion["bm25_weight"])):
        at = np.searchsorted(sorted_rows, source)
        matched = (at < len(sorted_rows)) & (sorted_rows[np.minimum(at, len(sorted_rows) - 1)] == source)
        scores[order[at[matched]]] += weight / (fusion["constant"] + np.flatnonzero(matched) + 1)
    return scores


class Retrieval:
    def __init__(self, config):
        self.kaggle = read_json(resolve(config["hybrid_kaggle_config"]))
        self.hybrid = read_json(resolve(self.kaggle["hybrid_config"]))
        self.submission = read_json(resolve(self.hybrid["submission_config"]))
        self.stage1, self.expected, ids, self.checkpoints = load_stage1(self.submission)
        self.data = load_contriever_data(self.stage1, self.expected, ids)
        self.policy = BM25Config.load(resolve(self.hybrid["bm25_config"])).to_dict()
        self.policy["product_fields"] = list(self.policy["product_fields"])
        self.fusion = self.hybrid["fusion"]
        self.by_item = {item: i for i, item in enumerate(ids)}
        self.gold = np.asarray([self.by_item[row["item_id"]] for row in self.data.train], dtype=np.int32)
        split = stratified_split(self.data.taxonomy.leaf_ids([r["category_path"] for r in self.data.train]),
                                 self.stage1["validation_count"], self.stage1["seed"])
        if fingerprint(split) != self.expected["split_sha256"] or len(np.unique(self.gold)) != len(self.gold):
            raise ValueError("Unexpected Contriever split or repeated training gold")
        self.train, self.valid = np.asarray(split["train"]), np.asarray(split["valid"])
        self.identity = {
            "inputs": self.data.hashes, "split": self.expected["split_sha256"], "policy": self.policy,
            "fusion": self.fusion, "epoch5": self.checkpoints[5][1]["sha256"],
        }

    def fuse(self, dense, lexical, depth):
        return hybrid_candidates(dense, lexical, depth, self.fusion["constant"], self.fusion["bm25_weight"])

    def mining_selection(self, config, smoke):
        train = self.train
        catalog = np.arange(len(self.data.catalog))
        if smoke:
            train = train[:config["smoke"]["train_queries"]]
            catalog = np.union1d(np.arange(config["smoke"]["catalog"] - len(train)), self.gold[train])
        return train, catalog

    def mining_identity(self, config, smoke):
        train, catalog = self.mining_selection(config, smoke)
        return {**self.identity, "schema": 1, "smoke": smoke, "query_rows": fingerprint(train.tolist()),
                "catalog_rows": fingerprint(catalog.tolist()), "exclusion": "own_gold_only"}

    def mine(self, config, args, device, output, runtime):
        train, catalog = self.mining_selection(config, args.smoke)
        receipt = self.mining_identity(config, args.smoke)
        if args.mine_limit is not None:
            train = train[:args.mine_limit]
            receipt = {**receipt, "query_rows": fingerprint(train.tolist()), "pilot": True}
        run_folder(output, receipt, args.resume)
        runtime_file = output / "mining_runtime.json"
        settings = {**runtime, "catalog_device": args.catalog_device, "evaluation": self.stage1["evaluation"]}
        if args.resume and runtime_file.is_file() and read_json(runtime_file) != settings:
            raise ValueError("Mining runtime differs from the interrupted run")
        save_json(runtime_file, settings)
        identity = fingerprint(receipt)
        queries = [self.data.train[i] for i in train]
        data = SimpleNamespace(catalog=[self.data.catalog[i] for i in catalog], queries=queries,
                               taxonomy=self.data.taxonomy)
        dense_depth = min(len(catalog) - 1, self.fusion["dense_depth"])
        lexical_depth = min(len(catalog) - 1, self.fusion["bm25_depth"])
        profile = {}
        dense = rank_maxsim(args, data, device, self.stage1, self.checkpoints[5][0], dense_depth + 1,
                            output / "dense_ranks.npz", identity, profile=profile)
        started = perf_counter()
        lexical, _ = rank_bm25(data.catalog, queries, self.policy, lexical_depth + 1,
                               output / "bm25_ranks.npz", identity)
        profile["bm25_seconds"] = perf_counter() - started
        local_gold = np.searchsorted(catalog, self.gold[train])
        rows = catalog[self.fuse(without_gold(dense, local_gold, dense_depth),
                                 without_gold(lexical, local_gold, lexical_depth), dense_depth)].astype(np.int32)
        path = output / "mining.npz"
        atomic_npz(path, identity=identity, rows=rows, query_rows=train)
        save_json(output / "summary.json", {"identity": identity, "queries": len(train), "depth": rows.shape[1],
                   "catalog": len(catalog), "profile_this_invocation": profile,
                   "dev_gold_products_seen": int(np.intersect1d(rows, self.gold[self.valid]).size),
                   "artifact_sha256": {name: file_sha256(output / name) for name in
                                       ("mining.npz", "dense_ranks.npz", "bm25_ranks.npz")}})

    def load_mining(self, config, folder, smoke):
        summary = read_json(folder / "summary.json")
        digest = {"mining.npz": summary["artifact_sha256"]["mining.npz"]}
        check_hashes(folder, digest)
        expected = fingerprint(self.mining_identity(config, smoke))
        train, catalog = self.mining_selection(config, smoke)
        with np.load(folder / "mining.npz", allow_pickle=False) as saved:
            rows = saved["rows"]
            if (summary["identity"] != expected or saved["identity"].item() != expected
                    or not np.array_equal(saved["query_rows"], train)
                    or not valid_rows(rows, len(train), min(len(catalog) - 1, self.fusion["dense_depth"]),
                                      len(self.data.catalog))
                    or np.any(rows == self.gold[train, None])):
                raise ValueError("Mining results do not match the full-catalog, own-gold-only policy")
        return train, rows, digest["mining.npz"]

    def development(self, depth):
        previous = resolve(self.kaggle["validation_run"])
        summary = read_json(previous / "summary.json")
        check_hashes(previous, summary["artifact_sha256"])
        query_ids = [self.data.train[i]["query_id"] for i in self.valid]
        if (summary["status"] != "complete" or summary["inputs"] != self.data.hashes
                or summary["config"]["fusion"] != self.fusion
                or summary["config"]["bm25_policy"] != self.policy
                or summary["checkpoint"]["sha256"] != self.identity["epoch5"]
                or read_json(previous / "query_ids.json") != query_ids
                or read_json(previous / "catalog_ids.json") != self.data.catalog_ids):
            raise ValueError("Development artifacts differ from the pinned split and search policy")
        options = self.hybrid["evaluation"]
        dense, stage2 = archived_validation(
            resolve(options["stage2_archive"]), options["stage2_archive_sha256"],
            ["validation_initial.npz", options["stage2_final_saved"]], self.expected, self.data, self.valid)
        (epoch8,) = archived_validation(
            resolve(self.submission["stage1_archive"]), self.submission["stage1_archive_sha256"],
            ["validation_08.npz"], self.expected, self.data, self.valid)
        bm25_path = previous / "bm25_ranks.npz"
        with np.load(bm25_path, allow_pickle=False) as saved:
            lexical, scores = saved["rows"], saved["scores"]
            if (saved["done"].item() != len(self.valid)
                    or saved["identity"].item() != fingerprint(read_json(previous / "execution.json"))
                    or not valid_rows(lexical, len(self.valid), self.fusion["bm25_depth"], len(self.data.catalog))
                    or scores.shape != lexical.shape or not np.isfinite(scores).all()):
                raise ValueError("Development BM25 cache is incomplete")
        ranked = self.fuse(dense["top_rows"], lexical, max(depth, summary["candidates_per_query"]))
        with np.load(previous / "candidates.npz", allow_pickle=False) as saved:
            np.testing.assert_array_equal(ranked[:, :summary["candidates_per_query"]], saved["top_indices"])
        k = self.kaggle["ltr_bm25_depth"]
        sources = tuple((r["top_rows"], r["top_scores"]) for r in (dense, epoch8, stage2))
        sources += ((lexical[:, :k], scores[:, :k]),)
        identity = {**self.identity, "bm25": file_sha256(bm25_path), "archives":
                    [self.submission["stage1_archive_sha256"], options["stage2_archive_sha256"]]}
        stage2_name = self.kaggle["stage2_member"]
        if options["stage2_final_saved"] != stage2_name.replace("weights_", "validation_").replace(".pt", ".npz"):
            raise ValueError("The Stage 2 test checkpoint must match the archived development ranks")
        identity["stage2"] = hashlib.sha256(load_member(resolve(options["stage2_archive"]), stage2_name)).hexdigest()
        return ranked[:, :depth], lexical, sources, identity

    def load_development_rrf(self, folder, depth):
        """Load a portable development candidate snapshot in the pinned catalog order."""
        receipt = read_json(folder / "summary.json")
        if (receipt["schema"] != 1 or receipt["retrieval"] != self.identity
                or not 10 <= depth <= receipt["depth"]):
            raise ValueError("Development RRF snapshot differs from the pinned inputs or requested depth")
        hashes = {"rrf_rows.npz": receipt["artifact_sha256"]["rrf_rows.npz"]}
        check_hashes(folder, hashes)
        with np.load(folder / "rrf_rows.npz", allow_pickle=False) as saved:
            rows = saved["rows"]
            if (not np.array_equal(saved["query_rows"], self.valid)
                    or not valid_rows(rows, len(self.valid), receipt["depth"], len(self.data.catalog))):
                raise ValueError("Development RRF rows do not match the pinned split and catalog")
        return rows[:, :depth], {"retrieval": self.identity, "snapshot": fingerprint(receipt), **hashes}

    def direct_test_data(self, smoke):
        data = self.data
        if smoke:
            nq, nc = (self.hybrid["smoke"][key] for key in ("queries", "catalog"))
            data = SimpleNamespace(**{**vars(data), "queries": data.queries[:nq], "query_ids": data.query_ids[:nq],
                                      "catalog": data.catalog[:nc], "catalog_ids": data.catalog_ids[:nc]})
        elif (len(data.queries), len(data.catalog)) != (self.kaggle["test_queries"], self.kaggle["catalog_size"]):
            raise ValueError("Processed inputs differ from the pinned test set and catalog")
        return data

    def load_test_candidate_run(self, folder, depth, smoke):
        """Reuse the natural RRF order of a completed direct ModernBERT submission."""
        data = self.direct_test_data(smoke)
        receipt = read_json(folder / "execution.json")
        summary = read_json(folder / "summary.json")
        identity = fingerprint(receipt)
        width = receipt["depth"]
        count, catalog_size = len(data.queries), len(data.catalog)
        if (receipt["mode"] != "submit-epoch" or receipt["retrieval"] != self.identity
                or receipt["smoke"] != smoke or summary["identity"] != identity
                or summary["status"] != "complete" or summary["depth"] != width
                or summary["queries"] != count or not 10 <= depth <= width):
            raise ValueError("Use a completed direct ModernBERT submission with matching RRF inputs and depth")
        name = "test_candidates.npz"
        digest = summary["artifact_sha256"][name]
        check_hashes(folder, {name: digest})
        with np.load(folder / name, allow_pickle=False) as saved:
            rows = saved["rows"]
            if (not valid_rows(rows, count, width, catalog_size)
                    or saved["query_ids"].tolist() != data.query_ids
                    or saved["catalog_ids"].tolist() != data.catalog_ids):
                raise ValueError("Saved RRF candidates differ from the pinned test query or catalog order")
        log("modernbert_test_candidates_reused", source=str(folder), queries=count, depth=depth)
        return data, rows[:, :depth], {"run_identity": identity, "sha256": digest}

    def direct_test_rrf(self, args, device, output, depth, identity):
        """Build Stage 1 epoch 5 + BM25 candidates for direct per-epoch submission."""
        data = self.direct_test_data(args.smoke)
        n, nc = len(data.queries), len(data.catalog)
        dense_depth = min(nc, self.fusion["dense_depth"])
        lexical_depth = min(nc, self.fusion["bm25_depth"])
        if not 10 <= depth <= dense_depth:
            raise ValueError(f"Direct submission depth must be between 10 and {dense_depth}")
        lexical = None
        assets = resolve(self.kaggle["assets"])
        if args.test_source_run:
            source = resolve(args.test_source_run)
            execution = read_json(source / "execution.json")
            completed = read_json(source / "summary.json")
            if (completed["status"] != "complete" or execution["smoke"] != args.smoke
                    or execution["variant"] not in ("rrf", "both")
                    or execution["inputs"] != data.hashes or execution["fusion"] != self.fusion
                    or execution["bm25_policy"] != self.policy
                    or execution["checkpoint_sha256"]["5"] != self.identity["epoch5"]
                    or (execution["queries"], execution["catalog"]) != (n, nc)):
                raise ValueError("Saved epoch-5 test source does not match this run")
            source_id = fingerprint(execution)
            dense, done = load_progress(source / "epoch5_ranks.npz", source_id, n, dense_depth, nc)
            if done != n:
                raise ValueError(f"Test epoch-5 rankings are incomplete ({done}/{n})")
            log("modernbert_maxsim_cache_reused", source=str(source), queries=n)
            lexical_path = source / "bm25_ranks.npz"
            if lexical_path.is_file():
                lexical, done = load_progress(lexical_path, source_id, n, lexical_depth, nc)
                if done != n:
                    raise ValueError(f"Test BM25 rankings are incomplete ({done}/{n})")
                log("modernbert_bm25_cache_reused", source=str(lexical_path), queries=n)
            elif source.parent.name == "runs" and not (assets / "bm25_test.npz").is_file():
                source_assets = source.parent.parent / execution["config"]["assets"]
                if (source_assets / "bm25_test.npz").is_file():
                    assets = source_assets
        else:
            dense = rank_maxsim(args, data, device, self.stage1, self.checkpoints[5][0], dense_depth,
                                output / "epoch5_ranks.npz", identity)
        if lexical is None:
            lexical, _ = test_lexical(data, self.kaggle, self.policy, lexical_depth,
                                      assets, output, identity, args.smoke)
        return data, self.fuse(dense, lexical, depth)

    def test_sources(self, args, device, output, depth, expected_stage2):
        assets = resolve(self.kaggle["assets"])
        fit = read_json(assets / FIT)
        stages = {f"epoch{i}": self.checkpoints[i][1]["sha256"] for i in (5, 8)}
        widths = (self.fusion["dense_depth"], self.kaggle["epoch8_depth"], self.fusion["dense_depth"])
        if (fit["inputs"] != self.data.hashes or fit["validation_split"] != self.expected["split_sha256"]
                or fit["source_depths"] != [*widths, self.kaggle["ltr_bm25_depth"]]
                or fit["checkpoint_sha256"]["stage2"] != expected_stage2
                or any(fit["checkpoint_sha256"][key] != value for key, value in stages.items())):
            raise ValueError("Test LTR source manifest differs from development")
        stage2_path = assets / self.kaggle["stage2_member"]
        stage2, stage2_receipt = initial_weights(stage2_path, model_contract(self.stage1, self.expected),
                                                 fit["checkpoint_sha256"]["stage2"])
        stages["stage2"] = stage2_receipt["sha256"]
        settings = (("epoch5", self.checkpoints[5][0], False), ("epoch8", self.checkpoints[8][0], False),
                    ("stage2", stage2, stage2_receipt.get("encoder_mode") == "full"))
        source_dir = resolve(args.test_source_run) if args.test_source_run else output
        source_id = fingerprint({**self.identity, "stages": stages})
        if args.test_source_run:
            execution = read_json(source_dir / "execution.json")
            complete = read_json(source_dir / "summary.json")
            if (execution["variant"] != "both" or execution["smoke"] or complete["status"] != "complete"
                    or execution["inputs"] != self.data.hashes or execution["fusion"] != self.fusion
                    or execution["bm25_policy"] != self.policy or execution["config"] != self.kaggle
                    or execution["fit_sha256"] != file_sha256(assets / FIT)
                    or any(execution["checkpoint_sha256"][str(i)] != stages[f"epoch{i}"] for i in (5, 8))):
                raise ValueError("Use a completed matching hybrid Kaggle run with --variant both")
            source_id = fingerprint(execution)
        lexical, lex_scores = test_lexical(self.data, self.kaggle, self.policy, self.fusion["bm25_depth"],
                                           assets, output, source_id, False)
        sources = []
        for (name, weights, full), width in zip(settings, widths):
            path = source_dir / f"{name}_ranks.npz"
            if args.test_source_run:
                _, done = load_progress(path, source_id, len(self.data.queries), width, len(self.data.catalog))
                if done != len(self.data.queries):
                    raise ValueError(f"Test source incomplete: {name}")
            sources.append(rank_maxsim(args, self.data, device, self.stage1, weights, width, path, source_id,
                                       full_finetuning=full, with_scores=True))
        ranked = self.fuse(sources[0][0], lexical, depth)
        if args.test_source_run and (source_dir / "candidates.npz").is_file():
            check_hashes(source_dir, complete["artifact_sha256"])
            with np.load(source_dir / "candidates.npz", allow_pickle=False) as saved:
                prefix = min(depth, saved["top_indices"].shape[1])
                np.testing.assert_array_equal(ranked[:, :prefix], saved["top_indices"][:, :prefix])
        k = self.kaggle["ltr_bm25_depth"]
        return ranked, lexical, tuple(sources) + ((lexical[:, :k], lex_scores),), source_id
