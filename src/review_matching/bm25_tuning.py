"""Resumable, staged BM25 development experiments; logs IDs and aggregates only."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import replace
from datetime import datetime, timezone
import json
import hashlib
from pathlib import Path
import random
from threading import RLock
import uuid

import numpy as np

from .bm25 import BM25Config
from .bm25_experiment import recall_metrics, run_bm25, runtime_info, write_json
from .encoder_data import file_sha256, load_source
from .paths import PROJECT_ROOT, load_project_config, project_path


def config_key(config):
    return json.dumps(config.to_dict(), sort_keys=True)


def result_order(record):
    metrics = record["metrics"]
    # Wall time varies across interruptions and concurrent runs; never changes selection.
    return (-metrics["recall@10"], -metrics["mrr@10"], record["key"])


def load_search_config(path):
    values = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    required = {"screen_size", "query_weightings", "product_field_sets", "k1_values", "b_values",
                "high_df_thresholds", "refinement_k1_values", "query_weight_ablation"}
    if set(values) != required or type(values["screen_size"]) is not int or values["screen_size"] < 1:
        raise ValueError("Invalid BM25 search configuration")
    if not isinstance(values["query_weight_ablation"], bool):
        raise ValueError("query_weight_ablation must be boolean")
    base = BM25Config()
    for key in ("query_weightings", "k1_values", "b_values", "high_df_thresholds", "refinement_k1_values"):
        if not isinstance(values[key], list) or not values[key] or len(set(values[key])) != len(values[key]):
            raise ValueError("Search choices must be nonempty unique lists")
    for mode in values["query_weightings"]:
        replace(base, query_weighting=mode)
    fields = values["product_field_sets"]
    if not isinstance(fields, dict) or not fields:
        raise ValueError("product_field_sets must be a nonempty mapping")
    for label, chosen in fields.items():
        if not label or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in label):
            raise ValueError("Invalid field-set label")
        replace(base, product_fields=tuple(chosen))
    for value in values["k1_values"] + values["refinement_k1_values"]:
        replace(base, k1=value)
    for value in values["b_values"]:
        replace(base, b=value)
    for value in values["high_df_thresholds"]:
        replace(base, high_df_threshold=value)
    return values


def number_label(value):
    return repr(float(value)).replace(".", "p").replace("-", "m").replace("+", "p")


class BM25Tuning:
    def __init__(self, baseline, suite_id=None, screen_size=None, workers=1,
                 search_config="configs/bm25_tuning_search.json"):
        if workers not in (1, 2):
            raise ValueError("workers must be 1 or 2")
        self.workers = workers
        self.lock = RLock()
        self.search_path = Path(search_config)
        if not self.search_path.is_absolute():
            self.search_path = PROJECT_ROOT / self.search_path
        self.search = load_search_config(self.search_path)
        search_key = json.dumps(self.search, sort_keys=True)
        if screen_size is None:
            screen_size = self.search["screen_size"]
        self.baseline = Path(baseline)
        if not self.baseline.is_absolute():
            self.baseline = PROJECT_ROOT / self.baseline
        baseline_summary = json.loads((self.baseline / "summary.json").read_text())
        if baseline_summary["status"] != "complete":
            raise ValueError("Baseline must be complete")
        if file_sha256(PROJECT_ROOT / "data/source_manifest.json") != baseline_summary["source_manifest_sha256"]:
            raise ValueError("Source manifest changed since baseline")
        for name, digest in baseline_summary["artifact_sha256"].items():
            if file_sha256(self.baseline / name) != digest:
                raise ValueError("Baseline artifact hash mismatch")
        rows, source_digest = load_source("train_gold")
        self.train_ids = [row["query_id"] for row in rows]
        self.catalog_ids = json.loads((self.baseline / "catalog_ids.json").read_text())
        lookup = {item: i for i, item in enumerate(self.catalog_ids)}
        self.gold = np.array([lookup[row["item_id"]] for row in rows], dtype=np.int32)
        del rows
        if source_digest != baseline_summary["datasets"]["train_gold"]["source_sha256"]:
            raise ValueError("Baseline/source mismatch")
        if not 1 <= screen_size <= len(self.train_ids):
            raise ValueError("Invalid screen size")
        self.seed = load_project_config()["seed"]
        self.selected = sorted(random.Random(self.seed).sample(range(len(self.train_ids)), screen_size))
        self.selected_ids = [self.train_ids[i] for i in self.selected]
        self.base_predictions = np.load(self.baseline / "train_gold/top_indices.npy", allow_pickle=False)
        if json.loads((self.baseline / "train_gold/query_ids.json").read_text()) != self.train_ids:
            raise ValueError("Baseline query order mismatch")
        if suite_id is None:
            suite_id = "bm25_tune_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:6]
        if not suite_id or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in suite_id):
            raise ValueError("Invalid suite ID")
        self.root = project_path("runs_dir") / suite_id
        self.root.mkdir(parents=True, exist_ok=True)
        state_path = self.root / "state.json"
        if state_path.is_file():
            self.state = json.loads(state_path.read_text())
            if (self.state["screen_query_ids"] != self.selected_ids
                    or self.state["train_source_sha256"] != source_digest
                    or self.state["baseline_run_id"] != baseline_summary["run_id"]):
                raise ValueError("Cannot resume with different data, baseline or selection")
            if self.state.get("search_plan_key", search_key) != search_key:
                raise ValueError("Search plan changed; use a new suite ID")
        else:
            if any(self.root.iterdir()):
                raise ValueError("Suite directory is not empty")
            self.state = {"suite_id": suite_id, "status": "running", "seed": self.seed,
                          "screen_query_ids": self.selected_ids, "train_source_sha256": source_digest,
                          "baseline_run_id": baseline_summary["run_id"], "runs": {}, "phases": {}}
            (self.root / "configs").mkdir()
            write_json(self.root / "screen_query_ids.json", self.selected_ids)
            self.add_result("baseline", self.baseline, BM25Config.load(self.baseline / "config.json"), "full", None)
        self.state["workers"] = workers
        self.state["search_plan_key"] = search_key
        self.state["search_plan_sha256"] = file_sha256(self.search_path)
        (self.root / "search_plan.json").write_bytes(self.search_path.read_bytes())
        self.state["selection_rule"] = "Recall@10, MRR@10, prefer parent on ties, canonical config; wall time excluded"
        # Revalidate completed results before a resumed phase can reuse them.
        for label, record in list(self.state["runs"].items()):
            folder = project_path("runs_dir") / record["run_id"]
            if label == "baseline":
                folder = self.baseline
            if label != "baseline":
                hashes = json.loads((folder / "runtime.json").read_text())["code_sha256"]
                for name in ("src/review_matching/bm25.py", "src/review_matching/bm25_experiment.py",
                             "src/review_matching/encoder_data.py", "src/review_matching/paths.py"):
                    if hashes[name] != file_sha256(PROJECT_ROOT / name):
                        raise ValueError("Scoring/data code changed; use a new suite or explicitly revalidate outputs")
            self.add_result(label, folder, self.config(label), record["kind"], record["parent"])
        hashes = runtime_info()["code_sha256"]
        version = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()[:12]
        snapshot = self.root / "code_snapshots" / version
        for name, digest in hashes.items():
            source = PROJECT_ROOT / name
            target = snapshot / name
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                target.write_bytes(source.read_bytes())
            if file_sha256(target) != digest:
                raise ValueError("Source snapshot hash mismatch")
        write_json(snapshot / "source_sha256.json", hashes)
        self.state["latest_code_snapshot"] = version
        self.save()

    def save(self):
        with self.lock:
            write_json(self.root / "state.pending.json", self.state)
            (self.root / "state.pending.json").replace(self.root / "state.json")
            columns = ["label", "kind", "run_id", "recall@1", "recall@5", "recall@10", "recall@100",
                       "mrr@10", "new_hits", "lost_hits", "net_hits", "seconds", "parent"]
            with (self.root / "results.pending.csv").open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=columns)
                writer.writeheader()
                for label, record in self.state["runs"].items():
                    writer.writerow({"label": label, **{k: record.get(k) for k in ("kind", "run_id", "seconds", "parent")},
                                     **{k: record["metrics"].get(k) for k in columns if k.startswith(("recall", "mrr"))},
                                     **record["comparison_to_baseline"]})
            (self.root / "results.pending.csv").replace(self.root / "results.csv")

    def add_result(self, label, folder, config, kind, parent):
        summary = json.loads((folder / "summary.json").read_text())
        if summary["status"] != "complete":
            raise ValueError("Child run is incomplete")
        if BM25Config.load(folder / "config.json") != config:
            raise ValueError("Child config mismatch")
        if summary["datasets"]["train_gold"]["source_sha256"] != self.state["train_source_sha256"]:
            raise ValueError("Child source mismatch")
        ids = json.loads((folder / "train_gold/query_ids.json").read_text())
        expected_ids = self.selected_ids if kind == "screen" else self.train_ids
        if ids != expected_ids or json.loads((folder / "catalog_ids.json").read_text()) != self.catalog_ids:
            raise ValueError("Child prediction ID order mismatch")
        for name, digest in summary["artifact_sha256"].items():
            if file_sha256(folder / name) != digest:
                raise ValueError("Child artifact hash mismatch")
        positions = np.load(folder / "train_gold/top_indices.npy", allow_pickle=False)
        scores = np.load(folder / "train_gold/top_scores.npy", allow_pickle=False)
        if positions.shape != (len(ids), config.top_k) or scores.shape != positions.shape:
            raise ValueError("Prediction shape mismatch")
        if (not np.isfinite(scores).all() or (np.diff(scores, axis=1) > 0).any()
                or (np.diff(np.sort(positions, axis=1), axis=1) == 0).any()
                or positions.min() < 0 or positions.max() >= len(self.catalog_ids)):
            raise ValueError("Invalid predictions")
        selection = self.selected if kind == "screen" else np.arange(len(self.gold))
        gold = self.gold[selection]
        metrics = recall_metrics(positions, gold)
        if metrics != summary["datasets"]["train_gold"]["metrics"]:
            raise ValueError("Stored/recomputed metric mismatch")
        hits = (positions[:, :10] == gold[:, None]).any(axis=1)
        previous = (self.base_predictions[selection, :10] == gold[:, None]).any(axis=1)
        wins, losses = int((hits & ~previous).sum()), int((~hits & previous).sum())
        with self.lock:
            self.state["runs"][label] = {"config": config.to_dict(), "key": config_key(config), "kind": kind,
                    "run_id": folder.name, "metrics": metrics, "seconds": summary["datasets"]["train_gold"]["seconds"],
                    "parent": parent, "comparison_to_baseline": {"new_hits": wins, "lost_hits": losses, "net_hits": wins-losses}}
            self.save()

    def run_one(self, label, config, kind, parent):
        with self.lock:
            cached = list(self.state["runs"].items())
        for existing, record in cached:
            if record["key"] == config_key(config) and record["kind"] == kind:
                return existing
        write_json(self.root / "configs" / (label + ".json"), config.to_dict())
        run_id = self.root.name + "_" + label
        if (project_path("runs_dir") / run_id).exists():
            candidate = project_path("runs_dir") / run_id
            summary_file = candidate / "summary.json"
            if summary_file.is_file() and json.loads(summary_file.read_text())["status"] == "complete":
                if BM25Config.load(candidate / "config.json") != config:
                    raise ValueError("Existing run/config mismatch")
                self.add_result(label, candidate, config, kind, parent)
                return label
            run_id += "_retry_" + uuid.uuid4().hex[:4]
        print(json.dumps({"suite": self.root.name, "starting": label, "kind": kind, "parent": parent}), flush=True)
        folder = run_bm25(config, datasets=("train_gold",), limit=None, run_id=run_id,
                          query_ids=self.selected_ids if kind == "screen" else None,
                          run_context={"suite_id": self.root.name, "label": label, "parent": parent,
                                       "concurrent_conditions": self.workers,
                                       "screen_query_ids_sha256": file_sha256(self.root / "screen_query_ids.json")})
        self.add_result(label, folder, config, kind, parent)
        return label

    def run_many(self, specifications):
        if self.workers == 1:
            return [self.run_one(*args) for args in specifications]
        # Independent indexes and output folders; only suite metadata is shared/locked.
        with ThreadPoolExecutor(max_workers=self.workers) as executor:
            futures = [executor.submit(self.run_one, *args) for args in specifications]
            return [future.result() for future in futures]

    def screen_record(self, label):
        record = self.state["runs"][label]
        if record["kind"] == "screen":
            return record
        folder = project_path("runs_dir") / record["run_id"]
        positions = np.load(folder / "train_gold/top_indices.npy", allow_pickle=False)[self.selected]
        return {**record, "metrics": recall_metrics(positions, self.gold[self.selected])}

    def phase(self, name, parent, variants):
        if name in self.state["phases"]:
            phase = self.state["phases"][name]
            expected = {config_key(config) for _, config in variants} | {self.state["runs"][parent]["key"]}
            observed = {self.state["runs"][label]["key"] for label in phase["screen_order"]}
            if phase["parent"] != parent or expected != observed:
                raise ValueError("Completed phase search choices/parent changed; use a new suite")
            return phase["winner"]
        labels = [parent]
        labels += self.run_many([(name + "_" + variant + "_screen", config, "screen", parent)
                                 for variant, config in variants])
        ordered = sorted(set(labels), key=lambda label: (
            *result_order(self.screen_record(label))[:2], label != parent, self.state["runs"][label]["key"]))
        full = [parent]
        specifications = []
        for label in ordered[:2]:
            record = self.state["runs"][label]
            config = BM25Config(**{**record["config"], "product_fields": tuple(record["config"]["product_fields"])})
            specifications.append((name + "_" + label.split(name + "_")[-1].replace("_screen", "") + "_full",
                                   config, "full", parent))
        full += self.run_many(specifications)
        full = sorted(set(full), key=lambda label: (
            *result_order(self.state["runs"][label])[:2], label != parent, self.state["runs"][label]["key"]))
        winner = full[0]
        self.state["phases"][name] = {"parent": parent, "screen_order": ordered, "full_confirmed": full, "winner": winner}
        self.save()
        print(json.dumps({"phase_complete": name, "winner": winner,
                          "metrics": self.state["runs"][winner]["metrics"]}), flush=True)
        return winner

    def config(self, label):
        values = dict(self.state["runs"][label]["config"])
        values["product_fields"] = tuple(values["product_fields"])
        return BM25Config(**values)

    def refine(self, parent):
        base = self.config(parent)
        variants = []
        if base.k1 == max(self.search["k1_values"]) and base.b == max(self.search["b_values"]):
            variants += [("k" + number_label(k), replace(base, k1=k)) for k in self.search["refinement_k1_values"]]
        original = self.config("baseline")
        if base.high_df_threshold is not None and (base.k1, base.b) != (original.k1, original.b):
            variants.append(("original_parameters", replace(base, k1=original.k1, b=original.b)))
        parent = self.phase("P5", parent, variants) if variants else parent
        base = self.config(parent)
        if self.search["query_weight_ablation"] and base.query_weighting != "raw":
            raw = replace(base, query_weighting="raw")
            self.run_one("P5_raw_ablation_screen", raw, "screen", parent)
            raw_label = self.run_one("P5_raw_ablation_full", raw, "full", parent)
            full = [parent, raw_label]
            chosen = min(full, key=lambda label: (
                *result_order(self.state["runs"][label])[:2], label != parent, self.state["runs"][label]["key"]))
            self.state["phases"]["P5A"] = {"parent": parent, "full_confirmed": full, "winner": chosen}
            parent = chosen
            self.save()
        return parent

    def run(self, through="P4", finalize=False):
        parent = "baseline"
        base = self.config(parent)
        parent = self.phase("P1", parent, [(mode, replace(base, query_weighting=mode))
                                           for mode in self.search["query_weightings"]])
        if through in ("P2", "P3", "P4", "P5"):
            base = self.config(parent)
            parent = self.phase("P2", parent, [(name, replace(base, product_fields=tuple(value)))
                                               for name, value in self.search["product_field_sets"].items()])
        if through in ("P3", "P4", "P5"):
            base = self.config(parent)
            variants = [(f"k{number_label(k)}_b{number_label(b)}", replace(base, k1=k, b=b))
                        for k in self.search["k1_values"] for b in self.search["b_values"]
                        if (k,b) != (base.k1,base.b)]
            parent = self.phase("P3", parent, variants)
        if through in ("P4", "P5"):
            base = self.config(parent)
            parent = self.phase("P4", parent, [("df" + number_label(value), replace(base, high_df_threshold=value))
                                                for value in self.search["high_df_thresholds"]])
        if through == "P5":
            parent = self.refine(parent)
        self.state["current_winner"] = parent
        self.state["status"] = "stages_complete_through_" + through
        if finalize:
            candidates = sorted((label for label, r in self.state["runs"].items() if r["kind"] == "full"),
                                 key=lambda label: (*result_order(self.state["runs"][label])[:2],
                                                     label != parent, self.state["runs"][label]["key"]))[:2]
            self.state["final_candidates"] = candidates
            self.state.setdefault("test_runs", {})
            for label in candidates:
                if label in self.state["test_runs"]:
                    continue
                config = self.config(label)
                run_id = self.root.name + "_test_" + label
                if (project_path("runs_dir") / run_id).exists():
                    run_id += "_" + uuid.uuid4().hex[:4]
                folder = run_bm25(config, datasets=("test_queries",), limit=None, run_id=run_id,
                                  run_context={"suite_id": self.root.name, "selected_from": label})
                self.state["test_runs"][label] = folder.name
                self.save()
            self.state["status"] = "complete_local_kaggle_pending"
        self.save()
        print("Suite artifacts:", self.root, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, help="Complete BM25 run on the current processed dataset")
    parser.add_argument("--suite-id")
    parser.add_argument("--screen-size", type=int)
    parser.add_argument("--search-config", default="configs/bm25_tuning_search.json")
    parser.add_argument("--workers", type=int, choices=[1,2], default=1)
    parser.add_argument("--through", choices=["P1", "P2", "P3", "P4", "P5"], default="P4")
    parser.add_argument("--finalize", action="store_true", help="Generate test CSVs for best two full-data conditions")
    args = parser.parse_args()
    BM25Tuning(args.baseline, args.suite_id, args.screen_size, args.workers, args.search_config).run(args.through, args.finalize)


if __name__ == "__main__":
    main()
