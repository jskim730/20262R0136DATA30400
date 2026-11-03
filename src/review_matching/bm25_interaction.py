"""Controlled k1/b check and aggregate length/density diagnostics, with no text logs."""

from collections import Counter
from dataclasses import replace
import json
import math
from pathlib import Path

import numpy as np

from .bm25 import BM25Config, BM25Index, catalog_text, review_query
from .bm25_experiment import run_bm25, write_json
from .bm25_tuning import BM25Tuning, config_key, number_label, result_order
from .encoder_data import file_sha256, load_source
from .paths import PROJECT_ROOT, project_path


def term_weight(tf, length, average_length, k1, b):
    """BM25 TF factor, without IDF/query weight; x=tf/(1-b+b*L/avgL)."""
    if tf == 0:
        return 0.0
    factor = 1 - b + b * length / average_length
    x = tf / factor
    return (k1 + 1) * x / (x + k1)


def describe(values):
    values = np.asarray(values)
    return {"count": len(values), "mean": float(values.mean()),
            "quantiles_0_25_50_75_90_99_100": np.quantile(values, [0,.25,.5,.75,.9,.99,1]).tolist()}


def length_diagnostics(suite, reference_config, source_state, output):
    catalog, _ = load_source("catalog")
    train, _ = load_source("train_gold")
    index = BM25Index(catalog, reference_config)
    gold = suite.gold
    gold_lengths = index.lengths[gold]
    edges = np.quantile(gold_lengths, [.25,.5,.75])
    bins = np.searchsorted(edges, gold_lengths, side="right")
    blank = np.array([not catalog[i]["description"].strip() for i in gold])
    runs = {}
    for k in (2.,4.,8.):
        config = replace(reference_config, k1=k, b=1.)
        record = next(r for r in source_state["runs"].values()
                      if r["kind"] == "full" and r["key"] == config_key(config))
        folder = project_path("runs_dir") / record["run_id"]
        positions = np.load(folder / "train_gold/top_indices.npy", allow_pickle=False)
        hits = (positions[:,:10] == gold[:,None]).any(axis=1)
        runs[str(k)] = {"run_id":record["run_id"], "hits":hits, "positions":positions,
                       "predicted_top1_lengths":describe(index.lengths[positions[:,0]]),
                       "predicted_top10_lengths":describe(index.lengths[positions[:,:10]].ravel()),
                       "recall_by_gold_length_quartile":{
                           str(i+1):{"queries":int((bins==i).sum()), "recall_at_10":float(hits[bins==i].mean())}
                           for i in range(4)},
                       "recall_by_gold_description":{
                           name:{"queries":int(mask.sum()),"recall_at_10":float(hits[mask].mean())}
                           for name,mask in (("blank",blank),("nonblank",~blank))}}
    gains = runs["8.0"]["hits"] & ~runs["2.0"]["hits"]
    losses = ~runs["8.0"]["hits"] & runs["2.0"]["hits"]
    # Decompose gold-document score mass by raw frequency and length; no terms leave this process.
    categories = ("single_short", "single_long", "repeated_short", "repeated_long")
    masses = {str(k):dict.fromkeys(categories,0.0) for k in (2.,8.)}
    matched = single = single_dense = total_pairs = zero_gold = 0
    for qi,row in enumerate(train):
        counts = Counter(index.tokenize(catalog_text(catalog[gold[qi]], reference_config.product_fields)))
        assert sum(counts.values()) == gold_lengths[qi]
        weights, _ = index.query_weights(review_query(row,reference_config.review_separator))
        per_query = {str(k):dict.fromkeys(categories,0.0) for k in (2.,8.)}
        for term, qw in weights.items():
            f = counts.get(term,0)
            if not f:
                continue
            matched += 1; single += int(f==1)
            short = gold_lengths[qi] < index.average_length
            single_dense += int(f==1 and short)
            group = ("single_" if f==1 else "repeated_") + ("short" if short else "long")
            df = len(index.postings[term][0])
            idf = math.log1p((len(catalog)-df+.5)/(df+.5))
            for k in (2.,8.):
                per_query[str(k)][group] += qw*idf*term_weight(f,gold_lengths[qi],index.average_length,k,1.)
        if not sum(per_query["2.0"].values()):
            zero_gold += 1; continue
        total_pairs += 1
        for k in (2.,8.):
            total = sum(per_query[str(k)].values())
            for category in categories:
                masses[str(k)][category] += per_query[str(k)][category]/total
    for k in masses:
        masses[k] = {key:value/total_pairs for key,value in masses[k].items()}
    serial = {key:{name:value for name,value in run.items() if name not in ("hits","positions")}
              for key,run in runs.items()}
    report = {"fixed_preprocessing":reference_config.to_dict(), "catalog_lengths":describe(index.lengths),
              "gold_lengths":describe(gold_lengths), "gold_quartile_boundaries":edges.tolist(),
              "length_ratio_max_to_min":float(index.lengths.max()/index.lengths[index.lengths>0].min()),
              "by_k1_at_b1":serial,
              "k2_to_k8":{"new_hits":int(gains.sum()),"lost_hits":int(losses.sum()),
                  "new_hit_gold_lengths":describe(gold_lengths[gains]),
                  "lost_hit_gold_lengths":describe(gold_lengths[losses]),
                  "fraction_new_hits_shorter_than_catalog_mean":float((gold_lengths[gains]<index.average_length).mean())},
              "matched_gold_query_term_pairs":matched,
              "fraction_matched_pairs_with_raw_tf1":single/matched,
              "fraction_matched_pairs_raw_tf1_but_normalized_tf_above1":single_dense/matched,
              "mean_querywise_gold_score_mass_by_tf_and_length":masses,
              "gold_queries_with_no_matching_terms":zero_gold,
              "interpretation":"Length-stratified associations and score decomposition; not an independent causal attribution or held-out evaluation."}
    write_json(output,report)
    print(json.dumps({"length_diagnostics":"complete","k2_to_k8_new_hits":int(gains.sum()),
                      "k2_to_k8_lost_hits":int(losses.sum()),"catalog_mean_tokens":index.average_length}),flush=True)


def run_interaction(plan_path):
    plan_path = Path(plan_path)
    if not plan_path.is_absolute():
        plan_path = PROJECT_ROOT / plan_path
    plan = json.loads(plan_path.read_text(encoding="utf-8-sig"))
    reference = BM25Config.load(PROJECT_ROOT / plan["reference_config"])
    cells = {(float(k),float(b)) for k in plan["k1_values"] for b in plan["b_values"]}
    cells |= {(float(plan["primary_k1"]),float(b)) for b in plan["extra_b_at_primary"]}
    configurations = [replace(reference,k1=k,b=b) for k,b in sorted(cells)]
    source = json.loads((project_path("runs_dir")/plan["reference_suite"]/"state.json").read_text())
    suite = BM25Tuning(project_path("runs_dir")/source["baseline_run_id"],plan["suite_id"],plan["screen_size"],workers=1)
    plan_digest = file_sha256(plan_path)
    if suite.state.get("interaction_plan_sha256",plan_digest) != plan_digest:
        raise ValueError("Interaction plan changed; choose a new suite ID")
    suite.state["interaction_plan_sha256"] = plan_digest
    (suite.root/"interaction_plan.json").write_bytes(plan_path.read_bytes())
    code = Path(__file__)
    (suite.root/"interaction_driver.py").write_bytes(code.read_bytes())
    suite.state["interaction_driver_sha256"] = file_sha256(code)
    wanted = {config_key(c) for c in configurations}
    for label,record in source["runs"].items():
        if record["key"] in wanted and "reuse_"+label not in suite.state["runs"]:
            suite.add_result("reuse_"+label,project_path("runs_dir")/record["run_id"],
                             BM25Config.load(project_path("runs_dir")/record["run_id"]/"config.json"),
                             record["kind"],record["parent"])
    parent = next(label for label,r in suite.state["runs"].items()
                  if r["kind"]=="full" and r["key"]==config_key(reference))
    variants = [("k"+number_label(c.k1)+"_b"+number_label(c.b),c)
                for c in configurations if config_key(c)!=config_key(reference)]
    winner = suite.phase("KB",parent,variants)
    primary = sorted((label for label,r in suite.state["runs"].items()
                      if r["kind"]=="screen" and r["config"]["k1"]==plan["primary_k1"]),
                     key=lambda label:result_order(suite.state["runs"][label]))[0]
    suite.run_one("KB_primary_best_full",suite.config(primary),"full",parent)
    suite.run_one("KB_primary_standard_b_full",replace(reference,k1=plan["primary_k1"],
                   b=plan["always_confirm_primary_at_b"]),"full",parent)
    full = [label for label,r in suite.state["runs"].items() if r["kind"]=="full" and r["key"] in wanted]
    winner = min(full,key=lambda label:(*result_order(suite.state["runs"][label])[:2],label!=parent,
                                       suite.state["runs"][label]["key"]))
    suite.state["current_winner"] = winner
    suite.state["status"] = "interaction_complete_local_kaggle_pending"
    suite.save()
    length_diagnostics(suite,reference,source,suite.root/"length_diagnostics.json")
    print(json.dumps({"interaction_complete":True,"winner":winner,
                      "metrics":suite.state["runs"][winner]["metrics"]}),flush=True)
    return suite.root


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan",default="configs/bm25_kb_interaction_20261103.json")
    args = parser.parse_args()
    run_interaction(args.plan)


if __name__=="__main__":
    main()
