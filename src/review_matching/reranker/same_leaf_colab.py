"""Single-GPU R2 continuation with same-leaf hard negatives and resumable evaluation."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from ..common.io import atomic_npz, check_hashes, file_sha256, fingerprint, read_json, save_json
from ..common.runs import lock_run, log, seed_runtime
from ..postprocess.column_norm import column_penalty, top_ten
from ..postprocess.meta_evidence import bootstrap
from .continuation_pairs import ContinuationPairs
from .expansion_inputs import stream
from .qq_boundary import load_arrays
from .qq_boundary_kaggle import PackedR2, model_at, parallel_scores, score_r2, tokenizer_at
from .query_checkpoint import QueryCheckpointStore
from .training import pair_loss, train_model


class SameLeafPairs(ContinuationPairs):
    def __init__(self, *args, focused_items, method, **kwargs):
        super().__init__(*args, **kwargs)
        self.focused_items = focused_items
        self.focused_lookup = {int(query): set(map(int, row[row >= 0]))
                               for query, row in zip(self.train_rows, focused_items, strict=True)}
        self.method = method

    def row(self, pos, settings, epoch, seed):
        specs, target, count = super().row(pos, settings, epoch, seed)
        query, gold, chosen, _, _ = specs[target]
        hard = self.focused_lookup[query]
        if not hard or stream(seed, epoch, query, 901).random() >= self.method["focused_fraction"]:
            return specs, target, count
        present = {row[1] for row in specs}
        # Base sampler shuffles groups. Replace only its deepest sampled negatives first.
        origin = {int(item): rank for rank, item in enumerate(self.negatives[pos]) if item >= 0}
        original_hard = set(self.hard[pos])
        slots = sorted((i for i, row in enumerate(specs) if i != target and row[1] not in hard),
                       key=lambda i: -1 if specs[i][1] in original_hard else origin.get(specs[i][1], -1),
                       reverse=True)
        incoming = (int(item) for item in self.focused_items[pos] if item >= 0 and item not in present)
        for slot, item in zip(slots, incoming):
            specs[slot] = (query, item, chosen, -1, ())
        for i, (q, item, reviews, owner, reference) in enumerate(specs):
            if i == target or item in hard:
                specs[i] = (q, item, reviews, -1, ())
        return specs, target, count

    def batch(self, *args, **kwargs):
        batch, labels, clipped = super().batch(*args, **kwargs)
        width = len(self.last_specs) // len(labels)
        flags = torch.tensor([item in self.focused_lookup[int(q)] and not refs
                              for q, item, _, _, refs in self.last_specs], device=labels.device).reshape(-1, width)
        # A natural bare group can also contain a mined item without an explicit replacement.
        gold_bare = torch.tensor([not self.last_specs[i*width+y][-1] for i, y in enumerate(labels.tolist())],
                                device=labels.device)
        self.hard_mask = flags & gold_bare[:, None]
        self.hard_mask.scatter_(1, labels[:, None], False)
        self.hard_groups = int(self.hard_mask.any(1).sum())
        self.hard_pairs = int(self.hard_mask.sum())
        return batch, labels, clipped

    def group_loss(self, logits, labels):
        gold = logits.gather(1, labels[:, None])
        penalties = F.softplus(logits - gold).masked_fill(~self.hard_mask, 0.)
        auxiliary = (penalties.sum(1) / self.hard_mask.sum(1).clamp_min(1)).sum()
        return pair_loss(logits, labels, "listwise_ce") + self.method["auxiliary_weight"] * auxiliary

    def profile(self, stats):
        super().profile(stats)
        stats["bare_same_leaf_groups"] = stats.get("bare_same_leaf_groups", 0) + self.hard_groups
        stats["bare_same_leaf_pairs"] = stats.get("bare_same_leaf_pairs", 0) + self.hard_pairs


def score_coordinates(args, plan, device, name, identity, model, encoder, queries, items, reviews):
    settings = {**plan["method"]["scoring"]}
    if args.cpu:
        settings.update(r2_precision="float32", batch_size=4)

    def batch(lo, hi):
        specs = [(int(q), int(item), review, -1, ())
                 for q, item, review in zip(queries[lo:hi], items[lo:hi], reviews[lo:hi], strict=True)]
        return score_r2(model, encoder, specs, settings, device)

    return parallel_scores(args.output, name, len(queries), plan["method"]["scoring_block"], 0, 1,
                           [identity, settings], batch)


def setup(args, plan, device, weights, sha, training=False):
    options = {**plan, "r2_max_length": min(plan["r2_max_length"], 128)} if args.smoke else plan
    encoder = PackedR2(args.packet, tokenizer_at(args.packet), options)
    model = model_at(args.packet, weights, sha, device, gradient_checkpointing=training and not args.cpu)
    return model if training else model.eval(), encoder


def mine(args, plan, device, source_sha, identity):
    data = load_arrays(args.packet / "training.npz")
    packed = load_arrays(args.packet / "proposals.npz")
    if not np.array_equal(packed["queries"], data["queries"]):
        raise ValueError("Packed training rows and proposed negatives differ")
    proposals = packed["candidates"].copy()
    if args.smoke:
        proposals[plan["training"]["effective_batch_queries"]:] = -1
    q, c = np.where(proposals >= 0)
    if not len(q):
        raise ValueError("No confirmed same-leaf candidates to mine")
    target = args.output / "mined.npz"
    if target.exists():
        if load_arrays(target)["identity"].item() != identity:
            raise ValueError("Mining output belongs to another run")
        return
    model, encoder = setup(args, plan, device, args.r2, source_sha)
    scores = score_coordinates(args, plan, device, "mine", identity, model, encoder, data["queries"][q],
                               proposals[q, c], packed["reviews"][q])
    matrix = np.full(proposals.shape, -np.inf, dtype=np.float32)
    matrix[q, c] = scores
    order = np.argsort(-matrix, axis=1, kind="stable")[:, :plan["method"]["replacements_per_group"]]
    selection = np.take_along_axis(proposals, order, axis=1)
    atomic_npz(target, identity=identity, candidates=selection)
    log("same_leaf_mining_complete", pairs=len(scores), qualified_queries=int((selection >= 0).any(1).sum()))


def train(args, plan, device, source_sha, identity):
    data = load_arrays(args.packet / "training.npz")
    mined_file = args.output / "mined.npz"
    mined = load_arrays(mined_file)
    if mined["identity"].item() != identity:
        raise ValueError("Mining output belongs to another run")
    train_id = fingerprint([identity, file_sha256(mined_file)])
    target = args.output / "summary.json"
    if target.exists():
        saved = read_json(target)
        if saved["identity"] != train_id:
            raise ValueError("Existing weights belong to another run")
        check_hashes(args.output, {entry["file"]: entry["sha256"] for entry in saved["epochs"]})
        return
    settings = {**plan["training"], **plan["method"]["training"]}
    if args.cpu:
        settings.update(precision="float32", gradient_checkpointing=False)
    queries = data["queries"]
    active = np.arange(settings["effective_batch_queries"] if args.smoke else len(queries))
    gold = np.full(plan["labeled_queries"], -1, dtype=np.int32)
    gold[queries] = data["gold"]
    retrieval = SimpleNamespace(gold=gold, train=queries, data=SimpleNamespace(catalog_ids=range(plan["catalog_size"])))
    model, encoder = setup(args, plan, device, args.r2, source_sha, training=True)
    pairs = SameLeafPairs(retrieval, queries, data["negatives"], encoder, plan["probabilities"], data["hard"],
                         active=active, focused_items=mined["candidates"], method=plan["method"])
    if not np.array_equal(pairs.bank, data["bank"]):
        raise ValueError("The training reference bank differs from the verified packet")
    train_model(model, pairs, settings, plan["seed"], device, args.output, train_id, resume=True,
                checkpoint_store=QueryCheckpointStore(args.output, train_id))


def compare(data, q, cols, difference, plan):
    matrix = np.zeros_like(data["precolumn"])
    for row in np.unique(q):
        use = q == row
        # Remove model-wide logit drift within each query before blending a partial score refresh.
        matrix[row, cols[use]] = (difference[use] - np.median(difference[use])) * data["slope"][row, cols[use]]
    fit = data["fit"]
    base = (data["top10"] == data["gold"][:, None]).any(1)
    variants = []
    for strength in plan["method"]["delta_strengths"]:
        scores = data["precolumn"] + strength*matrix
        values, penalty, _ = column_penalty(data["items"], scores, plan["catalog_size"], 1.)
        ranked = top_ten(data["items"], values - plan["evaluation"]["column_strength"]*penalty)
        if strength == 0 and not np.array_equal(ranked, data["top10"]):
            raise ValueError("Zero-delta control did not reproduce the archived QQ Top-10")
        hits = (ranked == data["gold"][:, None]).any(1)
        variants.append((strength, int(hits[fit].sum()), hits))
    strength, fit_hits, hit = max(variants, key=lambda v: (v[1], -v[0]))
    stats = {}
    for name, part in (("all", ~fit), ("no_reference", ~fit & ~data["attached"]),
                       ("has_reference", ~fit & data["attached"])):
        if part.any():
            delta = hit[part].astype(int) - base[part]
            stats[name] = {"queries": int(part.sum()), "baseline_hits": int(base[part].sum()), "hits": int(hit[part].sum()),
                           "wins": int((delta > 0).sum()), "losses": int((delta < 0).sum()),
                           "delta_pp": float(delta.mean()*100), "ci95_pp": bootstrap(delta*100, 10000, plan["seed"])}
    return {"strength": strength, "fit_hits": fit_hits, "fit_baseline_hits": int(base[fit].sum()),
            "fit_grid": [{"strength": v[0], "hits": v[1]} for v in variants], "assessment": stats}


def evaluate(args, plan, device, source_sha, identity):
    if args.mode != "pilot":
        raise ValueError("Use the held-out R2 checkpoint for development evaluation")
    mined = args.output / "mined.npz"
    summary = read_json(args.output / "summary.json")
    if summary["identity"] != fingerprint([identity, file_sha256(mined)]):
        raise ValueError("Cannot evaluate weights from another run")
    data = load_arrays(args.packet / "evaluate.npz")
    eligible = data["eligible"].copy()
    if args.smoke:
        rows = np.r_[np.flatnonzero(data["fit"])[:2], np.flatnonzero(~data["fit"])[:2]]
        reduced = np.zeros_like(eligible)
        reduced[rows] = eligible[rows]
        eligible = reduced
    q, cols = np.where(eligible)
    values = []
    for stage, checkpoint, sha in (("old", args.r2, source_sha), ("new", args.output/summary["epochs"][-1]["file"],
                                                   summary["epochs"][-1]["sha256"])):
        model, encoder = setup(args, plan, device, checkpoint, sha)
        values.append(score_coordinates(args, plan, device, f"dev_{stage}", [identity, sha], model, encoder,
                                        data["queries"][q], data["items"][q, cols], data["reviews"][q]))
        del model, encoder
    report = {"mode": args.mode, "smoke": args.smoke, "pairs_per_checkpoint": len(q),
              "checkpoint_sha256": summary["epochs"][-1]["sha256"], **compare(data, q, cols, values[1]-values[0], plan)}
    save_json(args.output / "assessment.json", report)
    log("same_leaf_assessment_complete", **report["assessment"]["all"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("mine", "train", "evaluate"))
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--r2", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("pilot", "production"), default="pilot")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    if args.cpu and not args.smoke:
        parser.error("CPU is for smoke tests")
    plan = read_json(args.packet / "plan.json")
    check_hashes(args.packet, plan["hashes"])
    source_sha = plan["initializers"][args.mode]
    check_hashes(args.r2.parent, {args.r2.name: source_sha})
    if not args.cpu and torch.cuda.device_count() != 1:
        raise RuntimeError("Select a single Colab GPU")
    device = torch.device("cpu" if args.cpu else "cuda:0")
    seed_runtime(plan["seed"], 2)
    args.output.mkdir(parents=True, exist_ok=True)
    identity = fingerprint([fingerprint(plan), source_sha, args.mode, args.smoke, str(torch.__version__),
                            device.type, file_sha256(Path(__file__))])
    with lock_run(args.output):
        {"mine": mine, "train": train, "evaluate": evaluate}[args.stage](args, plan, device, source_sha, identity)


if __name__ == "__main__":
    main()
