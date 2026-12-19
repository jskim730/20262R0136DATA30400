"""Parallel R2/QQ scoring and one-epoch DDP continuation for the fixed-pool experiment."""

import argparse
from contextlib import nullcontext
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

from ..common.io import atomic_npz, check_hashes, file_sha256, fingerprint, read_json, save_checkpoint, save_json
from ..common.runs import log
from ..postprocess.calibration import METHOD, fused
from ..postprocess.column_norm import column_penalty, top_ten
from .expansion_evaluation import fusion_inputs
from .expansion_inputs import PairEncoder
from .qq_boundary import load_arrays
from .query_eval_scoring import ProbePairs, score_block as score_qq
from .query_pairs import QueryPairs
from .training import amp, optimization, pair_loss


def tokenizer_at(packet):
    return AutoTokenizer.from_pretrained(packet / "model", local_files_only=True)


def model_at(packet, weights, sha, device, gradient_checkpointing=False):
    check_hashes(weights.parent, {weights.name: sha})
    config = AutoConfig.from_pretrained(packet / "model", local_files_only=True)
    config.reference_compile = False
    model = AutoModelForSequenceClassification.from_config(config, attn_implementation="sdpa")
    payload = torch.load(weights, map_location="cpu", weights_only=True)
    model.load_state_dict(payload["model"], strict=True)
    del payload
    if gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model.to(device)


class PackedReviews:
    def __init__(self, path):
        payload = load_arrays(path)
        self.ids, self.offsets = payload["ids"], payload["offsets"]

    def __getitem__(self, index):
        return self.ids[self.offsets[index]:self.offsets[index+1]].tolist()


class QQReviews:
    def __init__(self, packet):
        self.tokens = PackedReviews(packet / "qq_tokens.npz")

    def __getitem__(self, index):
        return [self.tokens[5*index+i] for i in range(5)]


class PackedR2(PairEncoder):
    def __init__(self, packet, tokenizer, plan):
        super().__init__(tokenizer, (), (), (), (), plan["r2_max_length"], plan["r2_review_limit"], True)
        self.products = PackedReviews(packet / "products.npz")
        self.review_tokens = [self, self]
        self.tokens = PackedReviews(packet / "r2_tokens.npz")

    def __getitem__(self, key):
        query, index = key
        # Review positions are stored as int8. Compute the flat row in Python integer arithmetic.
        return self.tokens[5 * int(query) + int(index)]

    def cache(self, specs):
        # Local preparation already tokenized all review and metadata segments.
        pass


def score_r2(model, encoder, specs, settings, device):
    features = [row for row, _ in encoder.encode(specs)]
    lengths = np.array([len(row["input_ids"]) for row in features])
    order = np.argsort(lengths, kind="stable")
    scores = np.empty(len(order), np.float32)
    start = 0
    with torch.inference_mode(), amp(device, settings["r2_precision"]):
        while start < len(order):
            stop = min(start+settings["batch_size"], len(order))
            while stop-start > 1 and lengths[order[stop-1]]*(stop-start) > settings["max_batch_tokens"]:
                stop -= 1
            ids = order[start:stop]
            batch = encoder.tokenizer.pad([features[i] for i in ids], return_tensors="pt").to(device)
            logits = model(**batch).logits
            if logits.shape != (len(ids), 1):
                raise ValueError("Expected one R2 logit per candidate")
            scores[ids] = logits[:, 0].float().cpu().numpy()
            start = stop
    if not np.isfinite(scores).all():
        raise FloatingPointError("Nonfinite R2 inference")
    return scores


def rank_bounds(count, rank, world):
    return count*rank//world, count*(rank+1)//world


def parallel_scores(output, name, total, block, rank, world, identity, score):
    first, last = rank_bounds(total, rank, world)
    path = output / f"{name}_{rank}.npz"
    key = fingerprint([identity, name, total, rank, world, block])
    values = np.empty(last-first, np.float32)
    done = 0
    if path.exists():
        saved = load_arrays(path)
        done = len(saved["scores"])
        if (saved["identity"].item() != key or not 0 <= done <= len(values)
                or (done != len(values) and done % block) or not np.isfinite(saved["scores"]).all()):
            raise ValueError("Invalid resumed inference shard")
        values[:done] = saved["scores"]
    for start in range(done, len(values), block):
        stop = min(start+block, len(values))
        values[start:stop] = score(first+start, first+stop)
        if stop == len(values) or stop % (16*block) == 0:
            atomic_npz(path, identity=key, scores=values[:stop])
            log("qq_boundary_score", stage_name=name, rank=rank, scored=stop, total=len(values))
    if len(values) == 0 and not path.exists():
        atomic_npz(path, identity=key, scores=values)
    if world > 1:
        dist.barrier()
    if rank == 0:
        parts = []
        for worker in range(world):
            shard = load_arrays(output / f"{name}_{worker}.npz")
            lo, hi = rank_bounds(total, worker, world)
            if (shard["identity"].item() != fingerprint([identity, name, total, worker, world, block])
                    or shard["scores"].shape != (hi-lo,)):
                raise ValueError("Incomplete or mismatched inference shards")
            parts.append(shard["scores"])
        return np.concatenate(parts)


def r2_stage(args, packet, plan, packet_id, output, device, rank, world):
    model = model_at(packet, Path(args.r2), plan["r2_sha256"], device).eval()
    encoder = PackedR2(packet, tokenizer_at(packet), plan)
    training = load_arrays(packet / "training.npz")
    development = load_arrays(packet / "development.npz")
    settings = plan["settings"]["inference"]
    for name, data in (("mining", training), ("tail", development)):
        is_mining = name == "mining"
        items = data["candidates"] if is_mining else data["candidates"][:, data["head"].shape[1]:]
        limit = min(len(items), 32) if args.smoke else len(items)
        items = items[:limit]
        width = items.shape[1]
        if is_mining:
            train_owner = data["item_owner"][items]
            order, queries = data["orders"], data["queries"]
        else:
            owner = data["owners"][:limit, data["head"].shape[1]:]
            order, queries = data["orders"], data["queries"]

        def batch(start, stop):
            specs = []
            for flat in range(start, stop):
                i, j = divmod(flat, width)
                q = int(queries[i])
                if is_mining:
                    target = train_owner[i, j]
                    chosen = order[i, :3]
                    ref_query = int(queries[target]) if target >= 0 else -1
                    ref_order = tuple(order[target, 3:]) if target >= 0 else ()
                else:
                    chosen = order[q, :3]
                    ref_query = int(owner[i,j])
                    ref_order = tuple(order[ref_query, 3:]) if ref_query >= 0 else ()
                specs.append((q, int(items[i,j]), chosen, ref_query, ref_order))
            return score_r2(model, encoder, specs, settings, device)

        identity = [packet_id, plan["r2_sha256"], args.smoke]
        scores = parallel_scores(output, name, items.size, settings["block_size"], rank, world, identity, batch)
        if rank == 0:
            atomic_npz(output / f"{name}.npz", scores=scores.reshape(items.shape), identity=fingerprint(identity))


def boundary_groups(data, scores, settings):
    items, gold, groups = data["candidates"][:len(scores)], data["gold"][:len(scores)], data["groups"][:len(scores)]
    if scores.shape != items.shape or not np.isfinite(scores).all():
        raise ValueError("R2 mining logits do not match the fixed training shortlist")
    order = np.argsort(-scores, axis=1, kind="stable")
    ranked = np.take_along_axis(items, order, axis=1)
    gold_rank = (ranked == gold[:, None]).argmax(1)+1
    lo, hi = settings["boundary_gold_ranks"]
    start, stop = settings["boundary_negative_ranks"]
    result = groups.copy()
    counts = np.zeros(len(scores), dtype=np.int8)
    for i in np.flatnonzero((gold_rank >= lo) & (gold_rank <= hi)):
        valid = data["item_owner"][ranked[i,start-1:stop]]
        # Preserve group order and any previously mined boundary negative.
        target = [j for j in valid if j >= 0 and j != i]
        new = [j for j in target if j not in groups[i]][:settings["negative_replacements"]]
        replaceable = [j for j in range(groups.shape[1]-1,-1,-1)
                       if groups[i,j] != i and groups[i,j] not in target]
        for j, candidate in zip(replaceable, new):
            result[i,j] = candidate
            counts[i] += 1
    if (not np.all((result == np.arange(len(result))[:, None]).sum(1) == 1)
            or np.any(np.diff(np.sort(result, axis=1),axis=1) == 0)):
        raise ValueError("Boundary negatives repeated an owner or replaced the positive")
    return result, gold_rank, counts


def groups_stage(args, packet, plan, packet_id, output, *_):
    data = load_arrays(packet / "training.npz")
    saved = load_arrays(output / "mining.npz")
    if saved["identity"].item() != fingerprint([packet_id, plan["r2_sha256"], args.smoke]):
        raise ValueError("R2 training scores belong to another run")
    scores = saved["scores"]
    wanted = min(len(data["queries"]), 32) if args.smoke else len(data["queries"])
    if len(scores) != wanted:
        raise ValueError("Incomplete R2 training shortlist scores")
    groups, ranks, counts = boundary_groups(data, scores, plan["settings"])
    atomic_npz(output / "groups.npz", boundary=groups, lexical=data["groups"][:len(groups)], ranks=ranks,
               replacements=counts, packet_id=packet_id)
    save_json(output / "mining.json", {
        "training_queries": len(groups), "gold_at_11_to_30": int(((ranks >= 11)&(ranks <= 30)).sum()),
        "groups_changed": int((counts>0).sum()), "replacement_pairs": int(counts.sum()),
        "scores_sha256": file_sha256(output / "mining.npz"), "groups_sha256": file_sha256(output / "groups.npz"),
    })
    log("qq_boundary_groups", **read_json(output / "mining.json"))


def qq_pairs(packet, plan, tokenizer, data=None, groups=None):
    cls = ProbePairs if data is None else QueryPairs
    if data is None:
        pairs = cls([], np.empty(0, np.int32), np.empty((1,0,5), np.int8),
                    np.empty((1,0,8), np.int32), tokenizer, plan["qq_max_length"])
        pairs.tokens = QQReviews(packet)
    else:
        rows = data["queries"]
        pairs = cls([], np.empty(0, np.int32), data["orders"][None], np.empty((1,0,8), np.int32),
                    tokenizer, plan["qq_max_length"])
        pairs.train, pairs.groups = rows[:len(groups)], groups[None]
        packed = QQReviews(packet)
        pairs.tokens = [packed[int(i)] for i in rows]
    return pairs


def train_stage(args, packet, plan, packet_id, output, device, rank, world):
    cfg = plan["settings"]
    settings = cfg["training"]
    data = load_arrays(packet / "training.npz")
    group_file = output / "groups.npz"
    check_hashes(output, {group_file.name: read_json(output / "mining.json")["groups_sha256"]})
    all_groups = load_arrays(group_file)
    if all_groups["packet_id"].item() != packet_id:
        raise ValueError("Mixed training plans")
    groups = all_groups[args.arm]
    batch_size = settings["effective_batch_queries"]
    if len(groups) % batch_size or batch_size % world:
        raise ValueError("Group count and effective batch must divide DDP evenly")
    updates = len(groups)//batch_size
    if args.smoke:
        updates = 1
    if not args.smoke and args.arm == "boundary" and not all_groups["replacements"].any():
        raise ValueError("R2 mining replaced no training groups")
    key = fingerprint([packet_id, plan["old_qq_sha256"], file_sha256(group_file), args.arm, world, args.smoke])
    folder = output / args.arm
    folder.mkdir(exist_ok=True)
    completed = folder / "summary.json"
    if completed.exists():
        summary = read_json(completed)
        if summary["identity"] != key or summary["updates"] != updates:
            raise ValueError("Completed checkpoint belongs to another run")
        check_hashes(folder, {"epoch_01.pt": summary["weights_sha256"]})
        return
    torch.manual_seed(cfg["seed"])
    model = model_at(packet, Path(args.qq), plan["old_qq_sha256"], device, settings["gradient_checkpointing"])
    device_ids = [device.index] if device.type == "cuda" else None
    wrapped = DistributedDataParallel(model, device_ids=device_ids, broadcast_buffers=False) if world > 1 else model
    model.train()
    pairs = qq_pairs(packet, plan, tokenizer_at(packet), data, groups)
    optimizer, scheduler = optimization(model, settings, updates)
    scaler = torch.amp.GradScaler("cuda", enabled=settings["precision"] == "float16")
    cursor, started = 0, perf_counter()
    resume = folder / "resume.pt"
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=True)
        if state["identity"] != key or not 0 <= state["step"] <= updates:
            raise ValueError("Training resume state differs")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        cursor = state["step"]
        del state
    schedule = np.random.default_rng(cfg["seed"]).permutation(len(groups))
    local_size = batch_size//world
    for step in range(cursor, updates):
        start = step*batch_size+rank*local_size
        for _ in range(8):
            # Reproduce rank-local dropout on retries and after resuming.
            torch.manual_seed(cfg["seed"] + (step+1)*world + rank)
            optimizer.zero_grad(set_to_none=True)
            loss_sum = torch.zeros((), device=device)
            for j, query in enumerate(schedule[start:start+local_size]):
                sync = wrapped.no_sync() if world > 1 and j+1 < local_size else nullcontext()
                with sync:
                    encoded, labels, _ = pairs.batch([query], settings, 1, cfg["seed"], device)
                    with amp(device, settings["precision"]):
                        logits = wrapped(**encoded).logits
                    if logits.shape != (8,1):
                        raise ValueError("Expected one logit for each member of an eight-pair group")
                    loss = pair_loss(logits.reshape(1,8).float(), labels, "listwise_ce")/local_size
                    scaler.scale(loss).backward()
                    loss_sum += loss.detach()
            finite = torch.isfinite(loss_sum).to(torch.int32)
            if world > 1:
                dist.all_reduce(finite, op=dist.ReduceOp.MIN)
            if not finite.item():
                raise FloatingPointError("Nonfinite QQ loss")
            scale = scaler.get_scale()
            if args.smoke:
                scaler.unscale_(optimizer)
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= scale:
                if args.smoke:
                    for part in (model.base_model, model.classifier):
                        norms = torch.stack([p.grad.detach().float().norm() for p in part.parameters() if p.grad is not None])
                        if not torch.isfinite(norms).all() or not bool(norms.max() > 0):
                            raise FloatingPointError("Invalid QQ encoder or head gradient")
                break
        else:
            raise FloatingPointError("Eight FP16 overflow retries for the same group batch")
        scheduler.step()
        if rank == 0 and ((step+1)%50 == 0 or step+1 == updates):
            log("qq_boundary_train", arm=args.arm, updates=step+1, total=updates, loss=float(loss_sum),
                seconds=round(perf_counter()-started, 1))
        if (step+1)%settings["checkpoint_every"] == 0 or step+1 == updates:
            if rank == 0:
                save_checkpoint(resume, {"identity": key, "step": step+1, "model": model.state_dict(),
                                        "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                                        "scaler": scaler.state_dict()})
            if world > 1:
                dist.barrier()
    if rank == 0:
        weights = folder / "epoch_01.pt"
        save_checkpoint(weights, {"identity": key, "epoch": 1, "model": model.state_dict()})
        save_json(completed, {"identity": key, "packet_id": packet_id, "updates": updates, "smoke": args.smoke,
                              "weights_sha256": file_sha256(weights)})
    if world > 1:
        dist.barrier()


def development_view(plan, data, tail):
    rows = data["candidates"][:len(tail)]
    raw = np.concatenate([data["head"][:len(tail)], tail], axis=1)
    evidence = data["evidence"][:len(tail)]
    items, features = fusion_inputs(rows, raw, evidence, plan["r2_temperature"], METHOD)
    base = fused(features, tuple(map(np.asarray, plan["r2_fusion"])))/plan["fusion_temperature"]
    qq = plan["qq_fusion"]
    fit = tuple(map(np.asarray, qq["fusion"]))
    zero = fused(np.dstack([features, np.zeros_like(base)]), fit)/qq["temperature"]
    bare = features[...,2] == 0
    if not bare.any(1).all():
        raise ValueError("A bare candidate is required for the archived score alignment")
    aligned = zero-np.take_along_axis(zero-base, bare.argmax(1)[:,None], axis=1)
    top = np.argsort(-base, axis=1, kind="stable")[:, :plan["settings"]["qq_depth"]]
    sort = np.argsort(-raw, axis=1, kind="stable")
    owners = np.take_along_axis(data["owners"][:len(tail)], sort, axis=1)
    if not np.array_equal(owners >= 0, features[...,2] == 1):
        raise ValueError("Candidate reference owners and evidence disagree")
    refs = np.take_along_axis(owners, top, axis=1)
    slope = float(fit[2][-2]/fit[1][-1]/qq["temperature"])
    return items, base, np.take_along_axis(aligned, top, axis=1), top, refs, slope


def predict_stage(args, packet, plan, packet_id, output, device, rank, world):
    data = load_arrays(packet / "development.npz")
    payload = load_arrays(output / "tail.npz")
    tail = payload["scores"]
    wanted = min(plan["development_queries"], 32) if args.smoke else plan["development_queries"]
    if (payload["identity"].item() != fingerprint([packet_id, plan["r2_sha256"], args.smoke])
            or tail.shape != (wanted, plan["settings"]["candidate_depth"]-data["head"].shape[1])):
        raise ValueError("Incomplete or mismatched fixed Top-500 tail")
    items, base, adjusted, top, refs, slope = development_view(plan, data, tail)
    m = len(items)
    centers = data["centers"][:m]
    wanted_refs = np.column_stack([refs, centers])
    pair_rows, pair_cols = np.where(wanted_refs >= 0)
    # Deduplicate the reference scored both as target and as a centering reference.
    pair_keys, inverse = np.unique(pair_rows*len(data["orders"])+wanted_refs[pair_rows,pair_cols], return_inverse=True)
    pair_queries = data["queries"][pair_keys//len(data["orders"])]
    pair_refs = pair_keys%len(data["orders"])
    settings = plan["settings"]["inference"]
    def rank_scores(scores):
        values, penalty, _ = column_penalty(items, scores, plan["catalog_size"], 1.)
        return top_ten(items, values-plan["column_strength"]*penalty)
    outputs = {"queries": data["queries"][:m], "r2": rank_scores(base)} if rank == 0 else {}
    arms = ("old", "boundary", "lexical") if args.lexical_control else ("old", "boundary")
    weight_hashes = {}
    for arm in arms:
        if arm == "old":
            weights, sha = Path(args.qq), plan["old_qq_sha256"]
        else:
            summary = read_json(output / arm / "summary.json")
            if summary["packet_id"] != packet_id or summary["smoke"] != args.smoke:
                raise ValueError("Using a QQ checkpoint from another experiment")
            weights, sha = output / arm / "epoch_01.pt", summary["weights_sha256"]
        weight_hashes[f"{arm}_qq"] = sha
        model = model_at(packet, weights, sha, device).eval()
        pairs = qq_pairs(packet, plan, tokenizer_at(packet))

        def batch(start, stop):
            return score_qq(model, pairs, pair_queries[start:stop], pair_refs[start:stop], data["orders"],
                            settings["batch_size"], settings["max_batch_tokens"], device, settings["qq_precision"])

        identity = [packet_id, file_sha256(output / "tail.npz"), sha, args.smoke]
        logits = parallel_scores(output, f"dev_{arm}", len(pair_keys), settings["block_size"], rank, world,
                                 identity, batch)
        if rank == 0:
            aligned = np.zeros(wanted_refs.shape, np.float64)
            aligned[pair_rows,pair_cols] = logits[inverse]
            delta = np.where(refs >= 0, aligned[:,:refs.shape[1]]-aligned[:,refs.shape[1]:].mean(1, keepdims=True), 0.)
            values = base.copy()
            np.put_along_axis(values, top, adjusted+slope*delta, axis=1)
            outputs[f"{arm}_qq"] = rank_scores(values)
        del model, pairs
    if rank == 0:
        path = output / "predictions.npz"
        atomic_npz(path, **outputs)
        save_json(output / "predictions.json", {
            "plan_identity": packet_id, "smoke": args.smoke, "lexical_control": args.lexical_control,
            "predictions_sha256": file_sha256(path), "pairs_per_qq_model": len(pair_keys),
            "r2_checkpoint_sha256": plan["r2_sha256"], "qq_checkpoint_sha256": weight_hashes,
        })
        log("qq_boundary_predictions_ready", queries=m, pairs_per_qq_model=len(pair_keys))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("r2", "groups", "train", "predict"))
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--r2", type=Path)
    parser.add_argument("--qq", type=Path)
    parser.add_argument("--arm", choices=("boundary", "lexical"), default="boundary")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--lexical-control", action="store_true")
    args = parser.parse_args()
    output, packet = args.output, args.packet
    output.mkdir(parents=True, exist_ok=True)
    plan = read_json(packet / "plan.json")
    check_hashes(packet, plan["hashes"])
    rank = int(os.environ.get("LOCAL_RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    torch.set_num_threads(2)
    if args.stage == "groups":
        if world != 1:
            raise ValueError("Run group construction once on CPU")
        groups_stage(args, packet, plan, fingerprint(plan), output)
        return
    if torch.cuda.device_count() < world:
        raise RuntimeError("Select two GPUs or launch a single GPU worker")
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl", device_id=device)
    try:
        {"r2": r2_stage, "train": train_stage, "predict": predict_stage}[args.stage](
            args, packet, plan, fingerprint(plan), output, device, rank, world)
    finally:
        if world > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
