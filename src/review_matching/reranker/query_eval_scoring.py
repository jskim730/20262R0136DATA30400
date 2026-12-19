"""Resume-safe GPU inference for development review pairs."""

from math import ceil
from pathlib import Path
from tempfile import gettempdir
from time import perf_counter

import numpy as np
import torch

from ..common.io import atomic_npz, file_sha256, fingerprint, read_json, resolve, save_json
from ..common.runs import lock_run, log, seed_runtime
from ..data.processed import ProcessedSource
from .expansion_inputs import allocate
from .query_eval_plan import read_plan
from .query_pairs import QueryPairs
from .training import amp, load_model


class ProbePairs(QueryPairs):
    """Reuse the training tokenizer, segment template and token allocation."""

    def features(self, query, ref, order):
        reviews = [self.tokens[query][i] for i in order[query, :3]]
        reviews.extend(self.tokens[ref][i] for i in order[ref, 3:])
        kept = allocate(list(map(len, reviews)), self.review_budget)
        ids = (self.prefix + self._segment(reviews[:3], kept[:3]) + self.middle
               + self._segment(reviews[3:], kept[3:]) + self.suffix)
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}


def checkpoint(folder, plan):
    execution, summary = (read_json(folder / name) for name in ("execution.json", "summary.json"))
    identity = fingerprint(execution)
    training = execution["input"]
    mode = training["mode"]
    if mode != "development" and not (mode == "smoke" and plan["smoke"]):
        raise ValueError("Use a completed 18k checkpoint trained without the development products")
    if (training["source_sha256"] != plan["source_sha256"]
            or (mode == "development" and training["rows_sha256"] != plan["training_rows_sha256"])):
        raise ValueError("Training checkpoint uses different reviews or training products")
    epochs = summary["epochs"]
    settings = execution["settings"]
    if (summary["identity"] != identity or len(epochs) != settings["epochs"] or not epochs
            or epochs[-1]["epoch"] != settings["epochs"]):
        raise ValueError("Training summary does not describe a completed checkpoint")
    if mode == "development":
        steps = ceil(plan["training_rows"] / settings["effective_batch_queries"]) * settings["epochs"]
        if summary["steps"] != steps:
            raise ValueError("Training stopped before the expected number of optimizer updates")
    final = epochs[-1]
    path = folder / Path(final["file"]).name
    if file_sha256(path) != final["sha256"]:
        raise ValueError("Final checkpoint SHA-256 differs from the training summary")
    return execution, identity, final, path


def score_block(model, pairs, query, refs, order, batch_size, max_batch_tokens, device, precision):
    features = [pairs.features(int(q), int(r), order) for q, r in zip(query, refs, strict=True)]
    lengths = np.asarray([len(x["input_ids"]) for x in features])
    sort_order = np.argsort(lengths, kind="stable")
    results = np.empty(len(refs), dtype=np.float32)
    start = 0
    with torch.inference_mode():
        while start < len(refs):
            stop = min(start + batch_size, len(refs))
            while stop - start > 1 and lengths[sort_order[stop-1]] * (stop-start) > max_batch_tokens:
                stop -= 1
            indices = sort_order[start:stop]
            encoded = pairs.tokenizer.pad([features[i] for i in indices], padding=True, return_tensors="pt").to(device)
            with amp(device, precision):
                logits = model(**encoded).logits
            if logits.shape != (len(indices), 1):
                raise ValueError("Expected one scalar per query-reference pair")
            results[indices] = logits[:, 0].float().cpu().numpy()
            start = stop
    if not np.isfinite(results).all():
        raise FloatingPointError("Nonfinite query-reference score")
    return results


def score(args):
    plan, query, refs, offsets, order = read_plan(resolve(args.plan))
    execution, training_id, epoch, weights = checkpoint(resolve(args.train_run), plan)
    spec = execution["model"]
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Select a GPU runtime in Colab")
    if device.type == "cpu" and args.precision != "float32":
        raise ValueError("Use --precision float32 for CPU scoring")
    if min(args.batch_size, args.max_batch_tokens, args.block_size) < 1:
        raise ValueError("Batch and block sizes must be positive")
    options = {"schema": 1, "plan_identity": fingerprint(plan), "pairs_sha256": plan["pairs_sha256"],
               "train_identity": training_id, "checkpoint_sha256": epoch["sha256"], "epoch": epoch["epoch"],
               "precision": args.precision, "batch_size": args.batch_size, "max_batch_tokens": args.max_batch_tokens,
               "block_size": args.block_size}
    output = resolve(args.output)
    lock = Path(gettempdir()) / "query-evaluation-locks" / fingerprint(str(output.resolve()))
    with lock_run(lock):
        output.mkdir(parents=True, exist_ok=True)
        receipt = output / "scoring.json"
        if receipt.exists():
            if read_json(receipt) != options:
                raise ValueError("Existing scoring run belongs to another plan, checkpoint, or scoring configuration")
        else:
            save_json(receipt, options)
        finished, final, progress = (output / name for name in ("score_summary.json", "qq_scores.npz", "progress.npz"))
        if finished.exists():
            result = read_json(finished)
            if result["scoring"] != options or file_sha256(final) != result["score_sha256"]:
                raise ValueError("Existing completed score file does not match this scoring run")
            log("qq_score_complete", pairs=len(refs), output=str(output), reused=True)
            return
        done, scores, seconds = 0, np.full(len(refs), np.nan, dtype=np.float32), 0.
        if progress.exists():
            with np.load(progress, allow_pickle=False) as saved:
                done, scores, seconds = int(saved["done"]), saved["scores"], float(saved["seconds"])
                if (saved["identity"].item() != fingerprint(options) or not 0 <= done <= len(refs)
                        or scores.shape != refs.shape or scores.dtype != np.float32
                        or not np.isfinite(scores[:done]).all()):
                    raise ValueError("Scoring progress does not match this run")
            log("qq_score_resumed", pairs=done, total=len(refs))
        if done < len(refs):
            split = read_json(resolve(plan["split_config"]))
            records, data_sha = ProcessedSource(split["data_dir"], split["data_manifest_sha256"])("train_gold")
            if data_sha != plan["source_sha256"] or len(records) != len(order):
                raise ValueError("Scoring reviews differ from the prepared source")
            seed_runtime(42, args.cpu_threads)
            model, tokenizer = load_model(spec, args.cache_dir, device, args.offline)
            if file_sha256(Path(tokenizer.name_or_path) / "tokenizer.json") != execution["tokenizer_sha256"]:
                raise ValueError("Scoring tokenizer differs from training")
            state = torch.load(weights, map_location="cpu", weights_only=True)
            if state["identity"] != training_id or state["epoch"] != epoch["epoch"]:
                raise ValueError("Model weights belong to a different run or epoch")
            model.load_state_dict(state["model"])
            del state
            model.eval()
            pairs = ProbePairs(records, np.arange(len(records)), order[None, ...],
                               np.empty((1, 0, 8), dtype=np.int32), tokenizer, spec["max_length"])
            pair_query = np.repeat(query, np.diff(offsets))
            for start in range(done, len(refs), args.block_size):
                stop = min(start+args.block_size, len(refs))
                started = perf_counter()
                scores[start:stop] = score_block(model, pairs, pair_query[start:stop], refs[start:stop], order,
                                                 args.batch_size, args.max_batch_tokens, device, args.precision)
                seconds += perf_counter() - started
                atomic_npz(progress, scores=scores, done=stop, seconds=seconds, identity=fingerprint(options))
                log("qq_score_progress", pairs=stop, total=len(refs), pairs_per_second=stop/seconds)
        atomic_npz(final, logits=scores, identity=fingerprint(options))
        save_json(finished, {"scoring": options, "pairs": len(refs), "seconds": seconds, "score_sha256": file_sha256(final)})
        log("qq_score_complete", pairs=len(refs), output=str(output), reused=False)
