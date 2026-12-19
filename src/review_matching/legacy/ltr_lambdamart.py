"""CPU-only LambdaMART training and inference; no MLP dependency."""

import time
import numpy as np

from .dense_experiment import write_json
from .ltr_data import FEATURE_NAMES


def lambda_parameters(config, seed):
    return {"objective": "lambdarank", "metric": "None", "label_gain": [0, 1],
            "lambdarank_truncation_level": config["truncation_level"],
            "learning_rate": config["learning_rate"], "num_leaves": config["num_leaves"],
            "min_data_in_leaf": config["min_data_in_leaf"], "lambda_l2": config["lambda_l2"],
            "max_bin": config["max_bin"], "feature_fraction": config["feature_fraction"],
            "seed": seed, "feature_fraction_seed": seed, "data_random_seed": seed,
            "deterministic": True, "force_col_wise": True, "num_threads": config["cpu_threads"],
            "device_type": "cpu", "verbosity": -1}


def train_lambdamart(cache, train, valid, config, seed, folder, rounds=None):
    started = time.perf_counter()
    import lightgbm as lgb
    if lgb.__version__ != "4.6.0":
        raise RuntimeError("This experiment requires lightgbm==4.6.0")
    train = np.asarray(train, np.int64)
    covered = train[cache.targets[train] >= 0]
    if not len(covered):
        raise ValueError("No retrieved training positives")
    pair_rows = cache.pair_rows(covered)
    groups = np.diff(cache.offsets)[covered]
    labels = np.zeros(len(pair_rows), np.int8)
    labels[np.r_[0, np.cumsum(groups)[:-1]] + cache.targets[covered]] = 1
    params = lambda_parameters(config, seed)
    train_set = lgb.Dataset(np.asarray(cache.features[pair_rows]), label=labels, group=groups,
                            params=params, feature_name=FEATURE_NAMES, free_raw_data=True)
    del pair_rows
    # Release the full float32 training copy before allocating validation rows.
    # Binning receives the same parameters as lgb.train, including max_bin.
    train_set.construct()
    valid_sets, callbacks = [], []
    evaluator = None
    if valid is not None:
        valid = np.asarray(valid, np.int64)
        vg = np.diff(cache.offsets)[valid]
        starts = np.r_[0, np.cumsum(vg)[:-1]]
        vt = cache.targets[valid]
        vl = np.zeros(vg.sum(), np.int8)
        vl[starts[vt >= 0] + vt[vt >= 0]] = 1
        validation = lgb.Dataset(np.asarray(cache.features[cache.pair_rows(valid)]), label=vl,
                                group=vg, reference=train_set, feature_name=FEATURE_NAMES)
        valid_sets = [validation]
        # Candidates are catalog-sorted; local order gives the same tie rule.
        local_positions = np.concatenate([np.arange(size) for size in vg])

        def evaluator(scores, _):
            truth = scores[starts + np.maximum(vt, 0)]
            earlier = local_positions < np.repeat(vt, vg)
            greater = (scores > np.repeat(truth, vg)) | ((scores == np.repeat(truth, vg)) & earlier)
            ranks = 1 + np.add.reduceat(greater.astype(np.int32), starts)
            hit = (vt >= 0) & (ranks <= 10)
            return "recall_at_10", float(hit.mean()), True

        callbacks = [lgb.early_stopping(config["patience"], first_metric_only=True, verbose=False)]
    history = {}
    callbacks.append(lgb.record_evaluation(history))
    tick = time.perf_counter()

    def progress(env):
        if env.iteration == 0 or (env.iteration + 1) % 25 == 0:
            import json
            print(json.dumps({"stage": "lambdamart_training", "iteration": env.iteration + 1,
                              "elapsed_seconds": time.perf_counter() - tick,
                              "recall_at_10": env.evaluation_result_list[0][2] if env.evaluation_result_list else None}), flush=True)
    progress.order = 15
    callbacks.append(progress)
    booster = lgb.train(params, train_set,
                        num_boost_round=rounds or config["rounds"], valid_sets=valid_sets,
                        valid_names=["inner_validation"] if valid_sets else None,
                        feval=evaluator, callbacks=callbacks)
    best = booster.best_iteration or booster.current_iteration()
    booster.save_model(str(folder / "model.txt"), num_iteration=best)
    write_json(folder / "history.json", history)
    write_json(folder / "feature_importance.json", dict(zip(FEATURE_NAMES, booster.feature_importance("gain").tolist())))
    result = {"best_iteration": best, "train_queries": len(covered), "excluded_candidate_misses": len(train) - len(covered),
              "train_pairs": int(groups.sum()), "seconds": time.perf_counter() - started,
              "dataset_seconds": tick - started,
              "device": "cpu", "lightgbm": lgb.__version__}
    write_json(folder / "training.json", result)
    return result


def predict_lambdamart(cache, queries, folder, threads=4, query_batch=64):
    import lightgbm as lgb
    model = lgb.Booster(model_file=str(folder / "model.txt"))
    scores = []
    for start in range(0, len(queries), query_batch):
        rows = cache.pair_rows(queries[start:start + query_batch])
        scores.append(model.predict(np.asarray(cache.features[rows]), num_threads=threads))
    return np.concatenate(scores)


