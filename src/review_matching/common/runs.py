"""Run folders, locks, logging and deterministic runtime settings."""

from contextlib import contextmanager
import json
import os
from pathlib import Path
import random

import numpy as np
import torch

from .io import read_json, save_json
from .paths import project_path


def seed_runtime(seed, threads):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def log(stage, **fields):
    print(json.dumps({"stage": stage, **fields}, allow_nan=False), flush=True)


def run_directory(run_id):
    if not run_id or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in run_id):
        raise ValueError("Use a simple unique run ID")
    return project_path("runs_dir") / run_id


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
