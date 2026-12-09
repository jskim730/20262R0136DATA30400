"""Learning-rate schedules, RNG capture and mixed-precision helpers."""

import random

import numpy as np
import torch


def scheduler_for(optimizer, updates, warmup_fraction):
    warmup = int(updates * warmup_fraction)
    def scale(step):
        if warmup and step < warmup:
            return (step + 1) / warmup
        return max(0., (updates - step) / max(1, updates - warmup))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, scale)


def capture_rng():
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"]:
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])


def gradient_norm(model, prefix):
    norms = [p.grad.detach().float().norm().square() for n, p in model.named_parameters()
             if n.startswith(prefix) and p.grad is not None]
    return float(torch.stack(norms).sum().sqrt()) if norms else 0.


def autocast(device, dtype):
    return torch.autocast(device_type=device.type, dtype=dtype, enabled=dtype != torch.float32)
