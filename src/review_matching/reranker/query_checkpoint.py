"""Two alternating, verified training checkpoints for a mounted Drive directory."""

from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import torch

from ..common.io import file_sha256, read_json, save_json
from ..common.runs import log


class QueryCheckpointStore:
    def __init__(self, directory, identity):
        self.directory = directory
        self.identity = identity
        self.slot = None

    def load(self):
        receipts = []
        for slot in range(2):
            try:
                receipt = read_json(self.directory / f"resume_{slot}.json")
                if receipt["identity"] != self.identity or not isinstance(receipt["step"], int):
                    raise ValueError("checkpoint receipt does not match the run")
                receipts.append((receipt["step"], slot, receipt["sha256"]))
            except FileNotFoundError:
                continue
            except (KeyError, TypeError, ValueError, OSError):
                log("query_checkpoint_invalid_receipt", slot=slot)
        for step, slot, digest in sorted(receipts, reverse=True):
            path = self.directory / f"resume_{slot}.pt"
            try:
                valid = file_sha256(path) == digest
            except OSError:
                valid = False
            if valid:
                state = torch.load(path, map_location="cpu", weights_only=False)
                if state["identity"] != self.identity or state["step"] != step:
                    raise ValueError("Checkpoint state differs from its verified receipt")
                self.slot = slot
                log("query_checkpoint_restored", step=step, slot=slot)
                return state
            log("query_checkpoint_invalid_copy", step=step, slot=slot)
        if receipts or any((self.directory / f"resume_{slot}.json").exists() for slot in range(2)):
            raise RuntimeError("No intact resume checkpoint. Keep this run and use a new run ID to restart.")
        return None  # No checkpoint ever reached its commit marker.

    def save(self, state):
        slot = 0 if self.slot is None else 1 - self.slot
        destination = self.directory / f"resume_{slot}.pt"
        # Write only the older slot. A terminated copy leaves the newest verified slot usable.
        with TemporaryDirectory(prefix="query-checkpoint-") as staging:
            local = Path(staging) / destination.name
            torch.save(state, local)
            digest = file_sha256(local)
            shutil.copyfile(local, destination)
            if file_sha256(destination) != digest:
                raise OSError("Checkpoint transfer could not be verified")
        save_json(self.directory / f"resume_{slot}.json",
                  {"step": state["step"], "identity": self.identity, "sha256": digest})
        self.slot = slot
        log("query_checkpoint_saved", step=state["step"], slot=slot)
