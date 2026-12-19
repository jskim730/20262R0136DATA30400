"""Re-pin the artifact hashes in configs/ after a full retraining run.

Every stage checks its inputs against SHA-256 values pinned in configs/, so archived artifacts from
different runs cannot be mixed. GPU training is not bit-identical across devices, so a full retrain
produces new checkpoints whose hashes differ from the archived ones. `scripts/run_all.sh full` calls
this module right after each producing stage to record the new hashes; the checks themselves stay on.

Only the hash string is replaced in each config file (formatting is kept), and the new value is read
back to confirm it landed under the intended key.
"""

import argparse
import hashlib
import json
import tarfile
from pathlib import PurePosixPath

from .io import check_hashes, file_sha256, read_json, resolve

SUBMISSION = "configs/contriever_submission.json"
STAGE2_TRAINING = "configs/contriever_maxsim_stage2.json"
HYBRID = "configs/contriever_hybrid.json"
HYBRID_KAGGLE = "configs/contriever_hybrid_kaggle.json"
STAGE2_RRF = "configs/contriever_stage2_rrf.json"
CONTINUATION = ("configs/dnew_continuation.json", "configs/dnew_continuation_full.json")
CONTINUATION_FULL = "configs/dnew_continuation_full.json"
FINAL = "configs/final_submission.json"
R2_RUN = "runs/dnew_e3_continuation_matched_R2"


def member_sha256(archive, name):
    """SHA-256 of the single archive member whose file name is `name`."""
    found = []
    with tarfile.open(resolve(archive), "r|*") as stream:
        for member in stream:
            if member.isfile() and PurePosixPath(member.name).name == name:
                found.append(hashlib.sha256(stream.extractfile(member).read()).hexdigest())
    if len(found) != 1:
        raise ValueError(f"Expected exactly one {name} in {archive}, found {len(found)}")
    return found[0]


def checkpoint_sha256(run, epoch):
    """Checkpoint hash recorded by a completed training run, verified against the file."""
    folder = resolve(run)
    summary = read_json(folder / "summary.json")
    rows = [row for row in summary.get("epochs", []) if row.get("epoch") == epoch]
    if len(rows) != 1:
        raise ValueError(f"{run} has no completed epoch {epoch}")
    check_hashes(folder, {rows[0]["file"]: rows[0]["sha256"]})
    return rows[0]["sha256"]


def lookup(value, keys):
    for key in keys:
        value = value[key]
    return value


def write_pin(config, keys, digest):
    """Replace the hash at `keys` in `config` without reformatting the file."""
    path = resolve(config)
    old = lookup(read_json(path), keys)
    if old == digest:
        print(f"{config}:{'.'.join(keys)} unchanged {digest}")
        return
    text = path.read_bytes().decode("utf-8")
    if text.count(f'"{old}"') != 1:
        raise ValueError(f"{config}: pinned value for {'.'.join(keys)} is not unique in the file")
    path.write_bytes(text.replace(f'"{old}"', f'"{digest}"').encode("utf-8"))
    if lookup(read_json(path), keys) != digest:
        raise ValueError(f"{config}: re-pinned value did not land under {'.'.join(keys)}")
    print(f"{config}:{'.'.join(keys)} {old[:12]}… -> {digest[:12]}…")


def stage1(_):
    archive = read_json(resolve(SUBMISSION))["stage1_archive"]
    if read_json(resolve(STAGE2_TRAINING))["init"] != archive:
        raise ValueError("Stage 2 must start from the Stage 1 archive named in the submission config")
    return [(SUBMISSION, ("stage1_archive_sha256",), file_sha256(resolve(archive))),
            (STAGE2_TRAINING, ("init_member_sha256",), member_sha256(archive, "best.pt"))]


def stage2(_):
    archive = read_json(resolve(HYBRID))["evaluation"]["stage2_archive"]
    member = read_json(resolve(HYBRID_KAGGLE))["stage2_member"]
    return [(HYBRID, ("evaluation", "stage2_archive_sha256"), file_sha256(resolve(archive))),
            (STAGE2_RRF, ("stage2_sha256",), member_sha256(archive, member))]


def dnew(_):
    parents = {(cfg["parent_run"], cfg["parent_epoch"]) for cfg in map(read_json, map(resolve, CONTINUATION))}
    if len(parents) != 1:
        raise ValueError("Continuation configs name different D_new parents")
    digest = checkpoint_sha256(*parents.pop())
    return [(config, ("parent_sha256",), digest) for config in CONTINUATION]


def dnew_five(_):
    run = resolve(read_json(resolve(CONTINUATION_FULL))["full_data"]["dev_score_run"])
    digest = read_json(run / "summary.json")["artifact_sha256"]["scores.npz"]
    check_hashes(run, {"scores.npz": digest})
    return [(CONTINUATION_FULL, ("full_data", "dev_score_sha256"), digest)]


def r2(run):
    return [(CONTINUATION_FULL, ("full_data", "proxy_dev_checkpoint_sha256"), checkpoint_sha256(run or R2_RUN, 1))]


def calibration(_):
    run = resolve(read_json(resolve(FINAL))["calibration_run"])
    return [(FINAL, ("calibration_sha256",), file_sha256(run / "r2full_dev.json"))]


STAGES = {"stage1": stage1, "stage2": stage2, "dnew": dnew, "dnew-five": dnew_five, "r2": r2,
          "calibration": calibration}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=STAGES, help="Which producing stage just finished")
    parser.add_argument("--run", help=f"Training run for 'r2' (default {R2_RUN})")
    args = parser.parse_args()
    try:
        for config, keys, digest in STAGES[args.stage](args.run):
            write_pin(config, keys, digest)
    except (OSError, ValueError, KeyError, tarfile.TarError, json.JSONDecodeError) as error:
        parser.exit(1, f"Re-pin {args.stage} failed: {error}\n")
