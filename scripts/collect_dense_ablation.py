"""Retrieve and verify finished TITAN outputs, then publish the comparison."""

import argparse
from getpass import getpass
from hashlib import sha256
from json import loads
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from review_matching.dense_ablation_report import ARMS, DATE, run_id
from review_matching.dense_experiment import read_json
from review_matching.encoder_data import file_sha256


SERVER = "aikusrv03"
REMOTE = f"cd ~/aiku/cont/dense_ablation_{DATE} && "
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", "-o", "IdentitiesOnly=yes",
       "-i", str(Path.home() / ".ssh/aikusrv04_ed25519"), SERVER]
RUN_FILES = ("config.json", "inputs.json", "execution.json", "summary.json", "catalog_ids.json",
             "validation_query_ids.json", "splits.json", "frozen.npz", "maxsim_pool.npz",
             "epoch_02.pt", "epoch_04.pt", "epoch_05.pt", "validation_02.npz", "validation_04.npz",
             "validation_05.npz")


def remote_text(command):
    if CONNECTION is None:
        return subprocess.run([*SSH, REMOTE + command], check=True, capture_output=True,
                              text=True, timeout=45).stdout
    return CONNECTION.run(command).decode()


class PasswordConnection:
    """Reuse a host-key-verified SSH connection with the password held in memory."""

    def __init__(self, password):
        sys.path.insert(0, str(ROOT / f"runs/dense_ablation_ssh_deps_{DATE}"))
        import paramiko

        self.paramiko = paramiko
        directory = Path.home() / ".ssh"
        with (directory / "config").open(encoding="utf-8") as stream:
            self.config = paramiko.SSHConfig.from_file(stream).lookup(SERVER)
        self.client = paramiko.SSHClient()
        self.client.load_system_host_keys(str(directory / "known_hosts"))
        self.password = password

    def run(self, command, stream=None):
        try:
            transport = self.client.get_transport()
            if transport is None or not transport.is_active():
                self.client.close()
                self.client.connect(self.config["hostname"], port=int(self.config.get("port", 22)),
                                    username=self.config["user"], password=self.password, allow_agent=False,
                                    look_for_keys=False, timeout=10, auth_timeout=10, banner_timeout=10)
                self.client.get_transport().set_keepalive(30)
            _, output, error = self.client.exec_command(REMOTE + command, timeout=60)
            with output, error:
                if stream is None:
                    response = output.read()
                else:
                    shutil.copyfileobj(output, stream)
                    response = None
                status = output.channel.recv_exit_status()
                if status != 0:
                    raise subprocess.CalledProcessError(status, command, stderr=error.read().decode())
                return response
        except (self.paramiko.BadHostKeyException, self.paramiko.AuthenticationException):
            raise
        except (OSError, EOFError, self.paramiko.SSHException) as error:
            self.client.close()
            raise subprocess.CalledProcessError(255, SERVER, stderr=str(error)) from error


CONNECTION = None


def receipt_map(text):
    return {name: digest for digest, name in (line.split(maxsplit=1) for line in text.splitlines())}


def verify_deployment():
    remote = receipt_map(remote_text("cat logs/deployment.sha256"))
    package = f"dist/dense_ablation_{DATE}.zip"
    # The existing TITAN deployment records the installed path under logs/.
    launcher = "logs/dense_ablation_titan.sh"
    launcher_source = ROOT / "scripts" / Path(launcher).name
    local = {package: file_sha256(ROOT / package),
             launcher: sha256(launcher_source.read_bytes().replace(b"\r\n", b"\n")).hexdigest()}
    if local != remote:
        raise ValueError("TITAN launcher or patch ZIP differs from the local copy")


def phase_receipts(name):
    output = remote_text(f"for p in full resume; do f=logs/{name}.$p.status.json; "
                         'if test -f "$f"; then printf "%s " "$f"; cat "$f"; fi; done')
    return {name: loads(receipt) for name, receipt in (line.split(maxsplit=1) for line in output.splitlines())}


def fetch_run(name, statuses):
    target = ROOT / "runs" / name
    dataset = [f"runs/{name}/{filename}" for filename in RUN_FILES]
    files = [*dataset, f"logs/{name}.log", *statuses]
    args = shlex.join(files)
    hashes = receipt_map(remote_text(f"sha256sum {args}"))
    if set(hashes) != set(files):
        raise ValueError(f"Unexpected remote checksum entries for {name}")
    if target.exists():
        if all((target / Path(member).name).is_file()
               and file_sha256(target / Path(member).name) == digest for member, digest in hashes.items()):
            return
        raise FileExistsError(f"Local destination exists with different files: {target}")

    with TemporaryDirectory(dir=ROOT / "runs", prefix=f".{name}-") as staging:
        staging = Path(staging)
        bundle = staging / "transfer.tar.gz"
        output = staging / name
        output.mkdir()
        with bundle.open("wb") as stream:
            if CONNECTION is None:
                subprocess.run([*SSH, REMOTE + f"tar -czf - {args}"], check=True, stdout=stream, timeout=600)
            else:
                CONNECTION.run(f"tar -czf - {args}", stream)
        with tarfile.open(bundle) as archive:
            if set(archive.getnames()) != set(files):
                raise ValueError(f"Unexpected remote archive members for {name}")
            for member in archive:
                if not member.isfile():
                    raise ValueError(f"Expected a regular file: {member.name}")
                path = output / Path(member.name).name
                with archive.extractfile(member) as source, path.open("xb") as destination:
                    while chunk := source.read(1 << 20):
                        destination.write(chunk)
                if file_sha256(path) != hashes[member.name]:
                    raise ValueError(f"Transferred file hash differs: {member.name}")
        (output / "remote_sha256.txt").write_text(
            "".join(f"{digest}  {Path(path).name}\n" for path, digest in hashes.items()), encoding="utf-8")
        output.rename(target)
    print(f"Verified {len(hashes)} files for {name}", flush=True)


def collect():
    verify_deployment()
    pending = []
    for letter, arm in ARMS.items():
        name = run_id(arm)
        statuses = phase_receipts(name)
        if statuses and next(reversed(statuses.values()))["exit_status"] == 0:
            fetch_run(name, statuses)
            continue
        session = f"dense-abl-{letter.lower()}"
        active = remote_text(f'tmux has-session -t "={session}" 2>/dev/null && echo yes || true').strip()
        if not active:
            # The EXIT trap publishes a receipt just before the pane exits.
            statuses = phase_receipts(name)
            if statuses and next(reversed(statuses.values()))["exit_status"] == 0:
                fetch_run(name, statuses)
                continue
            raise RuntimeError(f"{name} has no active tmux session or successful exit receipt")
        pending.append(name)
    return pending


def main():
    global CONNECTION

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait", action="store_true", help="Keep checking the two existing runs until completion")
    parser.add_argument("--password", action="store_true", help="Prompt for the TITAN SSH password without echo")
    parser.add_argument("--password-stdin", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--detach", action="store_true", help="Keep password-authenticated collection running locally")
    args = parser.parse_args()
    if args.detach and not (args.password and args.wait and sys.platform == "win32"):
        parser.error("--detach requires --wait and --password on Windows")
    if args.password:
        password = getpass(f"{SERVER} SSH password: ")
        if args.detach:
            log = ROOT / f"logs/dense_ablation_collect_password_{DATE}.log"
            log.parent.mkdir(exist_ok=True)
            with log.open("xb") as output:
                child = subprocess.Popen([sys.executable, "-u", __file__, "--wait", "--password-stdin"],
                                         stdin=subprocess.PIPE, stdout=output, stderr=subprocess.STDOUT, cwd=ROOT,
                                         creationflags=subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP)
                child.stdin.write((password + "\n").encode())
                child.stdin.close()
            print(f"Collector PID {child.pid}; {log}")
            return
    if args.password_stdin:
        password = sys.stdin.buffer.readline().decode().rstrip("\r\n")
    if args.password or args.password_stdin:
        CONNECTION = PasswordConnection(password)
        del password
    previous = None
    while True:
        try:
            pending = collect()
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as error:
            if not args.wait or getattr(error, "returncode", 255) != 255:
                raise
            if previous != "ssh_down":
                print(f"TITAN SSH connection unavailable, will retry: {error}", file=sys.stderr, flush=True)
            previous = "ssh_down"
            time.sleep(60)
            continue
        if not pending:
            break
        if pending != previous:
            print("Pending full runs:", ", ".join(pending), flush=True)
            previous = pending
        if not args.wait:
            return
        time.sleep(60)
    subprocess.run([sys.executable, str(ROOT / "scripts/dense_ablation_report.py"), "--publish"], check=True,
                   cwd=ROOT)
    if read_json(ROOT / f"reports/dense_ablation_category_pooled_{DATE}.json")["status"] != "complete":
        raise RuntimeError("Comparison did not complete")


if __name__ == "__main__":
    main()
