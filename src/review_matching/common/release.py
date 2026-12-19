"""Build and fetch the GitHub Release bundles that hold data, run inputs and checkpoints.

Bundles are deterministic tar.gz files (sorted members, fixed timestamps and owners), so rebuilding
from the same files gives the same SHA-256. Downloads are verified against `configs/release_assets.json`
before extraction, and extraction only writes regular files under the expected top-level folders.
"""

import argparse
import gzip
import shutil
import tarfile
import urllib.request
from pathlib import Path

from .io import file_sha256, read_json, resolve, write_json
from .paths import PROJECT_ROOT

MANIFEST = "configs/release_assets.json"
ALLOWED_ROOTS = ("data", "runs")


def bundle_files(spec):
    """Expand a bundle's paths (files or folders, relative to the project root) into sorted files."""
    files = []
    for entry in spec["paths"]:
        path = PROJECT_ROOT / entry
        if path.is_file():
            files.append(path)
        elif path.is_dir():
            files.extend(p for p in path.rglob("*") if p.is_file())
        else:
            raise FileNotFoundError(f"Missing release input: {entry}")
    excluded = set(spec.get("exclude", []))
    files = [p for p in files if p.relative_to(PROJECT_ROOT).as_posix() not in excluded]
    return sorted(set(files), key=lambda p: p.relative_to(PROJECT_ROOT).as_posix())


def write_bundle(files, target):
    temporary = target.with_suffix(".tmp")
    with temporary.open("wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as packed:
        with tarfile.open(fileobj=packed, mode="w", format=tarfile.PAX_FORMAT) as archive:
            for path in files:
                info = tarfile.TarInfo(path.relative_to(PROJECT_ROOT).as_posix())
                info.size, info.mtime, info.mode = path.stat().st_size, 0, 0o644
                with path.open("rb") as stream:
                    archive.addfile(info, stream)
    temporary.replace(target)


def build(output, names):
    manifest = read_json(resolve(MANIFEST))
    output.mkdir(parents=True, exist_ok=True)
    for name in names or list(manifest["assets"]):
        spec = manifest["assets"][name]
        target = output / name
        if spec.get("prebuilt"):
            shutil.copyfile(PROJECT_ROOT / spec["prebuilt"], target)
        else:
            write_bundle(bundle_files(spec), target)
        spec.update(sha256=file_sha256(target), bytes=target.stat().st_size)
        print(f"{name}: {spec['bytes']:,} bytes, {spec['sha256']}", flush=True)
    write_json(resolve(MANIFEST), manifest)


def fetch(name, spec, url, cache, source_dir):
    target = cache / name
    if target.is_file() and file_sha256(target) == spec["sha256"]:
        return target
    if source_dir:
        shutil.copyfile(Path(source_dir) / name, target)
    else:
        print(f"Downloading {url} ({spec['bytes'] / 2**20:,.0f} MiB)", flush=True)
        temporary = target.with_suffix(".part")
        with urllib.request.urlopen(url) as response, temporary.open("wb") as stream:
            shutil.copyfileobj(response, stream, length=2**20)
        temporary.replace(target)
    if file_sha256(target) != spec["sha256"]:
        raise ValueError(f"Checksum mismatch for {name}; delete {target} and retry")
    return target


def extract(archive_path):
    root = PROJECT_ROOT.resolve()
    with tarfile.open(archive_path, "r:gz") as archive:
        for member in archive:
            path = (root / member.name).resolve()
            if (not member.isfile() or not path.is_relative_to(root)
                    or Path(member.name).parts[0] not in ALLOWED_ROOTS):
                raise ValueError(f"Unexpected archive member: {member.name}")
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_name(path.name + ".part")
            with archive.extractfile(member) as source, temporary.open("wb") as stream:
                shutil.copyfileobj(source, stream, length=2**20)
            temporary.replace(path)


def download(level, source_dir=None, keep=False, force=False):
    manifest = read_json(resolve(MANIFEST))
    names = manifest["levels"][level]
    cache = PROJECT_ROOT / "cache" / "release"
    cache.mkdir(parents=True, exist_ok=True)
    for name in names:
        spec = manifest["assets"][name]
        # A bundle added after the first release names its own release tag.
        base = f"https://github.com/{manifest['repository']}/releases/download/{spec.get('tag', manifest['tag'])}"
        if not spec.get("sha256"):
            raise ValueError(f"{name} has no recorded checksum; build the release first")
        # The marker records which bundle version was extracted; every stage re-verifies the files it reads.
        marker = cache / f"{name}.extracted"
        if not force and marker.is_file() and marker.read_text(encoding="utf-8").strip() == spec["sha256"]:
            print(f"Already extracted {name} (use --force to fetch again)", flush=True)
            continue
        archive = fetch(name, spec, f"{base}/{name}", cache, source_dir)
        if spec.get("extract", True):
            extract(archive)
            marker.write_text(spec["sha256"] + "\n", encoding="utf-8")
            print(f"Extracted {name}", flush=True)
            if not keep:
                archive.unlink()
    for model in manifest.get("models", {}).get(level, []):
        # Public pretrained weights are fetched from the Hub at the pinned revision, not redistributed.
        from huggingface_hub import snapshot_download
        for attempt in range(2):
            # On Windows without symlink rights the first call can fail while the hub cache is being laid out.
            try:
                snapshot_download(model["id"], revision=model["revision"], cache_dir=str(resolve(model["cache_dir"])),
                                  allow_patterns=model["files"])
                break
            except OSError:
                if attempt:
                    raise
        print(f"Cached {model['id']}@{model['revision'][:8]}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    get = commands.add_parser("download", help="Fetch, verify and extract the bundles for a reproduction level")
    get.add_argument("level", nargs="?", default="replay", choices=("replay", "rescore", "train"))
    get.add_argument("--source-dir", help="Read bundles from this folder instead of GitHub (offline copy)")
    get.add_argument("--keep", action="store_true", help="Keep the downloaded archives under cache/release/")
    get.add_argument("--force", action="store_true", help="Fetch and extract again even if already extracted")
    make = commands.add_parser("build", help="Maintainer: pack bundles and record their checksums")
    make.add_argument("--output", default="dist/release")
    make.add_argument("names", nargs="*", help="Bundles to rebuild, default all")
    args = parser.parse_args()
    try:
        if args.command == "download":
            download(args.level, args.source_dir, args.keep, args.force)
        else:
            build(resolve(args.output), args.names)
    except (OSError, ValueError, KeyError, tarfile.TarError) as error:
        parser.exit(1, f"Release {args.command} failed: {error}\n")
