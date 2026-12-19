"""Release bundles: safe extraction, manifest consistency and deterministic packing."""

import io
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from review_matching.common import release
from review_matching.common.io import read_json


def archive_with(path, name, payload=b"x", kind=tarfile.REGTYPE):
    with tarfile.open(path, "w:gz") as archive:
        info = tarfile.TarInfo(name)
        info.type, info.size = kind, len(payload) if kind == tarfile.REGTYPE else 0
        archive.addfile(info, io.BytesIO(payload) if kind == tarfile.REGTYPE else None)


class ReleaseTest(unittest.TestCase):
    def test_rejects_members_outside_allowed_roots(self):
        with tempfile.TemporaryDirectory() as folder:
            for name, kind in (("../escape.txt", tarfile.REGTYPE), ("reference/x.pdf", tarfile.REGTYPE), ("src/evil.py", tarfile.REGTYPE),
                               ("runs/link", tarfile.SYMTYPE)):
                path = Path(folder) / "bad.tar.gz"
                archive_with(path, name, kind=kind)
                with self.assertRaises(ValueError):
                    release.extract(path)

    def test_manifest_levels_name_known_assets(self):
        manifest = read_json(release.PROJECT_ROOT / release.MANIFEST)
        for names in manifest["levels"].values():
            self.assertTrue(set(names) <= set(manifest["assets"]))
        for spec in manifest["assets"].values():
            self.assertRegex(spec["sha256"], "^[0-9a-f]{64}$")
            self.assertTrue(spec.get("prebuilt") or all(p.split("/")[0] in release.ALLOWED_ROOTS for p in spec["paths"]))

    def test_bundle_is_deterministic(self):
        # write_bundle stores paths relative to the project root, so the scratch folder must live inside it.
        cache = release.PROJECT_ROOT / "cache"
        cache.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=cache) as folder:
            root = Path(folder)
            (root / "a.txt").write_bytes(b"alpha")
            files = [root / "a.txt"]
            first, second = root / "one.tar.gz", root / "two.tar.gz"
            release.write_bundle(files, first)
            release.write_bundle(files, second)
            self.assertEqual(first.read_bytes(), second.read_bytes())


if __name__ == "__main__":
    unittest.main()
