"""Re-pinning config hashes after retraining: in-place replacement, archive members, run receipts."""

import hashlib
import io
import json
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from review_matching.common import repin

OLD, NEW = "a" * 64, "b" * 64


class RepinTest(unittest.TestCase):
    def test_write_pin_keeps_formatting_and_checks_key(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "config.json"
            text = '{\n  "x": {"seed": 42, "pin_sha256": "%s"},\n  "other": 1\n}\n' % OLD
            path.write_bytes(text.encode())
            repin.write_pin(path, ("x", "pin_sha256"), NEW)
            self.assertEqual(path.read_bytes().decode(), text.replace(OLD, NEW))
            repin.write_pin(path, ("x", "pin_sha256"), NEW)  # unchanged value is a no-op

    def test_write_pin_rejects_ambiguous_value(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "config.json"
            path.write_text(json.dumps({"a": OLD, "b": OLD}), encoding="utf-8")
            with self.assertRaises(ValueError):
                repin.write_pin(path, ("a",), NEW)

    def test_member_and_checkpoint_hashes(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            archive = root / "run.tar.gz"
            with tarfile.open(archive, "w:gz") as stream:
                for name, payload in (("run/best.pt", b"weights"), ("run/config.json", b"{}")):
                    info = tarfile.TarInfo(name)
                    info.size = len(payload)
                    stream.addfile(info, io.BytesIO(payload))
            self.assertEqual(repin.member_sha256(archive, "best.pt"), hashlib.sha256(b"weights").hexdigest())
            with self.assertRaises(ValueError):
                repin.member_sha256(archive, "missing.pt")

            (root / "epoch_01.pt").write_bytes(b"checkpoint")
            digest = hashlib.sha256(b"checkpoint").hexdigest()
            (root / "summary.json").write_text(json.dumps(
                {"epochs": [{"epoch": 1, "file": "epoch_01.pt", "sha256": digest}]}), encoding="utf-8")
            self.assertEqual(repin.checkpoint_sha256(root, 1), digest)
            with self.assertRaises(ValueError):
                repin.checkpoint_sha256(root, 2)
            (root / "epoch_01.pt").write_bytes(b"tampered")
            with self.assertRaises(ValueError):
                repin.checkpoint_sha256(root, 1)


if __name__ == "__main__":
    unittest.main()
