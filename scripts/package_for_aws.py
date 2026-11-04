"""Create a code-only upload ZIP; exclude data, outputs, credentials and environments."""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import uuid
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def build_package():
    allowed = [ROOT / name for name in ("README.md", "AGENTS.md", ".gitignore",
                "data/source_manifest.json", "data/processed/README.md",
                "review/audit_data.py", "reports/experiments.csv")]
    for directory in ("src", "scripts", "tests", "configs", "notebooks", "docs", "environment"):
        allowed.extend(p for p in (ROOT / directory).rglob("*")
                       if p.is_file() and p.suffix in {".py", ".sh", ".md", ".json", ".txt", ".ipynb"}
                       and ".local." not in p.name and "__pycache__" not in p.parts)
    payloads = {}
    for path in sorted(set(allowed)):
        if not path.is_file():
            continue
        content = path.read_bytes()
        if path.suffix == ".ipynb":
            notebook = json.loads(content)
            for cell in notebook["cells"]:
                if cell["cell_type"] == "code":
                    cell["outputs"] = []
                    cell["execution_count"] = None
            content = (json.dumps(notebook, ensure_ascii=False, indent=1) + "\n").encode("utf-8")
        payloads[path.relative_to(ROOT).as_posix()] = content
    manifest = {name: hashlib.sha256(value).hexdigest() for name, value in payloads.items()}
    payloads["CODE_PACKAGE_SHA256.json"] = json.dumps(manifest, indent=2).encode("utf-8")
    output_dir = ROOT / "dist"
    output_dir.mkdir(exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = output_dir / f"review_matching_code_{stamp}_{uuid.uuid4().hex[:8]}.zip"
    prefix = "20262R0136DATA30400/"
    with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, content in payloads.items():
            archive.writestr(prefix + name, content)
        for name in ("data/raw/", "data/processed/", "runs/", "cache/"):
            archive.writestr(prefix + name, b"")
    with zipfile.ZipFile(output) as archive:
        if archive.testzip() is not None:
            raise RuntimeError("ZIP integrity check failed")
    print(output)
    return output


if __name__ == "__main__":
    build_package()
