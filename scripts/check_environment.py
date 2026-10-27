"""Inspect the active Python/kernel environment without installing packages."""

import argparse
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def command_output(command):
    try:
        result = subprocess.run(command, cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=20)
        return result.stdout.strip() if result.returncode == 0 else None
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return None


def inspect_environment():
    packages = {}
    for name in ("numpy", "pandas", "torch", "transformers", "sentence-transformers", "scikit-learn", "ipykernel"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    torch_state = {"installed": importlib.util.find_spec("torch") is not None, "cuda_available": False}
    if torch_state["installed"]:
        try:
            import torch
            torch_state.update({"version": torch.__version__, "built_with_cuda": torch.version.cuda,
                                "cuda_available": torch.cuda.is_available(), "devices": []})
            if torch_state["cuda_available"]:
                torch_state["devices"] = [
                    {"index": i, "name": torch.cuda.get_device_properties(i).name,
                     "total_memory_bytes": torch.cuda.get_device_properties(i).total_memory}
                    for i in range(torch.cuda.device_count())
                ]
        except Exception as exc:
            torch_state["inspection_error"] = f"{type(exc).__name__}: {exc}"
    return {
        "python_executable": sys.executable, "python_version": platform.python_version(),
        "platform": platform.platform(), "project_root": str(PROJECT_ROOT), "packages": packages,
        "torch": torch_state, "disk_free_bytes": shutil.disk_usage(PROJECT_ROOT).free,
        "git_commit": command_output(["git", "rev-parse", "HEAD"]),
        "git_worktree_status": command_output(["git", "status", "--porcelain"]),
        "nvidia_smi": command_output(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"]),
        "scope": "Read-only runtime inspection; no package install, download, training or inference.",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    parser.add_argument("--require-cuda", action="store_true")
    args = parser.parse_args()
    report = inspect_environment()
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.require_cuda and not report["torch"]["cuda_available"]:
        raise SystemExit("CUDA is not available in this Python environment; see the inspection output.")


if __name__ == "__main__":
    main()
