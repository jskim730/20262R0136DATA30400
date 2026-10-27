# Execution entry points

- `check_environment.py`: inspect the exact Python interpreter/kernel, optional PyTorch/CUDA, Git revision and free disk. Standard library only when PyTorch is absent. Use `--require-cuda` when CUDA is required.
- `setup_environment.sh`: currently performs environment inspection only; it installs nothing. Dependency installation will be specified after inspecting the professor-provided SageMaker kernel.
- `run_final.sh`: reserved final reproduction entry point; currently exits with status 2 and an explicit not-implemented message.

Run shell scripts with `bash scripts/<name>.sh` on SageMaker. If launched from a
notebook, set `PYTHON_BIN` to `sys.executable` so the shell uses the notebook's
kernel interpreter. Do not assume the terminal's `python` matches the kernel.
No script commits or pushes to GitHub.
