# Runtime environment

Local workspace utilities require Python 3.11+ and use the standard library.
No research dependencies have been selected or installed by this setup.

On SageMaker, run `notebooks/00_environment_check.ipynb` in the intended kernel
before choosing Python/PyTorch/CUDA-compatible dependency versions. Package
installation must use that same interpreter and respect the provided user's
permissions. Do not assume administrator access or replace the system environment.

`runtime.local.json` and other `*.local.json`/`*.local.txt` snapshots are ignored
by Git because they can contain machine paths. After verification, record the
portable dependency versions here for reproduction. A local inspection does not
verify the AWS environment.
