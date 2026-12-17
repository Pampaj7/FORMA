#!/usr/bin/env bash
# Creates the Python environment of the experiments: a virtual environment inside the NGC PyTorch 24.10 container
# (public image nvcr.io/nvidia/pytorch:24.10-py3: Python 3.10, PyTorch 2.5, NumPy 1.24, SciPy 1.14), which inherits
# the packages of the container and adds the three geometry packages that it lacks. Needs network access for pip.
#
#   CONTAINER=/path/to/pytorch_24.10.sif VENV=/path/to/venv bash tools/setup_env.sh
#
# Run it on the host (it calls singularity itself), not inside the container. Inside the container the same steps are
# the three commands in the body below (venv --without-pip, activate, pip install).
#
# Then run the code inside the container with the venv active (experiments/run.sh does it):
#   singularity exec --nv "$CONTAINER" bash -c 'source "$VENV/bin/activate"; python3 ...'
set -euo pipefail
: "${CONTAINER:?path of the container image (Singularity/Apptainer .sif of nvcr.io/nvidia/pytorch:24.10-py3)}"
: "${VENV:?path of the virtual environment to create}"
export VENV
singularity exec "$CONTAINER" bash -c '
set -euo pipefail
# --without-pip: the NGC container has no ensurepip, so a plain venv fails; the pip of the container, run with the
# python of the venv, installs into the venv
[[ -x "$VENV/bin/python3" ]] || python3 -m venv --system-site-packages --without-pip "$VENV"
source "$VENV/bin/activate"
python3 -m pip install libigl==2.6.3 potpourri3d==1.4.0 robust-laplacian==1.1.0
python3 -c "import igl, potpourri3d, robust_laplacian, torch; print(\"ok: torch\", torch.__version__)"
'
