#!/usr/bin/env bash
# Like experiments/run.sh, but in the venv with open3d (.venv_open3d, see setup_open3d.sbatch).
#
#   experiments/outlineB/run_o3d.sh experiments/outlineB/alignment_matrix.py --subject-set heldout
#
# Does NOT work on the login node: singularity exists only on the compute nodes.
# One thread per process: the parallelization is per pair of meshes (one worker per core),
# and open3d/BLAS with all the threads of the node inside each worker would get in each other's way.
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/env.sh"
export VENV="${FORMA_O3D_VENV:-$FORMA_ROOT/.venv_open3d}"
experiments_require_venv
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

cd "$FORMA_ROOT"
exec singularity exec ${EXPERIMENTS_NV} "$CONTAINER" bash -c '
source "$VENV/bin/activate"
export LD_LIBRARY_PATH="$VENV/apt/root/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec python3 "$@"
' _ "$@"
