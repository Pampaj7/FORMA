#!/usr/bin/env bash
# As experiments/outlineB/run_o3d.sh, but in the venv of the unified GT (.venv_ugt, setup_env.sbatch):
# open3d + mediapipe + h5py.
#
#   v3_work/unified_gt/run.sh v3_work/unified_gt/flame_region.py
#
# Only on the compute nodes (singularity). BLAS threads: UGT_THREADS (default 1, as in run_o3d.sh:
# the parallelization, where there is any, is per process).
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/experiments/env.sh"
export VENV="${FORMA_UGT_VENV:-$FORMA_ROOT/.venv_ugt}"
experiments_require_venv
_t="${UGT_THREADS:-1}"
export OMP_NUM_THREADS=$_t OPENBLAS_NUM_THREADS=$_t MKL_NUM_THREADS=$_t
export O3D_APT="$FORMA_ROOT/.venv_open3d/apt/root/usr/lib/x86_64-linux-gnu"

cd "$FORMA_ROOT"
exec singularity exec ${EXPERIMENTS_NV} "$CONTAINER" bash -c '
source "$VENV/bin/activate"
export LD_LIBRARY_PATH="$O3D_APT${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec python3 "$@"
' _ "$@"
