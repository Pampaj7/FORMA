#!/usr/bin/env bash
# Runs python3 inside the container with the experiments venv active.
# Usable in sbatch, under srun, or directly on a compute node:
#
#   experiments/run.sh scripts/check_twotower_robust_env.py
#   experiments/run.sh -c "import diffusion_net; print('ok')"
#
# It does NOT work on the login node: singularity exists only on the compute nodes.
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"
experiments_require_venv
experiments_require_diffusion_net

cd "$FORMA_ROOT"
exec singularity exec ${EXPERIMENTS_NV} "$CONTAINER" bash -c '
source "$VENV/bin/activate"
exec python3 "$@"
' _ "$@"
