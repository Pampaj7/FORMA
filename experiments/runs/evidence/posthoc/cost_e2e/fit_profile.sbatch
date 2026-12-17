#!/usr/bin/env bash
#SBATCH --job-name=forma-fit-profile
#SBATCH --chdir=<local-path>
#SBATCH --output=<local-path>
#SBATCH --partition=<partition>
#SBATCH --qos=<qos>
#SBATCH --exclude=<host>
#SBATCH --gres=NONE
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=00:40:00
# Per-function profile of the per-mesh fit (fit_profile.py, POST HOC): 16 synthetic meshes (8 GNM + 8 ICT of e2e.stage) per
# configuration, one process, one thread. Only the shares matter (cProfile inflates the absolute times).
set -euo pipefail
export EXPERIMENTS_NV="" CUDA_VISIBLE_DEVICES=""
source "${FORMA_ROOT:-$PWD}/experiments/env.sh"
cd "$FORMA_ROOT"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 UGT_THREADS=1
lscpu | grep -E "Model name" || true
WD="/tmp/forma_fitprof_${SLURM_JOB_ID:-manual}"
trap 'rm -rf "$WD"' EXIT
mkdir -p "$WD"
DG_E2E_N=8 experiments/run.sh -u experiments/point_variants/dgcnn/e2e.py stage --work "$WD"
v3_work/unified_gt/run.sh -u experiments/runs/evidence/posthoc/cost_e2e/fit_profile.py --work "$WD" --n 16 --out "${FP_OUT:-experiments/runs/evidence/posthoc/cost_e2e/cpu}"
echo "[fit-profile] OK $(date +%T)"
