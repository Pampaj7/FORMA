#!/usr/bin/env bash
#SBATCH --job-name=forma-famos-composed
#SBATCH --chdir=<local-path>
#SBATCH --output=<local-path>
#SBATCH --error=<local-path>
#SBATCH --partition=<partition>
#SBATCH --qos=<qos>
#SBATCH --exclude=<host>
#SBATCH --gres=NONE
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#
# FaMoS, direct against composed reading for the GNM / FLAME fits and rigid ICP (fc.py, POST HOC / descriptive): CPU only,
# reads fits and distances already on disk; writes only in this folder.
#
#   sbatch experiments/runs/evidence/posthoc/famos_composed/fc.sbatch
set -euo pipefail
export EXPERIMENTS_NV=""
source "${FORMA_ROOT:-$PWD}/experiments/env.sh"
cd "$FORMA_ROOT"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

echo "[famos-composed] host=$(hostname) job=${SLURM_JOB_ID:-none} $(date +%T)"
t0=$(date +%s)
UGT_THREADS=8 v3_work/unified_gt/run.sh -u experiments/runs/evidence/posthoc/famos_composed/fc.py
echo "[famos-composed] OK in $(( $(date +%s) - t0 ))s"
