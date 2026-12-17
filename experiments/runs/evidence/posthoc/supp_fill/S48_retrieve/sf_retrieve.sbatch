#!/usr/bin/env bash
#SBATCH --job-name=forma-sf-retrieve
#SBATCH --chdir=<local-path>
#SBATCH --output=<local-path>
#SBATCH --error=<local-path>
#SBATCH --partition=cpu,<partition>
#SBATCH --exclude=<host>
#SBATCH --gres=NONE
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#
# Rows DGCNN / DGCNN-Open of supp:tab:retrieve (sf_retrieve.py, POST HOC / descriptive): CPU only, distances and
# latents already on disk; writes only here and (since 19/11, seeds 2/3) in ../rows_20261120.
#
#   sbatch experiments/runs/evidence/posthoc/supp_fill/S48_retrieve/sf_retrieve.sbatch
set -euo pipefail
export EXPERIMENTS_NV=""
source "${FORMA_ROOT:-$PWD}/experiments/env.sh"
cd "$FORMA_ROOT"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

echo "[sf-retrieve] host=$(hostname) job=${SLURM_JOB_ID:-none} $(date +%T)"
t0=$(date +%s)
UGT_THREADS=8 v3_work/unified_gt/run.sh -u experiments/runs/evidence/posthoc/supp_fill/S48_retrieve/sf_retrieve.py
echo "[sf-retrieve] OK in $(( $(date +%s) - t0 ))s"
