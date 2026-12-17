#!/usr/bin/env bash
#SBATCH --job-name=forma-sf-retrieve-ext
#SBATCH --chdir=<local-path>
#SBATCH --output=<local-path>
#SBATCH --error=<local-path>
#SBATCH --partition=cpu,<partition>
#SBATCH --exclude=<host>
#SBATCH --gres=NONE
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#
# Rows Compact / Full of supp:tab:retrieve_ext (sf_retrieve_ext.py, POST HOC / descriptive): CPU only, distances and
# Ava matrices already on disk; no writing outside this folder.
#
#   sbatch experiments/runs/evidence/posthoc/supp_fill/S47_retrieve_ext/sf_retrieve_ext.sbatch
set -euo pipefail
export EXPERIMENTS_NV=""
source "${FORMA_ROOT:-$PWD}/experiments/env.sh"
cd "$FORMA_ROOT"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

echo "[sf-retrieve-ext] host=$(hostname) job=${SLURM_JOB_ID:-none} $(date +%T)"
t0=$(date +%s)
UGT_THREADS=8 v3_work/unified_gt/run.sh -u experiments/runs/evidence/posthoc/supp_fill/S47_retrieve_ext/sf_retrieve_ext.py
echo "[sf-retrieve-ext] OK in $(( $(date +%s) - t0 ))s"
