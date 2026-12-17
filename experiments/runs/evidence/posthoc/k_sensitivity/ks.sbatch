#!/usr/bin/env bash
#SBATCH --job-name=forma-ks
#SBATCH --chdir=<local-path>
#SBATCH --output=<local-path>
#SBATCH --error=<local-path>
#SBATCH --partition=<partition>
#SBATCH --qos=<qos>
#SBATCH --exclude=<host>,<host>,<host>
#SBATCH --gres=NONE
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=01:30:00
#
# Sensitivity of the composition to k (ks.py run, then tex; POST HOC, descriptive). READS THE Ava-256 GT; only saved
# data (vb_beta, ICP matrices, synthetic held-out set), no new registration, no writes outside k_sensitivity.
#
#   sbatch experiments/runs/evidence/posthoc/k_sensitivity/ks.sbatch
set -euo pipefail
export EXPERIMENTS_NV=""
source "${FORMA_ROOT:-$PWD}/experiments/env.sh"
cd "$FORMA_ROOT"

echo "[ks] host=$(hostname) job=${SLURM_JOB_ID:-none} $(date +%T)"
t0=$(date +%s)
UGT_THREADS=8 v3_work/unified_gt/run.sh -u experiments/runs/evidence/posthoc/k_sensitivity/ks.py run --workers "${SLURM_CPUS_PER_TASK:-8}"
echo "[ks] OK in $(( $(date +%s) - t0 ))s"
