#!/usr/bin/env bash
#SBATCH --job-name=forma-axioms-ext
#SBATCH --chdir=<local-path>
#SBATCH --output=<local-path>
#SBATCH --error=<local-path>
#SBATCH --partition=<partition>
#SBATCH --exclude=<host>
#SBATCH --gres=NONE
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=00:45:00
#
# Metric axioms on Ava-256, extension (axioms_ext.py): DGCNN-Compact and canonical composed fits; CPU only, it reads
# frozen embeddings, fit_e1.npz and FR GT (descriptive only), no writing outside todo_20261029b.
#
#   sbatch experiments/runs/evidence/posthoc/todo_20261029b/axioms_ext.sbatch
set -euo pipefail
export EXPERIMENTS_NV=""
source "${FORMA_ROOT:-$PWD}/experiments/env.sh"
cd "$FORMA_ROOT"

echo "[axioms-ext] host=$(hostname) job=${SLURM_JOB_ID:-none} $(date +%T)"
t0=$(date +%s)
UGT_THREADS=4 v3_work/unified_gt/run.sh -u experiments/runs/evidence/posthoc/todo_20261029b/axioms_ext.py run
echo "[axioms-ext] OK in $(( $(date +%s) - t0 ))s"
