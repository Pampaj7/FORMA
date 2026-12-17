#!/usr/bin/env bash
#SBATCH --job-name=forma-tab4-dae
#SBATCH --chdir=<local-path>
#SBATCH --output=<local-path>
#SBATCH --error=<local-path>
#SBATCH --partition=<partition>
#SBATCH --qos=<qos>
#SBATCH --requeue
#SBATCH --exclude=<host>
#SBATCH --gres=NONE
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=01:30:00
#
# Deltas (dae_med, dmdae) of FORMA-DGCNN-Open s1234/s2345 - canonical composed fits on all views (tab4_dae.py): CPU
# only, READS THE GT (also of Ava-256, descriptive only). Writes only at the end, so a requeue restarts from scratch.
#
#   sbatch experiments/runs/evidence/dgcnn_open/tab4/tab4_dae.sbatch
set -euo pipefail
export EXPERIMENTS_NV=""
source "${FORMA_ROOT:-$PWD}/experiments/env.sh"
cd "$FORMA_ROOT"

echo "[tab4] host=$(hostname) job=${SLURM_JOB_ID:-none} $(date +%T)"
t0=$(date +%s)
UGT_THREADS=1 v3_work/unified_gt/run.sh -u experiments/runs/evidence/dgcnn_open/tab4/tab4_dae.py run
echo "[tab4] OK in $(( $(date +%s) - t0 ))s"
