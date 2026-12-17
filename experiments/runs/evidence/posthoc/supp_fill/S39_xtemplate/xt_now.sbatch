#!/usr/bin/env bash
#SBATCH --job-name=sf-xt-now
#SBATCH --chdir=<local-path>
#SBATCH --output=<local-path>
#SBATCH --partition=<partition>
#SBATCH --exclude=<host>
#SBATCH --gres=NONE
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#
# NoW cells (same, Delta) of supp:tab:xtemplate from the already saved NoW distances (xt_now.py; POST HOC / descriptive;
# READS THE GT of the development views, no data of Ava-256).
#   sbatch experiments/runs/evidence/posthoc/supp_fill/S39_xtemplate/xt_now.sbatch
set -euo pipefail
: "${SLURM_JOB_ID:?Slurm required}"
source "$PWD/experiments/env.sh"
export EXPERIMENTS_NV=""
echo "[xt-now] job=$SLURM_JOB_ID host=$(hostname) cpus=$SLURM_CPUS_PER_TASK $(date -Is)"
t0=$(date +%s)
UGT_THREADS=1 v3_work/unified_gt/run.sh -u experiments/runs/evidence/posthoc/supp_fill/S39_xtemplate/xt_now.py --workers "$SLURM_CPUS_PER_TASK"
echo "[xt-now] OK in $(( $(date +%s) - t0 ))s"
