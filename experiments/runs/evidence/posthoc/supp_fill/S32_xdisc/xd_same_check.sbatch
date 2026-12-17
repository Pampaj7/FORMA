#!/usr/bin/env bash
#SBATCH --job-name=sf-xd-same
#SBATCH --chdir=<local-path>
#SBATCH --output=<local-path>
#SBATCH --partition=<partition>
#SBATCH --exclude=<host>
#SBATCH --gres=NONE
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=00:40:00
#
# Saved same-variant distances for pairwise NICP, REALY, GW (xd_same_check.py; POST HOC / descriptive; development
# views, no data of Ava-256).
#   sbatch experiments/runs/evidence/posthoc/supp_fill/S32_xdisc/xd_same_check.sbatch
set -euo pipefail
: "${SLURM_JOB_ID:?Slurm required}"
source "$PWD/experiments/env.sh"
export EXPERIMENTS_NV=""
echo "[xd-same] job=$SLURM_JOB_ID host=$(hostname) $(date -Is)"
t0=$(date +%s)
v3_work/unified_gt/run.sh -u experiments/runs/evidence/posthoc/supp_fill/S32_xdisc/xd_same_check.py
echo "[xd-same] OK in $(( $(date +%s) - t0 ))s"
