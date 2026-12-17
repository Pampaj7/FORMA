#!/usr/bin/env bash
#SBATCH --job-name=sf-r22
#SBATCH --chdir=<local-path>
#SBATCH --output=<local-path>
#SBATCH --partition=<partition>
#SBATCH --exclude=<host>
#SBATCH --gres=NONE
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=00:40:00
#
# Values of 22/11 (r22.py; POST HOC / descriptive; READS the raw Ava-256 data only for the template, no selection).
#   sbatch experiments/runs/evidence/posthoc/supp_fill/R22/r22.sbatch            (R22_STEPS="icp detector template")
set -euo pipefail
: "${SLURM_JOB_ID:?Slurm required}"
source "$PWD/experiments/env.sh"
export EXPERIMENTS_NV=""
echo "[r22] job=$SLURM_JOB_ID host=$(hostname) $(date -Is)"
for s in ${R22_STEPS:-icp detector template}; do
  t0=$(date +%s)
  v3_work/unified_gt/run.sh -u experiments/runs/evidence/posthoc/supp_fill/R22/r22.py "$s"
  echo "[r22] $s OK in $(( $(date +%s) - t0 ))s"
done
