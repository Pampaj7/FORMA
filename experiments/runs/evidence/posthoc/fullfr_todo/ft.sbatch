#!/usr/bin/env bash
#SBATCH --job-name=fullfr-todo
#SBATCH --chdir=<local-path>
#SBATCH --output=<local-path>
#SBATCH --partition=<partition>
#SBATCH --gres=NONE
#SBATCH --exclude=<host>
# Missing cells of supp:tab:full_fr / full_sr (ft.py; POST HOC / descriptive): CPU only, no GT read.
#
#   sbatch -c 2 --mem=8G --time=00:15:00 experiments/runs/evidence/posthoc/fullfr_todo/ft.sbatch
set -euo pipefail
: "${SLURM_JOB_ID:?Slurm required}"
source "$PWD/experiments/env.sh"
export EXPERIMENTS_NV=""
echo "[fullfr-todo] job=$SLURM_JOB_ID host=$(hostname) $(date -Is)"
v3_work/unified_gt/run.sh -u experiments/runs/evidence/posthoc/fullfr_todo/ft.py
echo "[fullfr-todo] OK"
