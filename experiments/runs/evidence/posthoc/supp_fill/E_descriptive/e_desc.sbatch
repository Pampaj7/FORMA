#!/usr/bin/env bash
#SBATCH --job-name=sf-e-desc
#SBATCH --chdir=<local-path>
#SBATCH --output=<local-path>
#SBATCH --partition=<partition>
#SBATCH --exclude=<host>
#SBATCH --gres=NONE
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#
# Supp. E, Ava-256 "Descriptive comparisons": paired CIs FORMA-Compact s1 - ULRSSM and - GW on the replicates of conf_desc
# (e_desc.py; POST HOC / descriptive; READS THE GT of Ava-256, writes only aggregates in ../rows_20261120/).
#   sbatch experiments/runs/evidence/posthoc/supp_fill/E_descriptive/e_desc.sbatch
set -euo pipefail
: "${SLURM_JOB_ID:?Slurm required}"
source "$PWD/experiments/env.sh"
export EXPERIMENTS_NV=""
echo "[e-desc] job=$SLURM_JOB_ID host=$(hostname) cpus=$SLURM_CPUS_PER_TASK $(date -Is)"
t0=$(date +%s)
UGT_THREADS=1 v3_work/unified_gt/run.sh -u experiments/runs/evidence/posthoc/supp_fill/E_descriptive/e_desc.py --workers "$SLURM_CPUS_PER_TASK"
echo "[e-desc] OK in $(( $(date +%s) - t0 ))s"
