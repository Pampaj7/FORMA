#!/usr/bin/env bash
#SBATCH --job-name=sf-cm-icp-size
#SBATCH --chdir=<local-path>
#SBATCH --output=<local-path>
#SBATCH --partition=<partition>
#SBATCH --exclude=<host>,<host>,<host>
#SBATCH --gres=NONE
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=01:30:00
#
# Size cells of Rigid ICP in supp:tab:compmech (cm_icp_size.py; POST HOC / descriptive; READS THE GT of Ava-256,
# descriptive only, no selection). Resources as composition_mech/cm.sbatch.
#   sbatch experiments/runs/evidence/posthoc/supp_fill/S6_compmech/cm_icp_size.sbatch
set -euo pipefail
: "${SLURM_JOB_ID:?Slurm required}"
source "$PWD/experiments/env.sh"
export EXPERIMENTS_NV=""
echo "[cm-icp-size] job=$SLURM_JOB_ID host=$(hostname) $(date -Is)"
t0=$(date +%s)
UGT_THREADS=8 v3_work/unified_gt/run.sh -u experiments/runs/evidence/posthoc/supp_fill/S6_compmech/cm_icp_size.py
echo "[cm-icp-size] OK in $(( $(date +%s) - t0 ))s"
