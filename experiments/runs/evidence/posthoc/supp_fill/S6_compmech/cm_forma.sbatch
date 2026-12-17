#!/usr/bin/env bash
#SBATCH --job-name=sf-cm-forma
#SBATCH --chdir=<local-path>
#SBATCH --output=<local-path>
#SBATCH --partition=<partition>
#SBATCH --qos=<qos>
#SBATCH --exclude=<host>,<host>,<host>
#SBATCH --gres=NONE
#SBATCH --cpus-per-task=32
#SBATCH --mem=160G
#SBATCH --time=01:30:00
#
# FORMA and Rigid ICP k = 1 rows in supp:tab:compmech (cm_forma.py run, then tex; POST HOC / descriptive). READS THE GT of
# Ava-256; saved data only, writes only in supp_fill/S6_compmech and only at the end (a requeue restarts from scratch).
#   sbatch --requeue experiments/runs/evidence/posthoc/supp_fill/S6_compmech/cm_forma.sbatch
set -euo pipefail
: "${SLURM_JOB_ID:?Slurm required}"
source "$PWD/experiments/env.sh"
export EXPERIMENTS_NV=""
echo "[cm-forma] job=$SLURM_JOB_ID host=$(hostname) $(date -Is)"
t0=$(date +%s)
UGT_THREADS=8 v3_work/unified_gt/run.sh -u experiments/runs/evidence/posthoc/supp_fill/S6_compmech/cm_forma.py run \
  --workers "${SLURM_CPUS_PER_TASK:-8}"
echo "[cm-forma] OK in $(( $(date +%s) - t0 ))s"
