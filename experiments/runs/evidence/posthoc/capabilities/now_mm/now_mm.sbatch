#!/usr/bin/env bash
#SBATCH --job-name=forma-now-mm
#SBATCH --chdir=<local-path>
#SBATCH --output=<local-path>
#SBATCH --error=<local-path>
#SBATCH --partition=<partition>
#SBATCH --qos=<qos>
#SBATCH --exclude=<host>
#SBATCH --gres=NONE
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=02:00:00
#
# NoW metrical in mm on Ava-256 (now_mm.py run, then tex): protocol of tab:mm, READS THE Ava-256 GT (descriptive
# only; no writes outside capabilities/now_mm).
#
#   sbatch experiments/runs/evidence/posthoc/capabilities/now_mm/now_mm.sbatch
#   NOW_STAGE=resid sbatch experiments/runs/evidence/posthoc/capabilities/now_mm/now_mm.sbatch   (residuals, 4/11)
set -euo pipefail
export EXPERIMENTS_NV=""
source "${FORMA_ROOT:-$PWD}/experiments/env.sh"
cd "$FORMA_ROOT"

echo "[now-mm] host=$(hostname) job=${SLURM_JOB_ID:-none} $(date +%T)"
t0=$(date +%s)
UGT_THREADS=8 v3_work/unified_gt/run.sh -u experiments/runs/evidence/posthoc/capabilities/now_mm/now_mm.py ${NOW_STAGE:-run} --workers 8
echo "[now-mm] OK in $(( $(date +%s) - t0 ))s"
