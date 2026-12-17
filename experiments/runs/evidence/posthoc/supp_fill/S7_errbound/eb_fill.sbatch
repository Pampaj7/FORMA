#!/usr/bin/env bash
#SBATCH --job-name=sf-errbound
#SBATCH --chdir=<local-path>
#SBATCH --output=<local-path>
#SBATCH --error=<local-path>
#SBATCH --partition=<partition>
#SBATCH --qos=<qos>
#SBATCH --exclude=<host>,<host>,<host>
#SBATCH --gres=NONE
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#
# supp:tab:errbound with Compact s1/s2, Full, DGCNN (mean of 3 seeds) next to the existing rows (eb_fill.py run, then tex;
# POST HOC, descriptive). READS THE GT of Ava-256; saved data only, it writes only in supp_fill/S7_errbound.
#
#   sbatch --requeue experiments/runs/evidence/posthoc/supp_fill/S7_errbound/eb_fill.sbatch
set -euo pipefail
export EXPERIMENTS_NV=""
source "${FORMA_ROOT:-$PWD}/experiments/env.sh"
cd "$FORMA_ROOT"

echo "[eb-fill] host=$(hostname) job=${SLURM_JOB_ID:-none} $(date +%T)"
t0=$(date +%s)
UGT_THREADS=8 v3_work/unified_gt/run.sh -u experiments/runs/evidence/posthoc/supp_fill/S7_errbound/eb_fill.py run
echo "[eb-fill] OK in $(( $(date +%s) - t0 ))s"
