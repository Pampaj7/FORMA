#!/usr/bin/env bash
#SBATCH --job-name=sf-s31-axioms
#SBATCH --chdir=<local-path>
#SBATCH --output=<local-path>
#SBATCH --error=<local-path>
#SBATCH --partition=cpu,<partition>
#SBATCH --qos=<qos>
#SBATCH --exclude=<host>
#SBATCH --gres=NONE
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:40:00
#
# supp:tab:axioms, d_P rows (s31_axioms.py, POST HOC / descriptive): CPU only, reads frozen embeddings of Ava-256
# (no GT); writes only in supp_fill/S31_axioms and supp_fill/rows_20261120.
#
#   sbatch experiments/runs/evidence/posthoc/supp_fill/S31_axioms/s31_axioms.sbatch
set -euo pipefail
export EXPERIMENTS_NV=""
source "${FORMA_ROOT:-$PWD}/experiments/env.sh"
cd "$FORMA_ROOT"

echo "[s31] host=$(hostname) job=${SLURM_JOB_ID:-none} $(date +%T)"
t0=$(date +%s)
UGT_THREADS=4 v3_work/unified_gt/run.sh -u experiments/runs/evidence/posthoc/supp_fill/S31_axioms/s31_axioms.py
echo "[s31] OK in $(( $(date +%s) - t0 ))s"
