#!/usr/bin/env bash
#SBATCH --job-name=forma-eb
#SBATCH --chdir=<local-path>
#SBATCH --output=<local-path>
#SBATCH --error=<local-path>
#SBATCH --partition=<partition>
#SBATCH --qos=<qos>
#SBATCH --exclude=<host>,<host>,<host>
#SBATCH --gres=NONE
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=01:30:00
#
# Per-pair error bound of the composition (eb.py run, then tex; POST HOC, descriptive). READS THE Ava-256 GT;
# only saved data (embeddings, vb_beta, ICP matrices), no new registration, no writes outside errbound.
#
#   sbatch experiments/runs/evidence/posthoc/errbound/eb.sbatch
set -euo pipefail
export EXPERIMENTS_NV=""
source "${FORMA_ROOT:-$PWD}/experiments/env.sh"
cd "$FORMA_ROOT"

echo "[eb] host=$(hostname) job=${SLURM_JOB_ID:-none} $(date +%T)"
t0=$(date +%s)
UGT_THREADS=8 v3_work/unified_gt/run.sh -u experiments/runs/evidence/posthoc/errbound/eb.py run
echo "[eb] OK in $(( $(date +%s) - t0 ))s"
