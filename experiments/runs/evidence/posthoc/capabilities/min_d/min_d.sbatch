#!/usr/bin/env bash
#SBATCH --job-name=forma-cap-mind
#SBATCH --chdir=<local-path>
#SBATCH --output=<local-path>
#SBATCH --error=<local-path>
#SBATCH --partition=cpu,<partition>
#SBATCH --qos=<qos>
#SBATCH --exclude=<host>
#SBATCH --gres=NONE
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#
# Column min d of supp:tab:axioms (min_d.py, POST HOC / descriptive): CPU only, reads the frozen ICP matrices,
# plug-ins, fits and embeddings of Ava-256 (no GT); no writes outside capabilities/min_d.
#
#   sbatch experiments/runs/evidence/posthoc/capabilities/min_d/min_d.sbatch
set -euo pipefail
export EXPERIMENTS_NV=""
source "${FORMA_ROOT:-$PWD}/experiments/env.sh"
cd "$FORMA_ROOT"

echo "[min_d] host=$(hostname) job=${SLURM_JOB_ID:-none} $(date +%T)"
t0=$(date +%s)
UGT_THREADS=4 v3_work/unified_gt/run.sh -u experiments/runs/evidence/posthoc/capabilities/min_d/min_d.py
echo "[min_d] OK in $(( $(date +%s) - t0 ))s"
