#!/usr/bin/env bash
#SBATCH --job-name=forma-cap-triangle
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
# Triangle inequality for tab:capabilities (triangle.py, POST HOC / descriptive): CPU only, reads the frozen ICP matrices,
# plug-ins, fits, embeddings and FR/SR GT of Ava-256; no writes outside capabilities/triangle.
#
#   sbatch experiments/runs/evidence/posthoc/capabilities/triangle/triangle.sbatch
set -euo pipefail
export EXPERIMENTS_NV=""
source "${FORMA_ROOT:-$PWD}/experiments/env.sh"
cd "$FORMA_ROOT"

echo "[triangle] host=$(hostname) job=${SLURM_JOB_ID:-none} $(date +%T)"
t0=$(date +%s)
UGT_THREADS=4 v3_work/unified_gt/run.sh -u experiments/runs/evidence/posthoc/capabilities/triangle/triangle.py run
echo "[triangle] OK in $(( $(date +%s) - t0 ))s"
