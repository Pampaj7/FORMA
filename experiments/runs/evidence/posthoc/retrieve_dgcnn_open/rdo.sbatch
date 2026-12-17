#!/usr/bin/env bash
#SBATCH --job-name=forma-rdo
#SBATCH --chdir=<local-path>
#SBATCH --output=<local-path>
#SBATCH --error=<local-path>
#SBATCH --partition=cpu,<partition>
#SBATCH --qos=<qos>
#SBATCH --exclude=<host>
#SBATCH --gres=NONE
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#
# FORMA-DGCNN-Open as shortlist in retrieve-then-verify, k = 10 (rdo.py, POST HOC / descriptive): CPU only, reads
# latents and ICP matrices already on disk; no new registration, no writes outside this folder.
#
#   sbatch experiments/runs/evidence/posthoc/retrieve_dgcnn_open/rdo.sbatch
set -euo pipefail
export EXPERIMENTS_NV=""
source "${FORMA_ROOT:-$PWD}/experiments/env.sh"
cd "$FORMA_ROOT"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

echo "[rdo] host=$(hostname) job=${SLURM_JOB_ID:-none} $(date +%T)"
t0=$(date +%s)
UGT_THREADS=8 v3_work/unified_gt/run.sh -u experiments/runs/evidence/posthoc/retrieve_dgcnn_open/rdo.py run
echo "[rdo] OK in $(( $(date +%s) - t0 ))s"
