#!/usr/bin/env bash
#SBATCH --job-name=forma-gf-retrieve
#SBATCH --chdir=<local-path>
#SBATCH --output=<local-path>
#SBATCH --error=<local-path>
#SBATCH --partition=cpu,<partition>
#SBATCH --qos=<qos>
#SBATCH --exclude=<host>
#SBATCH --gres=NONE
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#
# supp:tab:retrieve, rows of FORMA-DGCNN and FORMA-DGCNN-Open (gr.py, POST HOC / descriptive): CPU only, reads latents and distances already on disk;
# no writes outside this folder (temporary work in $TMPDIR).
#
#   sbatch experiments/runs/evidence/posthoc/gapfill/retrieve/gr.sbatch
set -euo pipefail
export EXPERIMENTS_NV=""
source "${FORMA_ROOT:-$PWD}/experiments/env.sh"
cd "$FORMA_ROOT"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

echo "[gf-retrieve] host=$(hostname) job=${SLURM_JOB_ID:-none} $(date +%T)"
t0=$(date +%s)
UGT_THREADS=8 v3_work/unified_gt/run.sh -u experiments/runs/evidence/posthoc/gapfill/retrieve/gr.py
echo "[gf-retrieve] OK in $(( $(date +%s) - t0 ))s"
