#!/usr/bin/env bash
#SBATCH --job-name=sf-csens
#SBATCH --chdir=<local-path>
#SBATCH --output=<local-path>
#SBATCH --error=<local-path>
#SBATCH --partition=<partition>
#SBATCH --qos=<qos>
#SBATCH --exclude=<host>,<host>,<host>
#SBATCH --gres=NONE
#SBATCH --cpus-per-task=32
#SBATCH --mem=160G
#SBATCH --time=02:00:00
#
# supp:tab:csens with FORMA-DGCNN-Open s1 and FORMA-DGCNN (mean of 3 seeds) next to the 12 existing columns (csens_fill.py
# run, then tex; POST HOC, descriptive). CPU only, READS THE GT; it writes only in supp_fill/S19_csens. Restartable from zero.
#
#   sbatch --requeue experiments/runs/evidence/posthoc/supp_fill/S19_csens/csens_fill.sbatch
set -euo pipefail
: "${SLURM_JOB_ID:?Slurm required}"
source "$PWD/experiments/env.sh"
export EXPERIMENTS_NV= CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
W="${SLURM_CPUS_PER_TASK:-8}"
echo "[sf-csens] job=$SLURM_JOB_ID host=$(hostname) cpus=$W $(date -Is)"
t0=$(date +%s)
UGT_THREADS=1 v3_work/unified_gt/run.sh -u experiments/runs/evidence/posthoc/supp_fill/S19_csens/csens_fill.py run --workers "$W"
echo "[sf-csens] OK in $(( $(date +%s) - t0 ))s"
