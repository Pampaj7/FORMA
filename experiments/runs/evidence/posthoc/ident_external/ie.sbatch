#!/usr/bin/env bash
#SBATCH --job-name=forma-ident-ext
#SBATCH --chdir=<local-path>
#SBATCH --output=<local-path>
#SBATCH --error=<local-path>
#SBATCH --partition=<partition>
#SBATCH --exclude=<host>
#SBATCH --gres=NONE
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#
# External identity criterion (ie.py, POST HOC / descriptive): one step per job, CPU only.
#
#   IE_STEP=fits sbatch --cpus-per-task=64 --mem=128G experiments/runs/evidence/posthoc/ident_external/ie.sbatch
#   IE_STEP=icp  sbatch --cpus-per-task=64 --mem=64G  experiments/runs/evidence/posthoc/ident_external/ie.sbatch
#   IE_STEP=eval sbatch --dependency=afterok:<fits>:<icp> experiments/runs/evidence/posthoc/ident_external/ie.sbatch
#   IE_STEP=report sbatch experiments/runs/evidence/posthoc/ident_external/ie.sbatch   (tables from results.json)
# Data derived from FaMoS in datasets/FAMOS/ident_external (not included).
set -euo pipefail
export EXPERIMENTS_NV="" CUDA_VISIBLE_DEVICES=""
source "${FORMA_ROOT:-$PWD}/experiments/env.sh"
cd "$FORMA_ROOT"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 UGT_THREADS=1
STEP="${IE_STEP:?IE_STEP: fits | icp | eval | report}"
W="${SLURM_CPUS_PER_TASK:-8}"
R=experiments/runs/evidence/posthoc/ident_external/ie.py
echo "[ident-ext] host=$(hostname) job=${SLURM_JOB_ID:-none} step=$STEP cpu=$W $(date '+%F %T')"
t0=$(date +%s)
case "$STEP" in
    fits|icp) experiments/outlineB/run_o3d.sh -u $R "$STEP" --workers "$W" ;;
    eval|report) UGT_THREADS=8 v3_work/unified_gt/run.sh -u $R "$STEP" ;;
    *) echo "unknown step: $STEP" >&2; exit 2 ;;
esac
echo "[ident-ext] OK step=$STEP in $(( $(date +%s) - t0 ))s $(date '+%F %T')"
