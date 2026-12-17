#!/usr/bin/env bash
#SBATCH --job-name=gf-csens
#SBATCH --chdir=<local-path>
#SBATCH --output=<local-path>
#SBATCH --gres=NONE
#SBATCH --exclude=<host>
# supp:tab:csens, columns FORMA-DGCNN-Open and FORMA-DGCNN (csens_dg.py; POST HOC / descriptive): CPU only, READS THE GT.
# Writes only at the end: a requeue restarts from scratch.
#
#   sbatch -p <partition> --qos=<qos> --requeue -c 32 --mem=160G --time=03:00:00 csens_dg.sbatch
set -euo pipefail
: "${SLURM_JOB_ID:?Slurm required}"
source "$PWD/experiments/env.sh"
export EXPERIMENTS_NV= CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
W="${SLURM_CPUS_PER_TASK:-8}"
echo "[gf-csens] job=$SLURM_JOB_ID host=$(hostname) cpus=$W $(date -Is)"
t0=$(date +%s)
UGT_THREADS=1 v3_work/unified_gt/run.sh -u experiments/runs/evidence/posthoc/gapfill/csens/csens_dg.py run --workers "$W"
echo "[gf-csens] OK in $(( $(date +%s) - t0 ))s"
