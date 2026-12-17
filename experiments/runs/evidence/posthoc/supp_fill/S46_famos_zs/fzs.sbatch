#!/usr/bin/env bash
#SBATCH --job-name=forma-fzs
#SBATCH --chdir=<local-path>
#SBATCH --output=<local-path>
#SBATCH --partition=cpu,<partition>
#SBATCH --gres=NONE
#SBATCH --exclude=<host>
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#
# FORMA-DGCNN-Open in supp:tab:famos_zs (fzs.py, POST HOC / descriptive): latents and distances already on disk. CPU only.
#   sbatch experiments/runs/evidence/posthoc/supp_fill/S46_famos_zs/fzs.sbatch
set -euo pipefail
: "${SLURM_JOB_ID:?Slurm required}"
source "$PWD/experiments/env.sh"
export EXPERIMENTS_NV= CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
echo "[fzs] host=$(hostname) job=$SLURM_JOB_ID $(date -Is)"
experiments/run.sh -u experiments/runs/evidence/posthoc/supp_fill/S46_famos_zs/fzs.py
echo "[fzs] OK $(date -Is)"
