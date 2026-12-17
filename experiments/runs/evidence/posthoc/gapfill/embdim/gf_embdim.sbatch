#!/usr/bin/env bash
#SBATCH --job-name=gf-embdim
#SBATCH --chdir=<local-path>
#SBATCH --output=<local-path>
#SBATCH --partition=<partition>
#SBATCH --qos=<qos>
#SBATCH --requeue
#SBATCH --gres=NONE
#SBATCH --exclude=<host>
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=00:45:00
# App. supp:tab:embdim, held-out row (gf_embdim.py; POST HOC / descriptive): CPU only, no new embedding; READS
# the SR GT of the synthetic held-out set.
#   sbatch experiments/runs/evidence/posthoc/gapfill/embdim/gf_embdim.sbatch
set -euo pipefail
: "${SLURM_JOB_ID:?Slurm required}"
source "$PWD/experiments/env.sh"
export EXPERIMENTS_NV= CUDA_VISIBLE_DEVICES=
UGT_THREADS=4 v3_work/unified_gt/run.sh -u experiments/runs/evidence/posthoc/gapfill/embdim/gf_embdim.py
