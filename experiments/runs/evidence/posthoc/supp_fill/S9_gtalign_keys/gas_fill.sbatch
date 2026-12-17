#!/usr/bin/env bash
#SBATCH --job-name=sf-gtkeys
#SBATCH --chdir=<local-path>
#SBATCH --output=<local-path>
#SBATCH --error=<local-path>
#SBATCH --partition=<partition>
#SBATCH --qos=<qos>
#SBATCH --exclude=<host>,<host>,<host>
#SBATCH --gres=NONE
#SBATCH --cpus-per-task=32
#SBATCH --mem=160G
#SBATCH --time=03:00:00
#
# supp:tab:gtalign_keys with FORMA-DGCNN (mean of 3 seeds) and FORMA-DGCNN-Open s1 - ICP (gas_fill.py run, then tex;
# POST HOC, descriptive): 18 variants + EDM recomputed in memory with gas_eval. CPU only, READS THE GT; it writes only
# in supp_fill/S9_gtalign_keys. Restartable from zero.
#
#   sbatch --requeue experiments/runs/evidence/posthoc/supp_fill/S9_gtalign_keys/gas_fill.sbatch
set -euo pipefail
: "${SLURM_JOB_ID:?Slurm required}"
source "$PWD/experiments/env.sh"
export EXPERIMENTS_NV= CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
W="${SLURM_CPUS_PER_TASK:-8}"
echo "[sf-gtkeys] job=$SLURM_JOB_ID host=$(hostname) cpus=$W $(date -Is)"
t0=$(date +%s)
UGT_THREADS=1 v3_work/unified_gt/run.sh -u experiments/runs/evidence/posthoc/supp_fill/S9_gtalign_keys/gas_fill.py run --workers "$W"
echo "[sf-gtkeys] OK in $(( $(date +%s) - t0 ))s"
