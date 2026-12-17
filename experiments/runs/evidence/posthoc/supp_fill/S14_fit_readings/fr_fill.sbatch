#!/usr/bin/env bash
#SBATCH --job-name=sf-fitr
#SBATCH --chdir=<local-path>
#SBATCH --output=<local-path>
#SBATCH --gres=NONE
#SBATCH --exclude=<host>
# supp:tab:fit_readings, rows FORMA-DGCNN (mean of 3 seeds) and FORMA-DGCNN-Open - fit (fr_fill.py run --set <set>; POST HOC /
# descriptive): CPU only, READS THE GT (Ava-256 too). It writes only at the end, in supp_fill/S14_fit_readings/<set>: a
# requeue restarts from scratch. The report (rows.tex, design notes (not included)) after the two sets: MA_STAGE=report.
#
#   sbatch -p <partition> --qos=<qos> --requeue -c 32 --mem=192G --time=03:00:00 fr_fill.sbatch compact
#   sbatch -p <partition> --qos=<qos> --requeue -c 32 --mem=192G --time=03:00:00 fr_fill.sbatch open
#   sbatch -p <partition> --qos=<qos> -c 2 --mem=8G --time=00:20:00 --dependency=afterok:<a>:<b> fr_fill.sbatch report
set -euo pipefail
: "${SLURM_JOB_ID:?Slurm required}"
source "$PWD/experiments/env.sh"
export EXPERIMENTS_NV= CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
SET="${1:?compact | open | report}"
W="${SLURM_CPUS_PER_TASK:-8}"
F=experiments/runs/evidence/posthoc/supp_fill/S14_fit_readings/fr_fill.py
echo "[sf-fitr] $SET job=$SLURM_JOB_ID host=$(hostname) cpus=$W $(date -Is)"
t0=$(date +%s)
if [[ $SET == report ]]; then
  UGT_THREADS=1 v3_work/unified_gt/run.sh -u $F report
else
  UGT_THREADS=1 v3_work/unified_gt/run.sh -u $F run --set "$SET" --workers "$W"
fi
echo "[sf-fitr] OK in $(( $(date +%s) - t0 ))s"
