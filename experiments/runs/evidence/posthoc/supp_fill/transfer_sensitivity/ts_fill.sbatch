#!/usr/bin/env bash
#SBATCH --job-name=sf-ts
#SBATCH --chdir=<local-path>
#SBATCH --output=<local-path>
#SBATCH --partition=<partition>
#SBATCH --qos=<qos>
#SBATCH --requeue
#SBATCH --gres=NONE
#SBATCH --exclude=<host>
# supp:tab:transfer_sensitivity with FORMA-DGCNN and FORMA-DGCNN-Open (ts_fill.py; POST HOC / descriptive): CPU only,
# only embeddings already saved; READS THE GT (eval). Every step writes at the end, so a requeue restarts without harm.
#
#   sbatch -c 32 --mem=160G --time=03:00:00 ts_fill.sbatch eval <hifi3d|facescape|faceverse>
#   sbatch -c 2 --mem=16G --time=00:20:00 ts_fill.sbatch report
set -euo pipefail
: "${SLURM_JOB_ID:?Slurm required}"
source "$PWD/experiments/env.sh"
export EXPERIMENTS_NV= CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
D=experiments/runs/evidence/posthoc/supp_fill/transfer_sensitivity
W="${SLURM_CPUS_PER_TASK:-8}"
echo "[sf-ts] job=$SLURM_JOB_ID $* host=$(hostname) cpus=$W $(date -Is)"
t0=$(date +%s)
run() { UGT_THREADS=1 v3_work/unified_gt/run.sh -u "$@"; }
case "$1" in
  eval) run $D/ts_fill.py eval --source "$2" --workers "$W" ;;
  report) run $D/ts_fill.py report ;;
  *) echo "step: eval <source> | report" >&2; exit 2 ;;
esac
echo "[sf-ts] OK $* in $(( $(date +%s) - t0 ))s"
