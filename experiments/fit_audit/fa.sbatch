#!/usr/bin/env bash
#SBATCH --job-name=forma-fit-audit
#SBATCH --chdir=<local-path>
#SBATCH --output=<local-path>
#SBATCH --error=<local-path>
#SBATCH --partition=<partition>
#SBATCH --cpus-per-task=64
#SBATCH --mem=160G
#SBATCH --time=03:00:00
#
# Audit of the 3DMM fits (experiments/fit_audit/fa.py), POST HOC, DESCRIPTIVE: steps FA_STEPS (default all) in parallel, CPU
# only. Outputs in experiments/runs/evidence/posthoc/fit_audit; no writes in the frozen folders.
#
#   sbatch experiments/fit_audit/fa.sbatch
#   FA_STEPS="ava" FA_BOOT=20 sbatch --time=00:30:00 experiments/fit_audit/fa.sbatch          (trial)
set -euo pipefail
export EXPERIMENTS_NV=""
source "${FORMA_ROOT:-$PWD}/experiments/env.sh"
cd "$FORMA_ROOT"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 UGT_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export FA_COMMIT="$(git rev-parse HEAD)" FA_DIRTY="$(git status --porcelain -- experiments/fit_audit)"
B=(--n-boot "${FA_BOOT:-1000}")
echo "[fa] host=$(hostname) job=${SLURM_JOB_ID:-none} commit=$FA_COMMIT $(date +%T)"
pids=()
for st in ${FA_STEPS:-info iters ava dev}; do
  case $st in
    info)  v3_work/unified_gt/run.sh -u experiments/fit_audit/fa.py info & ;;
    iters) experiments/outlineB/run_o3d.sh -u experiments/fit_audit/fa.py iters --workers 12 & ;;
    ava)   v3_work/unified_gt/run.sh -u experiments/fit_audit/fa.py ava --workers 28 "${B[@]}" & ;;
    dev)   v3_work/unified_gt/run.sh -u experiments/fit_audit/fa.py dev --workers 24 "${B[@]}" & ;;
  esac
  pids+=($!)
done
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=1; done
echo "[fa] end $(date +%T), rc=$rc"
exit $rc
