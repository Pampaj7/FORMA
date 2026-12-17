#!/usr/bin/env bash
#SBATCH --job-name=sf-xd-gw
#SBATCH --chdir=<local-path>
#SBATCH --output=<local-path>
#SBATCH --partition=<partition>
#SBATCH --exclude=<host>
#SBATCH --gres=NONE
# GW same-variant for supp:tab:xdisc (xd_gw_same.py; POST HOC / descriptive; synthetic development views, no Ava-256).
#   sbatch -c 8  --mem=48G --time=00:50:00 .../xd_gw_same.sbatch repro      (check on the saved distances)
#   sbatch -c 32 --mem=48G --time=02:00:00 .../xd_gw_same.sbatch gw         (99,000 pairs, ~22 estimated core-hours)
#   sbatch -c 8  --mem=48G --time=01:00:00 --dependency=afterok:<gw> .../xd_gw_same.sbatch eval
set -euo pipefail
: "${SLURM_JOB_ID:?Slurm required}"
source "$PWD/experiments/env.sh"
export EXPERIMENTS_NV=""
P=experiments/runs/evidence/posthoc/supp_fill/S32_xdisc/xd_gw_same.py
W="${SLURM_CPUS_PER_TASK:-8}"
echo "[xd-gw] job=$SLURM_JOB_ID $* host=$(hostname) cpus=$W $(date -Is)"
t0=$(date +%s)
case "$1" in
  gw)    experiments/competitors/gw_percettivi/gp_run.sh -u $P gw --workers "$W" ;;
  repro) UGT_THREADS=1 v3_work/unified_gt/run.sh -u $P eval --workers "$W" --repro-only ;;
  eval)  UGT_THREADS=1 v3_work/unified_gt/run.sh -u $P eval --workers "$W" ;;
  *) echo "step: repro | gw | eval" >&2; exit 2 ;;
esac
echo "[xd-gw] OK $1 in $(( $(date +%s) - t0 ))s"
