#!/usr/bin/env bash
#SBATCH --job-name=gf-inv
#SBATCH --chdir=<local-path>
#SBATCH --output=<local-path>
#SBATCH --partition=<partition>
#SBATCH --exclude=<host>
# Invariance of GW and pairwise ULRSSM in supp:tab:xdisc_inv (gf_inv.py; POST HOC / descriptive).
#
#   sbatch --qos=<qos> --gres=NONE -c 32 --mem=32G --time=01:00:00 .../gf_inv.sbatch gw
#   sbatch --qos=<qos> --gres=NONE -c 64 --mem=128G --time=01:00:00 .../gf_inv.sbatch realy
#   sbatch --gres=gpu:t4:1 -c 24 --mem=110G --time=00:55:00 .../gf_inv.sbatch ulr   (on the GPU only the meshes in use)
#   sbatch --qos=<qos> --gres=NONE -c 8 --mem=128G --time=01:00:00 --dependency=afterok:<gw>:<ulr> .../gf_inv.sbatch eval
set -euo pipefail
: "${SLURM_JOB_ID:?Slurm required}"
source "$PWD/experiments/env.sh"
P=experiments/runs/evidence/posthoc/gapfill/xdisc_inv_baselines/gf_inv.py
W="${SLURM_CPUS_PER_TASK:-8}"
echo "[gf-inv] job=$SLURM_JOB_ID $* host=$(hostname) cpus=$W gpu=${CUDA_VISIBLE_DEVICES:-} $(date -Is)"
t0=$(date +%s)
case "$1" in
  gw)   export EXPERIMENTS_NV=""; experiments/competitors/gw_percettivi/gp_run.sh -u $P gw --workers "$W" ;;
  realy) export EXPERIMENTS_NV=""; UGT_THREADS=1 v3_work/unified_gt/run.sh -u $P realy --workers "$W" ;;
  ulr)  CACHE="/tmp/gf_inv_ulr_$SLURM_JOB_ID"; trap 'rm -rf "$CACHE"' EXIT
        export EXPERIMENTS_NV="--nv"; experiments/run.sh -u $P ulr --cache "$CACHE" --workers "$W" ${GF_ARGS:-} ;;
  eval) export EXPERIMENTS_NV=""; UGT_THREADS=1 v3_work/unified_gt/run.sh -u $P eval ;;
  *) echo "step: gw | realy | ulr | eval" >&2; exit 2 ;;
esac
echo "[gf-inv] OK $1 in $(( $(date +%s) - t0 ))s"
