#!/usr/bin/env bash
#SBATCH --job-name=forma-emb-dim
#SBATCH --chdir=<local-path>
#SBATCH --output=<local-path>
#SBATCH --error=<local-path>
#SBATCH --partition=<partition>
#SBATCH --qos=<qos>
#SBATCH --requeue
#SBATCH --exclude=<host>,<host>,<host>
#SBATCH --gres=NONE
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#
# Dimension of the shape codes (ed.py; POST HOC, DESCRIPTIVE). Steps in the given order, each rewrites its outputs:
#   sbatch experiments/runs/evidence/posthoc/emb_dim/ed.sbatch extract mm3d analyze fig report    # extract READS THE GT, also Ava-256
set -euo pipefail
export EXPERIMENTS_NV=""
source "${FORMA_ROOT:-$PWD}/experiments/env.sh"
cd "$FORMA_ROOT"
export FORMA_GNM_NPZ="${FORMA_GNM_NPZ:-$HOME/data/gnm_head/gnm_head.npz}"
ED=experiments/runs/evidence/posthoc/emb_dim/ed.py
echo "[ed] host=$(hostname) job=${SLURM_JOB_ID:-none} steps=$* $(date +%T)"
for step in "$@"; do
  t0=$(date +%s)
  case "$step" in
    extract|analyze) UGT_THREADS=1 v3_work/unified_gt/run.sh -u $ED "$step" --workers "${SLURM_CPUS_PER_TASK:-8}" ;;
    mm3d|report|selftest) v3_work/unified_gt/run.sh -u $ED "$step" ;;
    fig) v3_work/unified_gt/run.sh -u $ED fig ;;
    preview) v3_work/unified_gt/run.sh -u $ED fig --preview ;;
    *) echo "step $step" >&2; exit 2 ;;
  esac
  echo "[ed] $step OK in $(( $(date +%s) - t0 ))s"
done
