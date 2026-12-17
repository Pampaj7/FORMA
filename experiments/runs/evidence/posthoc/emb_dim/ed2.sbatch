#!/usr/bin/env bash
#SBATCH --job-name=forma-emb-dim2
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
# emb_dim second part (ed2.py; POST HOC). Steps in the given order. hava ONLY after the commit of ed2_k_ref.json:
#   sbatch experiments/runs/evidence/posthoc/emb_dim/ed2.sbatch gt probe eig hval      # gt READS THE GT, also Ava-256
#   (commit of ed2_k_ref.json)
#   sbatch experiments/runs/evidence/posthoc/emb_dim/ed2.sbatch hava fig report
set -euo pipefail
export EXPERIMENTS_NV=""
source "${FORMA_ROOT:-$PWD}/experiments/env.sh"
cd "$FORMA_ROOT"
export FORMA_GNM_NPZ="${FORMA_GNM_NPZ:-$HOME/data/gnm_head/gnm_head.npz}"
ED=experiments/runs/evidence/posthoc/emb_dim/ed2.py
echo "[ed2] host=$(hostname) job=${SLURM_JOB_ID:-none} steps=$* $(date +%T)"
for step in "$@"; do
  t0=$(date +%s)
  case "$step" in
    hval|hava) UGT_THREADS=1 v3_work/unified_gt/run.sh -u $ED "$step" --workers "${SLURM_CPUS_PER_TASK:-8}" ;;
    probe|pcaeq) UGT_THREADS=1 v3_work/unified_gt/run.sh -u $ED "$step" --workers "${SLURM_CPUS_PER_TASK:-8}" ;;
    gt|eig|fig|report|selftest) UGT_THREADS=${SLURM_CPUS_PER_TASK:-8} v3_work/unified_gt/run.sh -u $ED "$step" ;;
    *) echo "step $step" >&2; exit 2 ;;
  esac
  echo "[ed2] $step OK in $(( $(date +%s) - t0 ))s"
done
