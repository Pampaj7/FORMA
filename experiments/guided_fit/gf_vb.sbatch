#!/usr/bin/env bash
#SBATCH --job-name=forma-gf-vb
#SBATCH --chdir=<local-path>
#SBATCH --output=<local-path>
#SBATCH --partition=<partition>
#SBATCH --qos=<qos>
#SBATCH --requeue
#SBATCH --exclude=<host>
#SBATCH --gres=NONE
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#
# FORMA-guided fit, G0: vB fits redone with the hook (gf_vb.py), CPU only, no GT. Restartable: a set already
# on disk (experiments/runs/guided_fit/vb_<set>.npz) is skipped.
#   sbatch experiments/guided_fit/gf_vb.sbatch
set -euo pipefail
export EXPERIMENTS_NV=""
source "${FORMA_ROOT:-$PWD}/experiments/env.sh"
cd "$FORMA_ROOT"
echo "[gf-vb] host=$(hostname) job=${SLURM_JOB_ID:-none} $(date +%T)"
for s in control pilot; do
  experiments/outlineB/run_o3d.sh -u experiments/guided_fit/gf_vb.py "$s" --workers "${SLURM_CPUS_PER_TASK:-8}"
done
echo "[gf-vb] OK $(date +%T)"
