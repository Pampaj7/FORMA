#!/usr/bin/env bash
#SBATCH --job-name=forma-gf-g1
#SBATCH --chdir=<local-path>
#SBATCH --output=<local-path>
#SBATCH --partition=<partition>
#SBATCH --qos=<qos>
#SBATCH --requeue
#SBATCH --exclude=<host>
#SBATCH --gres=NONE
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#
# FORMA-guided fit (gf_g1.py), CPU only, reads the GT of the batch (pilot). One command per entry in GF_CMDS (separated by ';'),
# arguments of gf_g1.py; the checkpoints with the configuration fingerprint in experiments/runs/guided_fit/ckpt/ allow resuming.
#   GF_CMDS="selftest" sbatch experiments/guided_fit/gf_g1.sbatch
#   GF_CMDS="conv --arm c_forma_fr --lam 3; conv --arm c_forma_fr --lam 3 --schedule cosine" sbatch experiments/guided_fit/gf_g1.sbatch
set -euo pipefail
export EXPERIMENTS_NV="" CUDA_VISIBLE_DEVICES=""
source "${FORMA_ROOT:-$PWD}/experiments/env.sh"
cd "$FORMA_ROOT"
echo "[gf-g1] host=$(hostname) job=${SLURM_JOB_ID:-none} $(date +%T)"
IFS=';' read -ra CMDS <<< "${GF_CMDS:?}"
for c in "${CMDS[@]}"; do
  echo "[gf-g1] $(date +%T) gf_g1.py $c"
  # shellcheck disable=SC2086
  UGT_THREADS=${SLURM_CPUS_PER_TASK:-8} v3_work/unified_gt/run.sh -u experiments/guided_fit/gf_g1.py $c
done
echo "[gf-g1] OK $(date +%T)"
