#!/usr/bin/env bash
#SBATCH --job-name=forma-gf-g0
#SBATCH --chdir=<local-path>
#SBATCH --output=<local-path>
#SBATCH --partition=<partition>
#SBATCH --qos=<qos>
#SBATCH --requeue
#SBATCH --exclude=<host>
#SBATCH --gres=NONE
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#
# FORMA-guided fit, G0 (gf_g0.py), CPU only, READS THE HIFI3D GT. Stage in GF_STAGE (repro | pilot); the B0
# checkpoints in experiments/runs/guided_fit/ allow resuming after preemption.
#   GF_STAGE=repro sbatch experiments/guided_fit/gf_g0.sbatch
#   GF_STAGE=pilot sbatch --dependency=afterok:<gf_vb>:<gf_embed> experiments/guided_fit/gf_g0.sbatch
set -euo pipefail
export EXPERIMENTS_NV="" CUDA_VISIBLE_DEVICES=""
source "${FORMA_ROOT:-$PWD}/experiments/env.sh"
cd "$FORMA_ROOT"
echo "[gf-g0] host=$(hostname) job=${SLURM_JOB_ID:-none} stage=${GF_STAGE:?} $(date +%T)"
UGT_THREADS=${SLURM_CPUS_PER_TASK:-8} v3_work/unified_gt/run.sh -u experiments/guided_fit/gf_g0.py "$GF_STAGE"
echo "[gf-g0] OK $(date +%T)"
