#!/usr/bin/env bash
#SBATCH --job-name=forma-v3-c3f
#SBATCH --chdir=<local-path>
#SBATCH --output=<local-path>
#SBATCH --error=<local-path>
#SBATCH --open-mode=append
#SBATCH --partition=<partition>
#SBATCH --qos=<qos>
#SBATCH --requeue
#SBATCH --nodelist=<host>
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=130G
#SBATCH --time=12:00:00
#
#   FORMA_V3_ARM=ctrl|area|arearobust|bal|ugtmix experiments/submit.sh v3_work/trainer/ablations/c3f/train.sbatch
# Body in train_body.sh, copied at start (a file edited later does not affect the running job).
set -euo pipefail
source "${FORMA_ROOT:-$PWD}/experiments/env.sh"
B="/tmp/v3c3f_train_body_${SLURM_JOB_ID:-manual}_${SLURM_RESTART_COUNT:-0}.sh"
cp "$FORMA_ROOT/v3_work/trainer/ablations/c3f/train_body.sh" "$B"
exec bash "$B"
