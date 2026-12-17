#!/usr/bin/env bash
#SBATCH --job-name=forma-ugt-train-gt
#SBATCH --chdir=<local-path>
#SBATCH --output=<local-path>
#SBATCH --error=<local-path>
#SBATCH --partition=<partition>
#SBATCH --gres=NONE
#SBATCH --cpus-per-task=32
#SBATCH --mem=110G
#SBATCH --time=02:00:00
#
# E11, data: unified GT of the 65,600 identities of the scale run (train_gt.py), then the read-only check
# with the v2 trainer's loader (check_train_gt.py, trainer venv).
#
#   sbatch v3_work/unified_gt/train_gt.sbatch
#
# Memory: the 65,600^2 float32 matrix is 17.2 GB; the trainer's loader converts it to float64
# (34.4 GB) as it does in the run, plus the float32 copy during the conversion.
set -euo pipefail
export UGT_THREADS=32
v3_work/unified_gt/run.sh v3_work/unified_gt/train_gt.py
export OMP_NUM_THREADS=8
experiments/run.sh v3_work/unified_gt/check_train_gt.py
echo "[train-gt] OK"
