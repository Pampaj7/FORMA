#!/usr/bin/env bash
#SBATCH --job-name=forma-size-share
#SBATCH --chdir=<local-path>
#SBATCH --output=<local-path>
#SBATCH --error=<local-path>
#SBATCH --partition=<partition>
#SBATCH --gres=NONE
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#
# Share of size in the FR GT per domain (experiments/size_share/size_share.py; READS THE test GT) and the figure
# figures/output/fig_size_share.pdf (figures/scripts/fig_size_share.py). CPU only.
#   sbatch experiments/size_share/size_share.sbatch
set -euo pipefail
source "${FORMA_ROOT:-$PWD}/experiments/env.sh"
cd "$FORMA_ROOT"
export EXPERIMENTS_NV=""
export FIG_PREVIEW="${FIG_PREVIEW:-<local-path>}"
mkdir -p "$FIG_PREVIEW"
echo "[size-share] host=$(hostname) job=${SLURM_JOB_ID:-none} $(date +%T)"
v3_work/unified_gt/run.sh -u experiments/size_share/size_share.py
experiments/run.sh figures/scripts/fig_size_share.py
echo "[size-share] end $(date +%T)"
