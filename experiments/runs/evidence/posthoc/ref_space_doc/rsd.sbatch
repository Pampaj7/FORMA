#!/usr/bin/env bash
#SBATCH --job-name=forma-ref-space-doc
#SBATCH --chdir=<local-path>
#SBATCH --output=<local-path>
#SBATCH --error=<local-path>
#SBATCH --partition=<partition>
#SBATCH --exclude=<host>
#SBATCH --gres=NONE
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#
# DOCUMENTATION OF THE REFERENCE SPACE (rsd.py; POST HOC, DESCRIPTIVE). CPU, only saved maps and model assets.
#   sbatch --qos=<qos> experiments/runs/evidence/posthoc/ref_space_doc/rsd.sbatch
set -euo pipefail
echo "[rsd] POST HOC host=$(hostname) job=${SLURM_JOB_ID:-none} $(date +%T)"
UGT_THREADS=8 v3_work/unified_gt/run.sh -u experiments/runs/evidence/posthoc/ref_space_doc/rsd.py
echo "[rsd] OK $(date +%T)"
