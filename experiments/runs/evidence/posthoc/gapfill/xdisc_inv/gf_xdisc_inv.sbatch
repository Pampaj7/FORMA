#!/usr/bin/env bash
#SBATCH --job-name=gf-xdinv
#SBATCH --chdir=<local-path>
#SBATCH --output=<local-path>
#SBATCH --partition=<partition>
#SBATCH --qos=<qos>
#SBATCH --requeue
#SBATCH --gres=NONE
#SBATCH --exclude=<host>
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
# App. supp:tab:xdisc_inv for FORMA-DGCNN and FORMA-DGCNN-Open (gf_xdisc_inv.py; POST HOC / descriptive): only reads
# invariance.csv of posthoc/xdisc_dgcnn, no GT.
#   sbatch experiments/runs/evidence/posthoc/gapfill/xdisc_inv/gf_xdisc_inv.sbatch
set -euo pipefail
: "${SLURM_JOB_ID:?Slurm required}"
source "$PWD/experiments/env.sh"
export EXPERIMENTS_NV=
v3_work/unified_gt/run.sh -u experiments/runs/evidence/posthoc/gapfill/xdisc_inv/gf_xdisc_inv.py
