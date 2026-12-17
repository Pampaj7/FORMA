#!/usr/bin/env bash
#SBATCH --job-name=forma-fit-e2e-std
#SBATCH --chdir=<local-path>
#SBATCH --output=<local-path>
#SBATCH --partition=<partition>
#SBATCH --nodelist=<host>
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=16
#SBATCH --hint=nomultithread
#SBATCH --mem=64G
#SBATCH --time=01:00:00
# Standard fits end to end (POST HOC): same allocation as job <job> (cost_e2e/fit_e2e.sbatch, run unchanged
# inside this allocation: <host>, 16 physical cores, 16 single-threaded processes, V100 allocated and idle). Sample of
# 800 meshes (the first 400 per domain of the 10,000 of e2e.stage): first FLAME vB (reproduction of job <job>), then
# standard GNM and FLAME (confirmation of the rows measured at 10,000). Then std_summary.py -> results.json, rows.tex.
#   sbatch experiments/runs/evidence/posthoc/cost_e2e_std/fit_e2e_std.sbatch
#   DG_E2E_N=5000 sbatch --time=03:30:00 ...   (all 10,000 meshes; FE_CONFIGS="gnm:std flame2023:std")
set -euo pipefail
D=experiments/runs/evidence/posthoc/cost_e2e_std
export DG_E2E_N="${DG_E2E_N:-400}"
export FE_CONFIGS="${FE_CONFIGS:-flame2023:vb gnm:std flame2023:std}"
export FE_OUT="${FE_OUT:-$D/sample}"
bash experiments/runs/evidence/posthoc/cost_e2e/fit_e2e.sbatch
export EXPERIMENTS_NV=""
v3_work/unified_gt/run.sh -u $D/std_summary.py --sample "$FE_OUT"
