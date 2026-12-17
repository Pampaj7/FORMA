#!/usr/bin/env bash
#SBATCH --job-name=sf-fit-ladder
#SBATCH --chdir=<local-path>
#SBATCH --output=<local-path>
#SBATCH --partition=<partition>
#SBATCH --qos=<qos>
#SBATCH --exclude=<host>,<host>,<host>
#SBATCH --gres=NONE
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=01:30:00
#
# supp:tab:fit_ladder, rows FORMA-Open, FORMA-Full, FORMA-DGCNN-Open (fl_fill.py run; POST HOC / descriptive): CPU only,
# READS THE GT of the development domains; writes only results.json, at the end (a requeue restarts from scratch). The tex after
# S6_compmech/cm_forma.py (check of the Ava-256 cells): FL_STAGE=tex.
#   sbatch --requeue experiments/runs/evidence/posthoc/supp_fill/fit_ladder/fl_fill.sbatch
#   FL_STAGE=tex sbatch -c 2 --mem=8G --time=00:20:00 experiments/runs/evidence/posthoc/supp_fill/fit_ladder/fl_fill.sbatch
set -euo pipefail
: "${SLURM_JOB_ID:?Slurm required}"
source "$PWD/experiments/env.sh"
export EXPERIMENTS_NV= CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
F=experiments/runs/evidence/posthoc/supp_fill/fit_ladder/fl_fill.py
echo "[fl-fill] ${FL_STAGE:-run} job=$SLURM_JOB_ID host=$(hostname) $(date -Is)"
t0=$(date +%s)
if [[ ${FL_STAGE:-run} == tex ]]; then
  UGT_THREADS=1 v3_work/unified_gt/run.sh -u $F tex
else
  UGT_THREADS=1 v3_work/unified_gt/run.sh -u $F run --workers "${SLURM_CPUS_PER_TASK:-8}"
fi
echo "[fl-fill] OK in $(( $(date +%s) - t0 ))s"
