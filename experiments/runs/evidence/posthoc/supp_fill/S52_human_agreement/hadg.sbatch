#!/usr/bin/env bash
#SBATCH --job-name=forma-hadg
#SBATCH --chdir=<local-path>
#SBATCH --output=<local-path>
#SBATCH --error=<local-path>
#SBATCH --partition=cpu,<partition>
#SBATCH --gres=NONE
#SBATCH --exclude=<host>
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#
# FORMA-DGCNN (Compact) in supp:tab:human_agreement (hadg.py, POST HOC / descriptive). CPU only.
#   S=experiments/runs/evidence/posthoc/supp_fill/S52_human_agreement/hadg.sbatch
#   sbatch $S embed     3 seeds + the DGCNN-Open s1234 check in parallel (CPU, native; no response)
#   sbatch $S agree     reproduction, then the new rows (READS THE RESPONSES, only aggregates in output)
set -euo pipefail
: "${SLURM_JOB_ID:?Slurm required}"
export EXPERIMENTS_NV=""
source "$PWD/experiments/env.sh"
cd "$FORMA_ROOT"
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
H=experiments/runs/evidence/posthoc/supp_fill/S52_human_agreement/hadg.py
echo "[hadg] $1 host=$(hostname) job=$SLURM_JOB_ID $(date -Is)"
case "$1" in
  embed)
    # one model per process (the hooks of eval_v3 are installed once), threads = CPU / 4
    pids=()
    for x in 1234 2345 3456 open; do
      if [[ $x == open ]]; then arg=(--seed 1234 --open); else arg=(--seed $x); fi
      DG_THREADS=$(( SLURM_CPUS_PER_TASK / 4 )) experiments/run.sh -u $H embed "${arg[@]}" \
        > "experiments/logs/hadg-embed-$x-$SLURM_JOB_ID.log" 2>&1 & pids+=($!)
    done
    rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done
    (( rc == 0 )) ;;
  agree)
    v3_work/unified_gt/run.sh -u $H agree ;;
  *) echo "unknown step: $1" >&2; exit 2 ;;
esac
echo "[hadg] OK $(date -Is)"
