#!/usr/bin/env bash
#SBATCH --job-name=forma-forma-cpu
#SBATCH --chdir=<local-path>
#SBATCH --output=<local-path>
#SBATCH --partition=<partition>
#SBATCH --nodelist=<host>
#SBATCH --gres=NONE
#SBATCH --cpus-per-task=16
#SBATCH --hint=nomultithread
#SBATCH --mem=32G
#SBATCH --time=03:30:00
#SBATCH --requeue
# MEASURED end-to-end cost of FORMA on CPU ONLY (forma_cpu.py, POST HOC): same node type and same meshes as the measurement
# with the GPU (job <job>) and of the fits (job <job>), 16 physical cores, NO GPU (--gres=NONE, container without --nv,
# CUDA_VISIBLE_DEVICES empty; forma_cpu.py stops if torch sees a GPU). dgcnn and dn one after the other.
# A step whose cpu_<step>.json already exists in --out is skipped (resume after preemption with --requeue).
#   sbatch experiments/runs/evidence/posthoc/cost_e2e/forma_cpu.sbatch                         (10,000 meshes, Xeon <host>)
#   sbatch --qos=<qos> --requeue --nodelist=<host> --time=02:00:00 \
#     experiments/runs/evidence/posthoc/cost_e2e/forma_cpu.sbatch        (variant of 30/10, EPYC 7302: job <job>; an internal note, not included)
#   FC_STEPS=seeds DG_E2E_N=500 sbatch --qos=<qos> --nodelist=<free node> --time=00:30:00 ...   (seeds only)
#   DG_E2E_N=40 FC_OUT=<dir> sbatch -p <partition> --qos=<qos> --nodelist=<free node> \
#     --time=00:30:00 experiments/runs/evidence/posthoc/cost_e2e/forma_cpu.sbatch               (trial, 80 meshes)
set -euo pipefail
export EXPERIMENTS_NV="" CUDA_VISIBLE_DEVICES=""
source "${FORMA_ROOT:-$PWD}/experiments/env.sh"
cd "$FORMA_ROOT"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 UGT_THREADS=1
D=experiments/runs/evidence/posthoc/cost_e2e
O=(--out "${FC_OUT:-$D/cpu}")
state() {
  echo "[forma-cpu] $1 $(date +%T) load $(cut -d' ' -f1-3 /proc/loadavg); job cpus $(awk '/Cpus_allowed_list/ {print $2}' /proc/self/status); job gpus '${SLURM_JOB_GPUS:-}'"
  squeue -h -w "$(hostname -s)" -o "%i %u %j %C %b" || true
}
echo "[forma-cpu] host=$(hostname) job=${SLURM_JOB_ID:-none}"
lscpu | grep -E "Model name|Thread\(s\) per core" || true
WD="/tmp/forma_formacpu_${SLURM_JOB_ID:-manual}"
trap 'rm -rf "$WD"' EXIT
mkdir -p "$WD"
experiments/run.sh -u experiments/point_variants/dgcnn/e2e.py stage --work "$WD"        # the FORMA meshes, not timed
for s in ${FC_STEPS:-dgcnn dn}; do
  [[ -s "${O[1]}/cpu_$s.json" ]] && { echo "[forma-cpu] $s: cpu_$s.json already exists (resume after --requeue), skipped"; continue; }
  state "$s"
  experiments/run.sh -u $D/forma_cpu.py "$s" --work "$WD" "${O[@]}"
done
state fine
echo "[forma-cpu] OK $(date +%T)"
