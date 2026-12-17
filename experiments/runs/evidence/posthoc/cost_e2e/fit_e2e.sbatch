#!/usr/bin/env bash
#SBATCH --job-name=forma-fit-e2e
#SBATCH --chdir=<local-path>
#SBATCH --output=<local-path>
#SBATCH --partition=<partition>
#SBATCH --nodelist=<host>
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=16
#SBATCH --hint=nomultithread
#SBATCH --mem=64G
#SBATCH --time=06:00:00
# MEASURED end-to-end cost of the fits (fit_e2e.py): same node, same 16 physical cores and same meshes as the FORMA
# measurement (job <job>, e2e.sbatch; the V100 is not used, it is there for the same allocation). Configurations one
# after the other in the same allocation, never overlapping; node load recorded before each one, as in e2e.sbatch.
#   sbatch [--exclusive] experiments/runs/evidence/posthoc/cost_e2e/fit_e2e.sbatch     (synth, 10,000 meshes, 4 configs: job
#                                                                              <job> took 3 h 28 min)
#   DG_E2E_N=80 FE_OUT=<dir> sbatch --time=00:45:00 experiments/runs/evidence/posthoc/cost_e2e/fit_e2e.sbatch   (trial, 160 meshes)
#   DG_E2E_N=400 FE_OUT=experiments/runs/evidence/posthoc/cost_e2e/cpu/fit_a40 sbatch --qos=<qos> --requeue \
#     --nodelist=<host> --gres=NONE --mem=32G --time=01:30:00 ...   (WITHOUT GPU, 800 meshes, EPYC 7302: job <job>,
#                                                                              same node as forma_cpu dn; an internal note, not included)
#   FE_SET=famos FE_CONFIGS="gnm:vb flame2023:vb" sbatch --time=00:30:00 ...   (FaMoS TEST, 150 scans;
#                                                                              FE_ARGS="--n 16": trial)
set -euo pipefail
export EXPERIMENTS_NV=""
source "${FORMA_ROOT:-$PWD}/experiments/env.sh"
cd "$FORMA_ROOT"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 UGT_THREADS=1
D=experiments/runs/evidence/posthoc/cost_e2e
SET="${FE_SET:-synth}"
CONFIGS="${FE_CONFIGS:-gnm:vb flame2023:vb gnm:std flame2023:std}"
O=(--out "${FE_OUT:-$D/$SET}")
state() {
  echo "[fit-e2e] $1 $(date +%T) load $(cut -d' ' -f1-3 /proc/loadavg); job cpus $(awk '/Cpus_allowed_list/ {print $2}' /proc/self/status)"
  squeue -h -w "$(hostname -s)" -o "%i %u %j %C %b" || true
}
echo "[fit-e2e] host=$(hostname) job=${SLURM_JOB_ID:-none} set=$SET configs=$CONFIGS"
lscpu | grep -E "Model name|Thread\(s\) per core" || true
WA=()
if [[ "$SET" == synth ]]; then
  WD="/tmp/forma_fite2e_${SLURM_JOB_ID:-manual}"
  trap 'rm -rf "$WD"' EXIT
  mkdir -p "$WD"
  experiments/run.sh -u experiments/point_variants/dgcnn/e2e.py stage --work "$WD"      # the FORMA meshes, not timed
  WA=(--work "$WD")
fi
for c in $CONFIGS; do
  state "$c"
  v3_work/unified_gt/run.sh -u $D/fit_e2e.py --set "$SET" --model "${c%%:*}" --variant "${c##*:}" "${WA[@]}" "${O[@]}" ${FE_ARGS:-}
done
state fine
echo "[fit-e2e] OK $(date +%T)"
