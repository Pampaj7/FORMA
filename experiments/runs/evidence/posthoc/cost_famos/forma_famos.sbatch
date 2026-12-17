#!/usr/bin/env bash
#SBATCH --job-name=forma-forma-famos
#SBATCH --chdir=<local-path>
#SBATCH --output=<local-path>
#SBATCH --partition=<partition>
#SBATCH --nodelist=<host>
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=16
#SBATCH --hint=nomultithread
#SBATCH --mem=64G
#SBATCH --time=01:40:00
# FORMA end to end on the 150 FaMoS patches (forma_famos.py), same allocation and layout as the synthetic measurement
# (job <job>, e2e.sbatch: <host>, Xeon Platinum 8168, 16 physical cores, one V100, 64G, one process per step, steps in
# series). check (48.6 min) before every new number; stage not timed; r0 = warm-up,
# r1..r3 timed, each a new process per configuration; then the 10,000 synthetic meshes (DGCNN and DN Compact, one
# measurement each, ~45 min) for the same projection rule; report. Latents and patches only in /tmp of the job.
#   sbatch experiments/runs/evidence/posthoc/cost_famos/forma_famos.sbatch
#   FF_N=8 DG_E2E_N=10 FF_REPS=1 FF_OUT=<dir> sbatch --nodelist=<node> --gres=gpu:<type>:1 ...   (trial)
set -euo pipefail
export EXPERIMENTS_NV=""
source "${FORMA_ROOT:-$PWD}/experiments/env.sh"
cd "$FORMA_ROOT"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 UGT_THREADS=1
D=experiments/runs/evidence/posthoc/cost_famos
W="/tmp/forma_ffamos_${SLURM_JOB_ID:-manual}"
trap 'rm -rf "$W"' EXIT
mkdir -p "$W"
state() {  # load of the node and of the GPU, as e2e.sbatch
  echo "[ff] $1 $(date +%T) load $(cut -d' ' -f1-3 /proc/loadavg); cpus of the job $(awk '/Cpus_allowed_list/ {print $2}' /proc/self/status)"
  nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv,noheader || true
  squeue -h -w "$(hostname -s)" -o "%i %u %j %C %b" || true
}
echo "[ff] host=$(hostname) job=${SLURM_JOB_ID:-none}"
lscpu | grep -E "Model name|Thread\(s\) per core" || true
experiments/run.sh -u $D/forma_famos.py check
experiments/run.sh -u $D/forma_famos.py stage --work "$W"
for r in $(seq 0 "${FF_REPS:-3}"); do
  for c in dgcnn_compact dgcnn_open dn_open; do
    state "$c r$r"
    if [[ $c == dn_* ]]; then
      EXPERIMENTS_NV=--nv VENV="$FORMA_ROOT/.venv_e10" experiments/run.sh -u $D/forma_famos.py run --config $c --work "$W" --out "$W/r$r/$c"
    else
      EXPERIMENTS_NV=--nv experiments/run.sh -u $D/forma_famos.py run --config $c --work "$W" --out "$W/r$r/$c"
    fi
  done
done
for c in dgcnn_compact dn_compact; do      # 10,000 synthetic meshes, one measurement per configuration as <job>
  state "$c sintetiche"
  if [[ $c == dn_* ]]; then
    EXPERIMENTS_NV=--nv VENV="$FORMA_ROOT/.venv_e10" experiments/run.sh -u $D/forma_famos.py run --set synth --config $c --work "$W/synth" --out "$W/synth_run/$c"
  else
    EXPERIMENTS_NV=--nv experiments/run.sh -u $D/forma_famos.py run --set synth --config $c --work "$W/synth" --out "$W/synth_run/$c"
  fi
done
state fine
experiments/run.sh -u $D/forma_famos.py report --work "$W" ${FF_OUT:+--out "$FF_OUT"}
echo "[ff] OK $(date +%T)"
