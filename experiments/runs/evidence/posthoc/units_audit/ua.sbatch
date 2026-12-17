#!/usr/bin/env bash
#SBATCH --job-name=forma-units-audit
#SBATCH --chdir=<local-path>
#SBATCH --output=<local-path>
#SBATCH --error=<local-path>
#SBATCH --partition=<partition>
#SBATCH --exclude=<host>
#SBATCH --gres=NONE
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#
# AUDIT OF UNITS AND SIZE (ua.py; POST HOC, DESCRIPTIVE). CPU.
#   sbatch --qos=<qos> --requeue experiments/runs/evidence/posthoc/units_audit/ua.sbatch anthro extra    # READS Ava-256 and FaMoS
#   sbatch --qos=<qos> --requeue experiments/runs/evidence/posthoc/units_audit/ua.sbatch embed_dg size report
set -euo pipefail
export EXPERIMENTS_NV=""
source "${FORMA_ROOT:-$PWD}/experiments/env.sh"
cd "$FORMA_ROOT"
D=experiments/runs/evidence/posthoc/units_audit
CODE="$(readlink -f experiments/runs/massive_release/release_open_dgcnn_geom/code)"   # frozen copy of the DGCNN-Open code
echo "[ua] POST HOC host=$(hostname) job=${SLURM_JOB_ID:-none} steps=$* $(date +%T)"
for step in "$@"; do
  t0=$(date +%s)
  case "$step" in
    embed_dg) FORMA_ROOT="$PWD" "$CODE/experiments/run.sh" -u "$PWD/$D/ua.py" embed_dg ;;
    anthro|extra|size|report) experiments/run.sh -u $D/ua.py "$step" ;;
    *) echo "step $step" >&2; exit 2 ;;
  esac
  echo "[ua] $step OK in $(( $(date +%s) - t0 ))s"
done
