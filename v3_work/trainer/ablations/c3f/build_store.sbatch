#!/usr/bin/env bash
#SBATCH --job-name=forma-v3-store-c3f
#SBATCH --chdir=<local-path>
#SBATCH --output=<local-path>
#SBATCH --error=<local-path>
#SBATCH --open-mode=append
#SBATCH --partition=<partition>
#SBATCH --qos=<qos>
#SBATCH --requeue
#SBATCH --nodelist=<host>
#SBATCH --cpus-per-task=224
#SBATCH --mem=220G
#SBATCH --time=10:00:00
#
# mmap store of the operators of the E1 C3F cell (5,793 training identities + online eval), ONCE, on the local
# disk of <host> (/tmp is the md0 disk, not RAM): all arms read it, one copy in the page cache.
# Pre-pass with the vectorized build_grad of E9 (prepass_v3.py). Restartable. decision, 8 October.
# Estimates measured on 8 October: operators ~0.52 TB, store ~0.5 TB (md0 has 1.5 TB free); evecs in the loader layout.
set -euo pipefail
source "${FORMA_ROOT:-$PWD}/experiments/env.sh"
cd "$FORMA_ROOT"
export EXPERIMENTS_NV=
C="$EXPERIMENTS_RUNS/evidence/trainer_v3/ablations/c3f"
STORE="${FORMA_V3_STORE:-/tmp/forma_v3_store_c3f}"
echo "[store-c3f] $(date +%T) host=$(hostname) restart=${SLURM_RESTART_COUNT:-0} -> $STORE"
mkdir -p "$(dirname "$STORE")" && df -h "$(dirname "$STORE")"     # FORMA_V3_STORE on <local-raid> of the V100s (backbone ablation)
"$EXPERIMENTS_DIR/run.sh" v3_work/trainer/tools/build_store.py --spec "$C/spec.json" --split "$C/split.json" --out "$STORE" \
  --prepass-proc 216 --workers 64 --shards 64 --verify 200 --tolerate 50 2>&1 | grep --line-buffered -v "Warning\|sparse.FloatTensor"
du -sh "$STORE" && df -h /tmp
