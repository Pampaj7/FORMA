#!/usr/bin/env bash
#SBATCH --job-name=gf-ct
#SBATCH --chdir=<local-path>
#SBATCH --output=<local-path>
#SBATCH --partition=<partition>
#SBATCH --qos=<qos>
#SBATCH --requeue
#SBATCH --gres=NONE
#SBATCH --exclude=<host>
# Cross-template of FORMA-DGCNN and FORMA-DGCNN-Open for App. xtemplate_* and rankstab_xt (gf_ct.py; POST HOC /
# descriptive): CPU only, only encoding of existing checkpoints; READS THE GT (eval, rs). Every step writes at the end
# (now: rows resumable by ct_pairs.py), so a requeue restarts without damage.
#
#   sbatch -c 32 --mem=64G --time=02:00:00 gf_ct.sbatch ctfull <Open seed>     full-patch embeddings (ct_cpu.py)
#   sbatch -c 16 --mem=32G --time=00:30:00 gf_ct.sbatch nowcheck
#   sbatch -c 32 --mem=64G --time=03:00:00 gf_ct.sbatch now <source>
#   sbatch -c 32 --mem=128G --time=03:00:00 gf_ct.sbatch eval <source> <common|full>
#   sbatch -c 32 --mem=128G --time=02:00:00 gf_ct.sbatch rs
#   sbatch -c 2 --mem=16G --time=00:20:00 gf_ct.sbatch report
set -euo pipefail
: "${SLURM_JOB_ID:?Slurm required}"
source "$PWD/experiments/env.sh"
export EXPERIMENTS_NV= CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
D=experiments/runs/evidence/posthoc/gapfill/xtemplate
W="${SLURM_CPUS_PER_TASK:-8}"
declare -A RUN=([1234]=experiments/runs/massive_release/release_open_dgcnn_geom [2345]=experiments/runs/massive_release/release_open_dgcnn_geom_s2345)
echo "[gf-ct] job=$SLURM_JOB_ID $* host=$(hostname) cpus=$W $(date -Is)"
t0=$(date +%s)
run() { UGT_THREADS=1 v3_work/unified_gt/run.sh -u "$@"; }
case "$1" in
  ctfull)
    cal="${RUN[$2]:?seme Open: 1234 | 2345}/dev_eval_native/calib_e230.json"
    ck="$(sed -n 's/^ *"checkpoint": "\(.*\)",$/\1/p' "$cal" | head -1)"
    [[ -f "$ck" ]] || { echo "checkpoint missing: $ck" >&2; exit 2; }
    for s in hifi3d facescape faceverse; do
      run experiments/backbone_ablation/cpu/ct_cpu.py --ckpt "$ck" --calib "$cal" --label "dgcnnopen_s$2" --source "$s" \
        --workers "$W" --out "$D/ct_full/s$2/$s" --sampling native --variants full
    done ;;
  nowcheck|rs|report) run $D/gf_ct.py "$1" --workers "$W" ;;
  now) run $D/gf_ct.py now --source "$2" --workers "$W" ;;
  eval) run $D/gf_ct.py eval --source "$2" --variant "$3" --workers "$W" ;;
  *) echo "step: ctfull <seed> | nowcheck | now <source> | eval <source> <variant> | rs | report" >&2; exit 2 ;;
esac
echo "[gf-ct] OK $* in $(( $(date +%s) - t0 ))s"
