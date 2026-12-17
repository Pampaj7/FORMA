#!/usr/bin/env bash
#SBATCH --job-name=xd-dgcnn
#SBATCH --chdir=<local-path>
#SBATCH --output=<local-path>
#SBATCH --gres=NONE
#SBATCH --exclude=<host>
# FORMA-DGCNN and FORMA-DGCNN-Open in "Changing the mesh" (xdisc_dgcnn.py; POST HOC / descriptive): CPU only, only encoding
# of existing checkpoints; READS THE GT (xdisc, rs, ctall). Every step writes only at the end: a requeue restarts from scratch.
#
#   sbatch -p <partition> --qos=<qos> --requeue -c 32 --mem=160G --time=03:00:00 xdisc_dgcnn.sbatch xdisc
#   sbatch -p <partition> --qos=<qos> --requeue -c 32 --mem=160G --time=02:00:00 xdisc_dgcnn.sbatch rs
#   sbatch -p <partition> --qos=<qos> --requeue -c 16 --mem=64G --time=02:00:00 xdisc_dgcnn.sbatch ct <Open seed>
#   sbatch -p <partition> --qos=<qos> --requeue -c 16 --mem=96G --time=03:00:00 \
#       --dependency=afterok:<ct 1234>:<ct 2345> xdisc_dgcnn.sbatch ctall
#   sbatch -p <partition> --qos=<qos> --requeue -c 32 --mem=96G --time=02:00:00 xdisc_dgcnn.sbatch ctopen
#   sbatch -p <partition> --qos=<qos> --requeue -c 2 --mem=16G --time=00:20:00 \
#       --dependency=afterok:<xdisc>:<rs>:<ctall>:<ctopen> xdisc_dgcnn.sbatch report
# ct: check of the encoding (ctctl), then ct_cpu.py unchanged (native sampling, variant common, templates seen
# by the Compact recipe = the pairs of FORMA-Compact), checkpoint and c of <run>/dev_eval_native/calib_e230.json.
set -euo pipefail
: "${SLURM_JOB_ID:?Slurm required}"
source "$PWD/experiments/env.sh"
export EXPERIMENTS_NV= CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
D=experiments/runs/evidence/posthoc/xdisc_dgcnn
W="${SLURM_CPUS_PER_TASK:-8}"
declare -A RUN=([1234]=experiments/runs/massive_release/release_open_dgcnn_geom [2345]=experiments/runs/massive_release/release_open_dgcnn_geom_s2345)
echo "[xd-dgcnn] job=$SLURM_JOB_ID $* host=$(hostname) cpus=$W $(date -Is)"
t0=$(date +%s)
case "$1" in
  xdisc|rs|ctall|ctopen|report)
    UGT_THREADS=1 v3_work/unified_gt/run.sh -u $D/xdisc_dgcnn.py "$1" --workers "$W" ;;
  ct)
    cal="${RUN[$2]:?seme Open: 1234 | 2345}/dev_eval_native/calib_e230.json"
    ck="$(sed -n 's/^ *"checkpoint": "\(.*\)",$/\1/p' "$cal" | head -1)"
    [[ -f "$ck" ]] || { echo "checkpoint missing: $ck" >&2; exit 2; }
    UGT_THREADS=1 v3_work/unified_gt/run.sh -u $D/xdisc_dgcnn.py ctctl --seed "$2" --workers "$W"
    for s in hifi3d facescape faceverse; do
      UGT_THREADS=1 v3_work/unified_gt/run.sh -u experiments/backbone_ablation/cpu/ct_cpu.py --ckpt "$ck" --calib "$cal" \
        --label "dgcnnopen_s$2" --source "$s" --workers "$W" --out "$D/ct/s$2/$s" --sampling native --variants common
    done ;;
  *) echo "step: xdisc | rs | ct <seed> | ctall | ctopen | report" >&2; exit 2 ;;
esac
echo "[xd-dgcnn] OK $1 in $(( $(date +%s) - t0 ))s"
