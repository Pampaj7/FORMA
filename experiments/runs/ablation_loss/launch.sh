#!/usr/bin/env bash
# Loss ablation (PLAN.md next to this file): arms A0-A4 on the recipe of pilot S (experiments/scaling_pilot/launch.sh run S:
# 40,000 steps, open_core, no crop, DiffusionNet 128 x 4, factorized head), CPU-ONLY producers, 16 CPUs and 48G, a
# single GPU type for all (ABL_GPU, default t4), shared frozen code ($ROOT/code, made at the first launch from a clean
# tree, the same for smoke and run). An arm = the launch line of S plus its trainer flags (STREAM_TRAIN_ARGS
# of massive_node.sh).
#   experiments/runs/ablation_loss/launch.sh args <A0..A6>               the arm's flags (read by test_loss_arms.py)
#   experiments/runs/ablation_loss/launch.sh smoke <A0..A4> [steps]      smoke (200 steps, 100 per epoch, online eval and EMA every
#                                                                100, held-out watchdog) -> $ROOT/smoke/<arm>
#   experiments/runs/ablation_loss/launch.sh run <A0..A4|all> [seeds]    training, default seeds 1234 2345 3456
#   experiments/runs/ablation_loss/launch.sh continue <run> <job>        continuation from last.pth if <job> does not end well
# ABL_QOS (normal), ABL_TIME (30 h: runs on T4 measured at 20.3-25.8 h). A5 and A6 are outside the plan (decision of 29/10):
# they stay here only as definitions tested by test_loss_arms.py.
set -euo pipefail
cd "$(dirname "$0")/../../.."
ROOT="$PWD/experiments/runs/ablation_loss"
C3F="$PWD/experiments/runs/evidence/trainer_v3/ablations/c3f"
CODE="$ROOT/code"
args_of() {
  case "$1" in
    A0) echo "" ;;                         # full recipe
    A1) echo "--lambda_rank 0" ;;          # without L_R (subjects and meshes)
    A2) echo "--lambda-stress 0" ;;        # without L_S (subjects and meshes), ranking stays
    A3) echo "--no-use_id_loss" ;;         # without L_id
    A4) echo "--lambda_mesh 0" ;;          # without L_S^mesh and L_R^mesh
    A5) echo "--scale-aug=" ;;             # outside the plan: without scale augmentation (a_m = 1)
    # outside the plan: a single embedding, standard head on GT-FR in mm (= STREAM_ARM=ctrlfr of massive_node.sh)
    A6) echo "--head embed --stream-gt fr --dist_npz=$C3F/gt_frcal.npz --gt-scale 1.0 --size-table= --scale-aug=" ;;
    *) echo "arm $1 (A0..A6)" >&2; return 2 ;;
  esac
}
snapshot() {   # the frozen copy from a clean tree, on a node (no computation on the frontend; V100 without free CPUs)
  [[ -d "$CODE" ]] && return 0
  git diff --quiet HEAD -- v3_work experiments/scaling_pilot || { echo "tree not clean: commit before $CODE" >&2; exit 2; }
  srun -n 1 -p "<partition>" --gres=NONE --exclude="<host>","<host>","<host>" -c 2 --mem=2G --time=00:20:00 \
    python3 v3_work/stream/slurm/code_snapshot.py make "$PWD" "$CODE"
}
unset STREAM_GPU_PRODUCER STREAM_GPU_RATE STREAM_GPU_HYBRID STREAM_GPU_CACHE_GIB     # CPU-only producers
case "${1:?args | smoke | run}" in
  args) args_of "${2:?arm}" ;;
  smoke)
    a="${2:?arm}"
    snapshot
    STREAM_TRAIN_ARGS="$(args_of "$a")" STREAM_OUT="$ROOT/smoke/$a" SP_GROUP="loss$a" SP_QOS="${ABL_QOS:-normal}" \
      SP_CODE="$CODE" SP_MEM=48G GPU_TYPE="${ABL_GPU:-t4}" CPU=16 experiments/scaling_pilot/launch.sh smoke S "${3:-200}" ;;
  run)
    ARMS="${2:?A0..A4 | all}"
    [[ "$ARMS" == all ]] && ARMS="A0 A2 A1 A3"      # first wave, in order of priority (PLAN.md); A4 separately
    snapshot
    for a in $ARMS; do
      TA="$(args_of "$a")"
      for s in ${3:-1234 2345 3456}; do
        N="$a"; [[ "$s" == 1234 ]] || N+="_s$s"
        STREAM_TRAIN_ARGS="$TA" STREAM_OUT="$ROOT/$N" SP_GROUP="loss$a" SP_QOS="${ABL_QOS:-normal}" SP_CODE="$CODE" \
          SP_SEED="$s" SP_MEM=48G GPU_TYPE="${ABL_GPU:-t4}" CPU=16 \
          experiments/scaling_pilot/launch.sh run S 40000 "${ABL_TIME:-1-06:00:00}"
      done
    done ;;
  continue)   # <run> <job>: continuation after a TIMEOUT or an error of the job (afternotok), same launch line,
              # mandatory resume from last.pth (SP_CONTINUE, STREAM_EXPECT_RESUME); PLAN.md sec. 6: a single resume
    N="${2:?run (e.g. A3_s2345)}" J="${3:?training job}"
    a="${N%_s*}" s=1234; [[ "$N" == *_s* ]] && s="${N##*_s}"
    STREAM_TRAIN_ARGS="$(args_of "$a")" STREAM_OUT="$ROOT/$N" SP_GROUP="loss$a" SP_QOS="${ABL_QOS:-normal}" SP_CODE="$CODE" \
      SP_SEED="$s" SP_MEM=48G GPU_TYPE="${ABL_GPU:-t4}" CPU=16 SP_CONTINUE=1 SP_DEPEND="afternotok:$J" \
      experiments/scaling_pilot/launch.sh run S 40000 "${ABL_TIME_CONT:-12:00:00}" ;;
  *) echo "mode $1 (args | smoke | run | continue)" >&2; exit 2 ;;
esac
