#!/usr/bin/env bash
# Backbone ablation (README.md next to this file): DiffusionNet S, DGCNN and PointNet (v3_work/trainer/point_v3.py) with the
# S recipe (experiments/scaling_pilot/launch.sh), 40,000 steps, CPU-ONLY producers, 16 CPUs and 48G, same GPU type (BB_GPU),
# QoS <qos> with --requeue (authorized), ALL with the same frozen code (experiments/runs/backbone_ablation/code)
# and compared ONLY among themselves (S too is rerun here).
#   experiments/backbone_ablation/bb_ablation.sh smoke <S|dgcnn|pointnet>       200 steps -> experiments/runs/backbone_ablation/smoke/<arm>
#   experiments/backbone_ablation/bb_ablation.sh run <S|dgcnn|pointnet|all> [steps] [time]     seeds 1234 and 2345
#     -> experiments/runs/backbone_ablation/<arm>[_s2345]; for each run, as dependencies (afterany: the ring cleanup can
#        close a finished run as FAILED, smoke <job>; an incomplete run makes the evaluations fail, and they are relaunched):
#        standard dev (dev_eval.sbatch embed + score, checkpoints 8k-40k), cross-template (ct_ckpt.py on epoch 040,
#        common support and whole patch) and cross-discretization (ivs.py --bench xdisc, checkpoints 8k-40k)
#   experiments/backbone_ablation/bb_ablation.sh eval <run> [dependency]          (a run resumed in a new job: by hand)
#     BB_EPOCHS="040": only those epochs (dev and ivs); BB_DEP=afterok: dependency on the training (default afterany)
# Ablation v2 (PLAN_v2.md; commands in launch_v2.sh): arms dgcnn_pure, pointnet_pure, S_nodiff, S_nograd (smoke and run
# as above); BB_SEEDS (default "1234 2345") and BB_CODE (frozen copy, default $ROOT/code) for the seeds and the code.
set -euo pipefail
cd "$(dirname "$0")/../.."
ROOT="$PWD/experiments/runs/backbone_ablation"
EVD="$PWD/experiments/runs/evidence/backbone_ablation"
CODE="${BB_CODE:-$ROOT/code}"
GPU="${BB_GPU:-a10}"
EP_ALL="${BB_EPOCHS:-008 016 024 032 040}"
# CPU-ONLY producers (decision, 22 October): the GPU data path is under diagnosis (check of the residual of
# gpu_eig.eig_bk32), and with the hybrid at auto rate the reuse depended on the trainer speed (A10 smoke: S 2.16,
# dgcnn 3.55, pointnet 3.40). With CPU producers only, all arms are data-limited at the same rate.
unset STREAM_GPU_PRODUCER STREAM_GPU_RATE STREAM_GPU_HYBRID STREAM_GPU_CACHE_GIB
evals() {   # run [training job]
  # --kill-on-invalid-dep: if the previous step fails the dependents leave the queue (they do not stay DependencyNeverSatisfied)
  local N="$1" DEP="${2:+--dependency=${BB_DEP:-afterany}:$2}" K=--kill-on-invalid-dep=yes RUN J J2 J3 J4
  RUN="$ROOT/$N"
  J=$(SP_ROOT="$ROOT" SP_GROUP=bb SP_STEP=embed SP_SIZE="$N" SP_EPOCHS="$EP_ALL" sbatch --parsable $DEP $K --qos="<qos>" \
      --requeue --gres=gpu:$GPU:1 --mem=96G --time=06:00:00 experiments/scaling_pilot/dev_eval.sbatch)
  J2=$(SP_ROOT="$ROOT" SP_GROUP=bb SP_STEP=score SP_SIZE="$N" SP_EPOCHS="$EP_ALL" sbatch --parsable --dependency=afterok:$J $K \
       --qos="<qos>" --requeue -c 32 --mem=128G --time=03:00:00 experiments/scaling_pilot/dev_eval.sbatch)
  # the checkpoint is resolved when the job starts (unquoted glob in ct.sbatch)
  J3=$(CT_SCRIPT=ct_ckpt.py CT_ARGS="--ckpt $RUN/runs/v3_*/checkpoints/epoch040_ema.pth --label bb_${N}_e040 \
       --calib $RUN/dev_eval/calib_e040.json --seen gnm,ict,flame2023 --workers 64 --out $EVD/ct/$N" sbatch --parsable \
       --dependency=afterok:$J $K --qos="<qos>" --requeue -c 64 --mem=200G --time=04:00:00 experiments/cross_template/ct.sbatch)
  J4=$(IVS_MODEL="bb_$N" IVS_EPOCH="$(for e in $EP_ALL; do echo $((10#$e)); done | xargs)" IVS_ARGS="--run-dir $RUN --seen gnm,ict,flame2023 --out $EVD/ivs --bench xdisc" \
       sbatch --parsable $DEP $K --qos="<qos>" --requeue --time=06:00:00 experiments/invariance_vs_steps/ivs.sbatch)
  echo "  $N: dev embed $J, score $J2, cross-template $J3, cross-discretization $J4"
}
MODE="${1:?smoke | run | eval}"
case "$MODE" in
  eval) evals "${2:?run}" "${3:-}"; exit 0 ;;
  smoke)
    A="${2:?S | dgcnn | pointnet | dgcnn_pure | pointnet_pure | S_nodiff | S_identity | S_nograd}"
    STREAM_OUT="$ROOT/smoke/$A" SP_GROUP=bb SP_QOS="<qos>" SP_MEM="${SP_MEM:-48G}" GPU_TYPE="$GPU" CPU=16 SP_CODE="${BB_CODE:-}" \
      experiments/scaling_pilot/launch.sh smoke "$A" "${3:-200}"
    exit 0 ;;
  run) ;;
  *) echo "mode $MODE (smoke | run | eval)" >&2; exit 2 ;;
esac
ARM="${2:?S | dgcnn | pointnet | dgcnn_pure | pointnet_pure | S_nodiff | S_identity | S_nograd | all}" T="${3:-40000}" TIME="${4:-2-00:00:00}"
[[ -d "$CODE" ]] || python3 v3_work/stream/slurm/code_snapshot.py make "$PWD" "$CODE"
for a in $([[ "$ARM" == all ]] && echo S dgcnn pointnet || echo "$ARM"); do
  for s in ${BB_SEEDS:-1234 2345}; do
    N="$a"; [[ "$s" == 1234 ]] || N+="_s$s"
    out=$(STREAM_OUT="$ROOT/$N" SP_GROUP=bb SP_QOS="<qos>" SP_CODE="$CODE" SP_SEED="$s" SP_MEM=48G GPU_TYPE="$GPU" \
          CPU=16 experiments/scaling_pilot/launch.sh run "$a" "$T" "$TIME")
    echo "$out"
    evals "$N" "$(sed -n 's/^job \([0-9]*\) .*/\1/p' <<< "$out")"
  done
done
