#!/usr/bin/env bash
# Launch of the model to be released (design notes (not included)) with massive.sbatch: ONE launch line for smoke and run.
#   experiments/massive/launch.sh smoke <gpu> <n> [steps]      short trial on 1 node (e.g. smoke l40s 2 600; a10 to test the code)
#   experiments/massive/launch.sh main  <nodes> <gpus per node> <steps> <time>
#   experiments/massive/launch.sh a100  <gpu> <steps> <time>    ONE <host> node, -p <partition> --qos=<qos>
#       (preemptible: --requeue + resume from last.pth; for long secondary
#       restartable runs; the model to be released is not the paper run) -> experiments/runs/massive_release/main_a100
#   experiments/massive/launch.sh a10   <gpu> <steps> <time>    ONE A10 node, <partition>, the default QoS
#   continuation after a TIMEOUT: STREAM_OUT=<the same directory> experiments/massive/launch.sh <same mode and arguments>
# Recipe (declared in design notes (not included)): factorized head, GT-SR + log S (E12), k_eig 128, lr 1e-4 constant with
# decay to 1e-5 at 90% of the steps, EMA 0.999, 5 identities x 6 views per rank, single-domain batches with equal steps
# across the 8 domains, expression share 0.5, 6 discretizations without replacement (crop included), no
# rotation at every use, no mm_aug. Sources: release preset (sources.SOURCE_PRESETS), FaMoS without the held-out people.
# L40S: the default QoS. A100 (a100 mode): <qos> only by decision on 13 October. At most 8 GPUs.
set -euo pipefail
cd "$(dirname "$0")/../.."
MODE="${1:?smoke | main | a100}"
# RELEASE_SET=open: the open-core model (design notes (not included)): only GNM, ICT, FLAME 2023 Open (sources open_core),
# without --release (no test 3DMM, no FaMoS), held-out restricted to those domains, run dir release_open
SET="${RELEASE_SET:-full}"
case "$SET" in
  full) export STREAM_SOURCES=release STREAM_RELEASE=1; NAME=forma-massive-release; SUB=main ;;
  open) export STREAM_SOURCES=open_core STREAM_RELEASE=0 STREAM_STEP_JSONL=1 STREAM_HELDOUT_DOMAINS=gnm,ict,flame2023
        NAME=forma-massive-release-open; SUB=release_open ;;
  *) echo "RELEASE_SET=$SET (full | open)" >&2; exit 2 ;;
esac
export STREAM_ARM=factorized STREAM_RECIPE=c3m STREAM_EXPR_FRAC=0.5
export STREAM_ROT=0 STREAM_LABEL_DRAW=perm STREAM_K=128 STREAM_SEED=1234
export STREAM_HELDOUT="${STREAM_HELDOUT:-$PWD/datasets/MASSIVE_HELDOUT}"
[[ -f "$STREAM_HELDOUT/heldout.json" ]] || { echo "missing $STREAM_HELDOUT/heldout.json (experiments/massive/heldout.sbatch)" >&2; exit 2; }
COMMON=(-p "<partition>" --ntasks-per-node=1 --cpus-per-gpu=16 --requeue)
case "$MODE" in
  smoke)
    GPU="${2:?gpu}" N="${3:?n}" T="${4:-600}"
    export STREAM_STEPS="$T" STREAM_SPE=100 STREAM_SAVE_EVERY=1 STREAM_EVAL_EVERY=3 STREAM_CKPT_MIN=5
    export STREAM_LR_STEPS="$(( T * 9 / 10 )):1e-5"
    export STREAM_OUT="${STREAM_OUT:-$PWD/experiments/runs/massive_release/smoke_$(date +%m%d_%H%M)}"
    [[ "$GPU" == l40s ]] || export STREAM_TRAIN_CPUS_PER_RANK=4      # code trial on small GPUs
    sbatch -J forma-massive-rel-smoke "${COMMON[@]}" --nodes=1 --gpus-per-node="$GPU:$N" --mem-per-gpu=40G \
      --time=02:00:00 v3_work/stream/slurm/massive.sbatch ;;
  main)
    NN="${2:?nodes}" G="${3:?gpus per node}" T="${4:?steps}" TIME="${5:?time}"
    (( NN * G <= 8 )) || { echo "at most 8 GPUs for the massive run" >&2; exit 2; }
    export STREAM_STEPS="$T" STREAM_SPE=1000 STREAM_SAVE_EVERY=8 STREAM_CKPT_MIN=20
    export STREAM_LR_STEPS="$(( T * 9 / 10 )):1e-5"
    export STREAM_OUT="${STREAM_OUT:-$PWD/experiments/runs/massive_release/main}"
    sbatch -J forma-massive-release "${COMMON[@]}" --nodes="$NN" --gpus-per-node="l40s:$G" --mem-per-gpu=40G \
      --time="$TIME" v3_work/stream/slurm/massive.sbatch ;;
  a100)
    G="${2:?gpu}" T="${3:?steps}" TIME="${4:?time}"
    (( G <= 8 )) || { echo "at most 8 GPUs for the massive run" >&2; exit 2; }
    export STREAM_STEPS="$T" STREAM_SPE=1000 STREAM_SAVE_EVERY=8 STREAM_CKPT_MIN=20
    export STREAM_LR_STEPS="$(( T * 9 / 10 )):1e-5"
    export STREAM_OUT="${STREAM_OUT:-$PWD/experiments/runs/massive_release/${SUB}_a100}"
    [[ "$SET" == open ]] && STREAM_OUT="${STREAM_OUT%_a100}"
    # producers ~5 times slower per core on the EPYC 7742 (design notes (not included) 22.12): 32 CPUs per GPU (beyond that, Slurm rejects the request)
    sbatch -J "$NAME" -p "<partition>" --qos="<qos>" --ntasks-per-node=1 --cpus-per-gpu=32 --requeue \
      --nodes=1 --gpus-per-node="a100:$G" --mem-per-gpu=80G --time="$TIME" v3_work/stream/slurm/massive.sbatch ;;
  a10)
    # ONE A10 node, <partition>, the default QoS (not preemptible). Same variables as the a100 mode: a continuation
    # (STREAM_OUT=<run>) finds the same run dir again; with the same number of GPUs the global batch does not change
    G="${2:?gpu}" T="${3:?steps}" TIME="${4:?time}"
    (( G <= 4 )) || { echo "the A10 nodes have 4 GPUs" >&2; exit 2; }
    export STREAM_STEPS="$T" STREAM_SPE=1000 STREAM_SAVE_EVERY=8 STREAM_CKPT_MIN=20
    export STREAM_LR_STEPS="$(( T * 9 / 10 )):1e-5"
    export STREAM_OUT="${STREAM_OUT:-$PWD/experiments/runs/massive_release/${SUB}_a10}"
    [[ "$SET" == open ]] && STREAM_OUT="${STREAM_OUT%_a10}"
    # Slurm accepts at most 32 CPUs per job on these nodes (64 in total): 4 per rank (outside the run-dir hash,
    # train_v3.make_run_dir), the rest to the producers
    export STREAM_TRAIN_CPUS_PER_RANK="${STREAM_TRAIN_CPUS_PER_RANK:-4}"
    sbatch -J "$NAME" -p "<partition>" --ntasks-per-node=1 --cpus-per-gpu=$(( 32 / G )) --requeue \
      --nodes=1 --gpus-per-node="a10:$G" --mem-per-gpu=40G --time="$TIME" v3_work/stream/slurm/massive.sbatch ;;
  *) echo "mode $MODE (smoke | main | a100 | a10)" >&2; exit 2 ;;
esac
echo "STREAM_OUT=$STREAM_OUT"
