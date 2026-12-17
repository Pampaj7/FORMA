#!/usr/bin/env bash
# Evaluation of the loss ablation (PLAN.md sec. 4-5 and amendment of 30/10), to launch at the end of training. One line:
#   experiments/runs/ablation_loss/eval.sh all [run...]     per run: embed + c (dev_eval.sbatch, GPU ABL_EVAL_GPU) and score (CPU);
#                                                    then abl_eval.py xd on all (CPU) and ONE delta call on A0-A3 (CPU)
#   experiments/runs/ablation_loss/eval.sh a4                the same for the A4 runs, with its own separate delta call
#                                                    (delta_A4_e040): the CIs of A1-A3 do not depend on A4
# Single steps: eval.sh embed [run...] | xd [dep] | delta [dep]. Default runs: the 12 of the first wave. A run without
# epoch040_ema.pth is not evaluated (PLAN.md sec. 6) and this is reported; the other criteria of sec. 6 (non-finite losses, GPU,
# resumes, non-finite embeddings) are applied by abl_eval.py in xd and delta, with the cause. delta always receives the 3 seeds and
# pairs each arm with A0 on the seeds valid for both. all and a4 exit with rc 1 if arm trainings are still in the queue
# (including orphan continuations in DependencyNeverSatisfied: scancel by hand). Dependencies: score afterok on its embed (cancelled
# if the embed fails), xd afterany on all scores (a failed embed does not stop the other arms), delta afterok on xd.
# All jobs in <qos> with --requeue (short, restartable jobs); CPU outside <host> and the V100s (CPUs all
# allocated).
set -euo pipefail
cd "$(dirname "$0")/../../.."
ROOT="${ABL_ROOT:-$PWD/experiments/runs/ablation_loss}"          # ABL_ROOT: only for tests
EP=040
GPU="${ABL_EVAL_GPU:-t4}"                  # a single GPU type for the embeddings of all runs
X=(-p "<partition>" --qos="<qos>" --requeue --parsable --kill-on-invalid-dep=yes)
CPUX=(--gres=NONE --exclude="<host>","<host>","<host>")
SEEDS=(1234 2345 3456)
run_of() { [[ $2 == 1234 ]] && echo "$1" || echo "${1}_s$2"; }
runs_of() { local a s; for a in "$@"; do for s in "${SEEDS[@]}"; do run_of "$a" "$s"; done; done; }
ready() {    # run with the e040 EMA checkpoint
  compgen -G "$ROOT/$1/runs/v3_*/checkpoints/epoch${EP}_ema.pth" > /dev/null
}
embed() {    # run... -> ids of the score jobs, separated by ':'
  local deps="" r J J2
  for r in "$@"; do
    ready "$r" || { echo "$r: no epoch${EP}_ema.pth, not evaluated (PLAN.md sec. 6)" >&2; continue; }
    # T4 in <qos>: measured 65 min (dry run by the internal review on A0_s2345, with one 10-min retried attempt)
    J=$(SP_ROOT="$ROOT" SP_GROUP=loss SP_STEP=embed SP_SIZE="$r" SP_EPOCHS="$EP" sbatch "${X[@]}" --gres=gpu:$GPU:1 \
        -c 8 --mem=32G --time=02:00:00 -J "abl-embed-$r" experiments/scaling_pilot/dev_eval.sbatch)
    J2=$(SP_ROOT="$ROOT" SP_GROUP=loss SP_STEP=score SP_SIZE="$r" SP_EPOCHS="$EP" sbatch "${X[@]}" "${CPUX[@]}" \
         --dependency=afterok:$J -c 32 --mem=64G --time=02:00:00 -J "abl-score-$r" experiments/scaling_pilot/dev_eval.sbatch)
    echo "$r: embed $J, score $J2" >&2
    deps+="${deps:+:}$J2"
  done
  echo "$deps"
}
xd() {       # [afterany dependency] runs
  local dep="$1"; shift
  local runs; runs=$(printf '%s\n' "$@" | while read -r r; do ready "$r" && echo "$r"; done | paste -sd,)
  [[ -n "$runs" ]] || { echo "no run ready among: $*" >&2; return 1; }
  sbatch "${X[@]}" "${CPUX[@]}" ${dep:+--dependency=afterany:$dep} -c 32 --mem=128G --time=06:00:00 -J abl-xd \
    -o "experiments/logs/%x-%j.out" --wrap "cd $PWD && UGT_THREADS=1 EXPERIMENTS_NV= v3_work/unified_gt/run.sh -u \
    experiments/runs/ablation_loss/abl_eval.py xd --root $ROOT --runs $runs --epoch $EP --control --workers 32"
}
delta() {    # [dependency] arms output: one call, always the 3 seeds (a failed run or one without checkpoint exits with the cause)
  sbatch "${X[@]}" "${CPUX[@]}" ${1:+--dependency=afterok:$1} -c 4 --mem=16G --time=00:30:00 -J abl-delta \
    -o "experiments/logs/%x-%j.out" --wrap "cd $PWD && EXPERIMENTS_NV= v3_work/unified_gt/run.sh -u experiments/runs/ablation_loss/abl_eval.py \
    delta --root $ROOT --arms $2 --ref A0 --seeds $(IFS=,; echo "${SEEDS[*]}") --epoch $EP --out $ROOT/results/$3"
}
MAIN=A2,A1,A3                              # the final call of the first wave: always this one, never with A4
MODE="${1:?all | a4 | embed | xd | delta}"; shift || true
case "$MODE" in
  all|a4)
    # no evaluation while arm trainings are still in the queue, orphan continuations included (PLAN.md:208-209)
    P='^forma-sp-run-lossA[0-3]-'; [[ $MODE == a4 ]] && P='^forma-sp-run-lossA4-'
    Q=$(squeue -u "$USER" -h -o "%i %j %T %r" | awk -v p="$P" '$2 ~ p') || { echo "squeue failed" >&2; exit 1; }
    if [[ -n "$Q" ]]; then
      printf '%s\n' "arm trainings still in the queue: wait for the end; orphan continuations" \
        "(DependencyNeverSatisfied) must be cancelled by hand with scancel (PLAN.md:208-209)" "$Q" >&2
      exit 1
    fi
    if [[ $MODE == a4 ]]; then ARMS=A4 OUT=delta_A4_e$EP; mapfile -t RUNS < <(runs_of A4)
    else ARMS=$MAIN OUT=delta_e$EP; RUNS=("$@"); (( ${#RUNS[@]} )) || mapfile -t RUNS < <(runs_of A0 ${MAIN//,/ }); fi
    D=$(embed "${RUNS[@]}")
    J3=$(xd "$D" "${RUNS[@]}")
    J4=$(delta "$J3" "$ARMS" "$OUT")
    echo "xd $J3 (after $D), delta $J4 -> $ROOT/results/$OUT.{csv,md,json,tex}" ;;
  embed) RUNS=("$@"); (( ${#RUNS[@]} )) || mapfile -t RUNS < <(runs_of A0 ${MAIN//,/ }); embed "${RUNS[@]}" ;;
  xd) mapfile -t RUNS < <(runs_of A0 ${MAIN//,/ }); echo "xd $(xd "${1:-}" "${RUNS[@]}")" ;;
  delta) echo "delta $(delta "${1:-}" "$MAIN" "delta_e$EP")" ;;
  *) echo "mode $MODE (all | a4 | embed | xd | delta)" >&2; exit 2 ;;
esac
