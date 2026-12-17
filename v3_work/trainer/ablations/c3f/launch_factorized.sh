#!/usr/bin/env bash
# C3F arms of the factorized mode (internal design note, not included), PREPARED AND NOT LAUNCHED:
# a protocol amendment (factorized versus robal comparison, rule) with its sha256 recorded is needed first.
# The store in /tmp/forma_v3_store_c3f (job <job>) no longer exists (the <host> epilogue cleaned /tmp when the
# keepers <job> and <job> ended): it is rebuilt with the same recipe (build_store.sbatch, ~2.6 h on 224 CPUs);
# both arms read the SAME new store, so factorized and robal have the same operators.
#   1. arm data (build_factorized_data.sbatch, CPU) and store, in parallel;
#   2. store keeper (keep_store.sbatch) on the two arms;
#   3. arms (FORMA_V3_FACT_ARMS, default "robal factorized") with their eval (eval_body.sh: factorized branch).
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)/experiments/env.sh"
D="$FORMA_ROOT/v3_work/trainer/ablations/c3f"
LOG="$EXPERIMENTS_RUNS/evidence/trainer_v3/ablations/c3f_jobs.txt"
C="$EXPERIMENTS_RUNS/evidence/trainer_v3/ablations/c3f"
DEP=""
if [[ ! -f "$C/scale_table.npz" || ! -f "$C/factorized/gt_shape.npz" ]]; then
  F=$("$EXPERIMENTS_DIR/submit.sh" "$D/build_factorized_data.sbatch" --parsable)
  DEP=":$F"
  echo "$(date +%F_%T) factorized data=$F" | tee -a "$LOG"
fi
S=$("$EXPERIMENTS_DIR/submit.sh" "$D/build_store.sbatch" --parsable)
echo "$(date +%F_%T) store=$S (rebuilt, same recipe as <job>)" | tee -a "$LOG"
TRAIN=()
for arm in ${FORMA_V3_FACT_ARMS:-robal factorized}; do
  T=$(FORMA_V3_ARM="$arm" "$EXPERIMENTS_DIR/submit.sh" "$D/train.sbatch" --dependency="afterok:$S$DEP" --kill-on-invalid-dep=yes \
      --job-name="forma-v3-c3f-$arm" --parsable)
  E=$(FORMA_V3_ARM="$arm" "$EXPERIMENTS_DIR/submit.sh" "$D/eval.sbatch" --dependency="afterok:$T" --kill-on-invalid-dep=yes \
      --job-name="forma-v3-c3f-eval-$arm" --parsable)
  TRAIN+=("$T")
  echo "$(date +%F_%T) $arm training=$T eval=$E" | tee -a "$LOG"
done
K=$(FORMA_V3_KEEP_JOBS="$(IFS=,; echo "$S,${TRAIN[*]}")" "$EXPERIMENTS_DIR/submit.sh" "$D/keep_store.sbatch" --parsable)
echo "$(date +%F_%T) store keeper=$K (waits for $S ${TRAIN[*]})" | tee -a "$LOG"
