#!/usr/bin/env bash
# Smoke of part A (PLAN_v2.md): the train_body.sh line of one arm, real store and frozen copy, but 1172 steps
# (4 epochs: one per block, the trainer refuses fewer epochs than blocks, smoke <job>; final eval), resume checkpoint every minute and a separate run root (smoke_c3f/<arm>). First run
# with a test crash at step 1000 (halfway through epoch 4), second identical run without crash: it must RESUME from
# last.pth, like a training requeued after preemption, and reach 1172 steps. Exits with an error otherwise.
#   launch_v2.sh compact-smoke <store> [arm]     (job on a V100 of BB_C_NODE, with <local-raid> mounted in the container)
set -euo pipefail
source "${FORMA_ROOT:-$PWD}/experiments/env.sh"
cd "$FORMA_ROOT"
A="${1:-factorizedpointnetpure}"
R="$EXPERIMENTS_RUNS/backbone_ablation/smoke_c3f/$A${SMOKE_TAG:+_$SMOKE_TAG}"   # SMOKE_TAG: smokes in parallel (e.g. 4 and 8 CPUs)
# name as in train.sbatch: the last line of train_body.sh deletes "$0" only if it has this name (otherwise it exits with 1)
B="/tmp/v3c3f_train_body_smoke_${SLURM_JOB_ID:-manual}.sh"
trap 'rm -f "$B"' EXIT
rm -rf "$R"                                   # also after a requeue: the test restarts from zero
sed 's|--total-steps 21096|--total-steps 1172|;s|--ckpt-minutes 20 --log-every 500|--ckpt-minutes 1 --log-every 100 ${SMOKE_EXTRA:-}|' \
  v3_work/trainer/ablations/c3f/train_body.sh | sed "s|^RUNS_ROOT=.*|RUNS_ROOT=\"$R\"|" > "$B"
grep -q -- '--total-steps 1172' "$B" && grep -q -- '--ckpt-minutes 1 ' "$B" && grep -q "^RUNS_ROOT=\"$R\"" "$B" \
  || { echo "ERROR: train_body.sh not modified as expected" >&2; exit 2; }
export FORMA_V3_ARM="$A" FORMA_V3_SEED=1234
SMOKE_EXTRA="--test-crash-at-step 1000" bash "$B" && { echo "ERROR: no test crash" >&2; exit 1; }
L="$R/train.log"
grep -q "test crash at step 1000" "$L" || { echo "ERROR: the first run did not end with the test crash" >&2; exit 1; }
ls "$R"/v3_*/checkpoints/last.pth
bash "$B"
grep -E "RESUME|s/passo|steps executed|Epoch 00[1-4]" "$L"
grep -q "RESUME from .*last.pth: epoch 4" "$L" || { echo "ERROR: no resume in epoch 4" >&2; exit 1; }
grep -q "steps executed: 1172 (richiesti 1172)" "$L" || { echo "ERROR: final steps" >&2; exit 1; }
ls -la "$R"/v3_*/checkpoints/
echo "[smoke] OK $A"
