#!/usr/bin/env bash
# test_loss_arms.py on a node, CPU only: reference copy of the code at commit <ref> (git archive of v3_work, every other
# repo entry a link, as in code_snapshot.py), then the test in the container; outcome in test_loss_arms.json.
#   srun -p <partition> --gres=NONE --exclude=<host> -c 4 --mem=16G --time=00:30:00 \
#       experiments/runs/ablation_loss/test_loss_arms.sh <ref: the commit before the flags>
set -euo pipefail
cd "$(dirname "$0")/../../.."
REF="${1:?reference commit: the code before the flags}"
T="/tmp/abl_loss_ref_${SLURM_JOB_ID:-$$}"
rm -rf "$T"
mkdir -p "$T"
trap 'rm -rf "$T"' EXIT
git archive "$REF" v3_work | tar -x -C "$T"
for e in "$PWD"/*; do [[ "$(basename "$e")" == v3_work ]] || ln -s "$e" "$T/"; done
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 experiments/run.sh experiments/runs/ablation_loss/test_loss_arms.py --ref "$T" \
  --ref-commit "$(git rev-parse --short "$REF")" --out experiments/runs/ablation_loss/test_loss_arms.json
