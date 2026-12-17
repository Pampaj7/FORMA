#!/usr/bin/env bash
# Launch line of the Compact recipe (today's v3_work/trainer/ablations/c3f/train_body.sh, PLAN_v2.md part A):
# factorized and factorized_s2345 give EXACTLY the launch.txt of the paper runs (up to the root of EXPERIMENTS_RUNS,
# here a fake copy); the factorized<encoder> arms add ONLY --backbone and --width, factorizeddnrerun changes
# only the run root; all new arms run from the frozen copy (CODICE_CONGELATO). No job, no training:
# the trainer is replaced by true, the store is fake, the run root is in /tmp.
#   experiments/backbone_ablation/test_compact_launch.sh                       (frontend)
set -euo pipefail
cd "$(dirname "$0")/../.."
R="$PWD/experiments/runs/evidence/trainer_v3/ablations"
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
mkdir -p "$T/runs/evidence/trainer_v3/ablations" "$T/store"
ln -s "$R/c3f" "$T/runs/evidence/trainer_v3/ablations/c3f"
touch "$T/store/index.npz" "$T/store/manifest.json"
mkdir -p "$T/code/v3_work/stream/slurm"                       # fake frozen copy for the new arms
echo 'print("verifica finta")' > "$T/code/v3_work/stream/slurm/code_snapshot.py"
B="$T/train_body.sh"
sed 's|"\$EXPERIMENTS_DIR/run.sh" "\${CMD\[@\]}"|true|' v3_work/trainer/ablations/c3f/train_body.sh > "$B"
grep -q '^OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 true' "$B" || { echo "trainer not replaced"; exit 1; }
line() {   # arm seed -> generated launch.txt, with the real root and store
  EXPERIMENTS_RUNS="$T/runs" FORMA_V3_CODE="$T/code" FORMA_V3_STORE="$T/store" FORMA_V3_ARM="$1" FORMA_V3_SEED="$2" bash "$B" > /dev/null 2>&1
  local d="$T/runs/evidence/trainer_v3/ablations/c3f_runs/$1"; [[ "$2" == 1234 ]] || d+="_s$2"
  sed "s|$T/runs|$PWD/experiments/runs|g;s|$T/store|/tmp/forma_v3_store_c3f|g;s|$T/code/|CODICE_CONGELATO/|g" "$d/launch.txt"
}
for s in 1234 2345; do
  sfx=""; [[ "$s" == 1234 ]] || sfx="_s$s"
  diff <(line factorized "$s") "$R/c3f_runs/factorized$sfx/launch.txt" > /dev/null \
    || { echo "DIFFERENT: factorized seed $s"; diff <(line factorized "$s") "$R/c3f_runs/factorized$sfx/launch.txt"; exit 1; }
  echo "equal to the launch.txt of the paper: factorized$sfx"
  for a in factorizeddnrerun factorizeddgcnn factorizedpointnet factorizeddgcnnpure factorizedpointnetpure; do
    d=$(diff <(line factorized "$s" | tr ' ' '\n') <(line "$a" "$s" | tr ' ' '\n') | grep -E '^[<>]' | sed 's/^> /+/;s/^< /-/' | xargs || true)
    echo "  $a$sfx vs factorized$sfx: $d"
  done
done
echo OK
