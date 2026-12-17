#!/usr/bin/env bash
# Pre-pass of the operators of the C3F store on the free CPUs of other nodes (26 October: the CPUs of the V100s are busy,
# store <job> on <host> has 16 of them and would take ~17 h). Same prepass_v3.py and same arguments as
# build_store.py (subjects of prepass_subjects.txt, --convention areanorm, --tar-index of the spec, OMP 1), in blocks of
# subjects on shared storage (experiments/scratch/bb_partA/ops), each copied into <store>/ops_tmp on <local-raid> of <host> inside the job
# of the store (srun --overlap, cp -n) and then deleted: on shared storage >= 300 GB always stay free (quota). Then
# build_store.py on the same <store> skips the pre-pass of the meshes already present.
#   experiments/backbone_ablation/remote_ops.sh <job of the store> <lane: A|B> <blocks...>     (frontend, in background)
set -euo pipefail
cd "$(dirname "$0")/../.."
JOB="${1:?job of the store}" LANE="${2:?A|B}"; shift 2
D="$PWD/experiments/scratch/bb_partA" STORE="<local-raid>/$USER/forma_v3_store_c3f" NB=5
SPEC=experiments/runs/evidence/trainer_v3/ablations/c3f/spec.json
case "$LANE" in   # node:CPU (free CPUs measured with sinfo at 17:10 UTC, leaving a share to the others)
  A) NODES="<host>:110 <host>:120 <host>:150" ;;
  B) NODES="<host>:72 <host>:72 <host>:70 <host>:64" ;;
esac
TARS=$(python3 -c "import json; print(' '.join(json.load(open('$SPEC'))['tars']))")
IDX=$(python3 -c "import json; print(json.load(open('$SPEC'))['tar_index'])")
free_gb() { echo $(( "<quota-gb>" - "<used-bytes>" / 1000000000 )); }
for k in "$@"; do
  until (( $(free_gb) >= 300 + 125 )); do sleep 60; done          # one block ~105 GB of operators + ~10 of geometry
  ids=() tot=0
  for nc in $NODES; do tot=$(( tot + ${nc#*:} )); done
  # block k: one subject every NB (file order), split across the nodes in proportion to the CPUs
  mapfile -t S < <(awk -v k="$k" -v nb="$NB" 'NR % nb == k % nb' "$D/prepass_subjects.txt")
  i=0
  for nc in $NODES; do
    n=${nc%:*} c=${nc#*:} m=$(( (${#S[@]} * c + tot - 1) / tot ))
    out="$D/ops/b${k}_$n/ops"; mkdir -p "$out"
    printf '%s\n' "${S[@]:i:m}" > "$D/ops/b${k}_$n/subjects.txt"; i=$(( i + m ))
    part=(-p "<partition>" --qos=normal); [[ $n == "<host>" ]] && part=(-p "<partition>" --qos="<qos>" --requeue)
    ids+=("$(sbatch --parsable -J "forma-bb-ops-b$k" -w "$n" "${part[@]}" -c "$c" --mem=120G --time=02:00:00 \
      -o "experiments/logs/%x-$n-%j.out" --wrap "cd $PWD && OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 EXPERIMENTS_NV= \
      experiments/run.sh v3_work/trainer/prepass_v3.py --out-dir $out --subjects $D/ops/b${k}_$n/subjects.txt \
      --convention areanorm --n-proc $c --tar-index $IDX --tars $TARS")")
  done
  echo "$(date +%T) block $k: ${#S[@]} subjects, job ${ids[*]}"
  until ! squeue -h -j "$(IFS=,; echo "${ids[*]}")" 2>/dev/null | grep -q .; do sleep 30; done
  sacct -n -X -j "$(IFS=,; echo "${ids[*]}")" -o JobID,NodeList,State,Elapsed,ExitCode
  for nc in $NODES; do
    src="$D/ops/b${k}_${nc%:*}/ops"
    srun --jobid="$JOB" --overlap -n1 -c4 --mem=0 bash -c \
      "find '$src' -maxdepth 1 -name '*.npz' ! -name '.*' -print0 | xargs -0 -r -P 8 -n 200 cp -n -t '$STORE/ops_tmp'"
  done
  echo "$(date +%T) block $k copied: $(find "$D"/ops/b"${k}"_*/ops -maxdepth 1 -name '*.npz' ! -name '.*' | wc -l) meshes"
  rm -rf "$D"/ops/b"${k}"_*
done
