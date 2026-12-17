#!/usr/bin/env bash
# Backbone ablation v2 (PLAN_v2.md): ALL the launches. Order set by the authors: compact (part A), then pilot (part B).
#   experiments/backbone_ablation/launch_v2.sh pilot      part B: 15 runs on the pilot S recipe, chained evaluations
#                                                 (bb_ablation.sh: dev e040 and checkpoints 8k-40k, ct e040, ivs)
#   experiments/backbone_ablation/launch_v2.sh compact [arms]   part A: C3F store on <local-raid> of BB_C_NODE, smoke (test crash and
#                                                 resume), training of the arms (default all) x BB_C_SEEDS, cleanup. No
#                                                 chained evaluations: they are done on CPU (26 October, decision)
#   experiments/backbone_ablation/launch_v2.sh compact-arms <job> <arms>   extra arms after job <job> (smoke or store)
#   experiments/backbone_ablation/launch_v2.sh compact-smoke <store> [arm]   the smoke only (smoke_compact.sh), prints the job id
#   experiments/backbone_ablation/launch_v2.sh clean      job that deletes the store on <local-raid> after all the part A jobs
#   experiments/backbone_ablation/launch_v2.sh ct         part A: cross-template of the Compact runs (after their c)
#   experiments/backbone_ablation/launch_v2.sh paper      part A: paper tables (bb_compact.py matrix, xdisc, rs; after everything)
#   experiments/backbone_ablation/launch_v2.sh cost <ckpt>...   per-mesh cost of the _pure arms (cc_points.sbatch)
#   experiments/backbone_ablation/launch_v2.sh pilot-move <qos> <run>...   queued part B runs to relaunch (resume), GPU BB_MOVE_GPU
#   experiments/backbone_ablation/launch_v2.sh promote    PENDING trainings in <qos> move to the default QoS (GPU cap of the queue)
# Priority order within "pilot" (FIFO queue): pointnet_pure, dgcnn_pure, S_nodiff, S_identity, S_nograd (3 seeds), then the third
# seeds of S, dgcnn, pointnet. The new arms use a NEW frozen copy (code_v2, made at the first launch from the commit
# of this work: clean tree); the third seeds of the earlier arms use THEIR copy (code, commit <commit>), as seeds 1 and 2.
set -euo pipefail
cd "$(dirname "$0")/../.."
BB=experiments/backbone_ablation/bb_ablation.sh
ROOT="$PWD/experiments/runs/backbone_ablation"
EVD="$PWD/experiments/runs/evidence/backbone_ablation/compact"
C3F=v3_work/trainer/ablations/c3f
RUNS="$PWD/experiments/runs/evidence/trainer_v3/ablations/c3f_runs"
ARMS_C="factorizedpointnetpure factorizeddgcnnpure factorizedpointnet factorizeddgcnn factorizeddnrerun"
# part A: ONE V100 node (BB_C_NODE) with the store on the local RAID <local-raid>, as E1 for C3F (it does not count against --mem and
# the epilogue does not delete it: the "clean" job deletes it). <host> is not usable (23 October: 403 A100 jobs of another
# privileged user queued at the same priority, FIFO). Training in normal while there are slots, then
# <qos> (train.sbatch has --requeue and resumes from last.pth).
NODE="${BB_C_NODE-<host>}"   # BB_C_NODE= (empty): any V100, if the store is on both
export FORMA_V3_STORE="<local-raid>/$USER/forma_v3_store_c3f"
ON=(-p "<partition>" ${NODE:+--nodelist="$NODE"})
# the container does not mount <local-raid> by itself (store <job>: "Read-only file system: '<local-raid>'", like smoke <job> of E1);
# only in the part A modes: the jobs on the other nodes (A10 of part B) have no <local-raid>
[[ "${1:-}" == compact* ]] && export SINGULARITY_BIND="<local-raid>" APPTAINER_BIND="<local-raid>"
ckpt_c() {   # arm seed -> e072 checkpoint (the run dir has the hash: it is resolved when the job starts)
  local d="$RUNS/$1"; [[ "$2" == 1234 ]] || d+="_s$2"
  echo "$d/v3_*/checkpoints/epoch072_ema.pth"
}
case "${1:?pilot | pilot-move | compact | compact-arms | compact-smoke | clean | ct | paper | cost | promote}" in
  pilot)
    # the frozen copy is made from a clean tree; if it already exists (<commit>), the working tree does not enter the trainings
    [[ -f "$ROOT/code_v2/MANIFEST.json" ]] || git diff --quiet HEAD -- v3_work experiments/scaling_pilot \
      || { echo "tree not clean: commit before code_v2" >&2; exit 2; }
    for a in pointnet_pure dgcnn_pure S_nodiff S_identity S_nograd; do
      BB_CODE="$ROOT/code_v2" BB_SEEDS="1234 2345 3456" "$BB" run "$a"
    done
    BB_SEEDS=3456 "$BB" run all ;;
  pilot-move)   # <qos> <run>...: 26 October, the jobs requeued and moved with scontrol stayed in Priority. Per run:
                # old job cancelled, new job on V100 with the same bb_ablation.sh line, which resumes from last.pth
                # (SP_CONTINUE) or starts from scratch if the run had never started; the evaluations in afterany on the
                # old job stay queued but on hold (they are done on CPU) and move to afterany on the new one
                # BB_MOVE_GPU: GPU type of the new job (default v100; t4 on 26 October, to leave <host> to part A)
    q="${2:?qos}"; shift 2
    unset STREAM_GPU_PRODUCER STREAM_GPU_RATE STREAM_GPU_HYBRID STREAM_GPU_CACHE_GIB   # as bb_ablation.sh
    for N in "$@"; do
      d="$ROOT/$N" a="${N%_s[0-9]*}" s=1234
      [[ "$N" == *_s[0-9]* ]] && s="${N##*_s}"
      code=$(readlink "$d/code")
      old=$(squeue -u "$USER" -h -t PD -n "forma-sp-run-bb-$N" -o %i)
      [[ -n "$old" && -n "$code" ]] || { echo "$N: no queued job or no frozen copy" >&2; exit 2; }
      deps=$(squeue -u "$USER" -h -t PD -o "%i %E" | awk -v j="afterany:$old(" 'index($2, j) == 1 {print $1}' | xargs)
      [[ -z "$deps" ]] || scontrol hold $deps
      scancel "$old"
      cont=1
      if ! compgen -G "$d/runs/v3_*/checkpoints/last.pth" > /dev/null; then    # never started: only the link and run_tag
        [[ "$(ls -A "$d" | xargs)" == "code run_tag" ]] || { echo "$N: no last.pth but not empty" >&2; exit 2; }
        rm -r "$d"; cont=0
      fi
      out=$(SP_CONTINUE=$cont STREAM_OUT="$d" SP_GROUP=bb SP_QOS="$q" SP_CODE="$code" SP_SEED="$s" SP_MEM=48G \
            GPU_TYPE="${BB_MOVE_GPU:-v100}" CPU=16 experiments/scaling_pilot/launch.sh run "$a" 40000 2-00:00:00)
      J=$(sed -n 's/^job \([0-9]*\) .*/\1/p' <<< "$out")
      for e in $deps; do scontrol update jobid="$e" dependency="afterany:$J"; done
      echo "$out"
      echo "$N: $old cancelled -> $J ($q, $([[ $cont == 1 ]] && echo resume || echo from scratch)); on hold, now after $J: ${deps:-none}"
    done ;;
  compact)
    # --time: 3 h 25 on 64 CPUs of <host> (<job>, pre-pass ~190 CPU hours); with 16 CPUs ~12-13 h
    S=$(experiments/submit.sh $C3F/build_store.sbatch "${ON[@]}" --qos=normal --cpus-per-task="${BB_STORE_CPUS:-32}" \
        --time=24:00:00 --parsable)
    echo "C3F store $S on $NODE:$FORMA_V3_STORE"
    K=$("$0" compact-smoke "$S")
    echo "smoke $K (after the store)"
    "$0" compact-arms "$K" "${@:2}"
    "$0" clean ;;
  compact-smoke)  # <store job> [arm]: 1,172 steps with test crash and resume; the trainings wait for its afterok
    # BB_C_CPUS / BB_C_MEM as the trainings (26 October: 4 vs 8 CPUs measured with two smokes, SMOKE_TAG)
    sbatch --parsable ${2:+--dependency="afterok:$2"} --kill-on-invalid-dep=yes -J "forma-v3-c3f-bb-smoke${SMOKE_TAG:+-$SMOKE_TAG}" \
      "${ON[@]}" --qos="<qos>" --requeue --gres=gpu:v100:1 -c "${BB_C_CPUS:-8}" --mem="${BB_C_MEM:-130G}" \
      --time=02:00:00 -o "experiments/logs/%x-%j.out" \
      --wrap "cd $PWD && bash experiments/backbone_ablation/smoke_compact.sh ${3:-factorizedpointnetpure}" ;;
  compact-arms)   # <job to wait for> <arms...>: training of each arm x seeds (BB_C_SEEDS) on the store
    for s in ${BB_C_SEEDS:-}; do                 # seed spec (block_seed, as prepare_fr.sbatch)
      [[ "$s" == 1234 || -f "$PWD/experiments/runs/evidence/trainer_v3/ablations/c3f/spec_s$s.json" ]] || { echo "missing spec_s$s.json" >&2; exit 2; }
    done
    S="${2?job to wait for (empty: none)}"; shift 2
    ARMS=("$@"); (( ${#ARMS[@]} )) || read -ra ARMS <<< "$ARMS_C"
    # at most BB_C_NORMAL slots in normal (default 2): the others stay with the xtemplate arms, first priority of the authors
    free=$(( "<gpu-limit>" - $(squeue -u "$USER" -h -q "<qos>" -o "%b" | grep -c gpu || true) ))
    (( free > ${BB_C_NORMAL:-2} )) && free=${BB_C_NORMAL:-2}
    # seeds outside, arms inside: in the FIFO queue the first seeds of ALL arms go before the extra seeds
    for s in ${BB_C_SEEDS:-1234 2345}; do          # seeds beyond the primary ones (PLAN_v2.md sec. 6): BB_C_SEEDS
      for a in "${ARMS[@]}"; do
        q="<qos>"; (( free > 0 )) && q=normal && free=$(( free - 1 ))
        # --time: ~8 h expected on V100 (E1 C3F <job>: 1.3-1.4 s/step); a TIMEOUT is not requeued by itself
        T=$(FORMA_V3_ARM="$a" FORMA_V3_SEED="$s" experiments/submit.sh $C3F/train.sbatch "${ON[@]}" --qos="$q" --gres=gpu:v100:1 \
            --cpus-per-task="${BB_C_CPUS:-8}" --mem="${BB_C_MEM:-130G}" --time=20:00:00 ${S:+--dependency="afterok:$S"} \
            --kill-on-invalid-dep=yes --job-name="forma-v3-c3f-bb-$a-$s" --parsable)
        echo "$a seed $s: training $T ($q)"
      done
    done ;;
  clean)   # deletes the store on <local-raid> after ALL the queued part A jobs, only if they end well: afterok. With
           # afterany the failed smoke <job> got the trainings and then the store deleted (26 October); if a job fails
           # the store stays and is deleted by hand
    J=$(squeue -u "$USER" -h -o "%i %j" | awk '$2 ~ /^(forma-v3-store-c3f|forma-v3-c3f-bb-|forma-v3-c3f-eval-bb-|forma-calib-bb-)/ {print $1}' | paste -sd:)
    [[ -n "$J" ]] || { echo "no part A job in the queue" >&2; exit 2; }
    C=$(sbatch --parsable --dependency="afterok:$J" --kill-on-invalid-dep=yes -J forma-bb-store-rm "${ON[@]}" --qos=normal -c 1 --mem=1G \
        --time=00:30:00 -o "experiments/logs/%x-%j.out" --wrap "rm -rf '$FORMA_V3_STORE' && echo removed $FORMA_V3_STORE; df -h <local-raid>")
    echo "store cleanup $C on $NODE, after $(tr ':' ' ' <<< "$J" | wc -w) jobs" ;;
  ct)
    for a in $ARMS_C; do
      for s in 1234 2345; do
        CT_SCRIPT=ct_ckpt.py CT_ARGS="--ckpt $(ckpt_c "$a" "$s") --label bbc_${a}_s$s --calib $EVD/calib/${a}_s$s/calib.json \
          --seen bfm,ict,gnm --workers 64 --out $EVD/ct/${a}_s$s" sbatch --parsable --qos=<qos> --requeue -c 64 \
          --mem=200G --time=04:00:00 experiments/cross_template/ct.sbatch
      done
    done ;;
  paper)
    for st in matrix xdisc rs; do
      sbatch --parsable -J "forma-bbc-$st" -p "<partition>" --qos="<qos>" --requeue -c 64 --mem=192G --time=04:00:00 \
        -o "experiments/logs/%x-%j.out" --wrap "cd $PWD && v3_work/unified_gt/run.sh -u experiments/backbone_ablation/bb_compact.py $st --workers 64"
    done ;;
  cost)
    shift
    CC_CKPTS="$*" sbatch --parsable experiments/cost_comparison/cc_points.sbatch ;;
  promote)
    free=$(( "<gpu-limit>" - $(squeue -u "$USER" -h -q "<qos>" -o "%b" | grep -c gpu || true) ))
    for j in $(squeue -u "$USER" -h -t PD -q "<qos>" -o "%i %j" | awk '$2 ~ /^forma-sp-run-bb-/ {print $1}'); do
      (( free > 0 )) || break
      scontrol update jobid="$j" qos=normal && free=$(( free - 1 )) && echo "$j -> normal"
    done ;;
  *) echo "mode $1" >&2; exit 2 ;;
esac
