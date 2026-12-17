#!/usr/bin/env bash
# PER-NODE body of massive.sbatch (one srun per node; STREAM_* variables documented there).
#   1. node CPUs: the first STREAM_TRAIN_CPUS_PER_RANK x GPU cores (with their SMT siblings) to the ranks, the rest to the producers;
#   2. producer.py --provenance --canonical-gt --expr-frac --label-draw on the sources STREAM_SOURCES, ring in /tmp
#      (RAM, counts against the job memory) of STREAM_RING_GB_PER_GPU x GPU GiB, distinct seeds per node and segment
#      (STREAM_SEGMENT: previous starts of the run, restarts and continuations, massive.sbatch);
#   3. nvidia-smi (gpu.csv) and job memory (mem.csv), in $STREAM_OUT/node<N>/;
#   4. torchrun (c10d rendezvous on $STREAM_MASTER:$STREAM_PORT, the node GPUs as local ranks) of train_stream.py with the
#      STREAM_ARM head, E12 GT on the fly, global input, log of the views used; online eval on BFM
#      REMESH (only to run the whole trainer and pick checkpoints as always).
# Recipe of the decisive arms C3F/C3M (factorized/c3m/launch.txt), changing only what scaling needs (data from the
# stream, ranks, steps); the remaining differences are explicit variables, written to node.log:
#   constant lr 1e-4 (--lr-constant; C3M has --lr-steps 81747:5e-5, past the end); single-domain batches
#   (--stream-batch-domains single = --sampler balanced --domain-alpha 0); STREAM_IDS_PER_RANK x STREAM_MESHES_PER_ID
#   = 5 x <= 6 per rank as in C3M (with 12 ranks the global batch is 60 identities, twice the 6 ranks of C3M), with
#   STREAM_VIEWS (= STREAM_MESHES_PER_ID) views per identity from the producers.
# STREAM_RECIPE picks the data defaults (each one can be overridden by its own variable):
#   c3m (default with STREAM_SOURCES=validated) = C3M scaled up: C3M expression share per domain
#       (STREAM_EXPR_FRAC bfm2019=0,ict=0.2315,gnm=0.1968: ICT 50.000/54.008 x 2/8, GNM (5.038 x 2/8 + 4.962 x 1/7)
#       / 10.000, BFM 0; these are the rexprA/B labels of factorized/c3m/spec.json with the v1 sampler, 0.233 and 0.199
#       simulated), no multiplier (STREAM_MM_AUG empty), no rotation at every use (STREAM_ROT 0: C3M
#       rotates only in the noise of the v1 recipe), discretizations without replacement within the group (STREAM_LABEL_DRAW
#       perm, as _sample_subject_mesh_entries);
#   max (default for any other STREAM_SOURCES) = the deviations, to be proposed to the authors (design notes (not included)):
#       STREAM_EXPR_FRAC 0.5, STREAM_MM_AUG hybrid=0.3,expr_transfer=0.15,rbf=0.15, STREAM_ROT 30,15,10,
#       STREAM_LABEL_DRAW replace (with the weights of views.LABEL_WEIGHTS).
#   Differences declared also with c3m: BFM 2019 instead of BFM REMESH; STREAM_SIZE_MASK empty (C3M removes bfm
#   from the MSE of s because the BFM REMESH sizes are normalized one by one; those of BFM 2019 are real, CV
#   0.049, internal note, not included; STREAM_SIZE_MASK=bfm2019 to reproduce the mask); forward groups (C3M
#   sequential); fresh identities from the producers instead of 64.400 fixed ones; expressions on any discretization
#   (in C3M rexpr* are on the original topology); k_eig STREAM_K 128.
# Opt-in of the SECONDARY run (secondary_partial_a100.sbatch), off by default (launch line and ring as before):
#   STREAM_PARTIAL p (STREAM_PARTIAL_AREA lo,hi): variable partiality per view, producer.py --partial-p (partial_aug.py).
# Opt-in of cell B' of the 2x2 ablation (amendment 1), off by default: STREAM_FLAME_SUBDIV n, the flame2023 views
#   subdivided 1-to-4 n times at the midpoints (producer.py --subdiv flame2023=n, like the FLAME sets of D1).
# Model to release (design notes (not included), experiments/massive/), off by default: STREAM_RELEASE=1 = producer.py --release
#   (also HIFI3D, FaceVerse, FaceScape; FaMoS on FLAME 2023 Open) and --famos-exclude with the held-out persons of
#   $STREAM_HELDOUT/heldout.json (mandatory). STREAM_HELDOUT (directory from experiments/massive/heldout.py make): on
#   node 0 heldout.py watch evaluates every new epoch*_ema.pth on GPU 0 -> $STREAM_OUT/monitor/heldout.jsonl, and at the end of the
#   run a final pass; STREAM_HELDOUT_DOMAINS (e.g. gnm,ict,flame2023) restricts the held-out to those domains.
#   STREAM_LR_STEPS ("step:lr,..."): --lr-steps instead of --lr-constant (final decay).
# Opt-in of the scaling pilot (experiments/scaling_pilot/), off by default (launch line and ring as before):
#   STREAM_LABEL_WEIGHTS (producer.py --label-weights, e.g. crop=0 to drop the crop), STREAM_EXPR_SCALE f
#   (producer.py --expr-scale), STREAM_REUSE_HARD=1 (HARD reuse cap, train_stream.py --stream-reuse-hard),
#   STREAM_WIDTH / STREAM_BLOCKS (--width / --n_blocks after the v1 recipe), STREAM_WARMUP (--warmup-steps),
#   STREAM_GRAD_CKPT=1 (--grad-ckpt: per-block gradient checkpointing, wide models on 24 GB GPUs),
#   STREAM_PSEED (base of the producer seed, default 20261009: another seed of the pilot also changes the data).
# Opt-in of the backbone ablation (experiments/backbone_ablation/), off by default (launch line and run dir as before):
#   STREAM_BACKBONE dgcnn|pointnet (--backbone: point encoder of v3_work/trainer/point_v3.py, same head).
#   STREAM_GEOM_ONLY=1 (only with STREAM_BACKBONE *_pure and CPU producers): views without operators (producer.py --geom-only,
#   train_stream.py --stream-geom-only): same meshes, identities, targets and seeds; the producers skip eigenvectors and
#   gradients (~95% of their CPU), the consumer copies no operators and centers with the mass weights (FORMA-DGCNN-Open).
# Opt-in of the loss ablation (experiments/runs/ablation_loss/), off by default (launch line and run dir as before):
#   STREAM_TRAIN_ARGS = trainer flags at the end of the launch line, space separated (the last one wins: --lambda_rank 0,
#   --no-use_id_loss, --scale-aug= ...); no quotes, an empty value is written --flag=.
# Opt-in of the GPU producers (experiments/gpu_pipeline, v3_work/stream/gpu_producer.py), off by default (launch line,
#   run dir and ring as before): STREAM_GPU_PRODUCER=1 = one gpu_producer per GPU next to the rank instead of producer.py
#   (remesh/down8k/up60k/crop from a rotating pool of topologies); STREAM_GPU_RATE
#   (auto, default: cap on views/s adapted to the trainer step, gpu_producer.RateCtl; or a fixed number),
#   STREAM_GPU_RATE0 (initial cap with auto, 8), STREAM_GPU_MAX_CACHED (cap as a number of cuDSS factorizations, 0 = byte budget only; ~100-600
#   MB each), STREAM_GPU_POOL (pool entries per domain and discretization, 6), STREAM_GPU_CACHE_GIB, STREAM_GPU_CPU_WORKERS, STREAM_GPU_VENV;
#   STREAM_GPU_HYBRID=1 (with STREAM_GPU_PRODUCER=1): producer.py too on the same ring, on the remaining CPUs.
# Measurements only (experiments/massive/bench_speed.sbatch): STREAM_BENCH_FREEZE N = producers stopped with N shards in the ring.
# Opt-in of the cross-template views (v3_work/stream/xtemplate.py), off by default: STREAM_XTEMPLATE p = --xtemplate p to
#   all producers (CPU and GPU): every GNM/ICT/FLAME 2023 view with probability p from the same identity remapped
#   onto another open template of the sources; STREAM_XTEMPLATE_MODE extent = extent-only control (default remap).
# Opt-in of the open-only variant (weights/FORMA-Open/README.md, experiments/massive/final_openonly.env), off by default (launch
#   line and run dir as before): STREAM_OPEN_SPACE=1 = FORMA_UGT_SPACE=$STREAM_UGT_SPACE (default open_e8) to producers,
#   trainer and watcher (GT space in datasets/UNIFIED_GT_<SPACE>, v3_work/unified_gt/ugt.py; open_e8 = the E8
#   region on the mean of FLAME 2023 Open, maps and mu from GNM, ICT, FLAME 2023 Open; open = its own larger region, measurement
#   only; flame2023 views on their own mask in both), --stream-gt-mm = "sr" of the space's gt_unit.json, and
#   no online eval (no --data_dir, --dist_npz, --gt-scale, --scale-table, --size-table:
#   train_v3.no_eval_data). Only with STREAM_SOURCES=open_core and STREAM_ARM=factorized, without STREAM_RELEASE and STREAM_MM_AUG;
#   STREAM_XTEMPLATE with the maps of the space (datasets/STREAM/maps/xtemplate_<space>, xtemplate.py, validate);
#   STREAM_HELDOUT with the GT of the same space (datasets/MASSIVE_HELDOUT_OPEN_E8, heldout.py make --domains).
# Per-step jsonl log of rank 0 (train_v3.step_jsonl, FORMA_STEP_JSONL), with STREAM_RELEASE=1 or STREAM_STEP_JSONL=1:
#   $STREAM_OUT/steps.jsonl, every STREAM_STEP_JSONL_EVERY steps (10) and at every non-finite loss; does not change the run dir.
# Resume, also of the main run:
#   STREAM_PREEMPTIBLE (default 1; 0 = trainer in the foreground, as before): FORMA_PREEMPT_SAVE=1 to the trainer (on SIGTERM
#   it saves last.pth at the current step and exits: train_stream.py). Preemption, scontrol requeue and scancel send SIGTERM
#   ONLY to the task leader, i.e. to this bash, not to its children (proctrack/cgroup, Slurm 21.08: measured on 11 October,
#   experiments/runs/evidence/stream/partial_aug/sigtest), and SIGKILL to all after KillWait (30 s): here torchrun runs in the
#   background, the trap forwards SIGTERM (run.sh -> singularity -> torchrun -> rank, forwarding measured) and starts no
#   further attempts; the ring stays until the trainer has saved. With 0 the bash dies on SIGTERM and the EXIT trap
#   kills the ranks without saving: resume is from the last periodic checkpoint (STREAM_CKPT_MIN).
#   --stream (the ring) and --ckpt-minutes enter the run-dir hash (train_v3.make_run_dir): the ring is
#   /tmp/<STREAM_RUN_TAG>_stream/r0 at every start (STREAM_RUN_TAG = the job of the first start, also in a
#   continuation with a new job, massive.sbatch) and STREAM_CKPT_MIN must not change between starts.
#   Code: the copy in STREAM_CODE (massive.sbatch, first start; empty = the repo); data and paths of the launch
#   line from the live repo (FORMA_ROOT, EXPERIMENTS_RUNS), as before. STREAM_EXPECT_RESUME=1 (restart or continuation): the run dir
#   of this launch line must have last.pth (checked before the first attempt), otherwise error and exit 3.
set -euo pipefail
source "${STREAM_CODE:-${FORMA_ROOT:-$PWD}}/experiments/env.sh"
cd "$FORMA_ROOT"
CODE="${STREAM_CODE:-$FORMA_ROOT}"
source "$EXPERIMENTS_DIR/data_scale/recipe_v1.sh"
read -r NODE NN < <(python3 -c "import socket, sys; n = sys.argv[1].split(); h = socket.gethostname().split('.')[0]; \
print(next(i for i, x in enumerate(n) if x.split('.')[0] == h), len(n))" "${STREAM_NODES:-$(hostname -s)}")
RST="${SLURM_RESTART_COUNT:-0}"
SEG="${STREAM_SEGMENT:-$RST}"              # previous starts of the run (= RST if there are no continuations)
G=$(nvidia-smi -L | wc -l)
ARM="${STREAM_ARM:-factorized}"
SOURCES="${STREAM_SOURCES:?STREAM_SOURCES required: validated | max | open_core | list of domains (massive.sbatch)}"
IDS="${STREAM_IDS_PER_RANK:-5}"            # identities per rank and per step (C3M: --batch_subjects 5)
MPI="${STREAM_MESHES_PER_ID:-6}"           # max views per identity (C3M: --max_meshes_per_subject_train 6)
VIEWS="${STREAM_VIEWS:-$MPI}"              # views per identity written by the producers (producer.py --views)
BDOM="${STREAM_BATCH_DOMAINS:-single}"     # single (C3M) | mixed
SMASK="${STREAM_SIZE_MASK-}"               # domains out of the MSE of s (empty = none; see above)
K="${STREAM_K:-128}"
T="${STREAM_STEPS:-2000}"
S="${STREAM_SPE:-200}"
R="${STREAM_REUSE:-4}"
RCP="${STREAM_RECIPE:-$([[ "$SOURCES" == validated ]] && echo c3m || echo max)}"
case "$RCP" in
  c3m) D_EF="bfm2019=0,ict=0.2315,gnm=0.1968"; D_MMAUG=""; D_ROT="0"; D_LD="perm" ;;
  max) D_EF="0.5"; D_MMAUG="hybrid=0.3,expr_transfer=0.15,rbf=0.15"; D_ROT="30,15,10"; D_LD="replace" ;;
  *) echo "[node] ERROR: STREAM_RECIPE=$RCP (c3m | max)" >&2; exit 2 ;;
esac
EF="${STREAM_EXPR_FRAC:-$D_EF}"
MMAUG="${STREAM_MM_AUG-$D_MMAUG}"          # empty = pure identities only
ROT="${STREAM_ROT:-$D_ROT}"                # max yaw,pitch,roll at every use (0 = none)
LD="${STREAM_LABEL_DRAW:-$D_LD}"           # perm (without replacement, C3M) | replace
PART="${STREAM_PARTIAL:-}"                 # per-view probability of partiality (empty = off)
PAREA="${STREAM_PARTIAL_AREA:-}"           # lo,hi of the removed area fraction (empty = partial_aug default)
FSUB="${STREAM_FLAME_SUBDIV:-}"            # 1-to-4 subdivisions of the flame2023 views (empty = none)
LW="${STREAM_LABEL_WEIGHTS:-}"             # discretization weights (empty = views.LABEL_WEIGHTS, crop included)
XS="${STREAM_EXPR_SCALE:-}"                # amplitude of the 3DMM expressions (empty = 1, the prior)
XT="${STREAM_XTEMPLATE:-}"                 # per-view probability of the cross-template views (empty = off)
XTM="${STREAM_XTEMPLATE_MODE:-}"           # remap (producer.py default) | extent
REL="${STREAM_RELEASE:-0}"                 # 1 = model to release (producer.py --release)
HOUT="${STREAM_HELDOUT:-}"                 # monitoring held-out (heldout.py make; empty = no watcher)
OSP="${STREAM_OPEN_SPACE:-0}"              # 1 = open-only variant (open GT space, no online eval)
LRS="${STREAM_LR_STEPS:-}"                 # --lr-steps (empty = --lr-constant, the C3M recipe)
CPR="${STREAM_TRAIN_CPUS_PER_RANK:-8}"     # optimum measured on 10 October: groups 8 / 12 / 16 CPU = 108 / 112 / 110 mesh/s
RGB=$(( ${STREAM_RING_GB_PER_GPU:-10} * G ))
SEED="${STREAM_SEED:-1234}"
E="$STREAM_OUT/node$NODE"
mkdir -p "$E"
ln -sfn ../runs "$E/runs"
JOBTMP="/tmp/${STREAM_RUN_TAG:-${SLURM_JOB_ID:-manual}}_stream"
# --stream is in the run-dir hash (train_v3.make_run_dir): with r$RST a requeue would change the run dir and restart
# from scratch instead of resuming from last.pth; r0 at every start (JOBTMP is emptied anyway right below); at the first
# start RST = 0, so launch line and run dir are those as before
RING="$JOBTMP/r0"
rm -rf "$JOBTMP"
mkdir -p "$RING"
# || true: with set -e a failed rm in the trap (producers still writing) would exit 1 even when rc is 0
trap 'kill $(jobs -p) 2>/dev/null || true; rm -rf "$JOBTMP" 2>/dev/null || true' EXIT
log() { echo "[node$NODE] $(date +%F_%T) $*" | tee -a "$E/node.log"; }
log "host=$(hostname) GPU=$G ($(nvidia-smi --query-gpu=name --format=csv,noheader | sort | uniq -c | xargs)) CPU=$(nproc)" \
    "restart=$RST segmento=$SEG arm=$ARM sources=$SOURCES k=$K T=$T S=$S R=$R ring=$RING (${RGB}GiB) code=$CODE"
log "data: recipe $RCP, expression share $EF, mm_aug ${MMAUG:-no}, rotation at every use $ROT degrees," \
    "discretizations $LD"
[[ -n "$PART" ]] && log "variable partiality: p=$PART per view, area ${PAREA:-default} (producer.py --partial-p)"
[[ -n "$FSUB" ]] && log "flame2023 views subdivided 1-to-4 $FSUB times (producer.py --subdiv)"
[[ -n "$LW$XS" ]] && log "scaling pilot: discretizations ${LW:-default}, expression amplitude x${XS:-1}," \
    "size ${STREAM_WIDTH:-128}x${STREAM_BLOCKS:-4}, warmup ${STREAM_WARMUP:-0}, hard reuse cap ${STREAM_REUSE_HARD:-0}"
[[ -n "$XT" ]] && log "cross-template views: p=$XT per view, mode ${XTM:-remap} (producer.py --xtemplate)"
FEXCL=""
if [[ "$REL" == 1 ]]; then
  # always, whatever the sources (without FaMoS the exclusion has no effect): the held-out is mandatory
  [[ -f "$HOUT/heldout.json" ]] || { log "ERROR: STREAM_RELEASE=1 without \$STREAM_HELDOUT/heldout.json"; exit 2; }
  FEXCL=$(python3 -c "import json, sys; print(','.join(json.load(open(sys.argv[1]))['famos_heldout_persons']))" \
          "$HOUT/heldout.json")
  [[ -n "$FEXCL" ]] || { log "ERROR: no held-out FaMoS person in $HOUT/heldout.json"; exit 2; }
  log "MODEL TO RELEASE: producer.py --release (HIFI3D, FaceVerse, FaceScape admitted; FaMoS on FLAME 2023)," \
      "held-out FaMoS persons out of training: ${FEXCL:-none}"
fi
if [[ "$OSP" == 1 ]]; then
  [[ "$SOURCES" == open_core && "$ARM" == factorized && "$REL" != 1 && -z "$MMAUG" ]] || {
    log "ERROR: STREAM_OPEN_SPACE=1 only with STREAM_SOURCES=open_core and STREAM_ARM=factorized, without STREAM_RELEASE," \
        "STREAM_MM_AUG"
    exit 2; }
  export FORMA_UGT_SPACE="${STREAM_UGT_SPACE:-open_e8}"
  [[ "$FORMA_UGT_SPACE" == open* ]] || { log "ERROR: STREAM_UGT_SPACE=$FORMA_UGT_SPACE (open_e8 | open)"; exit 2; }
  XTD="$FORMA_ROOT/datasets/STREAM/maps/xtemplate_$FORMA_UGT_SPACE"
  [[ -z "$XT" || $(ls "$XTD"/*__*.npz 2>/dev/null | grep -vc raw) -eq 6 ]] || {
    log "ERROR: STREAM_XTEMPLATE in space $FORMA_UGT_SPACE without its 6 maps in $XTD (xtemplate.py)"; exit 2; }
  OGT=$(python3 -c "import json, sys; print(repr(json.load(open(sys.argv[1]))['sr']))" \
        "$FORMA_ROOT/datasets/UNIFIED_GT_${FORMA_UGT_SPACE^^}/gt_unit.json")
  log "OPEN-ONLY VARIANT: FORMA_UGT_SPACE=$FORMA_UGT_SPACE (datasets/UNIFIED_GT_${FORMA_UGT_SPACE^^}), --stream-gt-mm $OGT," \
      "no online eval" \
      "(no --data_dir, --dist_npz, --scale-table, --size-table); held-out ${HOUT:-none}"
fi
log "recipe: batch ${IDS} identities x <= ${MPI} views per rank (producers: ${VIEWS} views per identity), batch" \
    "$BDOM, constant lr, size mask: ${SMASK:-none}, forward ${STREAM_FORWARD:-groups}"

# --- CPUs: ranks and producers ---------------------------------------------------------------------------
read -r TRAIN_CPUS PROD_CPUS < <(python3 - $(( G * CPR )) <<'PY'
import os, sys
n, allowed = int(sys.argv[1]), sorted(os.sched_getaffinity(0))
def parse(s):
    out = set()
    for it in s.split(","):
        a, _, b = it.partition("-")
        out.update(range(int(a), int(b or a) + 1))
    return out
cores, seen = [], set()
for c in allowed:
    if c in seen:
        continue
    try:
        g = parse(open(f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list").read().strip())
    except OSError:
        g = {c}
    g &= set(allowed)
    seen |= g
    cores.append(sorted(g))
train, k = [], 0
while len(train) < n and k < len(cores):
    train += cores[k]
    k += 1
print(",".join(map(str, sorted(train))), ",".join(map(str, sorted(set(allowed) - set(train)))))
PY
)
NPROD=$(python3 -c "import sys; print(len([x for it in sys.argv[1].split(',') for x in range(int(it.split('-')[0]), int(it.split('-')[-1]) + 1)]))" "$PROD_CPUS")
log "rank CPUs: $TRAIN_CPUS; producers: $NPROD processes"

# --- producers -------------------------------------------------------------------------------------------
PSEED=$(( ${STREAM_PSEED:-20261009} + 1000 * NODE + 100000 * SEG ))
GEOM="${STREAM_GEOM_ONLY:-0}"
if [[ "$GEOM" == 1 ]]; then
  [[ "${STREAM_BACKBONE:-}" == *_pure && "${STREAM_GPU_PRODUCER:-0}" != 1 ]] || {
    log "ERROR: STREAM_GEOM_ONLY=1 only with STREAM_BACKBONE *_pure (DiffusionNet reads the operators) and CPU producers"; exit 2; }
  log "GEOMETRY ONLY: views without operators (producer.py --geom-only), backbone $STREAM_BACKBONE"
fi
if [[ "${STREAM_GPU_PRODUCER:-0}" == 1 ]]; then
  # GPU producers (v3_work/stream/gpu_producer.py, experiments/gpu_pipeline): one per GPU next to the rank, same ring and
  # format; venv with cuDSS; TF32 off only for them; adaptive rate on the trainer step (auto) or fixed
  [[ -z "$MMAUG$PART$FSUB" ]] || { log "ERROR: STREAM_GPU_PRODUCER=1 without mm_aug, partiality and subdivision"; exit 2; }
  GRATE="${STREAM_GPU_RATE:-auto}"
  GPW="${STREAM_GPU_CPU_WORKERS:-$(( NPROD / G > 5 ? 4 : (NPROD / G > 2 ? NPROD / G - 1 : 1) ))}"   # ~0.04 s of CPU per view
  log "GPU producers: $G x gpu_producer.py, rate $GRATE, cache ${STREAM_GPU_MAX_CACHED:-0}, pool ${STREAM_GPU_POOL:-6}," \
      "$GPW CPU processes each"
  for i in $(seq 0 $(( G - 1 ))); do
    VENV="${STREAM_GPU_VENV:-$FORMA_ROOT/.venv_e10}" SINGULARITYENV_TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0 taskset -c "$PROD_CPUS" \
      "$EXPERIMENTS_DIR/run.sh" "$CODE/v3_work/stream/gpu_producer.py" --ring "$RING" --ring-gb "$RGB" --k-eig "$K" \
      --evecs-dtype fp32 --sources "$SOURCES" --provenance --canonical-gt --expr-frac "$EF" --seed "$PSEED" \
      --views "$VIEWS" --label-draw "$LD" ${LW:+--label-weights "$LW"} ${XS:+--expr-scale "$XS"} \
      ${XT:+--xtemplate "$XT"} ${XTM:+--xtemplate-mode "$XTM"} $([[ "$REL" == 1 ]] && echo --release) ${FEXCL:+--famos-exclude "$FEXCL"} --device "cuda:$i" \
      --cpu-workers "$GPW" --pool-size "${STREAM_GPU_POOL:-6}" --max-cached "${STREAM_GPU_MAX_CACHED:-0}" ${STREAM_GPU_CACHE_GIB:+--cache-gib "$STREAM_GPU_CACHE_GIB"} \
      $([[ "$GRATE" == auto ]] && echo --auto-rate "$E/train.log" --max-rate "${STREAM_GPU_RATE0:-8}" || echo --max-rate "$GRATE") \
      --stats-every 60 --summary "$E/producer_g$i.json" > "$E/producer_g$i.log" 2>&1 &
  done
fi
if [[ "${STREAM_GPU_PRODUCER:-0}" != 1 || "${STREAM_GPU_HYBRID:-0}" == 1 ]]; then
  # hybrid (STREAM_GPU_HYBRID=1): the CPU producers too, on the same ring, with the CPUs left by the GPU producers
  if [[ "${STREAM_GPU_PRODUCER:-0}" == 1 ]]; then
    NPROD=$(( NPROD - G * (GPW + 2) > 1 ? NPROD - G * (GPW + 2) : 1 ))
    log "hybrid: producer.py too, with $NPROD processes on the same ring"
  fi
  EXPERIMENTS_NV= "$EXPERIMENTS_DIR/run.sh" "$CODE/v3_work/stream/producer.py" --ring "$RING" --ring-gb "$RGB" --n-proc "$NPROD" --k-eig "$K" \
    --evecs-dtype fp32 --sources "$SOURCES" --provenance --canonical-gt --expr-frac "$EF" --seed "$PSEED" \
    --views "$VIEWS" --label-draw "$LD" $([[ "$GEOM" == 1 ]] && echo --geom-only) \
    ${MMAUG:+--mm-aug "$MMAUG"} ${PART:+--partial-p "$PART"} ${PAREA:+--partial-area "$PAREA"} \
    ${FSUB:+--subdiv "flame2023=$FSUB"} ${LW:+--label-weights "$LW"} ${XS:+--expr-scale "$XS"} $([[ "$REL" == 1 ]] && echo --release) ${FEXCL:+--famos-exclude "$FEXCL"} \
    ${XT:+--xtemplate "$XT"} ${XTM:+--xtemplate-mode "$XTM"} --cpus "$PROD_CPUS" --stats-every 60 --summary "$E/producers.json" > "$E/producers.log" 2>&1 &
fi
PRODS=$(jobs -p)                           # the producers (STREAM_BENCH_FREEZE below)
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader -l 5 >> "$E/gpu.csv" 2>/dev/null &
(
  cg=$(awk -F: '$2=="memory"||$2==""{print $3}' /proc/self/cgroup | head -1)
  while true; do
    cur=$(cat /sys/fs/cgroup/memory${cg%/step_*}/memory.usage_in_bytes 2>/dev/null \
          || cat /sys/fs/cgroup${cg%/step_*}/memory.current 2>/dev/null || echo nan)
    echo "$(date +%s),$cur,$(du -sb "$RING" 2>/dev/null | cut -f1)"
    sleep 30
  done
) >> "$E/mem.csv" &
MIN=$(( G * 8 > 16 ? G * 8 : 16 ))
until [[ $(ls "$RING/shards" 2>/dev/null | wc -l) -ge $MIN ]]; do
  sleep 5
  kill -0 %1 2>/dev/null || { log "ERROR: producers dead"; tail -20 "$E/producers.log"; exit 3; }
done
log "ring ready: $(ls "$RING/shards" | wc -l) shards"
if [[ -n "${STREAM_BENCH_FREEZE:-}" ]]; then
  # speed measurements ONLY (experiments/massive/bench_speed.sbatch): with N shards in the ring the producers are killed (with
  # all their descendants) and the trainer runs alone on the remaining shards (with STREAM_REUSE_HARD=0 it reuses them)
  until [[ $(ls "$RING/shards" | wc -l) -ge $STREAM_BENCH_FREEZE ]]; do sleep 5; done
  desc() { local c; for c in $(pgrep -P "$1"); do desc "$c"; done; echo "$1"; }
  # KILL: on TERM the gpu_producers hang (measured, job <job>) and hold the GPU and the end-of-run `wait %1`
  for p in $PRODS; do kill -KILL $(desc "$p") 2>/dev/null || true; done
  sleep 10
  log "measurement: produttori fermati (producers stopped) with $(ls "$RING/shards" | wc -l) shards, the trainer runs alone"
fi

# --- trainer ---------------------------------------------------------------------------------------------
C3F="$EXPERIMENTS_RUNS/evidence/trainer_v3/ablations/c3f"
CGT="$FORMA_ROOT/datasets/CANONICAL_GT/train"
ARMF=(--area robust --area-robust smooth --dropout 0.0 --gt-keep-scale --input-norm global
      --scale-table "$EXPERIMENTS_RUNS/evidence/stream/scale_remesh500.npz" --stream-scale 0)
case "$([[ "$OSP" == 1 ]] && echo open || echo "$ARM")" in
  factorized|factorized2)
    KAPPA=$(python3 -c "import json; print(repr(json.load(open('$C3F/fr_params.json'))['kappa']))")
    ARMF+=(--head "$ARM" --size-table "$CGT/centroid_size_bfm_ict_gnm.npz" --scale-aug 0.8,1.25
           ${SMASK:+--size-mask-domains "$SMASK"} --gt-scale "$KAPPA" --stream-gt sr --dist_npz "$C3F/gt_sr.npz") ;;
  ctrlfr)
    ARMF+=(--stream-gt fr --dist_npz "$C3F/gt_frcal.npz") ;;
  open)      # STREAM_OPEN_SPACE=1: the factorized head without the online-eval sources (above)
    ARMF=(--area robust --area-robust smooth --dropout 0.0 --input-norm global --stream-scale 0 --head factorized
          --scale-aug 0.8,1.25 ${SMASK:+--size-mask-domains "$SMASK"} --stream-gt sr --stream-gt-mm "$OGT") ;;
  unified)
    ARMF=(--area robust --area-robust smooth --dropout 0.0 --stream-gt unified
          --dist_npz face_embedding/gt_encdec/autoencoder/latent_analysis/gt_distance_matrix/normalized_matrix_distances.npz) ;;
  *) log "ERROR: STREAM_ARM=$ARM"; exit 2 ;;
esac
EXTRA=()
[[ -n "${STREAM_EXTRA:-}" ]] && EXTRA+=(--stream-extra "$STREAM_EXTRA" --stream-extra-mirror "$JOBTMP/mirror" --stream-extra-mirror-threads "${STREAM_MIRROR_THREADS:-2}")
EP=$(( (T + S - 1) / S ))
# checkpoint (weights + EMA, epochNNN.pth 11.7 MB + epochNNN_ema.pth 2.9 MB in C3M) every ~10% of the run and at the end
CMD=("$CODE/v3_work/stream/train_stream.py" --stream "$RING" --stream-reuse "$R" --stream-rot "$ROT" --stream-sources "$SOURCES" --stream-log-views
  --stream-wait-s 1800 --total-steps "$T" --steps-per-epoch "$S" --epochs "$EP"
  $([[ "$OSP" == 1 ]] || echo --data_dir datasets/REMESH/npz_data_topo_500_withops_areanorm --no-cache)
  "${RECIPE_V1[@]}" --batch_subjects "$IDS" --max_meshes_per_subject_train "$MPI"
  $([[ -n "$LRS" ]] && echo --lr-steps "$LRS" || echo --lr-constant)
  --stream-batch-domains "$BDOM" --stream-log-batches "${STREAM_LOG_BATCHES:-200}"
  --forward "${STREAM_FORWARD:-groups}" --fast-data --ema-decay 0.999 --train-threads "$CPR"
  --eval_every "${STREAM_EVAL_EVERY:-$(( EP > 10 ? EP / 10 : 1 ))}"
  --save_every "${STREAM_SAVE_EVERY:-$(( EP > 10 ? EP / 10 : 1 ))}"
  --seed "$SEED" --runs_root "$STREAM_OUT/runs" --log-every 50 --ckpt-minutes "${STREAM_CKPT_MIN:-20}"
  "${ARMF[@]}" "${EXTRA[@]}")
# scaling pilot: only if requested (otherwise the launch line, and the run dir, are those as before)
[[ -n "${STREAM_WIDTH:-}" ]] && CMD+=(--width "$STREAM_WIDTH")
[[ -n "${STREAM_BLOCKS:-}" ]] && CMD+=(--n_blocks "$STREAM_BLOCKS")
[[ -n "${STREAM_WARMUP:-}" ]] && CMD+=(--warmup-steps "$STREAM_WARMUP")
[[ "${STREAM_REUSE_HARD:-0}" == 1 ]] && CMD+=(--stream-reuse-hard)
[[ "${STREAM_GRAD_CKPT:-0}" == 1 ]] && CMD+=(--grad-ckpt)
[[ -n "${STREAM_BACKBONE:-}" ]] && CMD+=(--backbone "$STREAM_BACKBONE")
[[ "$GEOM" == 1 ]] && CMD+=(--stream-geom-only)
[[ -n "${STREAM_TRAIN_ARGS:-}" ]] && { read -ra TA <<< "$STREAM_TRAIN_ARGS"; CMD+=("${TA[@]}"); }
printf '%q ' "${CMD[@]}" > "$E/launch.txt"; echo >> "$E/launch.txt"
if [[ "${STREAM_EXPECT_RESUME:-0}" == 1 ]]; then
  # restart or continuation: the run dir of THIS launch line must have last.pth (train_stream.py, check only)
  export FORMA_EXPECT_RESUME=1
  if ! FORMA_CHECK_RESUME_ONLY=1 "$EXPERIMENTS_DIR/run.sh" "${CMD[@]}" > "$E/resume_check.log" 2>&1; then
    log "ERROR: $(grep -m1 '^\[resume\]' "$E/resume_check.log" || tail -3 "$E/resume_check.log")"
    exit 3
  fi
  log "$(grep -m1 '^\[resume\]' "$E/resume_check.log")"
fi
export FORMA_STACK_DUMP_S="${FORMA_STACK_DUMP_S:-0}"
if [[ "$REL" == 1 || "${STREAM_STEP_JSONL:-0}" == 1 ]]; then
  export FORMA_STEP_JSONL="$STREAM_OUT/steps.jsonl" FORMA_STEP_JSONL_EVERY="${STREAM_STEP_JSONL_EVERY:-10}"
fi
WATCH=()
if [[ -n "$HOUT" && "$NODE" == 0 ]]; then
  # held-out watcher: GPU 0 of the node, 2 threads, on the producer CPUs; never used for checkpoint selection
  WATCH=("$CODE/experiments/massive/heldout.py" watch --heldout "$HOUT" --runs "$STREAM_OUT/runs"
         --out "$STREAM_OUT/monitor/heldout.jsonl" --device cuda:0
         ${STREAM_HELDOUT_DOMAINS:+--domains "$STREAM_HELDOUT_DOMAINS"})
  OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 taskset -c "$PROD_CPUS" "$EXPERIMENTS_DIR/run.sh" "${WATCH[@]}" \
    >> "$E/heldout_watch.log" 2>&1 &
  WPID=$!
  log "held-out watcher $HOUT (pid $WPID) -> $STREAM_OUT/monitor/heldout.jsonl"
fi
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
[[ -n "${STREAM_NCCL_IB_HCA:-}" ]] && export NCCL_IB_HCA="$STREAM_NCCL_IB_HCA"
# Resume after a crash: a NEW torchrun per attempt (--max-restarts 0, new rendezvous and port), which restarts
# from last.pth (--resume auto). The elastic restart INSIDE the same torchrun over several nodes hangs in the first
# NCCL collective (measured on 9 October, 1 + 1 GPU): this is why it is not used.
ATT=0
TERMED=""
TPID=""
if [[ "${STREAM_PREEMPTIBLE:-1}" == 1 ]]; then
  export FORMA_PREEMPT_SAVE=1
  trap 'TERMED=1; [[ -n "$TPID" ]] && kill -TERM "$TPID" 2>/dev/null' TERM
  log "preemptible: on SIGTERM the trainer saves at the current step; checkpoint every ${STREAM_CKPT_MIN:-20} min"
fi
while :; do
  XC=()
  [[ -n "${STREAM_TEST_CRASH:-}" && "$ATT" == 0 && "$RST" == 0 ]] && XC=(--test-crash-at-step "$STREAM_TEST_CRASH")
  log "torchrun attempt $ATT (attempt): $NN nodes, $G ranks here, rendezvous $STREAM_MASTER:$(( STREAM_PORT + ATT ))"
  TR=(taskset -c "$TRAIN_CPUS" "$EXPERIMENTS_DIR/run.sh" -m torch.distributed.run
    --nnodes "$NN" --nproc-per-node "$G" --rdzv-backend c10d --rdzv-endpoint "$STREAM_MASTER:$(( STREAM_PORT + ATT ))"
    --rdzv-id "${SLURM_JOB_ID:-manual}_${RST}_$ATT" --max-restarts 0 "${CMD[@]}" "${XC[@]}")
  set +e
  if [[ "${STREAM_PREEMPTIBLE:-1}" == 1 ]]; then
    # in the background: wait is interrupted by the trap (a foreground command would postpone it to its end)
    OMP_NUM_THREADS="$CPR" MKL_NUM_THREADS="$CPR" "${TR[@]}" \
      > >(stdbuf -oL tr '\r' '\n' | grep --line-buffered -v '%|\|FloatTensor\|SparseTensor' >> "$E/train.log") 2>&1 &
    TPID=$!
    [[ -n "$TERMED" ]] && kill -TERM "$TPID" 2>/dev/null    # SIGTERM arrived before this attempt
    while :; do
      wait "$TPID"
      rc=$?
      kill -0 "$TPID" 2>/dev/null || break
    done
    TPID=""
  else
    OMP_NUM_THREADS="$CPR" MKL_NUM_THREADS="$CPR" "${TR[@]}" 2>&1 \
      | stdbuf -oL tr '\r' '\n' | grep --line-buffered -v '%|\|FloatTensor\|SparseTensor' >> "$E/train.log"
    rc=${PIPESTATUS[0]}
  fi
  set -e
  log "trainer finished rc=$rc (attempt $ATT)"
  [[ "$rc" == 0 ]] && break
  [[ -n "$TERMED" ]] && { log "SIGTERM (preemption or requeue): no new attempt"; break; }
  ATT=$(( ATT + 1 ))
  [[ "$ATT" -gt "${STREAM_ATTEMPTS:-3}" ]] && break
  sleep 30
done
kill %1 2>/dev/null || true
wait %1 2>/dev/null || true
if [[ ${#WATCH[@]} -gt 0 ]]; then
  kill "$WPID" 2>/dev/null || true
  if [[ "$rc" == 0 ]]; then      # end of run: the final checkpoints, in the foreground
    OMP_NUM_THREADS=4 "$EXPERIMENTS_DIR/run.sh" "${WATCH[@]}" --once >> "$E/heldout_watch.log" 2>&1 || true
    log "held-out: final pass done ($STREAM_OUT/monitor/heldout.jsonl)"
  fi
fi
[[ "$NODE" == 0 ]] && python3 "$CODE/v3_work/stream/summarize_run.py" "$E" | tee -a "$E/node.log" || true
exit "$rc"
