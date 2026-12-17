#!/usr/bin/env bash
#SBATCH --job-name=forma-stream-massive
#SBATCH --chdir=<local-path>
#SBATCH --output=<local-path>
#SBATCH --error=<local-path>
#SBATCH --open-mode=append
#SBATCH --partition=<partition>
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=l40s:1
#SBATCH --cpus-per-gpu=20
#SBATCH --mem-per-gpu=80G
#SBATCH --time=02:00:00
#SBATCH --requeue
#
# Streaming run (P1) with the E12 GT, on one or more nodes: on EACH node producers + RAM ring + the node's DDP ranks
# (torchrun with c10d rendezvous across nodes), body in massive_node.sh (one srun per node).
#   trial, 1 GPU:     STREAM_SOURCES=validated sbatch v3_work/stream/slurm/massive.sbatch   (STREAM_STEPS=2000 ...)
#   short trials of the configuration (2 and 6 + 6 L40S): trial_validated.sbatch
#   main run, 12 L40S = 6 + 6 (SAME number of GPUs per node):
#     STREAM_SOURCES=<preset> sbatch --nodes=2 --gpus-per-node=l40s:6 --time=2-00:00:00 v3_work/stream/slurm/massive.sbatch
#   NO 8 + 4: with a different number of GPUs across nodes the first NCCL all_reduce never finishes (measured on 9
#   October with 2 + 1 GPUs: RoCE, socket, Ring, Tree, PXN/P2P/SHM off, NCCL 2.22 and the one of pytorch_25.09; 1 + 1,
#   1 + 1 + 1 and 2 + 2 work). A heterogeneous job (components separated by ':') starts only with STREAM_ALLOW_HETERO=1
#   and equal GPUs per component (e.g. 2 A100 of <host> + 2 L40S, tested).
#   A100 (secondary): sbatch -p <partition> --qos=<qos> --gpus-per-node=a100:8 --cpus-per-gpu=28 \
#            --mem-per-gpu=110G --time=2-00:00:00 v3_work/stream/slurm/massive.sbatch
# Resume: --requeue + the trainer's --resume auto + checkpoint at the current step on SIGTERM (STREAM_PREEMPTIBLE=1, the
# default, massive_node.sh). The run dir depends on the job (the ring /tmp/<job>_stream/r0 is in the hash) but not on restarts;
# the ring is refilled from scratch, the producers restart with new seeds (SEED + 1000 x node + 100000 x segment, written in
# every group; segment = previous starts of the run, lines of $STREAM_OUT/segments.log).
# Frozen code: at the first start slurm/code_snapshot.py copies the repo code (*.py, *.sh, *.sbatch) into
# $STREAM_OUT/code and this script re-executes itself from there: massive_node.sh, producers and trainer use the copy, the
# data stay those of the repo (same paths in the launch line, hence same run dir). At every restart the copy is
# verified (sha256 of the manifest) and resuming is mandatory: without last.pth in the run dir, an explicit error
# (massive_node.sh, STREAM_EXPECT_RESUME), never a restart from zero; a restart without the copy is an error.
# Continuation after a TIMEOUT with a new job: the same STREAM_OUT (the job of the first start, STREAM_RUN_TAG, is
# read from $STREAM_OUT/run_tag) and the same variables:
#   STREAM_OUT=<STREAM_OUT of the run> STREAM_SOURCES=<the same> sbatch <the same options> v3_work/stream/slurm/massive.sbatch
# Variables (default = the short trial; recipe and differences from the C3F/C3M arms at the top of massive_node.sh):
#   STREAM_SOURCES  MANDATORY, no default (without it, the job exits with an error). Presets (sources.SOURCE_PRESETS):
#                     validated = bfm2019, ict, gnm: the domains of the decisive C3F/C3M arms (BFM REMESH, ICT, GNM), with
#                                 BFM 2019 in place of BFM REMESH (3DDFA), which the stream does not have;
#                     max       = bfm2019, ict, gnm, flame2023, famos (= massive, the earlier preset: + FLAME 2023 Open
#                                 and FaMoS TRAIN, 80 people);
#                     open_core = gnm, ict, flame2023 (open core); or a list of domains
#   STREAM_ARM      factorized | factorized2 | ctrlfr (standard head on GT-FR) | unified (the earlier unified GT)
#   STREAM_IDS_PER_RANK (5), STREAM_MESHES_PER_ID (6), STREAM_VIEWS (producer views per identity, = MESHES)
#   STREAM_BATCH_DOMAINS (single; mixed = domains mixed within the batch), STREAM_SIZE_MASK (empty; e.g. bfm2019)
#   STREAM_RECIPE   data default: c3m (with validated: C3M expression shares per domain, no mm_aug,
#                   no rotation at every use, discretizations without replacement) | max (with the other presets:
#                   the deviations); details and numbers at the top of massive_node.sh. Each one can be overridden by:
#   STREAM_EXPR_FRAC (c3m bfm2019=0,ict=0.2315,gnm=0.1968; max 0.5), STREAM_ROT (c3m 0; max 30,15,10),
#   STREAM_LABEL_DRAW (c3m perm; max replace), STREAM_MM_AUG (below)
#   STREAM_STEPS, STREAM_SPE (steps per epoch), STREAM_K (64|128), STREAM_REUSE (soft cap, 4),
#   STREAM_SAVE_EVERY, STREAM_EVAL_EVERY (epochs; default ~10% of the run), STREAM_LOG_BATCHES (200: domain and sources of the
#   first batches per rank, runs/*/batch_domains_rank<r>.csv)
#   STREAM_FORWARD (groups; sequential = the v2 path), FORMA_STREAM_PROFILE=1 (per-phase timings)
#   STREAM_MM_AUG   probabilities of the multipliers (c3m empty = pure; max hybrid=0.3,expr_transfer=0.15,rbf=0.15)
#   STREAM_RING_GB_PER_GPU (10), STREAM_TRAIN_CPUS_PER_RANK (8), STREAM_EXTRA (shared rings, e.g. shared storage),
#   STREAM_MIRROR_THREADS (2)
#   STREAM_OUT (experiments/runs/evidence/stream/massive_<job>), STREAM_SEED (1234), STREAM_TEST_CRASH (step, tests only)
#   STREAM_PREEMPTIBLE (1: on SIGTERM the trainer saves at the current step; 0 = trainer in the foreground, as before),
#   STREAM_CKPT_MIN (20: resume checkpoint every N minutes; enters the run-dir hash: equal across starts)
set -euo pipefail
if [[ -z "${STREAM_SOURCES:-}" ]]; then
  echo "[massive] ERROR: STREAM_SOURCES is mandatory (validated | max | open_core | list of domains), no default" >&2
  exit 2
fi
if [[ -z "${STREAM_CODE:-}" ]]; then
  # --- before the rest: copy of the code (first start) or its verification (restart, continuation), then this
  # script re-executes itself from the copy. FORMA_ROOT and EXPERIMENTS_RUNS stay the live repo: data and launch-line paths
  export FORMA_ROOT="${FORMA_ROOT:-$PWD}"
  export EXPERIMENTS_RUNS="${EXPERIMENTS_RUNS:-$FORMA_ROOT/experiments/runs}" EXPERIMENTS_LOGS="${EXPERIMENTS_LOGS:-$FORMA_ROOT/experiments/logs}"
  export STREAM_OUT="${STREAM_OUT:-$EXPERIMENTS_RUNS/evidence/stream/massive_${SLURM_JOB_ID:-manual}}"
  mkdir -p "$STREAM_OUT"
  STREAM_OUT="$(cd "$STREAM_OUT" && pwd)"
  export STREAM_CODE="$STREAM_OUT/code"
  if [[ -f "$STREAM_CODE/MANIFEST.json" ]]; then
    python3 "$STREAM_CODE/v3_work/stream/slurm/code_snapshot.py" verify "$STREAM_CODE" 2>&1 | tee -a "$STREAM_OUT/massive.log"
    export STREAM_RUN_TAG="${STREAM_RUN_TAG:-$(cat "$STREAM_OUT/run_tag" 2>/dev/null || echo "${SLURM_JOB_ID:-manual}")}"
    export STREAM_EXPECT_RESUME=1
  elif [[ "${SLURM_RESTART_COUNT:-0}" -gt 0 ]]; then
    echo "[massive] ERROR: restart ${SLURM_RESTART_COUNT} without the code copy ($STREAM_CODE/MANIFEST.json)" >&2
    exit 2
  else
    python3 "$FORMA_ROOT/v3_work/stream/slurm/code_snapshot.py" make "$FORMA_ROOT" "$STREAM_CODE" 2>&1 \
      | tee -a "$STREAM_OUT/massive.log"
    export STREAM_RUN_TAG="${STREAM_RUN_TAG:-${SLURM_JOB_ID:-manual}}"
    echo "$STREAM_RUN_TAG" > "$STREAM_OUT/run_tag"
  fi
  exec bash "$STREAM_CODE/v3_work/stream/slurm/massive.sbatch"
fi
source "$STREAM_CODE/experiments/env.sh"
cd "$FORMA_ROOT"
# segment = previous starts of the run (producer seeds, massive_node.sh); code version in the recipes
SEG=0
[[ -f "$STREAM_OUT/segments.log" ]] && SEG=$(wc -l < "$STREAM_OUT/segments.log")
echo "$SEG job=${SLURM_JOB_ID:-} restart=${SLURM_RESTART_COUNT:-0} $(date +%F_%T)" >> "$STREAM_OUT/segments.log"
export STREAM_SEGMENT="$SEG"
export FORMA_CODE_VERSION="$(python3 "$STREAM_CODE/v3_work/stream/slurm/code_snapshot.py" version "$STREAM_CODE")"
# nodes: those of the job or, in a heterogeneous job, of its components in order (massive_node.sh derives index and count)
if [[ -n "${SLURM_HET_SIZE:-}" ]]; then
  NL=""; for i in $(seq 0 $(( SLURM_HET_SIZE - 1 ))); do v="SLURM_JOB_NODELIST_HET_GROUP_$i"; NL+="${NL:+,}${!v}"; done
  SRUN=(--het-group="$(seq -s, 0 $(( SLURM_HET_SIZE - 1 )))")
else
  NL="$SLURM_JOB_NODELIST"; SRUN=(--ntasks-per-node=1)
fi
export STREAM_NODES=$(scontrol show hostnames "$NL" | awk '!s[$0]++' | xargs)
export STREAM_MASTER=${STREAM_NODES%% *}
if [[ -n "${SLURM_HET_SIZE:-}" && $(wc -w <<< "$STREAM_NODES") -ne $SLURM_HET_SIZE ]]; then
  echo "[massive] ERROR: two components on the same node ($NL): use --nodelist or --exclude per component" >&2
  exit 2
fi
if [[ -n "${SLURM_HET_SIZE:-}" && "${STREAM_ALLOW_HETERO:-0}" != 1 ]]; then
  echo "[massive] ERROR: heterogeneous job: NCCL hangs if the GPUs per node differ (see above);" \
       "STREAM_ALLOW_HETERO=1 only with the same number of GPUs in every component" >&2
  exit 2
fi
export STREAM_PORT=$(( 29400 + ${SLURM_JOB_ID:-0} % 500 ))
echo "[massive] $(date +%F_%T) job=${SLURM_JOB_ID:-} restart=${SLURM_RESTART_COUNT:-0} segmento=$SEG" \
     "nodes=$STREAM_NODES rendezvous=$STREAM_MASTER:$STREAM_PORT arm=${STREAM_ARM:-factorized} sources=$STREAM_SOURCES" \
     "code=$STREAM_CODE ($FORMA_CODE_VERSION) tag=${STREAM_RUN_TAG:-${SLURM_JOB_ID:-manual}} resume=${STREAM_EXPECT_RESUME:-0}" \
  | tee -a "$STREAM_OUT/massive.log"
# one task per node, with all the CPUs and GPUs of the node in the job
srun "${SRUN[@]}" --kill-on-bad-exit=1 bash "$STREAM_CODE/v3_work/stream/slurm/massive_node.sh"
echo "[massive] $(date +%F_%T) end" | tee -a "$STREAM_OUT/massive.log"
