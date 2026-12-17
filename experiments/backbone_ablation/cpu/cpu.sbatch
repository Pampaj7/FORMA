#!/usr/bin/env bash
#SBATCH --chdir=<local-path>
#SBATCH --partition=cpu,<partition>
#SBATCH --gres=NONE
#SBATCH --exclude=<host>,<host>
#SBATCH --output=<local-path>
# Part A (PLAN_v2.md) CPU only: evaluations of the e072 checkpoints of the Compact recipe with the paper pipelines.
#   embed <arm> <seed> [V root]       4 dev views (cpu_embed.py); V and root only for tests
#   calib <arm> <seed> [outdir]       c of calib_ckpt.sbatch (held-out, fact_calib.py calib-ckpt)
#   dev <arm> <seed>                  calib and embed together (one job per run: at most 12 CPU jobs at a time)
#   ct <arm> <seed> <source|all> [calib.json out]   cross-template (ct_cpu.py), c from calib; variants CT_VARIANTS
#                                     (default full, whole patch; common,full for FORMA-DGCNN, PREREG_dgcnn_ava.md)
#   score <V> <emb-root> <fvn-root> <calib.json> <out>   dev_eval.py score (reproduction test)
#   paper <matrix|rs> [arguments]     bb_compact.py (paper matrix and ranking stability)
# CPU_SAMPLING=native|cuda_replay (default cuda_replay, part A): sampling of the point arms in embed and calib.
# The screening arms (NATIVE, experiments/point_variants/PREREG_point.md) go ONLY in native (default; cuda_replay is
# an error) and have the label <arm>native: calibration in calib/<arm>native_s<seed>, embedding tag
# <arm>native[s<seed>] (cpu_embed.py); the sampling of the calibration is written in sampling.txt
set -euo pipefail
: "${SLURM_JOB_ID:?Slurm required}"
source "$PWD/experiments/env.sh"
export EXPERIMENTS_NV= CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
D=experiments/backbone_ablation/cpu
EVD="$PWD/experiments/runs/evidence/backbone_ablation/compact"
RUNS="$PWD/experiments/runs/evidence/trainer_v3/ablations/c3f_runs"
NATIVE=" factorizedpnctrlpure factorizedpnstratpure factorizedpnfourierpure factorizedbpspure factorizeddgcnnpure "
SAMP="${CPU_SAMPLING:-cuda_replay}" LAB="${2:-}"
if [[ "$NATIVE" == *" ${2:-} "* ]]; then
  SAMP="${CPU_SAMPLING:-native}" LAB="$2native"
  [[ "$SAMP" == native ]] || { echo "ERROR: $2 only with CPU_SAMPLING=native (PREREG_point.md)" >&2; exit 2; }
fi
ckpt() { local d="$RUNS/$1"; [[ "$2" == 1234 ]] || d+="_s$2"; local c=("$d"/v3_*/checkpoints/epoch072_ema.pth); [[ ${#c[@]} == 1 && -f "${c[0]}" ]]; echo "${c[0]}"; }
echo "[bbc-cpu] job=$SLURM_JOB_ID $* host=$(hostname) cpus=$SLURM_CPUS_PER_TASK $(date -Is)"
case "$1" in
  embed)
    pids=()
    for v in hifi3d facescape faceverse faceverse_neutral; do
      experiments/run.sh -u $D/cpu_embed.py "$v" --arm "$2" --seed "$3" ${4:+--tag "$4"} ${5:+--root "$5"} --workers 2 \
        --sampling "$SAMP" \
        > "experiments/logs/bbc-embed-$2-$3-$SLURM_JOB_ID-$v.log" 2>&1 &
      pids+=($!)
    done
    rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done
    (( rc == 0 )) ;;
  calib)
    o="${4:-$EVD/calib/${LAB}_s$3}"; mkdir -p "$o"; ck=$(ckpt "$2" "$3")
    # no silent overwrites: embeddings already made with another sampling (or, for NATIVE, an unknown one) = error
    if [[ -f "$o/embeddings.npz" ]] && { [[ -f "$o/sampling.txt" && "$(cat "$o/sampling.txt")" != "$SAMP" ]] ||
         [[ ! -f "$o/sampling.txt" && "$LAB" != "$2" ]]; }; then
      echo "ERROR: $o/embeddings.npz with another sampling" >&2; exit 2
    fi
    [[ -f "$o/embeddings.npz" ]] || { echo "$SAMP" > "$o/sampling.txt"; experiments/run.sh -u $D/cpu_calib.py --ckpt "$ck" \
      --emb "$o/embeddings.npz" --sampling "$SAMP" 2>&1 | tee "$o/embed.log"; }
    [[ -f "$o/embeddings.npz" ]]
    experiments/run.sh v3_work/trainer/tools/fact_calib.py calib-ckpt --ckpt "$ck" --arm factorized --emb "$o/embeddings.npz" \
      --out "$o/calib.json" ;;
  dev)
    bash "$0" calib "$2" "$3" & c=$!
    bash "$0" embed "$2" "$3"
    wait $c ;;
  ct)
    if [[ "$4" == all ]]; then for s in hifi3d facescape faceverse; do bash "$0" ct "$2" "$3" "$s" "${5:-}" "${6:+$6/$s}"; done; exit 0; fi
    UGT_THREADS=1 v3_work/unified_gt/run.sh -u $D/ct_cpu.py --ckpt "$(ckpt "$2" "$3")" --calib "${5:-$EVD/calib/${LAB}_s$3/calib.json}" \
      --label "bbc_${LAB}_s$3" --source "$4" --workers "$SLURM_CPUS_PER_TASK" --out "${6:-$EVD/ct/${LAB}_s$3/$4}" \
      --sampling "$SAMP" --variants "${CT_VARIANTS:-full}" ;;
  score)
    UGT_THREADS=1 v3_work/unified_gt/run.sh -u experiments/scaling_pilot/dev_eval.py score --tag "scale_v3$2fulle072" \
      --emb-root "$3" --fvn-root "$4" --calib "$5" --out "$6" --workers "$SLURM_CPUS_PER_TASK" ;;
  paper)
    UGT_THREADS=1 v3_work/unified_gt/run.sh -u experiments/backbone_ablation/bb_compact.py "$2" --workers "$SLURM_CPUS_PER_TASK" "${@:3}" ;;
  *) echo "mode $1" >&2; exit 2 ;;
esac
echo "[bbc-cpu] OK $(date -Is)"
