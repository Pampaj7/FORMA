#!/usr/bin/env bash
# One arm of the v3 ablations on the E1 C3F cell (protocol: experiments/runs/evidence/trainer_v3/ablation_protocol.md).
# Same data, blocks, order, steps and recipe as e1_train_body.sh (cell c3f): split_c3f.json, spec of the at-scale
# run with 4 blocks, T 21.096, S 293, eval every 6 epochs, checkpoints at epochs 36 and 72, seed 1234. Operators
# from the shared store (build_store.sbatch). Sequential forward with --fast-data (= v2), EMA 0.999.
# Resume: fixed run dir per arm, --resume auto from checkpoints/last.pth (checkpoint every 20 minutes).
set -euo pipefail
source "${FORMA_ROOT:-$PWD}/experiments/env.sh"
cd "$FORMA_ROOT"
source "$EXPERIMENTS_DIR/data_scale/recipe_v1.sh"
ARM="${FORMA_V3_ARM:?FORMA_V3_ARM=ctrl|area|arearobust|bal|ugtmix}"
C="$EXPERIMENTS_RUNS/evidence/trainer_v3/ablations/c3f"
STORE="${FORMA_V3_STORE:-/tmp/forma_v3_store_c3f}"
GT="$C/gt.npz"
# backbone ablation on the Compact recipe (experiments/backbone_ablation/PLAN_v2.md): factorized<encoder> = the factorized
# arm with --backbone (point_v3.py) and the width that matches the parameters (as experiments/scaling_pilot/launch.sh)
# factorizeddnrerun: control, the factorized FORMA-Compact (DiffusionNet) relaunched under a NEW NAME (never in the
# paper's run dir) on the same store and the same GPUs as the encoders
BB="" BBW="" FH="$ARM" NOAUG=""
case "$ARM" in
  factorizeddgcnn|factorizeddgcnnpure)       BB=dgcnn BBW=428 FH=factorized ;;
  factorizedpointnet|factorizedpointnetpure) BB=pointnet BBW=328 FH=factorized ;;
  factorizeddnrerun)                         FH=factorized ;;
  # factorizednoaug: the factorized FORMA-Compact WITHOUT --scale-aug (a control with the same augmentation as dual,
  # not reported), code of the repo as factorized and dual
  factorizednoaug)                           FH=factorized NOAUG=1 ;;
  # variants without operators (experiments/point_variants/PREREG_point.md), pointnet width; pnctrl = pointnet_pure on the
  # geometry-only store (control of the data path, run dir different from that of part A)
  factorizedpnctrlpure)                      BB=pointnet BBW=328 FH=factorized ;;
  factorizedpnstratpure|factorizedpnfourierpure|factorizedbpspure)
                                             BB=${ARM#factorized}; BB=${BB%pure}; BBW=328; FH=factorized ;;
esac
[[ "$ARM" == *pure ]] && BB+=_pure
case "$ARM" in
  ctrl)       EXTRA=() ;;
  area)       EXTRA=(--area on) ;;
  arearobust) EXTRA=(--area robust --area-robust smooth) ;;
  bal)        EXTRA=(--sampler balanced --domain-alpha 0.0) ;;
  ugtmix)     EXTRA=(--gt unified --sampler balanced --domain-alpha 1.0 --batch-domains mixed --no-domain-blocked)
              GT="$C/gt_unified.npz" ;;
  loginv)     EXTRA=(--loss log+inv) ;;   # amendment of 9 October (ablation_protocol_amendment_2026-10-09.md)
  # robal = arearobust + bal, the two flags adopted together (internal design note, not included)
  # factorized_protocol.md (GT of E12): factorized = u on raw GT-SR x kappa, s on log S_i of E12; ctrlfr = standard
  # head on calibrated GT-FR; both with global input. Data: prepare_fr.sbatch, build_factorized_data.sbatch.
  robal)      EXTRA=(--area robust --area-robust smooth --sampler balanced --domain-alpha 0.0) ;;
  factorized|factorized2|ctrlfr|factorizeddgcnn|factorizeddgcnnpure|factorizedpointnet|factorizedpointnetpure|factorizeddnrerun|\
  factorizednoaug|factorizedpnctrlpure|factorizedpnstratpure|factorizedpnfourierpure|factorizedbpspure)
              [[ -f "$C/scale_table.npz" && -f "$C/fr_params.json" ]] || { echo "ERROR: data of $ARM missing" >&2; exit 3; }
              # dropout 0 (amendment 2 of factorized_protocol.md): with 0.1 s has a train/eval bias of -0.21 in log
              EXTRA=(--area robust --area-robust smooth --sampler balanced --domain-alpha 0.0
                     --input-norm global --scale-table "$C/scale_table.npz" --dropout 0.0)
              if [[ "$ARM" == factorized* ]]; then   # factorized2: u on normalized Xn, s = log R + delta (amendment 3)
                KAPPA=$(python3 -c "import json; print(repr(json.load(open('$C/fr_params.json'))['kappa']))")
                EXTRA+=(--head "$FH" --size-table "$FORMA_ROOT/datasets/CANONICAL_GT/train/centroid_size_bfm_ict_gnm.npz")
                [[ -n "$NOAUG" ]] || EXTRA+=(--scale-aug 0.8,1.25)
                EXTRA+=(--gt-scale "$KAPPA" --size-mask-domains bfm)
                GT="$C/gt_sr.npz"
                [[ -z "$BB" ]] || EXTRA+=(--backbone "$BB" --width "$BBW")
              else
                GT="$C/gt_frcal.npz"
              fi ;;
  # dual head (internal design note, not included): z_F on calibrated GT-FR (as ctrlfr), u on raw GT-SR x kappa (as
  # factorized), weights 1/1; recipe of the arms above, no size branch (as slurm/dual_short.sbatch, job <job>)
  dual)       [[ -f "$C/scale_table.npz" && -f "$C/fr_params.json" ]] || { echo "ERROR: data of $ARM missing" >&2; exit 3; }
              KAPPA=$(python3 -c "import json; print(repr(json.load(open('$C/fr_params.json'))['kappa']))")
              EXTRA=(--area robust --area-robust smooth --sampler balanced --domain-alpha 0.0
                     --input-norm global --scale-table "$C/scale_table.npz" --dropout 0.0
                     --head dual --dist-npz-shape "$C/gt_sr.npz" --gt-scale-shape "$KAPPA" --lambda-form 1.0 --lambda-shape 1.0)
              GT="$C/gt_frcal.npz" ;;
  *) echo "ERROR: arm $ARM" >&2; exit 2 ;;
esac
[[ -f "$STORE/index.npz" && -f "$STORE/manifest.json" ]] || { echo "ERROR: store $STORE incomplete on $(hostname)" >&2; exit 3; }
# seed: FORMA_V3_SEED (default 1234, the usual arms); another seed also changes block_seed (spec_s<seed>.json) and
# the run dir (<arm>_s<seed>), as in the policy of the at-scale run
SEED="${FORMA_V3_SEED:-1234}"
SPEC="$C/spec.json"
RUNS_ROOT="$EXPERIMENTS_RUNS/evidence/trainer_v3/ablations/c3f_runs/$ARM"
if [[ "$SEED" != 1234 ]]; then
  SPEC="$C/spec_s$SEED.json"
  RUNS_ROOT="${RUNS_ROOT}_s$SEED"
  [[ -f "$SPEC" ]] || { echo "ERROR: $SPEC missing (prepare_fr.sbatch)" >&2; exit 3; }
fi
mkdir -p "$RUNS_ROOT"
# backbone-ablation arms (FH != ARM): FROZEN code (v3_work/stream/slurm/code_snapshot.py), the same one
# at the first start and at every restart after a requeue; the other arms from the repo, as always
CODE="" TRAIN_PY=v3_work/trainer/train_v3.py
if [[ "$FH" != "$ARM" && -z "$NOAUG" ]]; then
  CODE="${FORMA_V3_CODE:-$EXPERIMENTS_RUNS/backbone_ablation/code_c3f}"
  python3 "$CODE/v3_work/stream/slurm/code_snapshot.py" verify "$CODE" || { echo "ERROR: frozen copy $CODE" >&2; exit 3; }
  TRAIN_PY="$CODE/$TRAIN_PY"
fi
CMD=("$TRAIN_PY" --total-steps 21096 --steps-per-epoch 293
  --split-json "$C/split.json" --data-spec "$SPEC" --store "$STORE"
  --frozen-heldout "$EXPERIMENTS_DIR/data_scale/heldout_frozen.json" --train-threads 8
  --domain-blocked --eval_domain bfm --gt-keep-scale --lr-steps 81747:5e-5 --cache-workers 8
  "${RECIPE_V1[@]}" --epochs 72 --eval_every 6 --save_every 36 --seed "$SEED"
  --dist_npz "$GT" --runs_root "$RUNS_ROOT" --forward sequential --fast-data --ema-decay 0.999
  --ckpt-minutes 20 --log-every 500 "${EXTRA[@]}")
printf '%q ' "${CMD[@]}" > "$RUNS_ROOT/launch.txt"; echo >> "$RUNS_ROOT/launch.txt"
echo "[c3f] $(date +%F_%T) arm=$ARM seed=$SEED host=$(hostname) job=${SLURM_JOB_ID:-none} restart=${SLURM_RESTART_COUNT:-0}" \
  "code=$([[ -n "$CODE" ]] && echo "$CODE $(python3 "$CODE/v3_work/stream/slurm/code_snapshot.py" version "$CODE")" \
            || git -C "$FORMA_ROOT" describe --always --dirty 2>/dev/null || echo ?)" \
  | tee -a "$RUNS_ROOT/train.log"
nvidia-smi --query-gpu=name --format=csv,noheader || true
OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 "$EXPERIMENTS_DIR/run.sh" "${CMD[@]}" 2>&1 \
  | stdbuf -oL tr '\r' '\n' | grep --line-buffered -v '%|' >> "$RUNS_ROOT/train.log"
grep -E "steps executed|^Best" "$RUNS_ROOT/train.log" | tail -4 || true
[[ "$0" == /tmp/v3c3f_train_body_* ]] && rm -f "$0"
