#!/usr/bin/env bash
#SBATCH --job-name=forma-gf-embed
#SBATCH --chdir=<local-path>
#SBATCH --output=<local-path>
#SBATCH --partition=<partition>
#SBATCH --qos=<qos>
#SBATCH --requeue
#SBATCH --exclude=<host>
#SBATCH --gres=NONE
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#
# FORMA-guided fit, G0: FORMA-Open encodings (DiffusionNet, epoch230_ema of release_open) of the pilot's original meshes
# (experiments/runs/guided_fit/vb_pilot.txt) and, as a control, of the original meshes of vb_control.txt (evaluated: Z already in
# the HIFI3D store, they are compared), CPU ONLY. The chain of bp_e3.sbatch (steps 2 and 4): areanorm operators k_eig 128
# (v2_work/potential/areanorm_operators.py), scale table (build_scale_table.py --view-dir --domain hifi3d), eval_v3.py
# + zs_embed.py with FORMA_V3_FACTORIZED_OUT=full, --device cpu. Output experiments/runs/guided_fit/embed_open/embeddings.npz;
# restartable (skipped if it already exists).
# --dist_npz: zs_embed uses it only to keep the subjects present in its names (zs_embed.py, gt_name_to_idx). By default
# here it is a NAMES-only file (the 500 of the pool, constant D_orig, no GT) built in $T; GF_DIST=<npz> replaces it
# (GF_DIST=datasets/HIFI3D/eval_view/gt_matrix.npz = as in job <job>, for the comparison), GF_EMB_OUT the output.
#   sbatch experiments/guided_fit/gf_embed.sbatch      (after gf_vb.sbatch)
set -euo pipefail
export EXPERIMENTS_NV="" CUDA_VISIBLE_DEVICES=""
source "${FORMA_ROOT:-$PWD}/experiments/env.sh"
cd "$FORMA_ROOT"
W=experiments/runs/guided_fit
OUT=${GF_EMB_OUT:-$W/embed_open/embeddings.npz}
[[ -s $OUT ]] && { echo "[gf-embed] $OUT already exists"; exit 0; }
CK=$(sed -n 's/^ckpt=//p' experiments/runs/evidence/trainer_v3/ablations/c3f_eval/form_hifi/data_328f2bfc1a/scale_v3factorizedmassopenfulle230_embed/eval_key.txt)
T="/tmp/forma_gf_embed_${SLURM_JOB_ID:-manual}"
trap 'rm -rf "$T"' EXIT
mkdir -p "$T/in" "$T/ops" "$(dirname "$OUT")"
echo "[gf-embed] host=$(hostname) job=${SLURM_JOB_ID:-none} $(date +%T) ckpt=$CK"
if [[ -z "${GF_DIST:-}" ]]; then
  GF_DIST="$T/names_only.npz"
  experiments/run.sh -c "import numpy as np, pathlib; n = sorted({p.name.split('_GTready_')[0] for p in pathlib.Path('datasets/HIFI3D/eval_view/npz').glob('id*_GTready_original.npz')}); D = np.ones((len(n), len(n)), np.float32); np.fill_diagonal(D, 0); np.savez('$GF_DIST', D_orig=D, names=np.asarray(n))"
fi
echo "[gf-embed] dist_npz=$GF_DIST"
for s in $(cat $W/vb_pilot.txt $W/vb_control.txt); do
  cp "datasets/HIFI3D/eval_view/npz/${s}_GTready_original.npz" "$T/in/"
done
N=${SLURM_CPUS_PER_TASK:-8}
pids=()
for (( i = 0; i < N; i++ )); do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 experiments/run.sh v2_work/potential/areanorm_operators.py \
    --input-dir "$T/in" --output-dir "$T/ops" --k-eig 128 --shard "$i/$N" > "$T/ops_$i.log" 2>&1 & pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
echo "[gf-embed] $(date +%T) operators: $(ls "$T/ops" | wc -l) of $(ls "$T/in" | wc -l)"
experiments/run.sh v3_work/trainer/tools/build_scale_table.py --view-dir "$T/in" --domain hifi3d --out "$T/scale_table.npz" --workers "$N"
FORMA_V3_SCALE_TABLES="$T/scale_table.npz" FORMA_V3_FACTORIZED_OUT=full FORMA_EVAL_SCENARIOS=clean \
  OMP_NUM_THREADS=$N MKL_NUM_THREADS=$N OPENBLAS_NUM_THREADS=$N \
  experiments/run.sh v3_work/trainer/eval_v3.py -- experiments/zs3dmm/zs_embed.py \
    --model_path "$CK" --checkpoint_selector best_by_clean --data_dir "$T/ops" \
    --dist_npz "$GF_DIST" --subject_split all --eval_fraction 0.2 --max_subjects 0 \
    --max_meshes_per_subject_eval 10 --preload_workers 4 --pair_mode cross_topology --seed 1234 --device cpu \
    --embeddings_out "$OUT"
echo "[gf-embed] OK $(date +%T)"
