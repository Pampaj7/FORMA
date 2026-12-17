#!/usr/bin/env bash
#SBATCH --job-name=forma-v3-c3f-factdata
#SBATCH --chdir=<local-path>
#SBATCH --output=<local-path>
#SBATCH --error=<local-path>
#SBATCH --partition=<partition>
#SBATCH --gres=NONE
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#
# Data of the C3F ``factorized`` arm (no GPU, restartable: outputs already written are skipped):
#   1. scale table of the meshes of the C3F store (tools/build_scale_table.py: area in mm^2 in the canonical frame
#      from the raw geometry, checked against the views) -> ablations/c3f/scale_table.npz;
#   2. tables of the eval views (HIFI3D eval_view, FaceScape dev eval_view and expr_view, FaceVerse expr_view)
#      -> factorized/scale_tables/<view>.npz (read by eval_v3 via FORMA_V3_SCALE_TABLES);
#   3. shape GT (kappa * dP, names and order of c3f/gt.npz) and centroid size of the 6,993 subjects
#      (tools/build_factorized_targets.py, unified-GT venv) -> ablations/c3f/factorized/.
set -euo pipefail
source "${FORMA_ROOT:-$PWD}/experiments/env.sh"
cd "$FORMA_ROOT"
export EXPERIMENTS_NV=
C="$EXPERIMENTS_RUNS/evidence/trainer_v3/ablations/c3f"
ST="$EXPERIMENTS_RUNS/evidence/trainer_v3/factorized/scale_tables"
mkdir -p "$ST" "$C/factorized"
W="${SLURM_CPUS_PER_TASK:-16}"
[[ -f "$C/scale_table.npz" ]] || OMP_NUM_THREADS=1 "$EXPERIMENTS_DIR/run.sh" v3_work/trainer/tools/build_scale_table.py \
  --spec "$C/spec.json" --split "$C/split.json" --out "$C/scale_table.npz" --workers "$W"
for v in hifi3d_eval:HIFI3D/eval_view:hifi3d devfs_eval:DEV_FACESCAPE/eval_view:facescape \
         devfs_expr:DEV_FACESCAPE/expr_view:facescape fv_expr:FACEVERSE_ZS/expr_view:faceverse; do
  IFS=: read -r name dir dom <<< "$v"
  [[ -f "$ST/$name.npz" ]] || OMP_NUM_THREADS=1 "$EXPERIMENTS_DIR/run.sh" v3_work/trainer/tools/build_scale_table.py \
    --view-dir "datasets/$dir/npz" --domain "$dom" --out "$ST/$name.npz" --workers "$W"
done
[[ -f "$C/factorized/gt_shape.npz" ]] || UGT_THREADS="$W" v3_work/unified_gt/run.sh \
  v3_work/trainer/tools/build_factorized_targets.py --ref-gt "$C/gt.npz" --split "$C/split.json" --out-dir "$C/factorized"
echo "[factdata] OK"
