#!/usr/bin/env bash
#SBATCH --job-name=forma-ugt
#SBATCH --chdir=<local-path>
#SBATCH --output=<local-path>
#SBATCH --error=<local-path>
#SBATCH --partition=<partition>
#SBATCH --gres=NONE
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#
# Unified GT (D2 / E8), the whole chain on CPU. Venv: setup_env.sbatch.
#
#   sbatch v3_work/unified_gt/pipeline.sbatch                 # everything
#   UGT_STEPS="shapes evidence report" sbatch v3_work/unified_gt/pipeline.sbatch
#
# Open-only space (ugt.py, weights/FORMA-Open/README.md; outputs in datasets/UNIFIED_GT_OPEN, figures in e8/open):
#   FORMA_UGT_SPACE=open UGT_REGION_MASK=own UGT_CORR_DOMAINS=flame,ict,gnm,hifi3d,faceverse,facescape \
#     UGT_STEPS="region corr unified" sbatch v3_work/unified_gt/pipeline.sbatch
# (hifi3d, faceverse, facescape: only to measure the coverage of the test meshes; region and mu: flame, ict, gnm)
# Open space with the E8 region (FLAME vertex indices; datasets/UNIFIED_GT_OPEN_E8), the large-run variant:
#   FORMA_UGT_SPACE=open_e8 UGT_REGION_MASK=own UGT_CORR_DOMAINS=flame,ict,gnm,hifi3d,faceverse,facescape \
#     UGT_REGION_FROM=datasets/UNIFIED_GT/unified_space.npz UGT_STEPS="region corr unified" sbatch v3_work/unified_gt/pipeline.sbatch
#
#   region    flame_region.py   face region in FLAME topology
#   corr      correspond.py     landmarks, NICP, barycentric maps (8 domains, ~2 min each)
#   unified   unified.py        common region, canonical_transforms.json, global mean
#   shapes    shapes.py         s_i of every identity (ICT 55,000, GNM 10,100, ...) and GT of the test sets
#   native    native_gt.py      intermediate GTs on the native patch (from maxabs to the unified one)
#   ccheck    check_canonical.py canonical_transforms.json applied to data meshes from disk
#   evidence  evidence.py       (a) (b) (c)
#   methods   eval_methods.py   existing methods with the unified GT (requested by an internal review)
#   report    report.py         experiments/runs/evidence/e8/summary.md
#
# Memory: the FaceScape core (4.9 GB) is read once (correspond), the ICT shapes in float32 ~1 GB.
set -euo pipefail

STEPS="${UGT_STEPS:-region corr unified shapes native ccheck evidence methods report}"
RUN="v3_work/unified_gt/run.sh"
export UGT_THREADS="${UGT_THREADS:-8}"
echo "[ugt] host=$(hostname) job=${SLURM_JOB_ID:-none} space=${FORMA_UGT_SPACE:-E8} steps: $STEPS"
for step in $STEPS; do
    t0=$(date +%s)
    case "$step" in
        region)   $RUN v3_work/unified_gt/flame_region.py ${UGT_REGION_MASK:+--mask "$UGT_REGION_MASK"} ;;
        corr)     $RUN v3_work/unified_gt/correspond.py ${UGT_CORR_DOMAINS:+--domains "$UGT_CORR_DOMAINS"} ;;
        unified)  $RUN v3_work/unified_gt/unified.py ${UGT_REGION_FROM:+--region-from "$UGT_REGION_FROM"} ;;
        shapes)   $RUN v3_work/unified_gt/shapes.py ;;
        native)   $RUN v3_work/unified_gt/native_gt.py ;;
        ccheck)   $RUN v3_work/unified_gt/check_canonical.py ;;
        evidence) $RUN v3_work/unified_gt/evidence.py ;;
        methods)  UGT_THREADS=1 $RUN v3_work/unified_gt/eval_methods.py ;;
        report)   $RUN v3_work/unified_gt/report.py ;;
        *) echo "unknown step: $step" >&2; exit 2 ;;
    esac
    echo "[ugt] $step: $(( $(date +%s) - t0 )) s"
done
echo "[ugt] OK"
