#!/usr/bin/env bash
#SBATCH --job-name=gf-emb3d
#SBATCH --chdir=<local-path>
#SBATCH --output=<local-path>
#SBATCH --partition=<partition>
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
# OpenShape and Uni3D-g on all the domains of supp:tab:full_fr (gf_emb3d.py; POST HOC / descriptive), venv of the
# competitors (experiments/competitors/comp_env.sh). No GT read here.
#
#   sbatch --gres=gpu:a40:1 experiments/runs/evidence/posthoc/gapfill/full_fr/gf_emb3d.sbatch
#   GF_ARGS="--limit 16 --domains hifi3d" sbatch --gres=gpu:a40:1 --time=00:15:00 .../gf_emb3d.sbatch   (trial)
set -euo pipefail
: "${SLURM_JOB_ID:?Slurm required}"
source "$PWD/experiments/env.sh"
source "$FORMA_ROOT/experiments/competitors/comp_env.sh"
export EXPERIMENTS_NV="--nv"
echo "[gf-emb3d] job=$SLURM_JOB_ID host=$(hostname) gpu=${CUDA_VISIBLE_DEVICES:-} $(date -Is)"
t0=$(date +%s)
for model in ${GF_MODELS:-openshape uni3d}; do
    singularity exec ${EXPERIMENTS_NV} "$CONTAINER" bash -c '
        source "$COMP_VENV/bin/activate"
        exec python3 -u experiments/runs/evidence/posthoc/gapfill/full_fr/gf_emb3d.py "$@"
    ' _ --model "$model" ${GF_ARGS:-}
done
echo "[gf-emb3d] OK in $(( $(date +%s) - t0 ))s"
