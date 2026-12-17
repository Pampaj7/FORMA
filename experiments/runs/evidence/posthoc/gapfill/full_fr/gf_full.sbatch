#!/usr/bin/env bash
#SBATCH --job-name=gf-full
#SBATCH --chdir=<local-path>
#SBATCH --output=<local-path>
#SBATCH --partition=<partition>
#SBATCH --gres=NONE
#SBATCH --exclude=<host>
# Cells "--" of supp:tab:full_fr / full_sr (gf_full.py; POST HOC / descriptive): CPU only, READS THE GT (also Ava-256,
# descriptive only). First gf_emb3d.sbatch (embeddings of OpenShape and Uni3D).
#
#   sbatch --qos=<qos> -c 16 --mem=160G --time=02:00:00 experiments/runs/evidence/posthoc/gapfill/full_fr/gf_full.sbatch
#   GF_ARGS="--views hifi3d" sbatch ... --time=00:30:00 .../gf_full.sbatch          (trial, no rows.tex)
set -euo pipefail
: "${SLURM_JOB_ID:?Slurm required}"
source "$PWD/experiments/env.sh"
export EXPERIMENTS_NV=""
echo "[gf-full] job=$SLURM_JOB_ID host=$(hostname) cpus=${SLURM_CPUS_PER_TASK:-} $(date -Is)"
t0=$(date +%s)
UGT_THREADS=1 v3_work/unified_gt/run.sh -u experiments/runs/evidence/posthoc/gapfill/full_fr/gf_full.py "${GF_STAGE:-run}" \
    --workers "${SLURM_CPUS_PER_TASK:-8}" ${GF_ARGS:-}
echo "[gf-full] OK in $(( $(date +%s) - t0 ))s"
