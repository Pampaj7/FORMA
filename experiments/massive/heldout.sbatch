#!/usr/bin/env bash
#SBATCH --job-name=forma-massive-heldout
#SBATCH --chdir=<local-path>
#SBATCH --output=<local-path>
#SBATCH --error=<local-path>
#SBATCH --partition=<partition>
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#
# Held-out set for monitoring the model to be released (experiments/massive/heldout.py make, design notes (not included)): shards in
# datasets/MASSIVE_HELDOUT/ring (outside git), declaration in datasets/MASSIVE_HELDOUT/heldout.json, copied to
# experiments/massive/heldout.json (in the commit). CPU only. Open-only variant (heldout.py, --domains):
#   FORMA_UGT_SPACE=open HELDOUT_OUT=datasets/MASSIVE_HELDOUT_OPEN HELDOUT_DECL=experiments/massive/heldout_open.json \
#     HELDOUT_ARGS="--domains gnm,ict,flame2023" sbatch experiments/massive/heldout.sbatch
set -euo pipefail
export EXPERIMENTS_NV=
OUT="${HELDOUT_OUT:-datasets/MASSIVE_HELDOUT}"
experiments/run.sh experiments/massive/heldout.py make --out "$OUT" --workers "${SLURM_CPUS_PER_TASK:-32}" ${HELDOUT_ARGS:-}
python3 - "$OUT/heldout.json" "${HELDOUT_DECL:-experiments/massive/heldout.json}" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
d.pop("sources", None)          # long descriptions: they stay in the full file next to the shards
open(sys.argv[2], "w").write(json.dumps(d, indent=1) + "\n")
PY
du -sh "$OUT"
