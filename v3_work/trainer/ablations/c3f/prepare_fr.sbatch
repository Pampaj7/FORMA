#!/usr/bin/env bash
#SBATCH --job-name=forma-v3-c3f-factprep
#SBATCH --chdir=<local-path>
#SBATCH --output=<local-path>
#SBATCH --error=<local-path>
#SBATCH --partition=<partition>
#SBATCH --gres=NONE
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#
# Data of the C3F arms of factorized_protocol.md, as soon as E12 writes datasets/CANONICAL_GT/train/READY:
#   gt_sr.npz    = raw GT-SR of E12 cut to the 6,993 subjects of c3f/gt.npz (make_testdata.py --gt-only)
#   gt_frcal.npz = CALIBRATED GT-FR of E12, same cut
#   fr_params.json: kappa = geometric mean of the per-domain calibration factors of SR (one value, protocol)
#   spec_s2345.json: the spec with block_seed 2345 (second seed)
set -euo pipefail
source "${FORMA_ROOT:-$PWD}/experiments/env.sh"
cd "$FORMA_ROOT"
export EXPERIMENTS_NV=
C="$EXPERIMENTS_RUNS/evidence/trainer_v3/ablations/c3f"
CGT="$FORMA_ROOT/datasets/CANONICAL_GT/train"
until [[ -f "$CGT/READY" ]]; do sleep 60; done
echo "[factprep] $(date +%F_%T) READY: $(cat "$CGT/READY")"
"$EXPERIMENTS_DIR/run.sh" v3_work/trainer/tests/make_testdata.py --gt-only --out-dir "$C" \
  --gt-src "$CGT/gt_sr_bfm_ict_gnm.npz" --gt-name gt_sr
"$EXPERIMENTS_DIR/run.sh" v3_work/trainer/tests/make_testdata.py --gt-only --out-dir "$C" \
  --gt-src "$CGT/gt_fr_bfm_ict_gnm_calib.npz" --gt-name gt_frcal
python3 - "$CGT/gt_sr_bfm_ict_gnm_calib.json" "$C/fr_params.json" "$CGT/READY" <<'PY'
import json, math, sys
f = json.load(open(sys.argv[1]))["factor"]
k = math.exp(sum(math.log(f[d]) for d in ("bfm", "ict", "gnm")) / 3)
json.dump({"kappa": k, "factors_sr_calib": f, "rule": "media geometrica dei fattori per dominio (factorized_protocol.md)",
           "ready": open(sys.argv[3]).read().strip()}, open(sys.argv[2], "w"), indent=1)
print("kappa", k, f)
PY
python3 - "$C/spec.json" "$C/spec_s2345.json" <<'PY'
import json, sys
s = json.load(open(sys.argv[1])); s["block_seed"] = 2345
json.dump(s, open(sys.argv[2], "w"), indent=1)
PY
echo "[factprep] $(date +%F_%T) OK"
