#!/usr/bin/env python3
"""Massive models: recognition on FaMoS TEST with the chain of ``experiments/external_famos_id/ei.py`` (imported, unchanged).

    experiments/run.sh v3_work/trainer/eval_v3.py -- experiments/massive_eval/me_famos_id.py embed --model massive_main \
        --checkpoint <pth>                    (GPU; eval_v3 reads --checkpoint for the model hooks, as in ei)
    v3_work/unified_gt/run.sh experiments/massive_eval/me_famos_id.py ours
    v3_work/unified_gt/run.sh experiments/massive_eval/me_famos_id.py eval
    (me.sbatch, steps famos_id_embed and famos_id_eval)

Only the names here: ``ei.CKPT`` / ``ei.EMB_REF`` with the final EMA checkpoints of the two models (those of the calibration) and their
matrix latents (famos step of eval_body.sh, embedding check on the 15 gallery scans), ``ei.EVID``
-> ``experiments/runs/evidence/massive_eval/famos_id`` (``selection.json``, ``spec_eval.json`` and ``prep_eval.json`` copied
from the evidence of ei: set elements and ``ei.write_results``). Same 150 scans, same patches and operators, same pairs, same 1000 replicates
(seed 1234). ``ours``: ``fact_paired.distances`` with the c of ``massive_eval/calib/<model>.json`` (fixed beforehand).
``eval``: ``ei.evaluate`` with the two models as "ours" and, among the competitors, the three readings of the paper's model
(factorized s1234, distances already on disk) next to those of ei: the paired deltas massive - paper and massive - ICP mm
come out of ``deltas.csv`` (positive = massive better). Distances and latents in ``datasets/FAMOS/external_id`` (outside git).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

THIS = Path(__file__).resolve().parent
REPO = THIS.parents[1]
for _p in (REPO / "experiments/external_famos_id", REPO / "v3_work/trainer/tools"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import ei  # noqa: E402  (read-only)

EV = REPO / "experiments/runs/evidence/massive_eval"
EVID0 = ei.EVID
# model -> (me_calib key, tag of the matrix's FaMoS TEST latents, label)
MASSIVE = {"massive_main": ("main", "v3factorizedmassmaine330full", "large main (330k steps)"),
           "massive_open": ("open", "v3factorizedmassopene230full", "large open (230k steps)")}
PAPER = "factorized_s1234"
READ = (("form", "d_F uncalibrated"), ("form_cal", "d_F cal."), ("shape", "d_P"))


def calib(m: str) -> dict:
    return json.loads((EV / "calib" / f"{MASSIVE[m][0]}.json").read_text())


def setup() -> None:
    ei.CKPT = {PAPER: ei.CKPT[PAPER], **{m: REPO / calib(m)["checkpoint"] for m in MASSIVE}}
    ei.EMB_REF = {**ei.EMB_REF, **{m: t for m, (_, t, _) in MASSIVE.items()}}
    ei.OURS = [(f"{m}|{r}", f"{lab}, {rl}", "nostro", True) for m, (_, _, lab) in MASSIVE.items() for r, rl in READ]
    ei.COMPETITORS = [(f"{PAPER}|{r}", f"paper s1234, {rl}", "nostro (paper)", False) for r, rl in READ] + \
        list(ei.COMPETITORS)
    ei.COLUMNS = ei.OURS + ei.COMPETITORS
    ei.EVID = EV / "famos_id"
    ei.EVID.mkdir(parents=True, exist_ok=True)
    for f in ("selection.json", "spec_eval.json", "prep_eval.json"):
        if not (ei.EVID / f).exists():
            shutil.copy2(EVID0 / f, ei.EVID / f)


def ours(s: str) -> None:
    """``ei.ours`` for the two models, with the c of their calibration."""
    import numpy as np
    import fact_paired as fp
    it = ei.items(s)
    iu, ju = ei.pairs(len(it))
    for m in MASSIVE:
        cb = calib(m)
        ck = ei.CKPT[m]
        with np.load(ei.DATA / s / "emb" / f"{m}.npz") as z:
            if list(z["names"].astype(str)) != [p.stem for _, _, p in it]:
                raise SystemExit(f"{m}: latents with different meshes")
            Z = np.asarray(z["Z"], np.float64)
        d = fp.distances(Z, iu, ju, ck, (cb["c_median"], cb["c_ls"]))
        ei.save_dist(s, m, {k: d[k] for k in ("form", "form_cal", "shape")},
                     {"c": cb["c_median"], "checkpoint": str(ck.relative_to(REPO)),
                      "calibration": str((EV / "calib" / f"{MASSIVE[m][0]}.json").relative_to(REPO))})


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("step", choices=("embed", "ours", "eval"))
    p.add_argument("--set", default="eval", choices=ei.SETS)
    p.add_argument("--model", default="", choices=("",) + tuple(MASSIVE))
    p.add_argument("--checkpoint", default="", help="embed: the model checkpoint (the same as the calibration)")
    a = p.parse_args()
    setup()
    if a.step == "embed":
        ei.embed(argparse.Namespace(set=a.set, model=a.model, checkpoint=a.checkpoint))
    elif a.step == "ours":
        ours(a.set)
    else:
        ei.evaluate(a.set)


if __name__ == "__main__":
    main()
