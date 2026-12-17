#!/usr/bin/env python3
"""Massive models on Ava-256: DESCRIPTIVE ONLY, outside the confirmatory test, with the descriptive chain of the test
(``experiments/ava256/conf_embed.py`` and ``conf_desc.py``, imported unchanged), without touching the frozen test.

    python3 experiments/massive_eval/me_ava.py prep                                               (spec, cartelle, link)
    EXPERIMENTS_NV=--nv experiments/run.sh experiments/ava256/conf_embed.py run --spec <spec> --set eval_view     (A100, as C3M e123)
    v3_work/unified_gt/run.sh experiments/massive_eval/me_ava.py eval --workers 64                (READS THE Ava-256 GT)
    (me.sbatch, steps ava_embed and ava_eval)

``prep``: the spec ``experiments/runs/evidence/massive_eval/ava256/spec.json`` = ``experiments/ava256/spec/ava256.json`` (evaluation
subjects, 6 topologies, GT, replicate seed, columns of the test: all unchanged) with: ``freeze`` false (it is not the
test: no ``verify``); ``columns.desc_models`` = C3M e123 (unchanged, reproduction check) + the two massive
models (final EMA checkpoint and sha256 of ``massive_eval/calib/<model>.json``, c of that calibration, fixed
beforehand) + ``c3m_e123_a10`` (C3M e123 redone here: GPU-class check); ``embed.sets`` = only ``eval_view``
with these three; ``embed.gpu`` = ``A10`` (the test's A100s are busy with multi-day jobs: declared deviation,
measured by the check: C3M e123 on A10 against its columns on A100); ``embed.ops_root`` and ``out.work`` / ``out.evidence``
NEW: ``datasets/V3_OPS_CACHE/massive_eval_ava`` (links to the test's operators and to ``names.npz``, no recomputation),
``experiments/runs/massive_eval/ava256`` (read-only links to ``baselines_param``, ``blmm``, ``desc``, ``head``,
``protocols`` of the test; ``embed`` new) and ``experiments/runs/evidence/massive_eval/ava256``. No write under
``experiments/runs/ava256_conf`` or ``experiments/runs/evidence/ava256_conf`` (``eval`` writes only to ``<evidence>/desc``).
``eval``: ``conf_desc.step_eval`` on the new spec (rows, confirmatory (+inf) and masked masks, 1000 replicates with the
spec seed, ``fm_eval.records``), with the two models among ours in ``fm_eval.METHODS`` and the paired deltas
``tipo`` = ``large`` of ``me_matrix`` (massive - factorized s1234, massive - ICP + Chamfer in mm). The test's columns
must come out identical to ``experiments/runs/evidence/ava256_conf/desc/spearman.csv`` (check in ``me_results.py``).
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

THIS = Path(__file__).resolve().parent
REPO = THIS.parents[1]
AVA = REPO / "experiments/ava256"
SPEC0 = AVA / "spec/ava256.json"
EV = REPO / "experiments/runs/evidence/massive_eval"
SPEC = EV / "ava256" / "spec.json"
WORK = "experiments/runs/massive_eval/ava256"
OPS = "datasets/V3_OPS_CACHE/massive_eval_ava"
FROZEN_WORK = REPO / "experiments/runs/ava256_conf"
LINKED = ("baselines_param", "blmm", "desc", "head", "protocols")
MASSIVE = {"massive_main": "main", "massive_open": "open"}       # column -> me_calib key
C3M, CTRL = "factorizedc3m_e123", "c3m_e123_a10"                  # GPU-class check
GPU = "A10"


def prep() -> None:
    s = json.loads(SPEC0.read_text())
    if not s.get("freeze") or s["out"]["work"] != str(FROZEN_WORK.relative_to(REPO)):
        raise SystemExit(f"{SPEC0}: not the spec of the frozen test")
    n = copy.deepcopy(s)
    n["name"] = s["name"]                                   # same view (blmm / bp): rows, scalars, params
    n["freeze"] = False
    n["note"] = ("Massive models, DESCRIPTIVE ONLY (experiments/massive_eval/me_ava.py): spec of the test with freeze false, "
                 "desc_models = C3M e123 + the two massive models, new outputs; frozen test untouched.")
    for col, k in MASSIVE.items():
        cb = json.loads((EV / "calib" / f"{k}.json").read_text())
        n["columns"]["desc_models"][col] = {"checkpoint": cb["checkpoint"], "checkpoint_sha256": cb["sha256_checkpoint"],
                                            "c": cb["c_median"],
                                            "embeddings": f"{WORK}/embed/eval_view/{col}/embeddings.npz",
                                            "calibration": str((EV / "calib" / f"{k}.json").relative_to(REPO))}
    c3m = copy.deepcopy(s["columns"]["desc_models"][C3M])
    n["columns"]["desc_models"][CTRL] = {**c3m, "embeddings": f"{WORK}/embed/eval_view/{CTRL}/embeddings.npz"}
    st = copy.deepcopy(s["embed"]["sets"]["eval_view"])
    st["arms"] = list(MASSIVE) + [CTRL]
    n["embed"]["sets"] = {"eval_view": st}
    n["embed"]["gpu"] = GPU
    n["embed"]["ops_root"] = OPS
    n["out"] = {"work": WORK, "evidence": str((EV / "ava256").relative_to(REPO))}
    work = REPO / WORK
    (work / "embed").mkdir(parents=True, exist_ok=True)
    for d in LINKED:
        if not (work / d).is_symlink():
            (work / d).symlink_to(FROZEN_WORK / d)
    src = REPO / s["embed"]["ops_root"] / "eval_view"
    dst = REPO / OPS / "eval_view"
    (dst / "ops").mkdir(parents=True, exist_ok=True)
    for p in sorted((src / "ops").glob("*.npz")):
        if not p.name.startswith(".") and not (dst / "ops" / p.name).exists():
            (dst / "ops" / p.name).symlink_to(p)
    if not (dst / "names.npz").exists():
        (dst / "names.npz").symlink_to(src / "names.npz")
    SPEC.parent.mkdir(parents=True, exist_ok=True)
    SPEC.write_text(json.dumps(n, indent=1) + "\n")
    print(f"[me-ava] spec {SPEC}; work {work} ({', '.join(LINKED)} read-only from the test); operators "
          f"{len(list((dst / 'ops').glob('*.npz')))} link in {dst}", flush=True)


def evaluate(workers: int) -> None:
    for _p in (AVA, REPO / "experiments/full_matrix", THIS):
        if str(_p) not in sys.path:
            sys.path.insert(0, str(_p))
    import conf_desc
    import fm_eval as fm
    import me_matrix
    for col, (_, _, _, lab) in me_matrix.MASSIVE.items():
        fm.METHODS[f"{col}|form_cal"] = (f"{lab}, d_F cal.", "ours", fm.FR, True)
        fm.METHODS[f"{col}|form"] = (f"{lab}, d_F uncalibrated", "ours", fm.FR, True)
        fm.METHODS[f"{col}|shape"] = (f"{lab}, d_P", "ours", fm.SR, True)
    for k, lab in (("form_cal", "d_F cal."), ("form", "d_F uncalibrated"), ("shape", "d_P")):
        fm.METHODS[f"{CTRL}|{k}"] = (f"controllo: C3M e123 su A10, {lab}", "ours", fm.SR if k == "shape" else fm.FR,
                                     True)
    me_matrix.patch_records(fm)
    conf_desc.step_eval(SPEC, workers, 1000)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("step", choices=("prep", "eval"))
    p.add_argument("--workers", type=int, default=32)
    a = p.parse_args()
    prep() if a.step == "prep" else evaluate(a.workers)


if __name__ == "__main__":
    main()
