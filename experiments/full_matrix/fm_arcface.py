#!/usr/bin/env python3
"""Full matrix: the ArcFace-render teacher of G0 on the 15 gallery scans of FaMoS TEST.

    experiments/baselines/run_bl.sh experiments/full_matrix/fm_arcface.py --stage /tmp/<job> --workers 32     (fm.sbatch, famos_arc)

G0 has FaMoS TRAIN (80 regenerated persons), not the TEST of the tables. Here ``g0_teacher`` (imported, not modified)
with an in-memory set ``famos_test``: the ``scan`` / ``gallery`` scans of the manifest (the rows of
``fact_paired.famos_frame``), copied into ``<stage>/meshes/famos_test/<view_id>_GTready_original.npz`` (label
``original`` because ``g0_teacher.frame`` tries the rotations on the original; native V: the render normalizes maxabs after
the rotation). Expected rotation ``x180`` (that of FaMoS TRAIN in G0); the frame check of G0
decides: if the choice (unique, with score > 0) is another one, that one is used and declared in ``frame_note.json``.
Camera, calibration of the crop on the detector, normal map, ArcFace ``w600k_r50``, mean of the 3 views: those of
``g0_teacher.run``. Outputs redirected (``g0_teacher.G0``) in ``experiments/runs/evidence/full_matrix/arcface/teacher/famos_test``.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

THIS = Path(__file__).resolve().parent
EXPERIMENTS = THIS.parent
sys.path.insert(0, str(EXPERIMENTS / "diagnostics"))
sys.path.insert(0, str(EXPERIMENTS / "baselines_mm"))

import g0_teacher as gt  # noqa: E402
import blmm  # noqa: E402

OUT = EXPERIMENTS / "runs" / "evidence" / "full_matrix" / "arcface"
NAME = "famos_test"


def stage_meshes(root: Path) -> list[str]:
    rows = [r for r in blmm.famos_manifest() if r["kind"] == "scan" and r["role"] == "gallery"]
    d = root / NAME
    d.mkdir(parents=True, exist_ok=True)
    for r in rows:
        with np.load(blmm.VIEWS["famos"]["dir"] / f"{r['name']}.npz") as z:
            np.savez(d / f"{r['view_id']}_GTready_original.npz", V=np.asarray(z["V"]), F=np.asarray(z["F"]))
    return sorted(r["view_id"] for r in rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stage", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    out = OUT / "teacher" / NAME / "teacher.npz"
    if out.exists():
        print(f"[fm-arc] {out}: already present", flush=True)
        return
    mesh_root = a.stage / "meshes"
    subjects = stage_meshes(mesh_root)
    gt.G0 = OUT
    gt.SETS[NAME] = ("gen", NAME, ("original",), "x180")
    base_subjects_of = gt.subjects_of
    gt.subjects_of = lambda name: subjects if name == NAME else base_subjects_of(name)  # noqa: E731
    fc = gt.frame(NAME, mesh_root)
    note = {"expected_first": "x180", "chosen": fc["chosen"], "score": fc["score"]}
    if not fc["agrees"]:
        if fc["chosen"] is None:
            raise SystemExit(f"{NAME}: frame check without a unique choice ({fc['score']})")
        gt.SETS[NAME] = ("gen", NAME, ("original",), fc["chosen"])
        fc = gt.frame(NAME, mesh_root)
    note["used"] = gt.SETS[NAME][3]
    (OUT / "teacher" / NAME).mkdir(parents=True, exist_ok=True)
    (OUT / "teacher" / NAME / "frame_note.json").write_text(json.dumps(note, indent=1) + "\n")
    gt.run(NAME, a.stage / "render", mesh_root, a.workers, 512)


if __name__ == "__main__":
    main()
