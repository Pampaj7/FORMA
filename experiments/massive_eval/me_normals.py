#!/usr/bin/env python3
"""Massive models: orientation of the normals at the model INPUT, training versus evaluation (no model, no GT).

    experiments/run.sh experiments/massive_eval/me_normals.py            -> experiments/runs/evidence/massive_eval/normals.json

Statistic per mesh: z of the area-weighted mean normal, n_mean = sum_f A_f n_f / sum_f A_f, in the frame seen by the
model: training = stream views as they are in the shards (``consumer.materialize``: ``global_v3.apply`` with R =
identity), here the held-out set ``datasets/MASSIVE_HELDOUT`` per domain; evaluation = meshes of each set as staged
by the chain (``zs_stage.py``: faces flipped only with ``FORMA_ZS_FLIP_FACES=1``) rotated with the domain R of
``global_v3.rotations`` (``eval_v3``: X = V R^T; Ava-256: the R of the spec). "Correct" orientation = same sign as training
(the stream generates all domains with outward normals). Per set: median and share of meshes with z > 0.
FaceVerse also with flipped faces (the ``fv`` / ``fvn`` step of eval_body.sh, valid for the paper's models).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

THIS = Path(__file__).resolve().parent
REPO = THIS.parents[1]
for _p in (REPO / "v3_work/stream", REPO / "v3_work/trainer"):
    sys.path.insert(0, str(_p))
D = REPO / "datasets"
N_PER_SET = 60
# set -> (mesh folder, domain of the R, flipped faces)
EVAL = {"hifi3d": (D / "HIFI3D/eval_view/npz", "hifi3d", False),
        "facescape": (D / "DEV_FACESCAPE/eval_view/npz", "facescape", False),
        "facescape_expr": (D / "DEV_FACESCAPE/expr_view/npz", "facescape", False),
        "faceverse_expr (without flip, now)": (D / "FACEVERSE_ZS/expr_view/npz", "faceverse", False),
        "faceverse_expr (with flip, before)": (D / "FACEVERSE_ZS/expr_view/npz", "faceverse", True),
        "faceverse_neutral (without flip, now)": (D / "FACEVERSE_ZS/eval_view/npz", "faceverse", False),
        "faceverse_neutral (with flip, before)": (D / "FACEVERSE_ZS/eval_view/npz", "faceverse", True),
        "famos (matrice, test_view)": (D / "FAMOS/test_view/npz", "famos", False),
        "famos (recognition, ei patches)": (D / "FAMOS/external_id/eval/npz", "famos", False),
        "ava256": (D / "AVA256/eval_view/npz", "ava256", False)}


def nz(V: np.ndarray, F: np.ndarray, R: np.ndarray) -> float:
    t = V[F]
    c = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])          # |c| = 2 A_f, orientation = normal
    n = c.sum(0) / np.linalg.norm(c, axis=1).sum()              # area-weighted mean of the unit normals
    return float((n @ R.T)[2])


def summary(x: list) -> dict:
    x = np.asarray(x)
    return {"n_mesh": int(len(x)), "z_mediana": float(np.median(x)), "z_media": float(x.mean()),
            "share_z_positive": float((x > 0).mean())}


def main() -> None:
    import global_v3
    from ring import Ring, ShardReader
    R = global_v3.rotations()
    spec = json.loads((REPO / "experiments/ava256/spec/ava256.json").read_text())
    R["ava256"] = np.asarray(spec["frame"]["R"], np.float64)
    out = {"definition": __doc__.split("\n\n")[1].replace("\n", " "), "training_heldout": {}, "evaluation": {}}
    z: dict = {}
    for _, p in sorted(Ring(D / "MASSIVE_HELDOUT/ring").seqs().items()):
        rd = ShardReader(p)
        for g, hg in enumerate(rd.groups):
            for v in range(len(hg["views"])):
                x = rd.view(g, v)
                z.setdefault(hg["domain"], []).append(nz(np.asarray(x["verts"], np.float64), np.asarray(x["faces"]),
                                                         np.eye(3)))
    out["training_heldout"] = {d: summary(x) for d, x in sorted(z.items())}
    for name, (d, dom, flip) in EVAL.items():
        files = sorted(d.glob("*.npz"))
        files = files[:: max(1, len(files) // N_PER_SET)][:N_PER_SET]
        x = []
        for f in files:
            with np.load(f) as m:
                V, F = np.asarray(m["V"], np.float64), np.asarray(m["F"])
            x.append(nz(V, F[:, ::-1] if flip else F, R[dom]))
        out["evaluation"][name] = {**summary(x), "folder": str(d.relative_to(REPO)), "dominio_R": dom,
                                    "faces_flipped": flip}
    p = REPO / "experiments/runs/evidence/massive_eval/normals.json"
    p.write_text(json.dumps(out, indent=1) + "\n")
    for k in ("training_heldout", "evaluation"):
        for n, s in out[k].items():
            print(f"[me-normals] {k:16s} {n:38s} z median {s['z_mediana']:+.3f}, share z>0 {s['share_z_positive']:.2f} "
                  f"({s['n_mesh']} mesh)", flush=True)


if __name__ == "__main__":
    main()
