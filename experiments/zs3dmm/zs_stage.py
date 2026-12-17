#!/usr/bin/env python3
"""Evaluated subjects of a zero-shot domain and their meshes, ready for the operators on /tmp.

    experiments/run.sh experiments/zs3dmm/zs_stage.py --view-dir datasets/HIFI3D/eval_view/npz \\
        --out-dir /tmp/forma_zs_hifi_joint/in --seed 1234

The subjects are those that the ranking scripts would draw from the whole pool with the
``common_args`` of eval_common.sh (``--subject_split eval --eval_fraction 0.2 --max_subjects
500`` and FORMA_EVAL_SEED): ``rebuild_subject_split`` imported, not rewritten, on the same sorted
list of subjects. They are also those of the ``<domain>_heldout`` set of the baselines
(``zs_bl.py``), which calls the same function on the same pool.

It is done here and not in the ranking script because the operators are only on /tmp and are
computed only for these subjects (600 meshes instead of 3000): the data dir of the eval contains
already and only the evaluated subjects, and the sbatch evaluates it with ``--subject_split all
--max_subjects 0``, as ws2_eval.sbatch does with its views.

Writes in ``--out-dir`` a symlink for each mesh of the chosen subjects (6 topologies each) and
``subjects.json`` next to it (in the parent dir).

``--transform`` (frame test): instead of the symlinks it writes copies with the vertices transformed by
a matrix of signs on the axes, e.g. ``x,-y,-z`` (180 degrees around x: from the ICT/HIFI3D frame,
y up and nose towards +z, to the BFM data frame, y down and nose towards -z) or ``-x,y,-z``
(180 degrees around y). Signs only: proper rotations (determinant +1, triangle orientation
unchanged) or reflections, rejected.

``--flip-faces``: also flips the triangle orientation (F[:, ::-1]). It is needed because the BFM training
meshes have the normals pointing INWARD (7% of the triangles outward, against 83-97% of
ICT, HIFI3D and FaceVerse: experiments/scratch/hifi3d/winding2.py): the full BFM convention is Rx(180)
PLUS flipped faces. Mass, Laplacian and eigenvectors do not depend on the orientation, the DiffusionNet
gradient operators do (the tangent reference follows the normal). The model uses the xyz coordinates, hence the frame enters its
input; Chamfer and GT do not (rotation-invariant distances, and maxabs takes the maximum of the
absolute values, invariant to sign changes): Chamfer must come out IDENTICAL, that is the check.
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
sys.path.insert(0, str(REPO_ROOT / "face_embedding" / "gt_encdec" / "remeshing" / "intrinsic"))

from robustness.data_utils import rebuild_subject_split  # noqa: E402

TOPOLOGIES = ("crop", "down8k", "noisy", "original", "remesh", "up60k")


def select_subjects(view_dir: Path, seed: int) -> list[str]:
    pool = sorted({p.name.split("_GTready_")[0] for p in view_dir.glob("id*_GTready_*.npz")})
    if not pool:
        raise SystemExit(f"no mesh id*_GTready_*.npz in {view_dir}")
    _, eval_subjects = rebuild_subject_split(pool, eval_fraction=0.2, seed=seed, max_subjects=500)
    return sorted(eval_subjects)


def parse_transform(spec: str) -> np.ndarray:
    """``x,-y,-z`` -> diag(1, -1, -1); signs only, determinant +1."""
    toks = [t.strip() for t in spec.split(",")]
    if len(toks) != 3 or [t.lstrip("-") for t in toks] != ["x", "y", "z"]:
        raise SystemExit(f"--transform: expected e.g. 'x,-y,-z', given '{spec}'")
    signs = np.array([-1.0 if t.startswith("-") else 1.0 for t in toks])
    if np.prod(signs) != 1.0:
        raise SystemExit(f"--transform {spec}: reflection (det -1), not a rotation")
    return signs


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--view-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--transform", default="", help="e.g. x,-y,-z; empty = no rotation")
    p.add_argument("--flip-faces", action="store_true", help="flips the triangle orientation")
    a = p.parse_args()
    signs = parse_transform(a.transform) if a.transform else None
    if signs is None and a.flip_faces:
        signs = np.ones(3)

    subjects = select_subjects(a.view_dir, a.seed)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    for stale in a.out_dir.glob("*.npz"):
        stale.unlink()
    for sid in subjects:
        for topo in TOPOLOGIES:
            src = a.view_dir / f"{sid}_GTready_{topo}.npz"
            if not src.exists():
                raise SystemExit(f"missing mesh: {src}")
            if signs is None:
                (a.out_dir / src.name).symlink_to(src.resolve())
            else:
                with np.load(src) as d:
                    V, F = (d["V"], d["F"]) if "V" in d else (d["verts"], d["faces"])
                np.savez(a.out_dir / src.name, V=(V * signs).astype(V.dtype),
                         F=np.ascontiguousarray(F[:, ::-1]) if a.flip_faces else F)
    (a.out_dir.parent / "subjects.json").write_text(json.dumps(
        {"seed": a.seed, "view_dir": str(a.view_dir), "transform": a.transform, "flip_faces": a.flip_faces,
         "subjects": subjects},
        indent=1) + "\n")
    print(f"[zs-stage] {len(subjects)} subjects (first {subjects[:3]}), "
          f"{len(subjects) * len(TOPOLOGIES)} meshes in {a.out_dir}"
          + (f", transformed vertices '{a.transform}'" if signs is not None else "")
          + (", flipped faces" if a.flip_faces else ""))


if __name__ == "__main__":
    main()
