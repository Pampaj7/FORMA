#!/usr/bin/env python3
"""Minimal loader of the FaceVerse v2 3DMM + shape-only forward, same interface as ``hifi_model``.

    experiments/run.sh experiments/zs3dmm/fv_model.py            # self-check on the .npy of FORMA_FV_NPY

Model (``faceverse_simple_v2.npy``, a numpy dict; FaceVerse forward)::

    V = meanshape + reshape(idBase @ id_coeff, (-1, 3))      # (28632, 3)

``idBase`` is (85,896, 150), xyz interleaved per row: this is verified on the edges as in
``hifi_model`` (interleaved layout 0.0079 mean edge after a sample, per coordinate
0.041 against 0.0078 of the mean: measured). The norms of the 150 modes decrease (1.64, 1.50, ...,
0.07) and the basis is not orthonormal: it is already scaled, and N(0, 1) is the prior of the model.

Resolution and region
---------------------
Two versions in the file: the full one (28,632 vertices, 56,698 triangles) and the simplified one
(``select_id``, 6,335 / 12,423). The FULL one is used: it is at the resolution of BFM (`original`
23,470 / 46,440), while the simplified one is below the ICT patch (9,409) and its face region
would drop to ~1,800 vertices, fewer than the `down8k` of the other domains.

No crop: the FaceVerse mesh is already a face mask, not a closed head -- from
ear to ear, from the forehead to the chin (the 66 landmarks cover y from -0.35, eyebrows, to
+0.48, chin, on a mesh that goes from -0.50 to +0.49), a single outer boundary (474 vertices, on the
back of the cheeks) plus the open mouth (92 vertices), like the HIFI3D patch which has mouth and
eyes open. Bbox proportions w:h:d = 1 : 1.06 : 0.61 against 1 : 1.09 : 0.71 of the HIFI3D
patch. ``skinmask`` is NOT a face region: it excludes lips, eyes, eyebrows and the whole
jaw contour (0/18 lip landmarks, 0/17 jaw landmarks), hence it is not
used. ``face_vertices`` are therefore all the vertices and ``f_face`` all the triangles, passed
anyway through ``largest_component`` as in the other domains.

Triangle orientation: 2 of the 56,698 triangles of the file are flipped with respect to their neighbours and
are reoriented at loading (``igl.bfs_orient``); without it, the libigl decimation does not
terminate. See ``_load_cached``.
"""

from __future__ import annotations

import os
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
sys.path.insert(0, str(THIS_DIR))
sys.path.insert(0, str(REPO_ROOT / "v2_work" / "genict"))

import mesh_ops as mo  # noqa: E402
from hifi_model import _mean_edge, _to_vertices, face_patch, hifi_shape_mesh  # noqa: E402

shape_mesh = hifi_shape_mesh  # same linear forward: template + shapedirs @ w


@lru_cache(maxsize=2)
def _load_cached(path: str, n_shape: int) -> dict:
    d = np.load(path, allow_pickle=True).item()
    mu = np.asarray(d["meanshape"], dtype=np.float64)
    nv = len(mu)
    B = np.asarray(d["idBase"], dtype=np.float64)      # (3n, k)
    if B.shape[0] != 3 * nv:
        raise ValueError(f"idBase {B.shape} incompatible with {nv} vertices")
    k_all = B.shape[1]
    k = k_all if n_shape <= 0 else min(n_shape, k_all)
    B = B[:, :k].T                                        # (k, 3n), as hifi_model
    F = np.asarray(d["tri"]).astype(np.int64)
    if F.min() != 0 or F.max() != nv - 1:
        raise ValueError(f"tri: indices in [{F.min()}, {F.max()}], expected [0, {nv - 1}]")
    # Two triangles of the file have the opposite orientation to their neighbours (4 inner edges traversed twice
    # in the same direction; HIFI3D and ICT: zero). The libigl edge collapse
    # requires it to be consistent: with these two triangles igl.qslim (and igl.decimate) below ~27,000
    # triangles exhausts the memory instead of terminating (job <job>, 66 GB). bfs_orient
    # realigns the orientation, without touching vertices or connectivity; the global orientation is that
    # of the majority, i.e. of the file.
    import igl
    F_or = np.asarray(igl.bfs_orient(F)[0], dtype=np.int64)
    flipped = ~np.all(F_or == F, axis=1)
    if flipped.mean() > 0.5:
        F_or, flipped = F_or[:, ::-1], ~flipped
    F = np.ascontiguousarray(F_or, dtype=np.int32)

    # Layout: on the template the layout does not matter (meanshape is already (n, 3)); it matters on the basis.
    # The mean edge after an N(0,1) sample is compared with that of the mean.
    z = np.random.default_rng(0).normal(size=k)
    edge0 = _mean_edge(mu, F)
    edges = {lay: _mean_edge(mu + _to_vertices(z @ B, lay), F) / edge0 for lay in ("interleaved", "planar")}
    layout = min(edges, key=edges.get)
    if max(edges.values()) < 2.0 * min(edges.values()):
        raise ValueError(f"ambiguous basis layout: relative edge {edges}")
    shapedirs = np.ascontiguousarray(np.moveaxis(_to_vertices(B, layout), 0, -1))  # (nv, 3, k)
    norms = np.linalg.norm(B, axis=1)

    F_face = mo.largest_component(mo.remove_degenerate(mu, F))
    used = np.unique(F_face)
    return {
        "v_template": mu,
        "shapedirs": shapedirs,
        "f": F,
        "f_face": np.ascontiguousarray(F_face, dtype=np.int32),
        "face_vertices": used.astype(np.int32),
        "info": {
            "keys": {"mean": "meanshape", "basis": "idBase", "sigma": None, "tri": "tri", "mask": None},
            "all_keys": sorted(d),
            "n_verts_head": int(nv),
            "n_faces_head": int(len(F)),
            "n_basis_in_file": int(k_all),
            "n_shape_used": int(k),
            "layout": layout,
            "mean_edge_by_layout": edges,
            "scaling": "as_is (N(0,1) on idBase, already scaled: decreasing mode norms)",
            "mode_norms_first5": [float(x) for x in norms[:5]],
            "mode_norms_last": float(norms[-1]),
            "sigma_first5": None,
            "region": "full mesh without crop (face mask from ear to ear)",
            "faces_reoriented": int(flipped.sum()),
            "face_faces_largest_component": int(len(F_face)),
            "face_vertices": int(len(used)),
        },
    }


def load_fv(path: Path | str | None = None, n_shape: int = 0) -> dict:
    """The FaceVerse v2 3DMM (full mesh); ``n_shape`` 0 = all 150 modes."""
    path = Path(path or os.environ.get("FORMA_FV_NPY", ""))
    if not path.is_file():
        raise FileNotFoundError(f"FaceVerse model not found: '{path}' (FORMA_FV_NPY)")
    return _load_cached(str(path.resolve()), int(n_shape))


@lru_cache(maxsize=2)
def _load_expressions_cached(path: str) -> dict:
    d = np.load(path, allow_pickle=True).item()
    nv = len(d["meanshape"])
    E = np.asarray(d["exBase"], dtype=np.float64)        # (3n, 52), as idBase
    names = [str(n) for n in d["exp_name_list"]]
    if E.shape != (3 * nv, len(names)):
        raise ValueError(f"exBase {E.shape} incompatible with {nv} vertices and {len(names)} names")
    # Same layout as idBase (interleaved, verified on the edges in _load_cached): it is
    # rechecked here on the widest expression, jawOpen at 1.0.
    layout = load_fv(path)["info"]["layout"]
    F = load_fv(path)["f"]
    mu = np.asarray(d["meanshape"], dtype=np.float64)
    j = names.index("jawOpen")
    edges = {lay: _mean_edge(mu + _to_vertices(E[:, j], lay), F) / _mean_edge(mu, F)
             for lay in ("interleaved", "planar")}
    if min(edges, key=edges.get) != layout:
        raise ValueError(f"layout of exBase {edges} differs from that of idBase ({layout})")
    return {"names": names,
            "exprdirs": np.ascontiguousarray(np.moveaxis(_to_vertices(E.T, layout), 0, -1)),  # (nv, 3, 52)
            "mean_edge_by_layout": edges}


def load_fv_expressions(path: Path | str | None = None) -> dict:
    """FaceVerse v2 expression basis: ``exBase`` (52 ARKit blendshapes, ``exp_name_list``).

    FaceVerse forward: ``V = meanshape + idBase @ id + exBase @ exp``; the ARKit coefficients
    lie in [0, 1]. ``exprdirs`` is (nv, 3, 52) on the whole head, as ``shapedirs``.
    """
    path = Path(path or os.environ.get("FORMA_FV_NPY", ""))
    if not path.is_file():
        raise FileNotFoundError(f"FaceVerse model not found: '{path}' (FORMA_FV_NPY)")
    return _load_expressions_cached(str(path.resolve()))


def _self_check() -> None:
    import json

    m = load_fv()
    print(json.dumps(m["info"], indent=2))
    k = m["shapedirs"].shape[2]
    V0 = shape_mesh(np.zeros(k), m)
    assert np.allclose(V0, m["v_template"]), "null coefficients: the mean shape must come back"
    V1 = shape_mesh(np.random.default_rng(0).normal(size=k), m)
    d = np.linalg.norm(V1 - V0, axis=1)
    bbox = V0.max(axis=0) - V0.min(axis=0)
    print(f"z~N(0,1): mean displacement {d.mean():.4g}, max {d.max():.4g} "
          f"({d.mean() / np.linalg.norm(bbox):.3%} of the diagonal)")
    Vf, Ff = face_patch(V1, m)
    Vp, Fp = mo.prepare_open_surface(Vf, Ff)
    assert len(Fp) == len(Ff) and len(Vp) == len(Vf), "the mesh is not a clean surface"
    print(f"patch: V={len(Vf)} F={len(Ff)} boundary={len(mo.extract_boundary_vertices(Ff))} vertices")
    print("OK fv_model")


if __name__ == "__main__":
    _self_check()
