#!/usr/bin/env python3
"""Minimal loader of the HIFI3D 3DMM (Tencent AI-NExT, East-Asian version) + shape-only forward.

    experiments/run.sh experiments/zs3dmm/hifi_model.py            # self-check on the .mat of FORMA_HIFI_MAT

Model (verbatim from ``3DMM/scripts/test_basis_io.py`` of tencent-ailab/hifi3dface,
``np_get_geometry``)::

    geo = mu_shape + para_shape @ basis_shape        # (1, 3n), then reshape (n, 3)

and the official sampler is ``np.random.normal(size=[1, n_basis])``: N(0, 1) directly
on ``basis_shape``. If the .mat also carries a standard deviation per mode
(``sigma_shape``), the basis is compared with it: orthonormal basis -> it is multiplied by
sigma; already scaled basis -> it is used as is. The decision is taken on the numbers and written in the
manifest, not assumed (``describe()``).

Vertex layout: ``np_get_geometry`` does ``reshape(-1, n, 3)`` (interleaved xyz), while
the npy loader of ``utils/basis.py`` does ``reshape(3, n).T`` (per coordinate). Here both are tried
and the one with the shortest triangle edges on the mean shape is kept: with the wrong
layout the coordinates of a vertex are three different vertices and the edges explode.

Face region
-----------
The HIFI3D vertices are the whole head (20,481: face, ears, neck, back of the head). The
REMESH-2 protocol compares face patches (BFM `original` is a face crop; ICT keeps the
geometry #0 "Face" of its README). As for ICT the region documented by the model
itself is used: ``mask_face``, the per-vertex boolean mask of the .mat ("face vertex mask in bool",
docstring of ``load_3dmm_basis``). The triangles with all three vertices in the mask are kept,
then only the largest connected component (``mesh_ops.largest_component``, as ICT), and
the indices are compacted. It is a FIXED set of indices, equal for every identity: this is what
makes `original` a topology.

Measured on AI-NEXT-Shape.mat (sha256 in the identity manifest): ``tri`` ALREADY contains
only the face (18,684 triangles, 0-based), and coincides triangle by triangle with the triangles
of the whole head of AI-NEXT-Shape-NoAug.mat (40,832) that fall in ``mask_face``; the
mask is identical in the two files. Patch: 9,518 vertices, 18,684 triangles, one component,
no non-manifold edge, one boundary of 358 vertices -- the same scale as the ICT patch
(9,409 / 18,460). The .mat has no standard deviations and the mode norms decrease (106, 36,
25, ...): the basis is already scaled, and z ~ N(0, 1) is the prior of the model.
"""

from __future__ import annotations

import hashlib
import os
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
sys.path.insert(0, str(REPO_ROOT / "v2_work" / "genict"))

import mesh_ops as mo  # noqa: E402  (genict: igl, no open3d)

MEAN_KEYS = ("mu_shape",)
BASIS_KEYS = ("basis_shape", "bases_shape")
SIGMA_KEYS = ("sigma_shape", "sig_shape", "ev_shape")
TRI_KEYS = ("tri", "tri_v")
MASK_KEYS = ("mask_face",)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_mat(path: Path) -> dict:
    """Variables of the .mat as numpy arrays; v7.3 (HDF5) via h5py, transposed to MATLAB order."""
    try:
        import scipy.io
        raw = scipy.io.loadmat(str(path))
        return {k: v for k, v in raw.items() if not k.startswith("__")}
    except NotImplementedError:
        import h5py
        out = {}
        with h5py.File(str(path), "r") as fh:
            for k, v in fh.items():
                if isinstance(v, h5py.Dataset):
                    out[k] = np.asarray(v).T  # h5py reads in C order: MATLAB is column-major
        return out


def _first(mat: dict, keys: tuple[str, ...], what: str, required: bool = True):
    for k in keys:
        if k in mat:
            return k, mat[k]
    if required:
        raise KeyError(f"{what}: none of the keys {keys} in the .mat (keys: {sorted(mat)})")
    return None, None


def _mean_edge(V: np.ndarray, F: np.ndarray) -> float:
    e = np.concatenate([V[F[:, 0]] - V[F[:, 1]], V[F[:, 1]] - V[F[:, 2]], V[F[:, 2]] - V[F[:, 0]]])
    return float(np.linalg.norm(e, axis=1).mean())


def _to_vertices(flat: np.ndarray, layout: str) -> np.ndarray:
    """(..., 3n) -> (..., n, 3) with the given layout."""
    n = flat.shape[-1] // 3
    if layout == "interleaved":
        return flat.reshape(*flat.shape[:-1], n, 3)
    return np.swapaxes(flat.reshape(*flat.shape[:-1], 3, n), -1, -2)


@lru_cache(maxsize=2)
def _load_cached(path: str, n_shape: int) -> dict:
    mat = read_mat(Path(path))
    mean_key, mu = _first(mat, MEAN_KEYS, "mean shape")
    basis_key, B = _first(mat, BASIS_KEYS, "shape basis")
    sigma_key, sigma = _first(mat, SIGMA_KEYS, "standard deviation", required=False)
    tri_key, tri = _first(mat, TRI_KEYS, "triangles")
    mask_key, mask = _first(mat, MASK_KEYS, "face mask", required=False)

    mu = np.asarray(mu, dtype=np.float64).ravel()
    n3 = mu.size
    if n3 % 3:
        raise ValueError(f"{mean_key}: {n3} values, not a multiple of 3")
    nv = n3 // 3
    B = np.asarray(B, dtype=np.float64)
    if B.ndim != 2 or n3 not in B.shape:
        raise ValueError(f"{basis_key}: shape {B.shape} incompatible with {n3} coordinates")
    if B.shape[1] != n3:  # (3n, k) -> (k, 3n), the convention of test_basis_io
        B = B.T
    k_all = B.shape[0]
    k = k_all if n_shape <= 0 else min(n_shape, k_all)
    B = B[:k]

    F = np.asarray(tri).astype(np.int64)
    if F.shape[1] != 3:
        F = F.T
    # In AI-NEXT-Shape.mat `tri` is already the face region only (18,684 triangles, indices
    # 1..19,980 0-based: vertex 0 is not used), hence min == 1 does NOT mean MATLAB
    # indices. 1-based only if the maximum index is exactly nv.
    if F.max() == nv:
        F = F - 1
    if F.min() < 0 or F.max() > nv - 1:
        raise ValueError(f"{tri_key}: indices in [{F.min()}, {F.max()}], expected in [0, {nv - 1}]")
    F = F.astype(np.int32)

    edges = {lay: _mean_edge(_to_vertices(mu, lay), F) for lay in ("interleaved", "planar")}
    layout = min(edges, key=edges.get)
    other = max(edges, key=edges.get)
    if edges[other] < 3.0 * edges[layout]:
        raise ValueError(f"ambiguous vertex layout: mean edge {edges}")

    v_template = _to_vertices(mu, layout)
    norms = np.linalg.norm(B, axis=1)
    scaling = "as_is (N(0,1) on basis_shape, as test_basis_io)"
    sigma_used = None
    if sigma is not None:
        sigma = np.asarray(sigma, dtype=np.float64).ravel()[:k]
        if np.allclose(norms, 1.0, rtol=1e-2):
            B = B * sigma[:, None]
            scaling = f"orthonormal basis x {sigma_key}"
            sigma_used = sigma
        elif np.allclose(norms, sigma, rtol=1e-2):
            scaling = f"already scaled basis ({sigma_key} == mode norms)"
        else:
            raise ValueError(f"{basis_key}: mode norms {norms[:4]}.. neither 1 nor {sigma_key} {sigma[:4]}..")
    shapedirs = np.ascontiguousarray(np.moveaxis(_to_vertices(B, layout), 0, -1))  # (nv, 3, k)

    if mask is None:
        raise KeyError(f"the .mat has no {MASK_KEYS}: a documented face region is required "
                       f"(keys: {sorted(mat)})")
    mask = np.asarray(mask).ravel().astype(bool)
    if mask.size != nv:
        raise ValueError(f"{mask_key}: {mask.size} values for {nv} vertices")
    F_mask = F[mask[F].all(axis=1)]
    # Largest component and no degenerate faces, on the mean shape: the indices remain those
    # of the whole head (``compact`` remaps them for each identity).
    F_mask = mo.remove_degenerate(v_template, F_mask)
    F_face = mo.largest_component(F_mask)
    used = np.unique(F_face)

    return {
        "v_template": v_template,
        "shapedirs": shapedirs,
        "f": F,
        "f_face": np.ascontiguousarray(F_face, dtype=np.int32),
        "face_vertices": used.astype(np.int32),
        "info": {
            "keys": {"mean": mean_key, "basis": basis_key, "sigma": sigma_key, "tri": tri_key,
                     "mask": mask_key},
            "all_keys": sorted(mat),
            "n_verts_head": int(nv),
            "n_faces_head": int(len(F)),
            "n_basis_in_file": int(k_all),
            "n_shape_used": int(k),
            "layout": layout,
            "mean_edge_by_layout": edges,
            "scaling": scaling,
            "mode_norms_first5": [float(x) for x in norms[:5]],
            "mode_norms_last": float(norms[-1]),
            "sigma_first5": None if sigma_used is None else [float(x) for x in sigma_used[:5]],
            "mask_vertices": int(mask.sum()),
            "mask_faces_all_in": int(len(F_mask)),
            "face_faces_largest_component": int(len(F_face)),
            "face_vertices": int(len(used)),
        },
    }


def load_hifi(path: Path | str | None = None, n_shape: int = 0) -> dict:
    """The HIFI3D 3DMM with the face region; ``n_shape`` 0 = all the modes of the .mat."""
    path = Path(path or os.environ.get("FORMA_HIFI_MAT", ""))
    if not path.is_file():
        raise FileNotFoundError(f"HIFI3D model not found: '{path}' (FORMA_HIFI_MAT)")
    return _load_cached(str(path.resolve()), int(n_shape))


def hifi_shape_mesh(weights: np.ndarray, model: dict) -> np.ndarray:
    """Whole head (nv, 3) for the coefficients `weights` (already in the scale of shapedirs)."""
    w = np.asarray(weights, dtype=np.float64).ravel()
    k = model["shapedirs"].shape[2]
    if not 0 < len(w) <= k:
        raise ValueError(f"need 1..{k} coefficients, given {len(w)}")
    return model["v_template"] + model["shapedirs"][:, :, : len(w)] @ w


shape_mesh = hifi_shape_mesh  # generic name, the one used by zs_identities.py


def face_patch(V_head: np.ndarray, model: dict) -> tuple[np.ndarray, np.ndarray]:
    """Compacted face patch: (V (n_face, 3), F (m, 3) int32) with fixed indices."""
    used = model["face_vertices"]
    remap = -np.ones(len(V_head), dtype=np.int64)
    remap[used] = np.arange(len(used))
    return np.ascontiguousarray(V_head[used]), remap[model["f_face"]].astype(np.int32)


def _self_check() -> None:
    import json

    m = load_hifi()
    print(json.dumps(m["info"], indent=2))
    k = m["shapedirs"].shape[2]
    V0 = hifi_shape_mesh(np.zeros(k), m)
    assert np.allclose(V0, m["v_template"]), "null coefficients: the mean shape must come back"
    bbox = V0.max(axis=0) - V0.min(axis=0)
    print(f"mean head: bbox {bbox.round(3).tolist()}")

    rng = np.random.default_rng(0)
    z = rng.normal(size=k)
    V1 = hifi_shape_mesh(z, m)
    d = np.linalg.norm(V1 - V0, axis=1)
    print(f"z~N(0,1): mean displacement {d.mean():.4g}, max {d.max():.4g} "
          f"({d.mean() / np.linalg.norm(bbox):.3%} of the diagonal)")
    assert d.mean() > 1e-6, "an N(0,1) sample does not move the mesh"

    Vf, Ff = face_patch(V1, m)
    Vp, Fp = mo.prepare_open_surface(Vf, Ff)
    assert len(Fp) == len(Ff) and len(Vp) == len(Vf), "the patch is not a clean surface"
    nb = len(mo.extract_boundary_vertices(Ff))
    print(f"face patch: V={len(Vf)} F={len(Ff)} boundary={nb} vertices; "
          f"bbox {(Vf.max(0) - Vf.min(0)).round(3).tolist()}")
    print("OK hifi_model")


if __name__ == "__main__":
    _self_check()
