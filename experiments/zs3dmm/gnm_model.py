#!/usr/bin/env python3
"""Minimal loader of the GNM Head v3.0 3DMM (Google, Apache-2.0) + shape-only forward, same interface as ``hifi_model``.

    experiments/run.sh experiments/zs3dmm/gnm_model.py            # self-check on the .npz of FORMA_GNM_NPZ

Model (``gnm_head.npz``, forward of ``repo/gnm/shape/gnm_common.py``, ~/data/gnm_head)::

    V_bind = template + identity @ vertex_identity_basis + expression @ expression_basis
    V      = LBS(V_bind + pose_correctives(rotations), joints(identity), rotations, translation)

Head with 17,821 vertices in metres, +Y up and nose towards +Z (the frame of ICT and HIFI3D), quad
mesh (17,662) with its triangulation (35,324 = two triangles per quad).

Identity and expression
-----------------------
``identity_names``: 170 ``head_*``, then 3 ``eyes_*`` and 80 ``teeth_*`` (253). Only the 170
of the head are used, in the order of the file; eyes and teeth stay at zero (eyeballs and dental arches are not in the
face region). The bases are already scaled (decreasing mode norms, in the manifest),
the example of ``gnm_numpy.py`` samples ``np.random.normal(size=gnm.identity_dim)`` and the README gives
-3..3 as the typical range: N(0, 1) is the prior, and it is sampled as ICT, without truncation. Zero expression for the identities; the expression basis (383:
100 + 100 eyes, 150 lower face, 32 tongue, 1 pupils) is loaded by
``load_gnm_expressions``, as ``load_fv_expressions``.

Pose: the API (``gnm(identity, expression, rotations, translation)``) ALWAYS goes through LBS. With
null rotations and translation the joint transformations are pure translations towards their
bind position, the pose correctives are zero (they depend on R - I) and the skinning weights
sum to 1 per vertex: the posed mesh coincides with the bind pose. This is not assumed: at
loading ``gnm_forward`` (numpy port of ``__call__``, ``linear_blend_skinning`` and
``joint_transforms_world``) evaluates a random identity in neutral pose and compares it with the
linear shape ``template + shapedirs @ w``, and exits if they differ (gap in the manifest). The region
is hence evaluated on the mesh in neutral pose, which is the linear shape.

Face region
-----------
Two groups of candidate vertices in the file:
  - ``skin_exterior`` (11,460 vertices): ALL the outer skin of the head -- scalp,
    back of the head, ears, neck down to the shoulders (bbox 0.26 x 0.34 x 0.24 m). It is not
    a face region: the per-vertex GT would be dominated by skull and neck, and the ``crop``
    (band from the outer boundary) would cut the neck instead of the face contour;
  - ``hockey_mask`` (4,592 vertices): the face mask, from the forehead to the chin and from cheek
    to cheek, with eyes, nostrils and mouth open (bbox w:h:d = 1 : 1.20 : 0.73, against
    1 : 1.05 : 0.64 of the HIFI3D patch and 1 : 1.47 : 0.86 of the ICT patch, which reaches the ears
    and the neck). It is the region documented by the model that corresponds to ``mask_face`` of HIFI3D and
    to the "Face" geometry of ICT: this one is used.

The native ``hockey_mask`` however has half the vertices of the ICT (9,409) and HIFI3D (9,518) patches: its
``down8k`` would drop to ~1,600 vertices, below that of any other domain (the same
reason for which the simplified version of FaceVerse was discarded in ``fv_model``). The mesh is
made of quads: instead of splitting each quad along a diagonal (``triangles`` of the file) it is divided
into 4 fan triangles from its center, the mean of the 4 corners (the center of the bilinear
patch). The center is a FIXED linear combination of the head vertices, hence it is
added to ``v_template``, ``shapedirs`` and ``exprdirs`` as an extra vertex (``n_quad_centers``),
and forward, ``face_patch`` and fixed indices remain those of the other domains. Result: ~9,000
vertices and ~17,700 triangles, the scale of the ICT and HIFI3D patches (exact numbers in the manifest). The
quads with all 4 corners in the mask are kept, then only the largest connected component, as
in the other domains.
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
from hifi_model import face_patch, hifi_shape_mesh  # noqa: E402

shape_mesh = hifi_shape_mesh  # same linear forward: template + shapedirs @ w (neutral pose, verified)

REGION = "hockey_mask"
GROUP_THRESHOLD = 1e-4          # _NONZERO_THRESHOLD di gnm_xnp.vertex_group_mask
HEAD_PREFIX = "head_"
POSE_TOLERANCE = 1e-6           # metres: neutral pose against linear shape (float32 of the file: ~1e-7)


def _rodrigues(r: np.ndarray) -> np.ndarray:
    theta = float(np.linalg.norm(r))
    if theta < 1e-12:
        return np.eye(3)
    k = r / theta
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + np.sin(theta) * K + (1.0 - np.cos(theta)) * K @ K


def gnm_forward(z: dict, identity: np.ndarray, expression: np.ndarray,
                rotations: np.ndarray, translation: np.ndarray) -> np.ndarray:
    """Numpy port of ``GNM.__call__`` (gnm_xnp.py, gnm_common.py) for a single sample, native head."""
    V = (z["template_vertex_positions"] + np.einsum("i,ivk->vk", identity, z["vertex_identity_basis"])
         + np.einsum("e,evk->vk", expression, z["expression_basis"]))
    J = z["template_joint_positions"] + np.einsum("i,ijk->jk", identity, z["joint_identity_basis"])
    R = np.stack([_rodrigues(r) for r in np.asarray(rotations, dtype=np.float64)])
    V = V + ((R - np.eye(3)).reshape(-1) @ z["pose_correctives_regressor"]).reshape(-1, 3)
    parents = [int(p) for p in z["joint_parent_indices"]]
    local = []
    for j in range(len(J)):
        M = np.eye(4)
        M[:3, :3] = R[j]
        M[:3, 3] = J[0] + translation if j == 0 else J[j] - J[parents[j]]
        local.append(M)
    world = [local[0]]
    for j in range(1, len(J)):
        world.append(world[parents[j]] @ local[j])
    world = np.stack(world)
    r_w, t_w = world[:, :3, :3], world[:, :3, 3]
    t_bind = t_w - (r_w @ J[:, :, None])[..., 0]
    W = z["skinning_weights"]
    return (np.einsum("jv,jmn->vmn", W, r_w) @ V[:, :, None])[..., 0] + np.einsum("jv,jm->vm", W, t_bind)


def _read(path: str) -> dict:
    with np.load(path) as d:
        out = {k: d[k] for k in d.files}
    for k, v in out.items():
        if v.dtype.kind == "f":
            out[k] = v.astype(np.float64)
    return out


def _quad_centers(X: np.ndarray, quads: np.ndarray) -> np.ndarray:
    """(nv, ...) -> (nv + nq, ...): appended at the end, the mean of the 4 corners of each quad."""
    return np.concatenate([X, X[quads].mean(axis=1)], axis=0)


@lru_cache(maxsize=2)
def _load_cached(path: str, n_shape: int) -> dict:
    z = _read(path)
    T = z["template_vertex_positions"]
    nv = len(T)
    id_names = [str(n) for n in z["identity_names"]]
    head = [i for i, n in enumerate(id_names) if n.startswith(HEAD_PREFIX)]
    if head != list(range(len(head))):
        raise ValueError(f"the {HEAD_PREFIX}* bases are not the first ones in the file: {head[:3]}..{head[-3:]}")
    k_all = len(head)
    k = k_all if n_shape <= 0 else min(n_shape, k_all)
    B = z["vertex_identity_basis"][:k]                    # (k, nv, 3)
    if B.shape[1:] != (nv, 3):
        raise ValueError(f"vertex_identity_basis {z['vertex_identity_basis'].shape} incompatible with {nv} vertices")

    # Neutral pose: the shape posed by the API (LBS) must coincide with the linear one.
    w_test = np.zeros(len(id_names))
    w_test[:k] = np.random.default_rng(0).normal(size=k)
    n_joints = len(z["joint_names"])
    V_posed = gnm_forward(z, w_test, np.zeros(len(z["expression_names"])), np.zeros((n_joints, 3)), np.zeros(3))
    pose_dev = float(np.abs(V_posed - (T + np.einsum("i,ivk->vk", w_test[:k], B))).max())
    if not pose_dev < POSE_TOLERANCE:
        raise ValueError(f"neutral pose differs from the linear shape: gap {pose_dev:.3g} m")
    weight_sum = z["skinning_weights"].sum(axis=0)

    # Region: quads with all 4 corners in the group, each into 4 fan triangles from the center.
    groups = [str(n) for n in z["vertex_group_names"]]
    mask = z["vertex_groups"][groups.index(REGION)] > GROUP_THRESHOLD
    Q_all = z["quads"].astype(np.int64)
    Q = Q_all[mask[Q_all].all(axis=1)]
    centers = nv + np.arange(len(Q))
    F_fan = np.concatenate([np.stack([Q[:, i], Q[:, (i + 1) % 4], centers], axis=1) for i in range(4)])
    v_template = _quad_centers(T, Q)
    shapedirs = np.ascontiguousarray(_quad_centers(np.moveaxis(B, 0, -1), Q))  # (nv + nq, 3, k)
    F_face = mo.largest_component(mo.remove_degenerate(v_template, F_fan))
    used = np.unique(F_face)
    # Triangle orientation: the fan keeps the order of the quads. It is required to be consistent (each
    # inner edge traversed once per direction, cf. the two flipped triangles of FaceVerse)
    # and outward as that of ICT: overall normal of the patch towards +Z, the nose.
    F_tri = z["triangles"].astype(np.int64)
    E = np.concatenate([F_face[:, [0, 1]], F_face[:, [1, 2]], F_face[:, [2, 0]]])
    if len(np.unique(E, axis=0)) != len(E):
        raise ValueError("triangle orientation of the region not consistent")
    tri = v_template[F_face]
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]).sum(axis=0)
    if not normal[2] > 0:
        raise ValueError(f"patch oriented inward: overall normal {normal}")

    norms = np.linalg.norm(B.reshape(k, -1), axis=1)
    ext = v_template[used].max(axis=0) - v_template[used].min(axis=0)
    return {
        "v_template": v_template,
        "shapedirs": shapedirs,
        "quads_face": Q.astype(np.int32),
        "f": np.ascontiguousarray(F_tri, dtype=np.int32),
        "f_face": np.ascontiguousarray(F_face, dtype=np.int32),
        "face_vertices": used.astype(np.int32),
        "info": {
            "keys": {"mean": "template_vertex_positions", "basis": "vertex_identity_basis[head_*]",
                     "sigma": None, "tri": "quads (fan from the center)", "mask": f"vertex_groups[{REGION}]"},
            "all_keys": sorted(z),
            "version": str(z["version"]),
            "variant": str(z["variant"]),
            "n_verts_head": int(nv),
            "n_faces_head": int(len(F_tri)),
            "n_quads_head": int(len(Q_all)),
            "n_basis_in_file": int(len(id_names)),
            "n_head_basis_in_file": int(k_all),
            "n_shape_used": int(k),
            "layout": "(I, V, 3)",
            "scaling": "as_is (N(0,1) on the head_* bases, already scaled: decreasing mode norms)",
            "mode_norms_first5": [float(x) for x in norms[:5]],
            "mode_norms_last": float(norms[-1]),
            "sigma_first5": None,
            "units": "metres",
            "frame": "+Y up, +Z nose (ICT frame)",
            "pose": "neutral: null rotations and translation (LBS == bind pose, verified)",
            "pose_neutral_max_dev_m": pose_dev,
            "skinning_weight_sum": [float(weight_sum.min()), float(weight_sum.max())],
            "region": f"{REGION}, quads split into 4 fan triangles from the center",
            "mask_vertices": int(mask.sum()),
            "mask_quads_all_in": int(len(Q)),
            "n_quad_centers": int(len(Q)),
            "face_faces_largest_component": int(len(F_face)),
            "face_vertices": int(len(used)),
            "face_bbox_m": [float(x) for x in ext],
            "face_normal_sum_unit": [float(x) for x in normal / np.linalg.norm(normal)],
        },
    }


def load_gnm(path: Path | str | None = None, n_shape: int = 0) -> dict:
    """The GNM Head 3DMM with the face region; ``n_shape`` 0 = all 170 head bases."""
    path = Path(path or os.environ.get("FORMA_GNM_NPZ", ""))
    if not path.is_file():
        raise FileNotFoundError(f"GNM model not found: '{path}' (FORMA_GNM_NPZ)")
    return _load_cached(str(path.resolve()), int(n_shape))


@lru_cache(maxsize=2)
def _load_expressions_cached(path: str) -> dict:
    with np.load(path) as d:
        E = d["expression_basis"].astype(np.float64)       # (383, nv, 3)
        names = [str(n) for n in d["expression_names"]]
    if E.shape[0] != len(names):
        raise ValueError(f"expression_basis {E.shape} incompatible with {len(names)} names")
    Q = load_gnm(path)["quads_face"].astype(np.int64)
    exprdirs = np.ascontiguousarray(_quad_centers(np.moveaxis(E, 0, -1), Q))  # (nv+nq, 3, 383)
    groups = {}
    for i, n in enumerate(names):
        groups.setdefault(n.rsplit("_", 1)[0], []).append(i)
    return {"names": names, "exprdirs": exprdirs, "groups": groups}


def load_gnm_expressions(path: Path | str | None = None) -> dict:
    """GNM Head expression basis: ``expression_basis`` (383 components, ``expression_names``).

    Forward: ``V_bind = template + identity_basis @ id + expression_basis @ expr`` (neutral pose);
    groups ``left_eye_region`` / ``right_eye_region`` (100 + 100), ``lower_face_region`` (150),
    ``tongue`` (32), ``pupils`` (1); typical range of the coefficients -3..3 (README). ``exprdirs``
    is (nv + nq, 3, 383), with the quad centers as ``shapedirs``.
    """
    path = Path(path or os.environ.get("FORMA_GNM_NPZ", ""))
    if not path.is_file():
        raise FileNotFoundError(f"GNM model not found: '{path}' (FORMA_GNM_NPZ)")
    return _load_expressions_cached(str(path.resolve()))


def _self_check() -> None:
    import json

    m = load_gnm()
    print(json.dumps(m["info"], indent=2))
    k = m["shapedirs"].shape[2]
    V0 = shape_mesh(np.zeros(k), m)
    assert np.allclose(V0, m["v_template"]), "null coefficients: the mean shape must come back"
    V1 = shape_mesh(np.random.default_rng(0).normal(size=k), m)
    d = np.linalg.norm(V1 - V0, axis=1)
    bbox = V0.max(axis=0) - V0.min(axis=0)
    print(f"z~N(0,1): mean displacement {d.mean():.4g} m, max {d.max():.4g} "
          f"({d.mean() / np.linalg.norm(bbox):.3%} of the diagonal)")
    assert d.mean() > 1e-6, "an N(0,1) sample does not move the mesh"
    Vf, Ff = face_patch(V1, m)
    Vp, Fp = mo.prepare_open_surface(Vf, Ff)
    assert len(Fp) == len(Ff) and len(Vp) == len(Vf), "the patch is not a clean surface"
    print(f"patch: V={len(Vf)} F={len(Ff)} boundary={len(mo.extract_boundary_vertices(Ff))} vertices; "
          f"bbox {(Vf.max(0) - Vf.min(0)).round(4).tolist()} m")
    ex = load_gnm_expressions()
    print("expression groups: " + ", ".join(f"{g}={len(i)}" for g, i in ex["groups"].items()))
    print("OK gnm_model")


if __name__ == "__main__":
    _self_check()
