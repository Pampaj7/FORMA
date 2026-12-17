#!/usr/bin/env python3
"""Step 1: the face region in FLAME topology, from the official mask.

    v3_work/unified_gt/run.sh v3_work/unified_gt/flame_region.py

Official masks: ``v2_work/genflame/official/FLAME_masks.pkl`` (readme: "vertex indices for
different masks for the publicly available FLAME head model"). The ``face`` mask (1,787 vertices)
goes from the forehead to the chin and laterally up to in front of the ears (|x| <= 75 mm, the ears
start at 63 mm but further back in z): it contains no ears, neck, back of the head, nor the eyeballs
(measured intersections: 0 vertices with ``left_ear``/``right_ear``/``neck``/``*_eyeball``/
``boundary``, 23 with ``scalp`` on the border of the forehead).

What remains to remove is the INTERIOR of eyes and mouth, which ``face`` contains: the eyelid rim that turns
behind the eyelid towards the eyeball and the inner surface of the lips (the mouth of the mean is
closed). Geometric rule, without hand-picked indices: a vertex is exterior if it is visible from
at least one direction within 75 degrees of +z (64 Fibonacci directions, ray from the surface
shifted by 0.05 mm along the normal, occluders = the whole FLAME head with the eyeballs) with the normal
facing that direction. Then the triangles with three exterior vertices and the single largest
connected component.

Output: ``datasets/UNIFIED_GT/flame_region.npz`` (``vidx`` FLAME indices of the region vertices,
``F`` reindexed triangles, ``n_face_mask``) and ``experiments/runs/evidence/e8/flame_region.png``.
No FLAME vertex saved: only indices (the license applies to the model).

Own mask (``--mask own``, only in the open spaces, ``FORMA_UGT_SPACE=open``): instead of ``face`` a region
defined by the geometry of the mean of FLAME 2023 Open, without FLAME_masks.pkl (weights/FORMA-Open/README.md, 5e):
  1. the head = largest connected component of the mesh (away the eyeballs, which are separate components);
  2. nose tip = the frontmost vertex of the head (maximum z); in its reference (mm, FLAME axes) one keeps
     z >= -110 (away ears, back of the head, neck behind the jaw) and -80 <= y <= 100 (from the chin to the hairline);
  3. openness >= 1/4: visible from at least a quarter of the 64 directions of ``exterior`` (75 degrees from +z, same rule
     and same occluders), away the cavities (nostrils, eye sockets behind the eyelids, inside of the lips);
  4. triangles with all three vertices inside, largest connected component.
Round numbers, chosen so that the extent is roughly that of ``face``: the overlap with the exterior part
of ``face`` is measured separately (``open_space_measure.py``), never read here. Then the same visibility rule as above.
"""

from __future__ import annotations

import argparse
import pickle

import numpy as np

import ugt as C
import domains
import render as rd

MASKS = C.REPO_ROOT / "v2_work" / "genflame" / "official" / "FLAME_masks.pkl"
OUT = C.DATA_ROOT / "flame_region.npz"
def load_masks() -> dict:
    with open(MASKS, "rb") as fh:
        return {k: np.asarray(v, dtype=np.int64) for k, v in pickle.load(fh, encoding="latin1").items()}


OWN_BOX_MM = {"z_min": -110.0, "y_min": -80.0, "y_max": 100.0}     # from the nose tip, FLAME axes
OWN_OPENNESS = 0.25


def own_face(V: np.ndarray, F: np.ndarray) -> tuple[np.ndarray, dict]:
    """Indices of the own face region on the head (V in mm, F with the eyeballs) and its description."""
    head = np.unique(C.largest_component(F))
    nose = int(head[np.argmax(V[head, 2])])
    P = V[head] - V[nose]
    b = OWN_BOX_MM
    cand = head[(P[:, 2] >= b["z_min"]) & (P[:, 1] >= b["y_min"]) & (P[:, 1] <= b["y_max"])]
    op = C.openness(V, F, cand)
    keep = np.zeros(len(V), dtype=bool)
    keep[cand[op >= OWN_OPENNESS]] = True
    face = np.unique(C.largest_component(F[keep[F].all(1)]))
    return face, {"rule": "flame_region.own_face", "box_mm_from_nose_tip": b, "min_openness": OWN_OPENNESS,
                  "nose_tip_vertex": nose, "n_head": int(len(head)), "n_box": int(len(cand)),
                  "n_open": int(keep.sum()), "n_face": int(len(face))}


def region(mask: str = "face") -> dict:
    tpl = domains.flame()
    V = tpl["V"] * 1000.0                  # mm
    F = tpl["F_render"]
    if mask == "own":
        face, own = own_face(V, F)
    else:
        masks = load_masks()
        face = np.unique(masks["face"])
        excluded = {k: int(np.isin(face, masks[k]).sum()) for k in
                    ("left_ear", "right_ear", "neck", "scalp", "boundary", "left_eyeball", "right_eyeball")}
    vis = C.exterior(V, F, face)
    keep = np.zeros(len(V), dtype=bool)
    keep[face[vis]] = True
    Fr = C.largest_component(F[keep[F].all(1)])
    vidx = np.unique(Fr)
    remap = -np.ones(len(V), dtype=np.int64)
    remap[vidx] = np.arange(len(vidx))
    Fr = remap[Fr]
    interior = face[~vis]
    info = {"n_face_mask": int(len(face)), "n_interior": int((~vis).sum())}
    if mask == "own":
        info.update(mask="own (no FLAME_masks.pkl)", own_face=own, model=tpl["note"])
    else:
        info.update(interior_in_lips=int(np.isin(interior, masks["lips"]).sum()),
                    interior_in_eye_region=int(np.isin(interior, masks["eye_region"]).sum()))
    info.update({
        "n_region": int(len(vidx)), "n_region_faces": int(len(Fr)),
        "dropped_by_component": int(keep.sum() - len(vidx)),
        **({} if mask == "own" else {"face_mask_intersections": excluded}),
        "area_mm2": float(C.face_areas(V[vidx], Fr).sum()),
        "n_boundary_vertices": int(C.boundary_vertices(Fr, len(vidx)).sum()),
        "bbox_mm": (V[vidx].max(0) - V[vidx].min(0)).tolist(),
    })
    return {"vidx": vidx, "F": Fr, "interior": interior, "face": face, "info": info, "V": V, "F_all": F}


def figure(r: dict, path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    V, F = r["V"], r["F_all"]
    surf = C.Surface(V, F)
    in_region = np.zeros(len(V), dtype=bool)
    in_region[r["vidx"]] = True
    is_interior = np.zeros(len(V), dtype=bool)
    is_interior[r["interior"]] = True
    tri_region = in_region[F].all(1)
    tri_interior = is_interior[F].any(1)
    fig, axs = plt.subplots(1, 3, figsize=(15, 5.4))
    for ax, (title, R) in zip(axs, (("frontal", np.eye(3)), ("3/4 (yaw 45)", C.rot_y(-45)),
                                    ("profile (yaw 90)", C.rot_y(-90)))):
        view = rd.framing(V, R, 700)
        out = rd.render(surf, view)
        img = out["img"].astype(float) / 255
        t = out["tri"]
        m_reg = (t >= 0) & tri_region[np.maximum(t, 0)]
        m_int = (t >= 0) & tri_interior[np.maximum(t, 0)]
        img[m_reg] = 0.55 * img[m_reg] + 0.45 * np.array([0.2, 0.5, 1.0])
        img[m_int] = 0.4 * img[m_int] + 0.6 * np.array([1.0, 0.15, 0.1])
        ax.imshow(img)
        ax.set_title(title)
        ax.axis("off")
    fig.suptitle(f"FLAME region: {r['info']['n_region']} vertices (blue); red = excluded interior "
                 f"({r['info']['n_interior']} vertices of the face mask)")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--mask", default="face", choices=["face", "own"],
                   help="face = FLAME_masks.pkl (default); own = own region (only FORMA_UGT_SPACE=open*)")
    a = p.parse_args()
    if a.mask == "own" and not C.OPEN:
        raise SystemExit("--mask own only in an open space (FORMA_UGT_SPACE=open): the E8 space is not rewritten")
    r = region(a.mask)
    C.save_npz(OUT, vidx=r["vidx"], F=r["F"], interior=r["interior"], face_mask=r["face"])
    C.save_json(C.DATA_ROOT / "flame_region.json", r["info"])
    figure(r, C.EVID_DIR / "flame_region.png")
    print(r["info"])


if __name__ == "__main__":
    main()
