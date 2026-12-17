#!/usr/bin/env python3
"""Patch of the Ava-256 views (choice 7 of the README, modified on 11 October by decision BEFORE any
evaluation: README, section "Changes").

    v3_work/unified_gt/run.sh experiments/ava256/ava_patch.py          (after ava_corr.py)

CONFIRMATORY: do not evaluate before the confirmatory protocol (README). Data and GT only.

**NoW-style footprint, the one of the FaMoS views** (``experiments/famos/famos_test_view.py`` -> ``now_common.now_mask`` and
``now_prepare_meshes.crop_patch``): sphere with centre subnasale + 0.3 (bridge - subnasale) and radius 1.4 (ex-ex + nose) / 2
from the iBUG landmarks 36, 39, 42, 45, 33 of the template; the triangles with all three vertices inside are kept. The sphere is
similarity-equivariant: computed in the FLAME frame of the correspondence it gives the same triangles as in the
NoW canonical frame of FaMoS. Landmarks: the FLAME 2020 iBUG embedding of the FaMoS views (``famos_common.flame_lmk68``) carried
onto the template with the map of ava_corr.py (barycentric if the FLAME triangle lies in the FLAME region, otherwise the
nearest region vertex). The contour is NOT the FLAME ``face`` mask (the region of the B-FLAME fit). Check:
the same landmarks from FaceMesh on the frontal render of the template (indices 33, 133, 362, 263, 2) and the resulting sphere.

**Holes: outer border, mouth and palpebral openings, no eyeball** (like the originals of HIFI3D and FaceScape dev;
FaceVerse covers the eyes). The Ava topology is closed over eyes and mouth: the palpebral opening is closed by a few
long triangles from margin to margin (the cap, without inner vertices), the mouth by triangles along the lip line. For each
hole the triangles within 20 mm (mouth 35 mm) of the centre of the ring of the NICP-deformed FLAME region around
that hole (the region the GT comes from) with the barycentre inside the ring projected on the frontal plane (x, y of the FLAME
frame) are removed; the largest connected component among those reaching within 10 mm of the centre of the landmarks of the hole
(iBUG 36-41, 42-47, 60-67) is kept. Tried and discarded before this rule (spurious rings, cap not removed): the nearest
region point on the ring (the NICP stretches the FLAME eyelids close to the cap: 2-5 triangles per eye), all three
vertices inside the ring (cap almost intact), the exteriority rule for the mouth (does not isolate the pocket), the cut along
the ring snapped to the Ava vertices (zigzag between the closed lips). The GT points falling on a removed triangle are
counted as residual. Every other hole (nostrils, fragments) is closed with the template triangles; butterfly vertices are
closed by adding the triangles of the holes touching them. The patch must end with 4 boundary loops, otherwise the script
stops.

Outputs: ``datasets/AVA256/corr/patch.npz`` (``patch_tri`` on the rows of the topology, ``patch_F``, centre and radius, the
removed discs) and ``experiments/ava256/patch_summary.json`` (counts, no geometry); internal check figure in
``datasets/AVA256/evidence/patch.png`` (render of the mean face: outside git).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sps
from scipy.sparse.csgraph import connected_components

THIS_DIR = Path(__file__).resolve().parent
for _p in (THIS_DIR, THIS_DIR.parents[1] / "v3_work" / "unified_gt", THIS_DIR.parent / "famos", THIS_DIR.parent / "recon"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import ava_common as ac  # noqa: E402
import correspond as CO  # noqa: E402
import domains  # noqa: E402
import famos_common as fc  # noqa: E402
import now_common  # noqa: E402
import render as rd  # noqa: E402
import ugt as C  # noqa: E402

TEMPLATE = ac.DATA_ROOT / "template.npz"
CORR_NPZ = ac.DATA_ROOT / "corr" / "ava256.npz"
SUMMARY = ac.SUMMARY_DIR / "patch_summary.json"
REGION = domains.DATASETS / "UNIFIED_GT" / "flame_region.npz"
HOLE_LMK = {"eye_r": tuple(range(36, 42)), "eye_l": tuple(range(42, 48)), "mouth": tuple(range(60, 68))}
HOLE_MAX_MM = 10.0                     # maximum distance between the centre of a ring and its group of landmarks
HOLE_RADIUS_MM = {"eye_r": 20.0, "eye_l": 20.0, "mouth": 35.0}   # candidates: within this distance from the centre of the ring
FACEMESH_LMK7 = (33, 133, 362, 263, 2)  # ex_r, en_r, en_l, ex_l, subnasale (sphere check only)
EXPECTED_LOOPS = 4


# ---------------------------------------------------------------------------- topology

def boundary_loops(F: np.ndarray) -> list[list[int]]:
    """Boundary loops (vertices in order) of an oriented mesh."""
    E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    _, inv, cnt = np.unique(np.sort(E, 1), axis=0, return_inverse=True, return_counts=True)
    nxt = {}
    for a, b in E[cnt[inv.ravel()] == 1]:
        nxt.setdefault(int(a), []).append(int(b))
    out, seen = [], set()
    for s0 in nxt:
        if s0 in seen:
            continue
        lp, v = [], s0
        while v not in seen:
            seen.add(v)
            lp.append(v)
            v = nxt[v][0]
        out.append(lp)
    return sorted(out, key=len, reverse=True)


def face_graph(F: np.ndarray) -> sps.coo_matrix:
    """Adjacency between triangles sharing an edge."""
    m = len(F)
    E = np.sort(np.concatenate([F[:, [1, 2]], F[:, [2, 0]], F[:, [0, 1]]]), 1)
    key = E[:, 0].astype(np.int64) * ac.N_VERTS + E[:, 1]
    tri = np.tile(np.arange(m), 3)
    o = np.argsort(key, kind="stable")
    same = key[o][1:] == key[o][:-1]
    a, b = tri[o][1:][same], tri[o][:-1][same]
    return sps.coo_matrix((np.ones(len(a)), (a, b)), shape=(m, m))


def components(F: np.ndarray, sel: np.ndarray) -> np.ndarray:
    """Label of the connected component (by edge) of the selected triangles, -1 outside."""
    idx = np.flatnonzero(sel)
    lab = -np.ones(len(F), dtype=np.int64)
    if len(idx):
        lab[idx] = connected_components(face_graph(F[idx]), directed=False)[1]
    return lab


def pick(F: np.ndarray, Tt: np.ndarray, sel: np.ndarray, centre: np.ndarray) -> np.ndarray:
    """The largest connected component of ``sel`` among those reaching within HOLE_MAX_MM of ``centre``."""
    lab = components(F, sel)
    best, size, dmin = -1, 0, np.inf
    for k in np.unique(lab[lab >= 0]):
        m = lab == k
        d = float(np.linalg.norm(Tt[np.unique(F[m])] - centre, axis=1).min())
        dmin = min(dmin, d)
        if d <= HOLE_MAX_MM and m.sum() > size:
            best, size = k, int(m.sum())
    if best < 0:
        raise SystemExit(f"no candidate within {HOLE_MAX_MM} mm of the centre of the hole ({dmin:.1f})")
    return lab == best


def hole_ring(F: np.ndarray, Tt: np.ndarray, cand_tri: np.ndarray, ring: np.ndarray, centre: np.ndarray,
              radius: float) -> tuple[np.ndarray, dict]:
    """Hole inside a ring of the deformed FLAME region (points in order, FLAME frame): triangles within ``radius``
    of the centre of the ring with the barycentre inside the ring projected on the frontal plane (x, y); the largest
    component near ``centre`` (``pick``). They are the triangles closing the opening from margin to margin (eye
    cap, closure of the lips)."""
    from matplotlib.path import Path as Poly
    c = ring.mean(0)
    cent = Tt[F].mean(1)
    near = cand_tri & (np.linalg.norm(cent - c, axis=1) <= radius)
    inside = np.zeros(len(F), dtype=bool)
    idx = np.flatnonzero(near)
    inside[idx[Poly(ring[:, :2]).contains_points(cent[idx, :2])]] = True
    return pick(F, Tt, inside, centre), {"candidates": int(inside.sum())}


def pinch_vertices(Fp: np.ndarray) -> np.ndarray:
    """Vertices with more than two boundary edges (non-manifold boundary, "butterfly")."""
    E = np.concatenate([Fp[:, [0, 1]], Fp[:, [1, 2]], Fp[:, [2, 0]]])
    _, inv, cnt = np.unique(np.sort(E, 1), axis=0, return_inverse=True, return_counts=True)
    b = E[cnt[inv.ravel()] == 1]
    deg = np.bincount(b.ravel(), minlength=ac.N_VERTS)
    return np.flatnonzero(deg > 2)


def fix_pinches(F: np.ndarray, patch: np.ndarray, holes: np.ndarray, rounds: int = 10) -> tuple[np.ndarray, np.ndarray, int]:
    """Adds to the patch the triangles of the holes touching a butterfly vertex, until there are none left."""
    added = 0
    for _ in range(rounds):
        pv = pinch_vertices(F[patch])
        if not len(pv):
            break
        add = holes & np.isin(F, pv).any(1)
        if not add.any():
            break
        patch, holes, added = patch | add, holes & ~add, added + int(add.sum())
    return patch, holes, added


def complement_fill(F: np.ndarray, patch: np.ndarray, holes: np.ndarray, neck_tri: np.ndarray) -> tuple[np.ndarray, int]:
    """Closes the spurious holes: the components of the triangles OUTSIDE the patch that touch neither the neck nor the removed discs."""
    out = ~patch
    sub = np.flatnonzero(out)
    g = face_graph(F[sub])
    _, lab = connected_components(g, directed=False)
    pos = -np.ones(len(F), dtype=np.int64)
    pos[sub] = np.arange(len(sub))
    keep_out = set(lab[pos[neck_tri[out[neck_tri]]]].tolist()) | set(lab[pos[np.flatnonzero(holes)]].tolist())
    fill = np.zeros(len(F), dtype=bool)
    fill[sub[~np.isin(lab, list(keep_out))]] = True
    return patch | fill, int(fill.sum())


# ---------------------------------------------------------------------------- landmarks

def transferred_landmarks(Tt: np.ndarray, z: dict) -> tuple[np.ndarray, list[str]]:
    """The 68 iBUG landmarks of FLAME 2020 on the template (FLAME frame, mm): barycentric on the images of the vertices of the FLAME region
    if the triangle lies in the region, otherwise the image of the nearest region vertex."""
    flame = domains.flame()
    Vf = flame["V"] * 1000.0
    Ff = flame["F_render"]
    fi, bc = fc.flame_lmk68()
    vidx_r = np.load(REGION)["vidx"]
    pos = -np.ones(len(Vf), dtype=np.int64)
    pos[vidx_r] = np.arange(len(vidx_r))
    img = C.bary_interp(Tt, z["vidx"], z["bary"])
    out, how = [], []
    for i in range(68):
        tri = Ff[fi[i]]
        if (pos[tri] >= 0).all():
            out.append((bc[i][:, None] * img[pos[tri]]).sum(0))
            how.append("barycentric")
        else:
            pf = (bc[i][:, None] * Vf[tri]).sum(0)
            j = int(np.linalg.norm(Vf[vidx_r] - pf, axis=1).argmin())
            out.append(img[j])
            how.append(f"nearest {np.linalg.norm(Vf[vidx_r][j] - pf):.2f} mm")
    return np.asarray(out), how


def facemesh_check(Tt: np.ndarray, F: np.ndarray, lm7: np.ndarray, centre: np.ndarray, radius: float) -> dict:
    """Same 5 sphere landmarks from FaceMesh (frontal render of the template) and the resulting sphere."""
    Vc, Fc, _ = C.compact(Tt, F)
    det = rd.detect(C.Surface(Vc, Fc), CO.flame_frame()["view"])
    if not det["hit"][list(FACEMESH_LMK7)].all():
        return {"ok": False}
    P = det["point"][list(FACEMESH_LMK7)]
    c2, r2 = now_common.now_mask(np.concatenate([P, lm7[5:]]))
    return {"ok": True, "landmark_distance_mm": [round(float(x), 2) for x in np.linalg.norm(P - lm7[:5], axis=1)],
            "centre_shift_mm": float(np.linalg.norm(c2 - centre)), "radius_ratio": float(r2 / radius)}


# ---------------------------------------------------------------------------- patch

def build() -> tuple[dict, dict]:
    with np.load(TEMPLATE) as t, np.load(CORR_NPZ) as zz:
        T, F = t["V"], t["F"].astype(np.int64)
        z = {k: zz[k] for k in ("vidx", "bary", "Y_mm", "T_landmark_s", "T_landmark_R", "T_landmark_t",
                                "vidx_unified", "bary_unified")}
    Tt = C.apply_sim(T, float(z["T_landmark_s"]), z["T_landmark_R"], z["T_landmark_t"])   # FLAME frame, mm
    n = len(T)
    lm, how = transferred_landmarks(Tt, z)
    lm7 = lm[list(now_common.LMK7_IBUG)]
    centre, radius = now_common.now_mask(lm7)
    inside = np.linalg.norm(Tt - centre, axis=1) <= radius
    sphere = np.zeros(len(F), dtype=bool)
    sphere[inside[F].all(1)] = True
    neck_tri = np.flatnonzero(C.boundary_edge_mask(F).any(1))

    # holes: inside the rings of the deformed FLAME region around eyes and mouth
    Fr = np.load(REGION)["F"]
    Y = z["Y_mm"]
    loops = boundary_loops(Fr)
    tri_index = {tuple(sorted(t)): i for i, t in enumerate(F.tolist())}
    gt_tri = np.array([tri_index.get(tuple(sorted(t)), -1) for t in z["vidx_unified"].tolist()])
    is_gt = np.zeros(len(F), dtype=bool)
    is_gt[gt_tri[gt_tri >= 0]] = True
    holes, hole_info = np.zeros(len(F), dtype=bool), {}
    for name, ids in HOLE_LMK.items():
        target = lm[list(ids)].mean(0)
        d = [float(np.linalg.norm(Y[lp].mean(0) - target)) for lp in loops]
        k = int(np.argmin(d))
        if d[k] > HOLE_MAX_MM:
            raise SystemExit(f"{name}: no ring of the FLAME region within {HOLE_MAX_MM} mm ({d[k]:.1f})")
        disc, extra = hole_ring(F, Tt, sphere, Y[loops[k]], target, HOLE_RADIUS_MM[name])
        extra.update(flame_loop_vertices=len(loops[k]), loop_centre_to_landmarks_mm=round(d[k], 2))
        n_gt = int((disc & is_gt).sum())
        if (disc & holes).any():
            raise SystemExit(f"{name}: hole overlapping another one")
        holes |= disc
        dv = np.unique(F[disc])
        hole_info[name] = {**extra, "triangles": int(disc.sum()), "gt_triangles_in_hole": n_gt,
                           "extent_mm": [round(float(x), 1) for x in Tt[dv].max(0) - Tt[dv].min(0)]}
    patch = C_mask(F, sphere & ~holes)
    patch, n_filled = complement_fill(F, patch, holes, neck_tri)
    patch, holes, n_pinch = fix_pinches(F, patch, holes)
    patch = C_mask(F, patch)
    lps = boundary_loops(F[patch])

    # GT coverage inside the view: triangle of the map in the patch, or its three vertices
    pv = np.zeros(n, dtype=bool)
    pv[np.unique(F[patch])] = True
    in_tri = (gt_tri >= 0) & patch[np.maximum(gt_tri, 0)]
    in_vert = pv[z["vidx_unified"]].all(1)
    W = np.load(domains.DATASETS / "UNIFIED_GT" / "unified_space.npz")["w"]
    W = W / W.sum()
    fm = facemesh_check(Tt, F, lm7, centre, radius)
    pF = F[patch]
    info = {
        "rule": "NoW sphere (now_common.now_mask) from the iBUG landmarks of the template; removed the triangles with the barycentre inside "
                "the rings of the deformed FLAME region around eyes and mouth (frontal projection); other holes closed "
                "with the template triangles; 4 boundary loops",
        "landmarks_lmk7": dict(zip(map(str, now_common.LMK7_IBUG), [how[i] for i in now_common.LMK7_IBUG])),
        "sphere_radius_mm_flame_frame": float(radius),
        "gt_points_inside_sphere": int((np.linalg.norm(C.bary_interp(Tt, z["vidx_unified"], z["bary_unified"]) - centre,
                                                       axis=1) <= radius).sum()),
        "facemesh_check": fm, "holes": hole_info, "spurious_holes_filled_triangles": n_filled,
        "pinch_triangles_added": n_pinch, "pinch_vertices_left": int(len(pinch_vertices(pF))),
        "patch": {"n_vertices": int(pv.sum()), "n_faces": int(patch.sum()),
                  "area_mm2_flame_frame": float(C.face_areas(Tt, pF).sum()),
                  "boundary_loops": [len(lp) for lp in lps], "n_boundary_loops": len(lps)},
        "gt_coverage": {"n": int(len(gt_tri)), "triangle_in_view": int(in_tri.sum()), "vertices_in_view": int(in_vert.sum()),
                        "area_weight_outside": float(W[~in_tri].sum())},
    }
    arrays = {"patch_tri": patch, "patch_F": pF, "centre_flame_mm": centre, "radius_flame_mm": radius,
              "holes_tri": holes, "T_landmark_s": z["T_landmark_s"], "T_landmark_R": z["T_landmark_R"],
              "T_landmark_t": z["T_landmark_t"]}
    return arrays, {"info": info, "Tt": Tt, "F": F, "patch": patch, "holes": holes, "centre": centre, "radius": radius}


def C_mask(F: np.ndarray, sel: np.ndarray) -> np.ndarray:
    """Largest connected component (by edge) of the selected triangles, as a mask on the rows of F."""
    idx = np.flatnonzero(sel)
    _, lab = connected_components(face_graph(F[idx]), directed=False)
    out = np.zeros(len(F), dtype=bool)
    out[idx[lab == np.bincount(lab).argmax()]] = True
    return out


def figure(ctx: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    Tt, F = ctx["Tt"], ctx["F"]
    surf = C.Surface(Tt, F)
    fig, axs = plt.subplots(1, 3, figsize=(15, 5.4))
    for ax, (title, R) in zip(axs, (("frontal", np.eye(3)), ("3/4", C.rot_y(-45)), ("profile", C.rot_y(-90)))):
        view = rd.framing(Tt, R, 600)
        o = rd.render(surf, view)
        img = o["img"].astype(float) / 255
        t = np.maximum(o["tri"], 0)
        hit = o["tri"] >= 0
        mp = hit & ctx["patch"][t]
        mh = hit & ctx["holes"][t]
        img[mp] = 0.6 * img[mp] + 0.4 * np.array([0.2, 0.5, 1.0])
        img[mh] = 0.4 * img[mh] + 0.6 * np.array([1.0, 0.2, 0.1])
        ax.imshow(img)
        ax.set_title(f"{title}: blue = patch, red = removed discs")
        ax.axis("off")
    i = ctx["info"]
    fig.suptitle(f"patch {i['patch']['n_vertices']} v / {i['patch']['n_faces']} t, loops {i['patch']['boundary_loops']}, "
                 f"GT in the view {i['gt_coverage']['triangle_in_view']}/{i['gt_coverage']['n']}")
    fig.tight_layout()
    ac.EVID_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(ac.EVID_DIR / "patch.png", dpi=80)
    plt.close(fig)


def main() -> None:
    ac.refuse_if_frozen("the patch")
    arrays, ctx = build()
    C.save_npz(ac.PATCH_NPZ, **arrays)
    C.save_json(SUMMARY, ctx["info"])
    figure(ctx)
    i = ctx["info"]
    print(f"[ava-patch] {i['patch']['n_vertices']} vertices / {i['patch']['n_faces']} triangles, loops "
          f"{i['patch']['boundary_loops']}, holes closed {i['spurious_holes_filled_triangles']} triangles; GT in the view "
          f"{i['gt_coverage']['triangle_in_view']}/{i['gt_coverage']['n']} (vertices {i['gt_coverage']['vertices_in_view']}); "
          f"sphere {i['sphere_radius_mm_flame_frame']:.1f} mm; FaceMesh {i['facemesh_check']}; holes "
          f"{ {k: (v['triangles'], v['gt_triangles_in_hole']) for k, v in i['holes'].items()} }; butterflies "
          f"added {i['pinch_triangles_added']}, left {i['pinch_vertices_left']}", flush=True)
    if i["patch"]["n_boundary_loops"] != EXPECTED_LOOPS:
        raise SystemExit(f"the patch has {i['patch']['n_boundary_loops']} boundary loops, expected {EXPECTED_LOOPS}")


if __name__ == "__main__":
    main()
