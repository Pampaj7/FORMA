#!/usr/bin/env python3
"""Steps 3-4a: common region, canonical transforms, global mean.

    v3_work/unified_gt/run.sh v3_work/unified_gt/unified.py      (after correspond.py)

Unified region: the vertices of the FLAME region (flame_region.py) covered by the map of ALL the
8 domains (correspond.py: not on the template border, within 2 mm), then the single largest
connected component. A single region for all: a distance between identities of different domains makes
sense only on the same support. The domain that limits it most is BFM (the p23470 crop does not
reach the temples and the upper border of the forehead): measured and written in the json.

Canonical transforms (``datasets/UNIFIED_GT/canonical_transforms.json``, read by other
code): for each domain the least-squares similarity, weighted by the FLAME area of the vertices,
from the points of the unified region on the mean template, in the frame and units of the domain's DATA,
to the vertices of the FLAME mean in mm. ``x_canon = s * R @ x + t``: +y up, +z out of the
face, mm, FLAME origin. ``flip_faces``: after the transform (proper rotation, positive
scale) the normals of the domain's triangles point inwards, hence they must be flipped (F[:, ::-1])
to make them outward.

Global mean mu: generalized Procrustes (similarity, area weights) of the means of the TRAINING
domains (flame, bfm, ict, gnm, facescape; not the test domains, which stay out of every choice)
brought onto the region, with equal weights per domain; at every round mu is brought back onto the FLAME mean
with a similarity (FLAME frame and scale, mm). The area weights w are the barycentric areas of the
vertices on mu, recomputed at every round.

Outputs: ``datasets/UNIFIED_GT/unified_space.npz`` (everything needed to compute s_i: indices
and barycentrics per domain, mu, w, triangles) and ``experiments/runs/evidence/e8/unified_region.png``.

Open space (``FORMA_UGT_SPACE=open``, ugt.py): domains flame (FLAME 2023 Open), ict, gnm, both for the common region
and for mu; covered also means inside the patch of the stream views (``stream_patch``); reference = the mean
of FLAME 2023 Open; in addition ``frames.json`` (GT-F frame read by cgt.FRAMES_JSON
in this space: declared u, rigid transform of the domain mean towards the FLAME mean, the rule of
canonical_gt/gt.py::frames). Outputs in the directory of the space.
``--region-from <npz>`` (open spaces only, e.g. ``open_e8``): the common region is that of another space, given as
FLAME vertex indices (``flame_vidx``; FLAME 2023 Open has the 5,023-vertex topology of FLAME 2020, hence it is a
selection of vertices, no geometry), taken on the mean and with the maps of THIS space. The points that cannot be
computed here (outside the FLAME region of the space, not covered, outside the patches) are counted in
``region.region_from`` and stay out: the region does not grow.
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np

import ugt as C
import domains
import render as rd

FLAME_NAME = "FLAME 2023 Open" if C.OPEN else "FLAME 2020"
APPLIES_TO = {
    "flame": f"mesh {FLAME_NAME} (v_template + shapedirs @ betas, metres), e.g. v2_work/genflame and datasets/FLAME",
    "bfm": "V of the BFM REMESH npz (datasets/REMESH/npz_data_topo_500*/id0000-0499_GTready_*.npz), micrometres; "
           "all the topologies of the same identity are in the same frame",
    "ict": "V of the ICT npz (datasets/ICT/*, datasets/ICT_SCALE/shards, ICT_ZS), ICT units (~cm)",
    "gnm": "V of the GNM npz (datasets/GNM_DISTILL/shards, GNM_ZS), metres; also the whole head of gnm_head.npz",
    "facescape": "output of the FaceScape v1.6 bilinear (gen_full: core . id . exp, 26,278-vertex topology)",
    "hifi3d": "V of the HIFI3D npz (datasets/HIFI3D/identities, topo, eval_view), units of the .mat",
    "faceverse": "V of the FaceVerse npz (datasets/FACEVERSE_ZS/*), native frame of faceverse_simple_v2.npy",
    "multiface": "ONLY the template (mean of the neutrals, frame of subject 002421669): the tracked meshes of "
                 "datasets/Multiface/prep have the head pose of each frame, a rigid alignment per mesh is needed",
}


def load_corr(name: str) -> dict:
    with np.load(C.CORR_DIR / f"{name}.npz") as z:
        return {k: z[k] for k in z.files}


def gpa(means: dict, w0: np.ndarray, F: np.ndarray, ref: np.ndarray, n_iter: int = 50) -> tuple:
    mu, w = ref.copy(), w0.copy()
    for it in range(n_iter):
        aligned = {d: C.apply_sim(M, *C.umeyama(M, mu, w)) for d, M in means.items()}
        new = np.mean(list(aligned.values()), axis=0)
        new = C.apply_sim(new, *C.umeyama(new, ref, w))
        w = C.vertex_areas(new, F)
        delta = float(np.abs(new - mu).max())
        mu = new
        if delta < 1e-6:
            break
    return mu, w, it + 1


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--region-from", default="", help="npz with flame_vidx: the common region of another space")
    a = ap.parse_args()
    if a.region_from and not C.OPEN:
        raise SystemExit("--region-from only in an open space (FORMA_UGT_SPACE=open*)")
    reg = np.load(C.DATA_ROOT / "flame_region.npz")
    vidx0, Fr0 = reg["vidx"], reg["F"]
    flame = domains.flame()
    V_flame = flame["V"] * 1000.0
    corr = {d: load_corr(d) for d in domains.DOMAINS}
    if C.OPEN:
        for d, ok in stream_patch(corr).items():
            corr[d]["covered"] = corr[d]["covered"] & ok
    cov = np.stack([corr[d]["covered"] for d in domains.DOMAINS])
    keep = cov.all(0)
    rfrom = None
    if a.region_from:
        with np.load(a.region_from) as z:
            want = np.asarray(z["flame_vidx"])
        inreg = np.isin(vidx0, want)
        rfrom = {"file": str(a.region_from), "n_given": int(len(want)),
                 "n_outside_flame_region": int((~np.isin(want, vidx0)).sum()),
                 "n_not_covered_by_domain": {d: int((inreg & ~corr[d]["covered"]).sum()) for d in domains.DOMAINS}}
        keep &= inreg
    Fk = C.largest_component(Fr0[keep[Fr0].all(1)])
    ridx = np.unique(Fk)                                  # indices in the FLAME region (1671)
    remap = -np.ones(len(vidx0), dtype=np.int64)
    remap[ridx] = np.arange(len(ridx))
    F = remap[Fk]
    P_flame = V_flame[vidx0[ridx]]
    w_flame = C.vertex_areas(P_flame, F)
    A0 = C.face_areas(V_flame[vidx0], Fr0).sum()
    # variant without the BFM constraint (the domain that limits most): only measured and saved, for
    # when BFM 3DDFA is replaced (design notes (not included)); the GT uses the region of all
    keep_nb = np.stack([corr[d]["covered"] for d in domains.DOMAINS if d != "bfm"]).all(0)
    F_nb = C.largest_component(Fr0[keep_nb[Fr0].all(1)])
    ridx_nobfm = np.unique(F_nb)
    excluded_by = {d: int((~corr[d]["covered"]).sum()) for d in domains.DOMAINS}
    only_by = {d: int(((~corr[d]["covered"]) & (cov.sum(0) == len(domains.DOMAINS) - 1)).sum())
               for d in domains.DOMAINS}

    # means of the domains on the region (data frame) and canonical transforms
    means, canon = {}, {}
    for d in domains.DOMAINS:
        tpl = domains.template(d)
        vidx, bary = corr[d]["vidx"][ridx], corr[d]["bary"][ridx]
        M = C.bary_interp(tpl["V"], vidx, bary)
        means[d] = M
        s, R, t = C.umeyama(M, P_flame, w_flame)
        res = np.sqrt(((C.apply_sim(M, s, R, t) - P_flame) ** 2).sum(1))
        info = json.loads((C.CORR_DIR / f"{d}.json").read_text())
        canon[d] = {
            "s": s, "R": R.tolist(), "t": t.tolist(), "det_R": float(np.linalg.det(R)),
            "flip_faces": bool(info["canonical"]["flip_faces"]),
            "units_in": info.get("units", ""), "frame_in": info.get("frame", ""),
            "applies_to": APPLIES_TO[d],
            "residual_to_flame_mean_mm": {"rms_area_weighted": float(np.sqrt(np.average(res ** 2, weights=w_flame))),
                                          "max": float(res.max())},
        }
        if d != "flame":
            L = info["landmarks"]
            canon[d]["correspondence_checks"] = {
                "landmark_residual_after_nicp_median_mm": L["residual_after_nicp_mm"]["median"],
                "landmark_held_out_median_mm": L["held_out_after_nicp_mm"]["median"],
                "chamfer_symmetric_mean_mm": info["chamfer_mm"]["symmetric_mean"],
            }
    # FLAME: exactly m -> mm (the FLAME mean is the reference)
    canon["flame"].update({"s": 1000.0, "R": np.eye(3).tolist(), "t": [0.0, 0.0, 0.0]})

    mu, w, n_it = gpa({d: means[d] for d in domains.TRAIN_DOMAINS}, w_flame, F, P_flame)
    A = float(w.sum())
    dom_aligned = {}
    for d in domains.DOMAINS:
        T = C.umeyama(means[d], mu, w)
        dom_aligned[d] = C.apply_sim(means[d], *T)

    arrays = {"ridx": ridx, "flame_vidx": vidx0[ridx], "F": F, "mu": mu, "w": w, "area_total": A,
              "ridx_nobfm": ridx_nobfm,
              "domains": np.array(domains.DOMAINS), "train_domains": np.array(domains.TRAIN_DOMAINS)}
    for d in domains.DOMAINS:
        arrays[f"vidx_{d}"] = corr[d]["vidx"][ridx]
        arrays[f"bary_{d}"] = corr[d]["bary"][ridx]
        arrays[f"mean_{d}"] = dom_aligned[d]
    if C.OPEN:     # maps of the test 3DMMs on the region (only measurements and control NICPs; region and mu do not use them)
        for d in ("hifi3d", "faceverse", "facescape"):
            if (C.CORR_DIR / f"{d}.npz").exists():
                c = load_corr(d)
                arrays[f"vidx_{d}"], arrays[f"bary_{d}"] = c["vidx"][ridx], c["bary"][ridx]
    C.save_npz(C.DATA_ROOT / "unified_space.npz", **arrays)

    region_info = {
        "n_region_flame": int(len(vidx0)), "n_unified": int(len(ridx)), "n_faces": int(len(F)),
        "area_flame_region_mm2": float(A0), "area_unified_on_flame_mm2": float(w_flame.sum()),
        "area_unified_on_mu_mm2": A, "uncovered_by_domain": excluded_by,
        "uncovered_only_by_domain": only_by, "gpa_iterations": n_it,
        "dropped_by_component": int(keep.sum() - len(ridx)),
        **({"region_from": {**rfrom, "n_kept": int(len(ridx)), "n_lost": rfrom["n_given"] - int(len(ridx))}}
           if rfrom else {}),
        "variant_without_bfm": {"n_vertices": int(len(ridx_nobfm)),
                                "area_on_flame_mm2": float(C.face_areas(V_flame[vidx0], F_nb).sum())},
    }
    out = {
        "description": "x_canon = s * R @ x + t (R 3x3 row by row, x column vector in the frame and in the "
                       f"units of the domain's data). Canonical frame = {FLAME_NAME}: +y up, +z out of the "
                       "face, millimetres, FLAME origin. Least-squares similarity (weights = FLAME area "
                       "per vertex) from the unified region of the domain's mean template to the FLAME mean. "
                       "flip_faces: flip the orientation of the triangles (F[:, ::-1]) to have outward normals.",
        "reference": f"mean {FLAME_NAME} {'flame2023_Open.pkl' if C.OPEN else 'generic_model.pkl'} x 1000, "
                     f"unified region of {len(ridx)} vertices "
                     f"({w_flame.sum():.0f} mm^2 on the FLAME mean)",
        "region": region_info,
        "domains": canon,
        "notes": [
            "The similarities bring each mean template onto the FLAME mean, scale included: a transformed datum "
            "has the scale relative to ITS template (a mean BFM face becomes as large as the mean FLAME face).",
            "The scale includes the change of units (BFM micrometres -> mm: s ~ 1e-3; GNM metres -> mm: s ~ 1e3).",
            "Data normalized per mesh (maxabs, unit area) are NOT in the data frame: the transform "
            "holds for the raw coordinates of the npz.",
            "Multiface: it holds only for the template; each tracked mesh has its own pose.",
        ],
        "source": "v3_work/unified_gt/unified.py; correspondences in datasets/UNIFIED_GT/corr/<domain>.json",
    }
    C.save_json(C.DATA_ROOT / "canonical_transforms.json", out)
    if C.OPEN:
        C.save_json(C.DATA_ROOT / "frames.json", open_frames(means, P_flame, w_flame))
    figure(V_flame, flame["F_render"], vidx0, ridx, corr)
    print(region_info)
    for d in domains.DOMAINS:
        c = canon[d]
        print(f"[unified] {d}: s={c['s']:.6g} flip={c['flip_faces']} residual towards the FLAME mean "
              f"{c['residual_to_flame_mean_mm']['rms_area_weighted']:.2f} mm (rms)")


def stream_patch(corr: dict) -> dict:
    """Open space: vertices of the FLAME region whose map lies entirely in the patch of the stream views (v3_work/mm:
    hockey_mask of GNM, Face of ICT), so every GT point lies on the base mesh of every view (in the E8 space
    this was guaranteed by the region limited by BFM; sources.MMSource requires it)."""
    if str(C.REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(C.REPO_ROOT))
    from v3_work.mm import load_model
    return {d: np.isin(corr[d]["vidx"], load_model(d).region_vertices).all(1) for d in ("ict", "gnm")}


U_DECLARED = {"flame": 1000.0, "ict": 10.0, "gnm": 1000.0}      # mm per unit (cgt.UNITS_DECLARED)


def open_frames(means: dict, P_flame: np.ndarray, w_flame: np.ndarray) -> dict:
    """GT-F frame of the open space: declared u, (R, t) = weighted rigid transform of u * mean towards the FLAME mean."""
    fr = {}
    for d in domains.DOMAINS:
        u = U_DECLARED[d]
        if d == "flame":                 # as in gt.py: FLAME is the reference, m -> exact mm
            R, t = np.eye(3), np.zeros(3)
        else:
            _, R, t = C.umeyama(u * means[d], P_flame, w_flame, scale=False)
        fr[d] = {"u": u, "R": R.tolist(), "t": t.tolist(), "unit_source": "declared (domains.py)"}
    return {"description": f"GT-F frame of the open space (unified.py), reference: mean {FLAME_NAME} in mm",
            "domains": fr}


def figure(V, F, vidx0, ridx, corr) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    surf = C.Surface(V, F)
    in_unified = np.zeros(len(V), dtype=bool)
    in_unified[vidx0[ridx]] = True
    in_r0 = np.zeros(len(V), dtype=bool)
    in_r0[vidx0] = True
    lost = {d: np.zeros(len(V), dtype=bool) for d in domains.DOMAINS}
    for d in domains.DOMAINS:
        lost[d][vidx0[~corr[d]["covered"]]] = True
    colors = {"bfm": (1.0, 0.2, 0.1), "faceverse": (1.0, 0.8, 0.0), "gnm": (0.6, 0.2, 0.9),
              "facescape": (0.1, 0.8, 0.3), "ict": (0.0, 0.8, 0.8), "hifi3d": (1.0, 0.4, 0.8),
              "multiface": (0.5, 0.5, 0.5), "flame": (0, 0, 0)}
    fig, axs = plt.subplots(1, 2, figsize=(12, 6.2))
    for ax, (title, R) in zip(axs, (("frontal", np.eye(3)), ("3/4", C.rot_y(-50)))):
        view = rd.framing(V, R, 700)
        o = rd.render(surf, view)
        img = o["img"].astype(float) / 255
        tri = np.maximum(o["tri"], 0)
        hit = o["tri"] >= 0
        m = hit & in_unified[F[tri]].all(-1)
        img[m] = 0.55 * img[m] + 0.45 * np.array([0.2, 0.5, 1.0])
        for d, col in ((d, c) for d, c in colors.items() if d in lost):
            md = hit & in_r0[F[tri]].all(-1) & lost[d][F[tri]].any(-1)
            img[md] = 0.3 * img[md] + 0.7 * np.array(col)
        ax.imshow(img)
        ax.axis("off")
        ax.set_title(title)
    handles = [plt.Line2D([], [], marker="s", ls="", color=c, label=f"not covered by {d}")
               for d, c in colors.items() if d != "flame" and d in lost]
    fig.legend(handles=handles, loc="lower center", ncol=4)
    fig.suptitle(f"Unified region: {len(ridx)} of {len(vidx0)} vertices of the FLAME region (blue)")
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    fig.savefig(C.EVID_DIR / "unified_region.png", dpi=100)
    plt.close(fig)


if __name__ == "__main__":
    main()
