#!/usr/bin/env python3
"""Check: where does the difference between maxabs GT and unified GT come from? Intermediate GTs on the NATIVE patch.

    v3_work/unified_gt/run.sh v3_work/unified_gt/native_gt.py      (after shapes.py)

On the pools of 500 of HIFI3D and FaceVerse, on the ``original`` topology of the views (the saved shape
of the identities, no FLAME map), a chain of GTs that changes one ingredient at a time:
  G0 ``maxabs``            the published GT (centre on the vertex mean, division by the max
                           |coordinate|, mean of the per-vertex norms);
  G1 ``native_maxabs_rms`` same normalization, per-vertex RMS instead of the mean of the norms;
  G2 ``native_sim``        similarity Procrustes (equally weighted vertices) towards the generalized
                           mean of the pool, per-vertex RMS: the effect of the alignment;
  G3 ``native_sim_area``   as G2 but with area weights (alignment and RMS): the same definition as the
                           unified GT, on the native patch;
  G3r ``native_sim_area_region``  as G3 but only on the native vertices inside the footprint of the unified
                           region (closest point on the deformed FLAME region, not on its border,
                           within 2 mm): separates the effect of the REGION from that of the resampling;
  G4 ``unified``           the unified GT (common FLAME region, via barycentric map).
If G3 and G4 are similar, the FLAME map does not change the picture and the difference with maxabs comes
from the alignment; the jumps G0->G1->G2->G3 tell how much each ingredient weighs.

Writes ``datasets/UNIFIED_GT/gt/<domain>_<gt>.npz`` (format of ``load_gt_distance_matrix``).
"""

from __future__ import annotations

import numpy as np

import ugt as C
import domains
from shapes import GT_DIR, ids_range


def procrustes_batch(P: np.ndarray, ref: np.ndarray, W: np.ndarray, scale: bool = True) -> np.ndarray:
    mx = np.einsum("v,nvd->nd", W, P)
    my = W @ ref
    Xc, Yc = P - mx[:, None], ref - my
    Cm = np.einsum("v,va,nvb->nab", W, Yc, Xc)
    U, S, Vt = np.linalg.svd(Cm)
    D = np.ones((len(P), 3))
    D[:, 2] = np.sign(np.linalg.det(U @ Vt))
    R = np.einsum("nab,nb,nbc->nac", U, D, Vt)
    s = (S * D).sum(1) / np.einsum("v,nvd->n", W, Xc ** 2) if scale else np.ones(len(P))
    return s[:, None, None] * np.einsum("nvb,nab->nva", Xc, R) + my


def gpa(P: np.ndarray, W: np.ndarray, n_iter: int = 5) -> np.ndarray:
    mu = P[0]
    for _ in range(n_iter):
        A = procrustes_batch(P, mu, W)
        new = A.mean(0)
        new = procrustes_batch(new[None], P[0], W)[0]     # frame and scale of the first shape
        mu = new
    return procrustes_batch(P, mu, W)


def rms_dist(A: np.ndarray, W: np.ndarray) -> np.ndarray:
    X = A.reshape(len(A), -1) * np.repeat(np.sqrt(W), 3)[None]
    sq = (X ** 2).sum(1)
    D = np.sqrt(np.clip(sq[:, None] + sq[None] - 2 * X @ X.T, 0, None))
    np.fill_diagonal(D, 0)
    return 0.5 * (D + D.T)


def region_footprint(dom: str, V_native_mean: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Vertices of the native patch inside the footprint of the unified region (bool, n)."""
    import nicp as NI
    with np.load(C.DATA_ROOT / "unified_space.npz") as z:
        ridx, Fu = z["ridx"], z["F"]
    with np.load(C.CORR_DIR / f"{dom}.npz") as z:
        Y = z["Y_mm"][ridx]
        T = (float(z["T_landmark_s"]), z["T_landmark_R"], z["T_landmark_t"])
    # the native patch in the FLAME frame with the landmark similarity (the same as the NICP)
    X = C.apply_sim(V_native_mean, *T)
    surf = C.Surface(Y, Fu)
    c = surf.closest(X)
    bnd = NI.on_boundary(Fu, c["tri"], c["bary"], C.boundary_edge_mask(Fu), C.boundary_vertices(Fu, len(Y)))
    return ~bnd & (c["dist"] < 2.0)


def main() -> None:
    for dom, root, prefix, off in (("hifi3d", "HIFI3D", "hifi", 900000), ("faceverse", "FACEVERSE_ZS", "fv", 910000)):
        sids = ids_range(off, off + 500)
        Vs, F = [], None
        for s in sids:
            with np.load(domains.DATASETS / root / "identities" / f"{prefix}{int(s[2:]) - off:04d}.npz") as z:
                Vs.append(np.asarray(z["V"], np.float64))
                F = np.asarray(z["F"], np.int64) if F is None else F
        P = np.stack(Vs)
        n = P.shape[1]
        Wu = np.full(n, 1.0 / n)
        # G1: maxabs normalization (normalize_vertices of faceBench), RMS
        Pm = P - P.mean(1, keepdims=True)
        Pm = Pm / np.abs(Pm).reshape(len(P), -1).max(1)[:, None, None]
        D1 = rms_dist(Pm, Wu)
        # G2: uniformly weighted similarity towards the generalized mean
        D2 = rms_dist(gpa(P, Wu), Wu)
        # G3: area-weighted similarity and RMS (areas on the raw mean of the pool)
        wa = C.vertex_areas(P.mean(0), F)
        Wa = wa / wa.sum()
        D3 = rms_dist(gpa(P, Wa), Wa)
        # G3r: same area weights, only inside the footprint of the unified region
        tpl = domains.template(dom)
        if dom == "hifi3d":
            import hifi_model
            Vmean, _ = hifi_model.face_patch(tpl["V"], hifi_model.load_hifi(domains.HIFI_MAT))
        else:
            Vmean = tpl["V"]
        if np.abs(Vmean - P.mean(0)).max() > 0.05 * np.abs(Vmean).max():
            print(f"[native] WARNING {dom}: mean of the model far from the mean of the pool", flush=True)
        foot = region_footprint(dom, Vmean, F)
        Wr = np.where(foot, wa, 0.0)
        Wr = Wr / Wr.sum()
        D3r = rms_dist(gpa(P, Wr), Wr)
        print(f"[native] {dom}: footprint of the unified region {int(foot.sum())}/{n} vertices, "
              f"area {wa[foot].sum() / wa.sum():.2f} of the patch", flush=True)
        for tag, D in (("native_maxabs_rms", D1), ("native_sim", D2), ("native_sim_area", D3),
                       ("native_sim_area_region", D3r)):
            C.save_npz(GT_DIR / f"{dom}_{tag}.npz", D_orig=D, names=np.array(sids))
        unused = n - len(np.unique(F))
        print(f"[native] {dom}: {len(sids)} identities, {n} vertices ({unused} not referenced), "
              f"medians D1 {np.median(D1[np.triu_indices(500, 1)]):.4g} D2 {np.median(D2[np.triu_indices(500, 1)]):.4g} "
              f"D3 {np.median(D3[np.triu_indices(500, 1)]):.4g}", flush=True)


if __name__ == "__main__":
    main()
