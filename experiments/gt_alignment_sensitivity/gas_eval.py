#!/usr/bin/env python3
"""Sensitivity of the reference GT (FR, SR) and of the ranking of the methods to the choices of canonical alignment.

    v3_work/unified_gt/run.sh experiments/gt_alignment_sensitivity/gas_eval.py --workers 32     (gas.sbatch; READS THE GT)
    v3_work/unified_gt/run.sh experiments/gt_alignment_sensitivity/gas_eval.py --summary-only   (only results.md from the CSVs)

Descriptive and **post hoc**. The reference GT (``v3_work/canonical_gt/train_fr_sr.py``) aligns every identity with a
robust rigid fit (Tukey IRLS, ``cgt.Canon.rigid_robust``) towards the mean mesh mu of the unified region (1478 points,
area weights W of mu) and measures FR = sqrt(sum_v W_v ||a_i,v - a_j,v||^2) (mm) and SR on the pre-shapes z = (a - c) / S. Each
variant changes ONE choice and recomputes FR and SR on the same subjects (same native shapes, ``cgt.native_points``):

  - mu (target of the alignment; reference weights W unchanged, to isolate the target):
    ``mu_gnm`` mean of the GNM model (unified region, GT-F frame, mm); ``mu_flame2023`` v_template of FLAME 2023
    Open (same topology as FLAME: the indices ``flame_vidx``); ``mu_lodo_<d>`` GPA (``unified.gpa``) of the means of the
    training domains already saved in ``unified_space.npz`` (``mean_<d>``) without domain d, brought onto mu with a
    similarity (the existing reference space, used as it is; no file of the FLAME 2020 model read here);
    ``mu_famos_neutral`` / ``mu_famos_expr``: mean of the neutral meshes / of all saved frames (expressions included,
    mean per subject, then across subjects) of the FaMoS TRAIN subjects, each brought onto mu with the robust rigid fit.
  - region (alignment and distances on the subset, weights W restricted and renormalized): ``region_inner`` inner
    face (below, ``inner_region``); ``region_blob_<k>`` 80% of the points: the 20% closest to a random centre removed.
  - weights: ``weights_uniform`` W = 1 / m in the alignment and in the distances.
  - alignment (distances on the whole region with W): ``align_ls`` rigid least squares; ``align_lmk7`` rigid
    least squares from the 7 NoW landmarks only (iBUG 36, 39, 42, 45, 33, 48, 54, as ``pr_run``) on the corresponding
    unified points, applied to the whole region; ``align_inner`` robust rigid estimated on the inner face and
    applied to the whole region; ``support_inner`` rigid on the whole region, distances on the inner face only
    (crossing fit / support with ``align_inner`` and ``region_inner``).
  - check: ``align_rob_conv`` the same IRLS as ``rigid_robust``, stopping only when the LAST update of
    all shapes is below tolerance (``rigid_robust`` accumulates ``conv |=``; cgt.py is not modified), with the
    convergence diagnostics of the reference (``convergence``).
  - external reference without alignment: ``edm`` = EDM (FR) and EDM_s (SR) of E12 (``cgt.edm_features``: internal
    Euclidean distances between 400 points sampled by area, Frobenius with uniform weights).

Landmarks: the 51 iBUG of ``assets/utils/FLAME-face.json`` on the "face" region of FLAME 2023 Open (``loaders.load_flame``),
brought to the unified point with the same FLAME vertex or, if outside, to the closest one on the FLAME 2023 mean (distance in the
json). Inner face: points of mu with |x - x_eyes| <= 1/2 the distance between the outer eye corners and y between
y_mouth - h / 4 and y_eyes + h / 2, h = y_eyes - y_mouth (eyes = mean of the 4 corners, mouth = mean of the 2 corners).

Measures, for HIFI3D, FaceScape (dev), FaceVerse (= FV neutral, same GT), FaMoS TEST:
  1. agreement between GTs: Spearman between the distances of the variant and the reference ones on the pairs of the subjects of the
     table (100; FaMoS 15), 95% percentile CI over 1000 per-subject replicates (weights c_a c_b, ranks of the repeated
     rows as ``fm_eval._rep``), and the point estimate on the pool of 500;
  2. ranking: Spearman of every column of the main table (``cd_eval.TABLE``) with the GT of the variant, on the
     ``nocrop`` rows of the common mask of ``fm_eval`` (``cd_eval.view_data``: same rows, seeds, replicates;
     no new method distances); Kendall tau between the vector of the Spearman correlations with the reference GT and with the
     variant (per GT, methods declared for that GT), with CI on the same replicates; key contrasts (``CONTRASTS``)
     and their shift variant - reference, paired replicate by replicate. FaMoS: rows scan gallery -> scan of
     ``fm_eval`` (``bpp.frame("famos")`` + plug-ins), 15 subjects.

Outputs in ``experiments/runs/evidence/gt_alignment_sensitivity/``: ``gt_agreement.csv``, ``ranking.csv`` (Spearman per method),
``tau.csv``, ``contrasts.csv``, ``variants.json`` (definitions and checks), ``results.md`` (generated tables; the text
from "## Lettura" onwards is kept). Ava-256 is not touched.
"""

from __future__ import annotations

import argparse
import copy
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

THIS = Path(__file__).resolve().parent
EXPERIMENTS = THIS.parent
REPO = EXPERIMENTS.parent
for _p in (REPO, REPO / "v3_work" / "canonical_gt", EXPERIMENTS / "cross_discretization", EXPERIMENTS / "famos"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import cgt  # noqa: E402  (sola lettura: Canon, native_points, rigid_fit, _euclid)
from cgt import domains  # noqa: E402

EV = REPO / "experiments" / "runs" / "evidence"
OUT = EV / "gt_alignment_sensitivity"
EVAL_GT = REPO / "datasets" / "CANONICAL_GT" / "eval"
SETS = ("hifi3d", "facescape", "faceverse", "famos")           # GT; faceverse_neutral uses that of faceverse
VIEWS = ("hifi3d", "facescape", "faceverse", "faceverse_neutral", "famos")
GT_SET = {"hifi3d": "hifi3d", "facescape": "facescape", "faceverse": "faceverse", "faceverse_neutral": "faceverse",
          "famos": "famos"}
DOMAIN = {"hifi3d": "HIFI3D", "facescape": "FaceScape", "faceverse": "FaceVerse", "faceverse_neutral": "FV neutral",
          "famos": "FaMoS"}
LMK7 = (36, 39, 42, 45, 33, 48, 54)
BLOB_KEEP, BLOB_SEED, N_BOOT = 0.8, 20261022, 1000
CONV_MAX_IT = 2000             # robust rigid fit with convergence on the last update (``rigid_robust_conv``)
FAMILY = {"ref": "reference", "mu": "mu", "region": "region", "weights": "weights", "align": "alignment",
          "check": "convergence check", "external": "external reference"}
CHOICES = ("mu", "region", "weights", "align")  # families of the choices of canonical alignment
# (name, GT, column a, column b): delta = rho(a) - rho(b)
CONTRASTS = [
    ("ICP mm - ICP cs (removing size)", "fr", "mm_rigid_icp_chamfer", "cs_rigid_icp_chamfer"),
    ("ICP mm - ICP cs (removing size)", "sr", "mm_rigid_icp_chamfer", "cs_rigid_icp_chamfer"),
    ("NoW metrical - NoW original (per-pair scale)", "fr", "plugin:now_metrical|mm", "plugin:now_original|mm"),
    ("NoW metrical - NoW original (per-pair scale)", "sr", "plugin:now_metrical|mm", "plugin:now_original|mm"),
    ("Compact s1 d_F cal - ICP mm", "fr", "factorized_s1234|form_cal", "mm_rigid_icp_chamfer"),
    ("Compact s2 d_F cal - ICP mm", "fr", "factorized_s2345|form_cal", "mm_rigid_icp_chamfer"),
    ("Full d_F cal - ICP mm", "fr", "massive_main|form_cal", "mm_rigid_icp_chamfer"),
    ("Open d_F cal - ICP mm", "fr", "massive_open|form_cal", "mm_rigid_icp_chamfer"),
    ("Compact s1 d_P - ICP cs", "sr", "factorized_s1234|shape", "cs_rigid_icp_chamfer"),
    ("Full d_P - ICP cs", "sr", "massive_main|shape", "cs_rigid_icp_chamfer"),
    ("Open d_P - ICP cs", "sr", "massive_open|shape", "cs_rigid_icp_chamfer"),
]


# ------------------------------------------------------------------------------------------ variants

def lmk7_points(cn: cgt.Canon) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(indices (7,) in the unified region, mm distance of the substitute, FLAME 2023 mean on the unified points in m)."""
    from v3_work.mm import loaders
    import flame_model
    m = loaders.load_flame("flame2023")
    vt = flame_model.load_flame(str(loaders.model_path("flame2023")))["v_template"]
    fv = cn.sp.z["flame_vidx"]
    full = np.asarray([m.region_vertices[m.landmarks[list(m.landmark_ids).index(k)]] for k in LMK7])
    d = np.linalg.norm(vt[full][:, None] - vt[fv][None], axis=-1) * 1000.0
    li = d.argmin(1)
    return li, d[np.arange(len(li)), li], vt[fv]


def inner_region(mu: np.ndarray, li: np.ndarray) -> np.ndarray:
    """Boolean mask of the inner face on mu (docstring)."""
    L = mu[li]
    eyes, mouth = L[:4].mean(0), L[5:].mean(0)
    h = eyes[1] - mouth[1]
    half_w = 0.5 * abs(L[0, 0] - L[3, 0])
    return (np.abs(mu[:, 0] - eyes[0]) <= half_w) & (mu[:, 1] >= mouth[1] - h / 4) & (mu[:, 1] <= eyes[1] + h / 2)


def blob_region(mu: np.ndarray, k: int) -> np.ndarray:
    """80% of the points: the 20% closest (Euclidean on mu) to a randomly chosen point removed (seed BLOB_SEED + k)."""
    c = np.random.default_rng(BLOB_SEED + k).integers(len(mu))
    o = np.argsort(np.linalg.norm(mu - mu[c], axis=1), kind="stable")
    keep = np.ones(len(mu), bool)
    keep[o[: len(mu) - int(round(BLOB_KEEP * len(mu)))]] = False
    return keep


_CN: list = []


def _famos_subject(path: Path) -> tuple[np.ndarray, np.ndarray, int]:
    cn = _CN[0]
    with np.load(path) as z:
        Vn, V = z["V_neutral"].astype(np.float64), z["V"].astype(np.float64)
    return (cn.rigid_robust(cn.sp.map("flame", Vn[None]))["a"][0], cn.rigid_robust(cn.sp.map("flame", V))["a"].mean(0),
            len(V))


def famos_means(cn: cgt.Canon, workers: int) -> tuple[np.ndarray, np.ndarray, dict]:
    """Means (neutral, all saved frames) of the FaMoS TRAIN subjects, each brought onto mu with the robust rigid fit;
    mean per subject, then across subjects."""
    import famos_common as fc
    tasks = [fc.TRAIN_DIR / f"{s}.npz" for s in fc.load_split()["train"]]
    _CN[:] = [cn]                                           # inherited by the fork, not serialized
    with mp.get_context("fork").Pool(workers) as pool:
        out = pool.map(_famos_subject, tasks, chunksize=1)
    return (np.mean([o[0] for o in out], 0), np.mean([o[1] for o in out], 0),
            {"n_subjects": len(out), "n_frames": int(sum(o[2] for o in out))})


def build_variants(cn: cgt.Canon, workers: int) -> tuple[dict, dict]:
    """{name: spec} and information. spec: family, target (m, 3), alignment points ``fit`` (mask),
    alignment weights ``wfit`` (m,), robust, distance points ``sup`` (mask), weights ``wd`` (m,)."""
    import unified
    mu, W, m = cn.mu, cn.W, len(cn.mu)
    allp = np.ones(m, bool)
    li, li_mm, f23 = lmk7_points(cn)
    inner = inner_region(mu, li)
    base = {"target": mu, "fit": allp, "wfit": W, "robust": True, "sup": allp, "wd": W}
    V = {"ref": {**base, "family": "ref", "what": "robust rigid towards mu, whole region, area weights"}}
    tpl = domains.template("gnm")
    V["mu_gnm"] = {**base, "family": "mu", "target": cn.to_F("gnm", cn.sp.linear("gnm", tpl)[0][None])[0],
                   "what": "target = mean of the GNM model (GT-F frame, mm)"}
    if abs(cn.frames["flame"]["u"] - 1000.0) > 1e-6:
        raise SystemExit("FLAME frame of GT-F: unexpected unit")
    V["mu_flame2023"] = {**base, "family": "mu", "target": cn.to_F("flame", f23[None])[0],
                         "what": "target = v_template of FLAME 2023 Open (GT-F frame, mm)"}
    means = {d: cn.sp.z[f"mean_{d}"] for d in domains.TRAIN_DOMAINS}
    F = cn.sp.z["F"]
    mu_all = unified.gpa(means, cn.sp.w, F, mu)[0]
    info = {"gpa_all5_vs_mu_max_mm": float(np.abs(mu_all - mu).max())}
    for d in domains.TRAIN_DOMAINS:
        V[f"mu_lodo_{d}"] = {**base, "family": "mu", "target": unified.gpa({k: v for k, v in means.items() if k != d},
                                                                          cn.sp.w, F, mu)[0],
                             "what": f"target = GPA of the means of the training domains without {d}"}
    t0 = time.time()
    mn, me, info["famos_means"] = famos_means(cn, workers)
    print(f"[gas] FaMoS means in {time.time() - t0:.0f}s", flush=True)
    V["mu_famos_neutral"] = {**base, "family": "mu", "target": mn,
                             "what": "target = mean of the FaMoS TRAIN neutral meshes (80 subjects)"}
    V["mu_famos_expr"] = {**base, "family": "mu", "target": me,
                          "what": "target = mean of all saved FaMoS TRAIN frames (expressions included)"}
    V["region_inner"] = {**base, "family": "region", "fit": inner, "sup": inner,
                         "what": "alignment and distances on the inner face only"}
    for k in range(3):
        b = blob_region(mu, k)
        V[f"region_blob_{k}"] = {**base, "family": "region", "fit": b, "sup": b,
                                 "what": f"alignment and distances on 80% of the points (blob removed, seed {BLOB_SEED + k})"}
    U = np.full(m, 1.0 / m)
    V["weights_uniform"] = {**base, "family": "weights", "wfit": U, "wd": U,
                            "what": "uniform weights in the alignment and in the distances"}
    V["align_ls"] = {**base, "family": "align", "robust": False, "what": "rigid least squares (not robust)"}
    lm = np.zeros(m, bool)
    lm[li] = True
    V["align_lmk7"] = {**base, "family": "align", "robust": False, "fit": lm, "wfit": U,
                       "what": "rigid least squares from the 7 NoW landmarks only, applied to the whole region"}
    V["align_inner"] = {**base, "family": "align", "fit": inner,
                        "what": "robust rigid estimated on the inner face, applied to the whole region"}
    V["support_inner"] = {**base, "family": "region", "sup": inner,
                          "what": "robust rigid on the whole region, distances on the inner face only"}
    V["align_rob_conv"] = {**base, "family": "check", "conv": True,
                           "what": f"robust rigid with convergence checked on the last update (max "
                                   f"{CONV_MAX_IT} iterations)"}
    V["edm"] = {**base, "family": "external", "edm": True,
                "what": f"EDMA of E12 (cgt.edm_features: {cgt.EDM_K} area-weighted points, internal distances, no "
                        "alignment): EDM_F against FR, EDM_S (size-normalized) against SR"}
    area = cn.sp.w
    for k, v in V.items():
        v["n_fit"], v["n_sup"] = int(v["fit"].sum()), int(v["sup"].sum())
        v["area_sup_frac"] = float(area[v["sup"]].sum() / area.sum())
        v["target_rms_vs_mu_mm"] = float(np.sqrt((W * ((v["target"] - mu) ** 2).sum(1)).sum()))
    info.update(lmk7_unified_idx=li.tolist(), lmk7_proxy_mm=li_mm.tolist(), n_inner=int(inner.sum()),
                inner_area_frac=float(area[inner].sum() / area.sum()))
    return V, info


def irls_step(cn: cgt.Canon, X: np.ndarray, R: np.ndarray, t: np.ndarray) -> tuple:
    """One IRLS step of ``cgt.Canon.rigid_robust`` (same Tukey weights, same c) from (R, t): (R2, t2, dR, dt)."""
    w = cn.W
    r = np.linalg.norm(np.einsum("nvb,nab->nva", X, R) + t[:, None] - cn.mu[None], axis=-1)
    c = np.maximum(cgt.TUKEY_C * cgt.weighted_median(r, w), 1e-12)
    psi = np.clip(1.0 - (r / c[:, None]) ** 2, 0.0, None) ** 2
    R2, t2 = cgt.rigid_fit(X, cn.mu, w[None] * psi)
    return R2, t2, np.abs(R2 - R).max(axis=(1, 2)), np.abs(t2 - t).max(axis=1)


def rigid_robust_conv(cn: cgt.Canon, X: np.ndarray) -> dict:
    """As ``rigid_robust``, but it stops only when ALL shapes have the LAST update below the tolerance
    (``rigid_robust`` accumulates ``conv |=``: having met it once is enough). It does not touch cgt.py."""
    R, t = cgt.rigid_fit(X, cn.mu, np.broadcast_to(cn.W, X.shape[:2]))
    for it in range(1, CONV_MAX_IT + 1):
        R, t, dR, dt = irls_step(cn, X, R, t)
        conv = (dR < cgt.IRLS_TOL_R) & (dt < cgt.IRLS_TOL_T)
        if conv.all():
            break
    return {"R": R, "t": t, "iterations": it, "converged": conv, "dR": dR, "dt": dt}


def convergence(cn: cgt.Canon, X: np.ndarray) -> dict:
    """Diagnostics of the reference robust rigid fit: shapes at the iteration limit, residual change (one more
    IRLS step from the stopping point), and the same for the version with convergence on the last update."""
    o = cn.rigid_robust(X)
    _, _, dR, dt = irls_step(cn, X, o["R"], o["t"])
    late = (dR >= cgt.IRLS_TOL_R) | (dt >= cgt.IRLS_TOL_T)
    c = rigid_robust_conv(cn, X)
    q = lambda x: {"median": float(np.median(x)), "max": float(np.max(x))}  # noqa: E731
    return {"n": len(X), "ref_iterations_max": int(o["iterations"].max()),
            "ref_at_limit": int(((o["iterations"] >= cgt.IRLS_MAX_IT) & ~o["converged"]).sum()),
            "ref_next_step_above_tol": int(late.sum()), "ref_next_step_dR": q(dR), "ref_next_step_dt_mm": q(dt),
            "conv_iterations": int(c["iterations"]), "conv_all": bool(c["converged"].all()),
            "conv_last_dR_max": float(c["dR"].max()), "conv_last_dt_max_mm": float(c["dt"].max()),
            "pose_diff_angle_deg_max": float(cgt.rot_angle(np.einsum("nab,ncb->nac", c["R"], o["R"])).max()),
            "pose_diff_t_mm_max": float(np.abs(c["t"] - o["t"]).max())}


def aligned(cn: cgt.Canon, X: np.ndarray, v: dict) -> np.ndarray:
    """Shapes X (n, m, 3) aligned with the rigid fit of the variant, estimated on the ``fit`` points and applied to all."""
    c = copy.copy(cn)
    f = v["fit"]
    c.mu, c.W = v["target"][f], v["wfit"][f] / v["wfit"][f].sum()
    o = rigid_robust_conv(c, X[:, f]) if v.get("conv") else (c.rigid_robust if v["robust"] else c.rigid_ls)(X[:, f])
    return np.einsum("nvb,nab->nva", X, o["R"]) + o["t"][:, None]


def fr_sr(a: np.ndarray, v: dict) -> tuple[np.ndarray, np.ndarray]:
    """FR (mm) and SR (pre-shapes at centroid size 1) on the ``sup`` points with the renormalized ``wd`` weights."""
    a = a[:, v["sup"]]
    W = v["wd"][v["sup"]] / v["wd"][v["sup"]].sum()
    c = np.einsum("v,nvd->nd", W, a)
    S = np.sqrt(np.einsum("v,nv->n", W, ((a - c[:, None]) ** 2).sum(-1)))
    z = (a - c[:, None]) / S[:, None, None]
    sq = np.sqrt(W)[None, :, None]
    out = []
    for Y in (a, z):
        Q = (sq * Y).reshape(len(Y), -1)
        out.append(cgt._euclid(Q, Q, 1.0, True))
    return out[0], out[1]


def gt_variants(cn: cgt.Canon, V: dict) -> tuple[dict, dict]:
    """{set: {"ids", variant: {"fr", "sr"}}} on the evaluation pools, and the check of the reference against the saved GT
    (``datasets/CANONICAL_GT/eval``)."""
    import famos_common as fc
    G, ctrl = {}, {}
    for name in SETS:
        nat = cgt.native_points(name, cn)
        ids, P = list(nat["ids"]), nat["P"]
        if name == "famos":
            te = np.flatnonzero(nat["split"] == "test")
            te = te[np.argsort([fc.view_id(ids[i]) for i in te])]
            ids, P = [fc.view_id(ids[i]) for i in te], P[te]
        X = cn.to_F(nat["domain"], P)
        G[name] = {"ids": ids}
        for k, v in V.items():
            if v.get("edm"):
                G[name][k] = {"fr": cgt.edm_distances(cn.edm_features(X)),
                              "sr": cgt.edm_distances(cn.edm_features(X, scale_free=True))}
            else:
                G[name][k] = dict(zip(("fr", "sr"), fr_sr(aligned(cn, X, v), v)))
        gset = "famos_test" if name == "famos" else name
        ctrl[name] = {"convergence": convergence(cn, X)}
        iu = np.triu_indices(len(ids), 1)
        for g in ("fr", "sr"):
            d = np.abs(G[name]["align_rob_conv"][g] - G[name]["ref"][g])[iu]
            ctrl[name]["convergence"][f"{g}_abs_diff"] = {"median": float(np.median(d)), "max": float(d.max()),
                                                          "max_rel": float(d.max() / G[name]["ref"][g].max())}
        for g in ("fr", "sr"):
            with np.load(EVAL_GT / f"{gset}_{g}.npz") as z:
                if [str(s) for s in z["names"]] != ids:
                    raise SystemExit(f"{gset}_{g}: names different")
                Do = z["D_orig"].astype(np.float64)
            unit = json.loads((EVAL_GT / f"{gset}_{g}.json").read_text())
            Do *= unit["mm_per_unit" if g == "fr" else "dP_per_unit"]
            ctrl[name][f"ref_{g}_vs_saved_max_rel"] = float(np.abs(G[name]["ref"][g] - Do).max() / Do.max())
        print(f"[gas] GT {name}: {len(ids)} identities, check {ctrl[name]}", flush=True)
    return G, ctrl


# ------------------------------------------------------------------------------------------ replicates

_J: dict = {}


def _ranks(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Standardized ranks of the rows repeated w times (``fm_eval._rep``)."""
    from scipy.stats import rankdata
    r = rankdata(np.repeat(x, w))
    r -= r.mean()
    return r / np.sqrt((r * r).sum())


def _rep(k: int) -> np.ndarray:
    """rho (gt, columns) of a replicate: Pearson of the ranks of the rows repeated c_a c_b, on the finite rows."""
    J = _J
    c = J["counts"][k]
    wt = c[J["sa"]].astype(np.int64) * c[J["sb"]]
    out = np.full((len(J["gts"]), len(J["cols"])), np.nan)
    for sel, cols in J["blocks"]:
        keep = sel & (wt > 0)
        if keep.sum() < 3:
            continue
        w = wt[keep]
        Rg = np.stack([_ranks(g[keep], w) for g in J["gts"]])
        Rm = np.stack([_ranks(J["cols"][ci][keep], w) for ci in cols])
        out[:, cols] = Rg @ Rm.T
    return out


def replicas(cols: list, gts: list, sa, sb, counts, workers: int) -> np.ndarray:
    """V (1 + replicates, gt, columns). Columns grouped by set of finite rows (usually a single one)."""
    global _J
    fin = [np.isfinite(c) for c in cols]
    blocks = {}
    for ci, f in enumerate(fin):
        if f.sum() >= 3:
            blocks.setdefault(f.tobytes(), (f, []))[1].append(ci)
    _J = {"counts": counts, "sa": sa, "sb": sb, "cols": cols, "gts": gts, "blocks": list(blocks.values())}
    with mp.get_context("fork").Pool(workers) as pool:
        reps = pool.map(_rep, range(len(counts)), chunksize=4)
    return np.stack(reps)


def ci(x: np.ndarray) -> tuple[float, float]:
    b = x[1:][np.isfinite(x[1:])]
    return tuple(np.percentile(b, [2.5, 97.5])) if len(b) else (np.nan, np.nan)


def kendall_rows(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Kendall tau-b row by row between A and B (replicates, methods), on the columns finite in both."""
    from scipy.stats import kendalltau
    out = np.full(len(A), np.nan)
    for r in range(len(A)):
        f = np.isfinite(A[r]) & np.isfinite(B[r])
        if f.sum() >= 3:
            out[r] = kendalltau(A[r, f], B[r, f]).statistic
    return out


# ------------------------------------------------------------------------------------------ views

def view_rows(view: str, pdirs: list) -> dict:
    """Nocrop rows of the common mask (``cd_eval.view_data``) or the FaMoS block of ``fm_eval``: columns of the
    table, GT of the rows, subjects (names), sa, sb, replicates."""
    import cd_eval as cd
    fm = cd.fm
    if view == "famos":
        bpp, bpe2, bp = fm.bpp, fm.bpe2, fm.bp
        bpp.COLS[:] = bpp.NEW + bpp.NEW_E1 + bpe2.COMP
        bpp.EXTRA[:] = [bpe2.extra_matrices, fm.famos_extra]
        cols, _, _, sa, sb, counts, seed, _ = bpp.frame("famos", N_BOOT)
        ren = {f"{m}_{d}": f"{m}_orig_{d}" for m in bp.MODELS for d in ("coef", "fr", "sr")}
        cols = {ren.get(c, c): v for c, v in cols.items()}
        _, keys = bpp.new_matrices("famos")
        Pd, _, _ = fm.plugin_columns("famos", keys, pdirs)
        with np.load(fm.blmm.DATASETS / "FAMOS" / "test_view" / "gt_matrix.npz") as z:
            names = [str(x) for x in z["names"]]
        order = np.asarray([[s for s, _ in keys].index(n) for n in names])
        cols.update({c: Mx[np.ix_(order, order)][sa, sb] for c, Mx in Pd.items()})
        gt = {g: cols[f"gt_{g}"] for g in ("fr", "sr")}
        sel = (sa != sb) & np.isfinite(gt["fr"]) & np.isfinite(gt["sr"])
        X = {"cols": {c: cols[c][sel] if c in cols else np.full(sel.sum(), np.nan) for c in cd.COLS},
             "gt": {g: v[sel] for g, v in gt.items()}, "subjects": np.asarray(names), "sa": sa[sel], "sb": sb[sel],
             "counts": counts, "seed": seed}
    else:
        D = cd.view_data(view, pdirs)
        G = fm.groups_fm(D["ta"], D["tb"], D["mask"])
        r = G[("nocrop", "-")]
        subjects = np.array(sorted(set(D["rows"]["subject_a"]) | set(D["rows"]["subject_b"])))
        X = {"cols": {c: D["cols"][c][r] for c in cd.COLS}, "gt": {g: D["gt"][g][r] for g in ("fr", "sr")},
             "subjects": subjects, "sa": D["sa"][r], "sb": D["sb"][r], "counts": D["counts"], "seed": D["seed"]}
    X["n_rows"] = int(len(X["sa"]))
    return X


def gt_on_rows(G: dict, X: dict, variant: str, g: str) -> np.ndarray:
    pos = {s: i for i, s in enumerate(G["ids"])}
    p = np.asarray([pos[s] for s in X["subjects"]])
    return G[variant][g][p[X["sa"]], p[X["sb"]]]


def agreement(G: dict, X: dict, V: dict, workers: int) -> list:
    """Spearman variant - reference on the pairs of the subjects of the table, with the replicates of the view."""
    pos = {s: i for i, s in enumerate(G["ids"])}
    p = np.asarray([pos[s] for s in X["subjects"]])
    ia, ib = np.triu_indices(len(p), 1)
    out = []
    for g in ("fr", "sr"):
        ref = G["ref"][g][p[ia], p[ib]]
        names = [k for k in V if k != "ref"]
        cols = [G[k][g][p[ia], p[ib]] for k in names]
        R = replicas(cols, [ref], ia, ib, X["counts"], workers)[:, 0, :]
        iu = np.triu_indices(len(G["ids"]), 1)
        from scipy.stats import spearmanr
        for j, k in enumerate(names):
            out.append({"variant": k, "gt": g, "rho": R[0, j], "lo": ci(R[:, j])[0], "hi": ci(R[:, j])[1],
                        "n_soggetti": len(p), "rho_pool": float(spearmanr(G[k][g][iu], G["ref"][g][iu]).statistic),
                        "n_pool": len(G["ids"])})
    return out


def ranking(view: str, G: dict, X: dict, V: dict, workers: int) -> tuple[list, list, list, dict]:
    import cd_eval as cd
    names = list(V)
    gts = [gt_on_rows(G, X, k, g) for k in names for g in ("fr", "sr")]
    cols = [X["cols"][c] for c in cd.COLS]
    R = replicas(cols, gts, X["sa"], X["sb"], X["counts"], workers).reshape(len(X["counts"]), len(names), 2, -1)
    ci_ = {c: i for i, c in enumerate(cd.COLS)}
    rho, tau, con = [], [], []
    for gi, g in enumerate(("fr", "sr")):
        decl = [ci_[c] for _, cf, cs in cd.TABLE for c in [(cf if g == "fr" else cs)] if c]
        for vi, k in enumerate(names):
            A = R[:, vi, gi]
            for lab, cf, cs in cd.TABLE:
                c = cf if g == "fr" else cs
                if c:
                    x = A[:, ci_[c]]
                    rho.append({"dominio": view, "variant": k, "gt": g, "metodo": lab, "colonna": c, "rho": x[0],
                                "lo": ci(x)[0], "hi": ci(x)[1]})
            if k != "ref":
                t = kendall_rows(R[:, 0, gi][:, decl], A[:, decl])
                tb = t[1:][np.isfinite(t[1:])]
                tau.append({"dominio": view, "variant": k, "gt": g, "tau": t[0], "lo": ci(t)[0], "hi": ci(t)[1],
                            "mediana_boot": float(np.median(tb)) if len(tb) else np.nan, "n_replicates_valid": len(tb),
                            "n_methods": int(np.isfinite(A[0, decl]).sum())})
            for lab, cg, a, b in CONTRASTS:
                if cg != g:
                    continue
                d = A[:, ci_[a]] - A[:, ci_[b]]
                d0 = R[:, 0, gi, ci_[a]] - R[:, 0, gi, ci_[b]]
                s = d - d0
                con.append({"dominio": view, "variant": k, "gt": g, "contrast": lab, "delta": d[0], "lo": ci(d)[0],
                            "hi": ci(d)[1], "shift": s[0], "s_lo": ci(s)[0], "s_hi": ci(s)[1]})
    # check: the recomputed reference GT against that of the rows (Spearman with every column, point estimate)
    ctrl = {"n_rows": X["n_rows"], "seed": X["seed"]}
    for gi, g in enumerate(("fr", "sr")):
        ref_rows = X["gt"][g]
        mine = gts[gi]
        ok = np.isfinite(ref_rows)
        ctrl[f"gt_{g}_ratio_spread"] = float(np.ptp(mine[ok] / ref_rows[ok]) / np.median(mine[ok] / ref_rows[ok]))
    return rho, tau, con, ctrl


def repro(Rh: pd.DataFrame) -> dict:
    """rho of the reference against ``cross_discretization/cost.csv`` (pooled different, point and CI) and, for FaMoS, against
    ``full_matrix/spearman.csv`` and ``massive_eval/matrix/spearman.csv`` (nocrop, common step)."""
    cost = pd.read_csv(EV / "cross_discretization" / "cost.csv")
    cost = cost[cost["lettura"] == "pooled"]
    fmx = pd.concat([pd.read_csv(EV / "full_matrix" / "spearman.csv"), pd.read_csv(EV / "massive_eval/matrix/spearman.csv")])
    fmx = fmx[(fmx["dominio"] == "famos") & (fmx["passo"] == "common") & (fmx["insieme_righe"] == "nocrop")]
    out = {}
    for v, x in Rh[Rh["variant"] == "ref"].groupby("dominio"):
        worst, n, miss = ("", 0.0), 0, []
        for _, r in x.iterrows():
            if v == "famos":
                s = fmx[(fmx["colonna"] == r["colonna"]) & (fmx["gt"] == r["gt"])]
                vals = ("rho", "ic_lo", "ic_hi")
            else:
                s = cost[(cost["dominio"] == v) & (cost["colonna"] == r["colonna"]) & (cost["gt"] == r["gt"])]
                vals = ("different", "different_lo", "different_hi")
            if not len(s) or not np.isfinite(r["rho"]):
                miss.append(f"{r['colonna']} {r['gt']}")
                continue
            s = s.iloc[0]
            d = max(abs(r["rho"] - s[vals[0]]), abs(r["lo"] - s[vals[1]]), abs(r["hi"] - s[vals[2]]))
            n += 1
            if d > worst[1]:
                worst = (f"{r['colonna']} {r['gt']}", float(d))
        out[v] = {"n_compared": n, "max_abs_diff_point_ci": worst[1], "worst": worst[0], "not_compared": miss}
    return out


# ------------------------------------------------------------------------------------------ markdown

def f3(x, lo=None, hi=None, sign=False) -> str:
    if x is None or not np.isfinite(x):
        return "n/d"
    s = f"{x:+.3f}" if sign else f"{x:.3f}"
    return s if lo is None else f"{s} [{lo:+.3f}, {hi:+.3f}]" if sign else f"{s} [{lo:.3f}, {hi:.3f}]"


def write_md(A: pd.DataFrame, T: pd.DataFrame, K: pd.DataFrame, info: dict) -> None:
    Vd = info["variants"]
    fam = {k: v["family"] for k, v in Vd.items()}
    L = ["# Sensitivity of the reference GT to canonical alignment", "",
         "Generated by `experiments/gt_alignment_sensitivity/gas_eval.py` (definitions in the docstring); numbers in "
         "`gt_agreement.csv`, `ranking.csv`, `tau.csv`, `contrasts.csv`, `variants.json`. Descriptive and **post hoc**: "
         "no confirmatory rule, no variant chosen after the numbers. Each variant changes a single choice of the "
         "reference GT (robust rigid towards mu, unified region of 1478 points, area weights) and recomputes FR and SR "
         "on the same subjects; the method distances are those already saved (`nocrop` rows of the common mask "
         "of `fm_eval`, 1000 per-subject replicates, seeds of the matrix). FV neutral has the FaceVerse GT: its agreement "
         "between GTs equals that of FaceVerse, only the ranking changes. Ava-256 is not touched.", "",
         "## Variants", "",
         "| variant | family | definition | alignment points | distance points (area) | target - mu (rms mm) |",
         "| --- | --- | --- | --- | --- | --- |"]
    for k, v in Vd.items():
        L.append(f"| `{k}` | {FAMILY[v['family']]} | {v['what']} | {v['n_fit']} | {v['n_sup']} "
                 f"({100 * v['area_sup_frac']:.0f}%) | {v['target_rms_vs_mu_mm']:.2f} |")
    g = info["build"]
    L += ["", f"Checks: GPA of the 5 saved means against mu, maximum gap {g['gpa_all5_vs_mu_max_mm']:.1e} mm; "
          f"NoW landmarks on the unified points (substitute, mm): " + ", ".join(f"{x:.2f}" for x in g["lmk7_proxy_mm"]) +
          f"; inner face {g['n_inner']} points ({100 * g['inner_area_frac']:.0f}% of the area); FaMoS TRAIN "
          f"{g['famos_means']['n_subjects']} subjects, {g['famos_means']['n_frames']} frames. Reference recomputed "
          "against the saved GT (maximum relative gap): " + "; ".join(
              f"{DOMAIN[s]} " + ", ".join(f"{k.split('_')[1].upper()} {x:.1e}" for k, x in c.items()
                                          if k.startswith("ref_"))
              for s, c in info["gt_control"].items()) + ". Reproduction of the Spearman correlations of the reference (point and CI; "
          "`cross_discretization/cost.csv` pooled, FaMoS `full_matrix` / `massive_eval/matrix`): " + "; ".join(
              f"{DOMAIN[v]} {r['n_compared']} columns, maximum gap {r['max_abs_diff_point_ci']:.1e}"
              for v, r in info["repro"].items()) + ".", ""]
    L += ["## Already measured (reported, not recomputed)", ""] + info["prior"] + [""]
    L += ["## 0. Convergence of the reference robust rigid fit", "",
          "`cgt.Canon.rigid_robust` accumulates convergence (`conv |= ...`) and stops when every shape has met the "
          "tolerance (dR < 1e-9, dt < 1e-7 mm) AT LEAST ONCE, not necessarily at the last update. cgt.py "
          "is not modified: here the same IRLS is repeated, stopping only when the last update of all the "
          f"shapes is below tolerance (`align_rob_conv`, max {CONV_MAX_IT} iterations). *One more step* = one IRLS step "
          "from the stopping point of the reference (residual change). Gaps of the distances on the pairs of the pool; the "
          "Spearman and the ranking are in sections 1-3 (row `align_rob_conv`).", "",
          "| set | shapes | max iterations (ref.) | at the limit (ref.) | one more step above tolerance | max residual dR | "
          "max residual dt (mm) | iterations (corrected) | all converged | max angle between poses (degrees) | "
          "FR median / max gap (mm) | SR median / max gap |",
          "| --- |" + " --- |" * 11]
    for sname, c in info["gt_control"].items():
        q = c["convergence"]
        L.append(f"| {DOMAIN[sname]} | {q['n']} | {q['ref_iterations_max']} | {q['ref_at_limit']} | "
                 f"{q['ref_next_step_above_tol']} | {q['ref_next_step_dR']['max']:.1e} | "
                 f"{q['ref_next_step_dt_mm']['max']:.1e} | {q['conv_iterations']} | {q['conv_all']} | "
                 f"{q['pose_diff_angle_deg_max']:.1e} | {q['fr_abs_diff']['median']:.1e} / {q['fr_abs_diff']['max']:.1e} | "
                 f"{q['sr_abs_diff']['median']:.1e} / {q['sr_abs_diff']['max']:.1e} |")
    L.append("")
    L += ["## 1. Agreement between GTs: Spearman variant - reference", "",
          "Pairs of the subjects of the table (100; FaMoS 15), per-subject 95% CI; in round brackets the point estimate on the pool "
          "of 500 (FaMoS: 15).", ""]
    sets = [s for s in VIEWS if s in set(A["dominio"])]
    for g in ("fr", "sr"):
        L += [f"### {g.upper()}", "", "| variant | " + " | ".join(DOMAIN[s] for s in sets) + " |",
              "| --- |" + " --- |" * len(sets)]
        for k in [k for k in Vd if k != "ref"]:
            cells = []
            for s in sets:
                r = A[(A["dominio"] == s) & (A["variant"] == k) & (A["gt"] == g)].iloc[0]
                cells.append(f"{f3(r['rho'], r['lo'], r['hi'])} ({r['rho_pool']:.3f})")
            L.append(f"| `{k}` | " + " | ".join(cells) + " |")
        L.append("")
    views = [v for v in VIEWS if v in set(T["dominio"])]
    L += ["## 2. Ranking of the methods: Kendall tau between the Spearman correlations with the reference GT and with the variant", "",
          "Methods of the main table declared for that GT (FR: "
          f"{int(T[T['gt'] == 'fr']['n_methods'].max())}, SR: {int(T[T['gt'] == 'sr']['n_methods'].max())}), nocrop rows. "
          "Cell: point (bootstrap median) [95% percentile CI]. The two rankings are recomputed on the same replicate: "
          "the CI is **exploratory** (tau close to the bound 1, the point can fall outside the CI). Valid replicates: "
          f"{int(T['n_replicates_valid'].min())}-{int(T['n_replicates_valid'].max())} out of {N_BOOT}.", ""]
    for g in ("fr", "sr"):
        L += [f"### {g.upper()}", "", "| variant | " + " | ".join(DOMAIN[v] for v in views) + " |",
              "| --- |" + " --- |" * len(views)]
        for k in [k for k in Vd if k != "ref"]:
            cells = []
            for v in views:
                r = T[(T["dominio"] == v) & (T["variant"] == k) & (T["gt"] == g)]
                cells.append(f"{r.iloc[0]['tau']:.3f} ({r.iloc[0]['mediana_boot']:.3f}) [{r.iloc[0]['lo']:.3f}, "
                             f"{r.iloc[0]['hi']:.3f}]" if len(r) else "-")
            L.append(f"| `{k}` | " + " | ".join(cells) + " |")
        L.append("")
    choice = [k for k in Vd if fam[k] in CHOICES]
    sgn = lambda r: 1 if r["lo"] > 0 else -1 if r["hi"] < 0 else 0  # noqa: E731
    L += ["## 3. Key results: contrasts with the reference GT and their range over the variants", "",
          f"delta = rho(a) - rho(b), over the {len(choice)} variants of the choices (mu, region, weights, alignment; "
          "convergence check and EDM in section 3b). Three separate readings: *direction* = variants with a point delta "
          "of the same sign as the reference; *CI status* = variants with the same CI status as the "
          "reference (above 0, below 0, or containing 0; a CI containing 0 does NOT prove the absence of a "
          "difference); *maximum shift* = the variant with the largest |delta variant - delta reference|: "
          "**selected on the data**, its paired CI is pointwise (not corrected for the selection).", "",
          "| contrast | GT | domain | riferimento | min (variant) | max (variant) | direction | CI status | "
          "maximum shift |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for (lab, g), _ in K.groupby(["contrast", "gt"], sort=False):
        for v in views:
            x = K[(K["contrast"] == lab) & (K["gt"] == g) & (K["dominio"] == v)]
            if not len(x) or not np.isfinite(x["delta"]).any():
                continue
            r0 = x[x["variant"] == "ref"].iloc[0]
            xv = x[x["variant"].isin(choice)]
            lo, hi = xv.loc[xv["delta"].idxmin()], xv.loc[xv["delta"].idxmax()]
            sm = xv.loc[xv["shift"].abs().idxmax()]
            same_dir = int((np.sign(xv["delta"]) == np.sign(r0["delta"])).sum())
            kept = int(sum(sgn(r) == sgn(r0) for _, r in xv.iterrows()))
            L.append(f"| {lab} | {g.upper()} | {DOMAIN[v]} | {f3(r0['delta'], r0['lo'], r0['hi'], True)} | "
                     f"{lo['delta']:+.3f} (`{lo['variant']}`) | {hi['delta']:+.3f} (`{hi['variant']}`) | "
                     f"{same_dir}/{len(xv)} | {kept}/{len(xv)} | "
                     f"{f3(sm['shift'], sm['s_lo'], sm['s_hi'], True)} (`{sm['variant']}`) |")
    L += ["", "### 3b. Contrasts with the external EDM reference and with the rigid fit with corrected convergence", "",
          "delta [CI] with the indicated GT; shift = variant - reference, paired CI.", "",
          "| contrast | GT | domain | riferimento | EDM | EDM shift | corrected convergence | shift |",
          "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for (lab, g), _ in K.groupby(["contrast", "gt"], sort=False):
        for v in views:
            x = K[(K["contrast"] == lab) & (K["gt"] == g) & (K["dominio"] == v)].set_index("variant")
            if not len(x) or not np.isfinite(x["delta"]).any() or "edm" not in x.index:
                continue
            r0, e, c = x.loc["ref"], x.loc["edm"], x.loc["align_rob_conv"]
            L.append(f"| {lab} | {g.upper()} | {DOMAIN[v]} | {f3(r0['delta'], r0['lo'], r0['hi'], True)} | "
                     f"{f3(e['delta'], e['lo'], e['hi'], True)} | {f3(e['shift'], e['s_lo'], e['s_hi'], True)} | "
                     f"{f3(c['delta'], c['lo'], c['hi'], True)} | {f3(c['shift'], c['s_lo'], c['s_hi'], True)} |")
    L += ["", "## 3c. Crossing fit / support of the inner face", "",
          "`ref` -> `align_inner` (only the fit on the inner face) -> `support_inner` (only the distances on the inner face) "
          "-> `region_inner` (both). Spearman with the reference GT (point, 100 subjects; FaMoS 15) and tau.", "",
          "| variant | GT | " + " | ".join(f"{DOMAIN[s]} rho" for s in sets) + " | " +
          " | ".join(f"{DOMAIN[v]} tau" for v in views) + " |", "| --- | --- |" + " --- |" * (len(sets) + len(views))]
    for k in ("align_inner", "support_inner", "region_inner"):
        for g in ("fr", "sr"):
            ra = [A[(A["dominio"] == s) & (A["variant"] == k) & (A["gt"] == g)]["rho"] for s in sets]
            rt = [T[(T["dominio"] == v) & (T["variant"] == k) & (T["gt"] == g)]["tau"] for v in views]
            L.append(f"| `{k}` | {g.upper()} | " + " | ".join(f"{x.iloc[0]:.3f}" if len(x) else "-" for x in ra + rt) + " |")
    L += ["", "## 4. Which choice weighs most: summary by family", "",
          "By family and domain: minimum Spearman between GTs (FR / SR), minimum tau (FR / SR), maximum absolute shift "
          "of the key contrasts (point).", "",
          "| family | domain | min rho GT FR | min rho GT SR | min tau FR | min tau SR | max abs shift |",
          "| --- | --- | --- | --- | --- | --- | --- |"]
    for f in CHOICES + ("external", "check"):
        ks = [k for k in Vd if fam[k] == f]
        for v in views:
            a = A[(A["dominio"] == GT_SET[v]) & A["variant"].isin(ks)]
            t = T[(T["dominio"] == v) & T["variant"].isin(ks)]
            c = K[(K["dominio"] == v) & K["variant"].isin(ks)]
            mn = lambda d, g, col: f"{d[d['gt'] == g][col].min():.3f}" if len(d[d["gt"] == g]) else "-"  # noqa: E731
            L.append(f"| {FAMILY[f]} | {DOMAIN[v]} | {mn(a, 'fr', 'rho')} | {mn(a, 'sr', 'rho')} | {mn(t, 'fr', 'tau')} | "
                     f"{mn(t, 'sr', 'tau')} | {c['shift'].abs().max():.3f} |")
    L += ["", "The maximum shift is selected on the data (see section 3).", ""]
    L.append("")
    old = (OUT / "results.md").read_text() if (OUT / "results.md").exists() else ""
    tail = old[old.index("\n## Lettura"):] if "\n## Lettura" in old else ""
    (OUT / "results.md").write_text("\n".join(L) + tail + ("" if tail.endswith("\n") or not tail else "\n"))


def prior_lines() -> list:
    """E8 (Procrustes towards mu against pairwise; native similarity with uniform weights against area weights) and E12 (LS against
    robust), from the saved files."""
    e8 = json.loads((EV / "e8" / "evidence.json").read_text())["a"]
    L = []
    for d, x in e8.items():
        s = x["spearman_eval"]
        q = lambda k: f"{s[k]['point']:.4f} [{s[k]['ci_low']:.4f}, {s[k]['ci_high']:.4f}]"  # noqa: E731
        L.append(f"- E8, {d} ({x['n_subjects']} subjects): unified GT, Procrustes towards mu against pairwise Procrustes "
                 f"{q('unified|unified_pairwise')}; native similarity with uniform weights against area weights "
                 f"{q('native_sim|native_sim_area')} (`experiments/runs/evidence/e8/evidence.json`).")
    e12 = pd.read_csv(EV / "e12" / "gt_corr.csv")
    e12 = e12[(e12["gt_a"] == "F_rig_ls") & (e12["gt_b"] == "F_rig_rob")]
    L.append("- E12, FR rigid LS against robust: " + "; ".join(
        f"{r['set']} {r['point']:.3f} [{r['ci_low']:.3f}, {r['ci_high']:.3f}]" for _, r in e12.iterrows()) +
        " (`experiments/runs/evidence/e12/gt_corr.csv`). Here the same choice is the variant `align_ls`, also for SR.")
    return L


# ------------------------------------------------------------------------------------------------ main

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--views", default=",".join(VIEWS))
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--summary-only", action="store_true")
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rd = lambda n: pd.read_csv(OUT / n)  # noqa: E731
    if a.summary_only:
        write_md(rd("gt_agreement.csv"), rd("tau.csv"), rd("contrasts.csv"),
                 json.loads((OUT / "variants.json").read_text()))
        return
    # self-check: Kendall tau and weighted ranks
    assert abs(kendall_rows(np.array([[1., 2, 3, 4]]), np.array([[1., 2, 4, 3]]))[0] - 4 / 6) < 1e-12
    assert np.allclose(_ranks(np.array([3., 1, 2]), np.array([1, 2, 1])), np.array([1.5, -1, -1, .5]) / np.sqrt(4.5))
    t0 = time.time()
    cn = cgt.Canon()
    V, build = build_variants(cn, a.workers)
    print(f"[gas] variants {list(V)} in {time.time() - t0:.0f}s: {build}", flush=True)
    G, gctrl = gt_variants(cn, V)
    import cd_eval as cd
    pdirs = cd.setup()
    A, Rh, T, K, rctrl = [], [], [], [], {}
    for v in a.views.split(","):
        t1 = time.time()
        X = view_rows(v, pdirs)
        Gs = G[GT_SET[v]]
        if v != "faceverse_neutral":
            A += [{"dominio": GT_SET[v], **r} for r in agreement(Gs, X, V, a.workers)]
        rho, tau, con, rctrl[v] = ranking(v, Gs, X, V, a.workers)
        Rh += rho
        T += tau
        K += con
        print(f"[gas] {v}: {X['n_rows']} rows, {time.time() - t1:.0f}s, check {rctrl[v]}", flush=True)
    A, Rh, T, K = (pd.DataFrame(x) for x in (A, Rh, T, K))
    A.to_csv(OUT / "gt_agreement.csv", index=False)
    Rh.to_csv(OUT / "ranking.csv", index=False)
    T.to_csv(OUT / "tau.csv", index=False)
    K.to_csv(OUT / "contrasts.csv", index=False)
    keep = ("family", "what", "n_fit", "n_sup", "area_sup_frac", "target_rms_vs_mu_mm", "robust")
    info = {"variants": {k: {f: v[f] for f in keep} for k, v in V.items()}, "build": build, "gt_control": gctrl,
            "rows_control": rctrl, "repro": repro(Rh), "prior": prior_lines(), "seconds": time.time() - t0}
    (OUT / "variants.json").write_text(json.dumps(info, indent=1, default=str) + "\n")
    write_md(A, T, K, info)


if __name__ == "__main__":
    main()
