#!/usr/bin/env python3
"""Full and comparable matrix: every method on the SAME rows, same common mask, same replicates.

    v3_work/unified_gt/run.sh experiments/full_matrix/fm_eval.py --workers 64      (fm.sbatch, step eval; READS THE test GTs)
    v3_work/unified_gt/run.sh experiments/full_matrix/fm_eval.py --summary-only    (results.md only, from the CSVs)

Imported read-only: ``fact_paired`` (GT, columns of the arms, ``_pearson``, FaMoS TEST), ``bp_paired`` /
``bp_paired_e2`` (all_cross rows, B on the 600 meshes, composition, the frame of T1 for the check), ``blmm`` /
``blmm_eval`` (geometric matrices, scalars, templates), ``bp`` (distances of the identity meshes of the fits).

Rows per domain (HIFI3D, FaceScape dev, FaceVerse with expressions, neutral FaceVerse: 100 subjects x 6 topologies):
the 148,500 of ``bp_paired_e2.all_cross_rows`` (pairs of different subjects, different topologies, crop included; for the
neutral view the same keys and GT as FaceVerse) + the 6 x 4,950 of same topology built on the same pairs of subjects
(like ``bp_paired_e3.run_topo``, here also crop - crop). COMMON mask = rows where ALL the columns of the domain
are finite (a column entirely NaN on the domain does not enter and is declared not applicable). Sets (subsets of the
same mask): ``nocrop`` (different topologies, no crop), ``crop`` (one crop), ``all_cross``, per perturbation
P ``with_perturbation`` (P on one side, the other a different topology without crop: the decomposition of ``nocrop``; for P =
crop it is the set ``crop``), ``topology_pair`` (unordered pair), ``same_topology``
(per P, ``without_crop`` and all), ``ordered_pair``; the means ``mean_20_ordered_without_crop`` and ``mean_5_same_topology`` (the
quantities of topo_pairs_e3, for the check). FaMoS TEST: the scan gallery -> scan block of ``fact_paired.famos_frame``
(105 rows), a single set (``nocrop``); crop and perturbations do not exist.

Replicates: 1000 over subjects, ``default_rng(seed)`` on the sorted subjects, seed = that of T1 (``fact_paired.rows_for``
of the domain: HIFI3D 990708, FaceScape 796786, FaceVerse and neutral 271049; FaMoS ``famos_eval.bootstrap_counts(15, n,
1234)``), the same for all the sets of the domain. Spearman weighted c_a c_b like ``fact_paired._rep`` (ranks of the
repeated rows, Pearson). 95% percentile CI; paired deltas = difference replicate by replicate.

Deltas (``deltas.csv``): ``vs_nostro`` = arm - competitor (positive = ours is ahead) for every competitor and
reference: FR against factorized s1234/s2345 cal. d_F and non-cal. d_F and ctrlfr s1234/s2345; SR against factorized
s1234/s2345 d_P and ctrlfr; ``scala_allineamento`` (a - b, ``LADDER``); ``best_vs_best`` = best ours - best
competitor among the declared readings (chosen on the point: post hoc selection, descriptive). Ladder: main
and secondary steps (``LADDER``: 1b = per-pair scale, NoW original - NoW metrical; 2b and 3 in mm confounded by size; with SR
steps 4 and 5 also against ICP cs and NICP cs) and the
count per synthetic family in the direction "more alignment = worse". Sensitivity to the failures of the per-pair NICP
(HIFI3D, FaceScape): mask without the NICP and failure = maximum distance (dedicated ``passo``).

Plug-ins (new competitors): every folder ``experiments/runs/evidence/competitors_new/<method>/`` or ``<method>/<tag>/`` (or
``--plugins``) MARKED by ``fm_plugin.json`` (the folders without it, e.g. pilot/ or prep/, are ignored and listed in
controls.json; a file without any mesh of the domain is an error with the name of the plug-in) with, per
domain, ``<domain>.npz`` (``subjects``, ``topologies``, one or more matrices ``D`` / ``D_<reading>`` (n, n) on the meshes
listed; FaMoS: ``subjects`` = view_id, ``topologies`` = ``scan_gallery``) or ``<domain>.csv`` (``subject_a``,
``topology_a``, ``subject_b``, ``topology_b`` and one column per reading; the missing pair is looked up reversed), and
``fm_plugin.json`` (mandatory, even ``{}``; optional ``label``, ``family``, ``readings``: {reading: {``label``,
``gt``: ["fr", "sr"]}}, ``declared``). The common mask does not depend on the plug-ins. Variants: ``declared`` true or
absent (the protocols with the exact landmarks do not write it) = declared; ``false`` or ``null`` = not declared; the
``lmk_det`` of the protocols (landmarks of the detector) is not declared but reported as an additional marked column.
A declared plug-in finite on the rows with different topologies of the mask (on the same topology: all or none,
like the per-pair NICP) enters the ``common`` step; an undeclared one with the same coverage goes into the step
``undeclared variants`` (same rows and replicates, only Spearman and ``vs_nostro`` deltas; never in the best competitor
nor in the ladder); one with holes (declared or not) goes into a step ``own rows (n rows with different topologies)`` per
set of finite rows, with the reference arms and the protocol with the exact landmarks on the same rows; the rows
lost with respect to the mask are in controls.json (``plugins``) and in results.md. Columns ``declared`` (spearman.csv),
``declared_a`` / ``declared_b`` (deltas.csv): declared variant (True for the internal methods); ``prereg_declared`` = declared
reading for the GT of a declared variant.

Outputs in ``experiments/runs/evidence/full_matrix/``: ``spearman.csv``, ``deltas.csv``, ``non_applicabili.csv``,
``controls.json``, ``results.md`` (the crop in a separate descriptive section, "Crop (descriptive, supplementary)").
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

THIS = Path(__file__).resolve().parent
EXPERIMENTS = THIS.parent
REPO = EXPERIMENTS.parent
sys.path.insert(0, str(EXPERIMENTS / "baselines_param"))

import bp_paired as bpp  # noqa: E402  (sola lettura: fact_paired, blmm_eval, blmm, bp)
import bp_paired_e2 as bpe2  # noqa: E402

fp, be, blmm, bp = bpp.fp, bpp.be, bpp.blmm, bpp.bp
EV = EXPERIMENTS / "runs" / "evidence"
OUT = EV / "full_matrix"
PLUGIN_ROOT = EV / "competitors_new"
OUT_W = OUT                                  # outputs (--out for the tests)
VIEWS = ("hifi3d", "facescape", "faceverse", "faceverse_neutral", "famos")
VIEW6 = VIEWS[:4]
DOMAIN = {"hifi3d": "HIFI3D", "facescape": "FaceScape (dev)", "faceverse": "FaceVerse with expressions",
          "faceverse_neutral": "FaceVerse neutral", "famos": "FaMoS TEST"}
TOPOS = ("original", "remesh", "down8k", "up60k", "noisy", "crop")
NOCROP = TOPOS[:-1]
GTS = ("fr", "sr")
SPEC = EXPERIMENTS / "runs" / "competitors_hifi3d" / "desc_spectral.npz"
ARC_FV = EXPERIMENTS / "runs" / "arcface_render_zs"

# ------------------------------------------------------------------------------------------ methods
# column -> (label, family, declared GTs, ours)
FR, SR, BOTH = ("fr",), ("sr",), ("fr", "sr")
METHODS: dict = {}
for _s in ("s1234", "s2345"):
    METHODS[f"factorized_{_s}|form_cal"] = (f"factorized {_s}, d_F cal.", "ours", FR, True)
    METHODS[f"factorized_{_s}|form"] = (f"factorized {_s}, d_F uncalibrated", "ours", FR, True)
    METHODS[f"factorized_{_s}|shape"] = (f"factorized {_s}, d_P", "ours", SR, True)
for _s in ("s1234", "s2345"):
    METHODS[f"ctrlfr_{_s}|z"] = (f"ctrlfr {_s}", "ours", FR, True)
for _e in ("e123", "e205"):
    METHODS[f"factorizedc3m_{_e}|form_cal"] = (f"C3M {_e}, d_F cal.", "ours", FR, True)
    METHODS[f"factorizedc3m_{_e}|form"] = (f"C3M {_e}, d_F uncalibrated", "ours", FR, True)
    METHODS[f"factorizedc3m_{_e}|shape"] = (f"C3M {_e}, d_P", "ours", SR, True)
METHODS.update({
    "mm_rigid_icp_chamfer": ("ICP + Chamfer in mm (per pair)", "geometric", BOTH, False),
    "cs_rigid_icp_chamfer": ("ICP + Chamfer cs (per pair, scale removed)", "geometric", BOTH, False),
    "mm_nicp_p2tri": ("NICP per pair in mm", "geometric", BOTH, False),
    "cs_nicp_p2tri": ("NICP per pair cs", "geometric", BOTH, False),
    "mm_nicp_template": ("NICP on template in mm", "geometric", BOTH, False),
    "cs_nicp_template": ("NICP on template cs", "geometric", BOTH, False),
    "varifold": ("varifold in mm (unit mass)", "geometric", BOTH, False)})
_MN = {"gnm": "GNM (seen)", "flame2023": "FLAME 2023 Open"}
_VN = {"orig": "preregistered", "va": "vA", "vb": "vB"}
for _m in ("gnm", "flame2023"):
    for _v in ("orig", "va", "vb"):
        METHODS[f"{_m}_{_v}_coef"] = (f"{_MN[_m]} {_VN[_v]}, coefficients", "fit 3DMM", BOTH, False)
        METHODS[f"{_m}_{_v}_fr"] = (f"{_MN[_m]} {_VN[_v]}, identity mesh FR", "fit 3DMM", FR, False)
        METHODS[f"{_m}_{_v}_sr"] = (f"{_MN[_m]} {_VN[_v]}, identity mesh SR", "fit 3DMM", SR, False)
    METHODS[f"{_m}_vb_comp"] = (f"{_MN[_m]} vB, composition S_B + k d_P", "fit 3DMM", FR, False)
METHODS.update({
    "arcface_normals": ("ArcFace-render, normal map 3 viste (G0)", "percettivi", BOTH, False),
    "arcface_shaded": ("ArcFace-render, shaded 3 viste (E12)", "percettivi", BOTH, False),
    "shapedna_k50": ("ShapeDNA k=50", "spectral", BOTH, False),
    "hks": ("HKS globale", "spectral", BOTH, False),
    "wks": ("WKS globale", "spectral", BOTH, False),
    "openshape": ("OpenShape PointBERT", "3D networks", BOTH, False),
    "uni3d": ("Uni3D-g", "3D networks", BOTH, False),
    "est_cs": ("size estimated from the mesh (not oracle)", "references", BOTH, False),
    "oracle_size": ("oracle size (S of FR)", "references", BOTH, False)})
REFERENCES = ("est_cs", "oracle_size")
# references of the vs_nostro deltas per GT (ctrlfr is not a declared reading for SR: FR only)
REF = {"fr": ("factorized_s1234|form_cal", "factorized_s2345|form_cal", "factorized_s1234|form",
              "factorized_s2345|form", "ctrlfr_s1234|z", "ctrlfr_s2345|z"),
       "sr": ("factorized_s1234|shape", "factorized_s2345|shape")}


def post_hoc(col: str, view: str = "") -> bool:
    """POST HOC readings: calibrated d_F (amendment 4), variants A and B of the fits and the composition (amendments 1 and 2 of the
    parametric competitors), the FaMoS templates built here (mm and cs); C3M is preregistered as descriptive (its
    non-calibrated d_F and d_P are not post hoc, the calibrated d_F is)."""
    return ("|form_cal" in col or "_va_" in col or "_vb_" in col or
            (view == "famos" and col in ("mm_nicp_template", "cs_nicp_template")))


# alignment ladder: (gt, a, b, step, role, more aligned side); delta = a - b. Role: main or secondary
# (2b and 3 in mm are confounded by size: the NICP on template in mm follows the oracle size, the per-pair NICP in mm
# does not; with SR the correct reference is size-free, ICP mm is secondary). More aligned side (for the count): b
# in steps 1-3 (cs = size removed per mesh; NICP = deformation; per-pair NICP = deformation specific to the
# pair), a in 1b (NoW original: scale estimated per pair in the Procrustes and in the ICP; NoW metrical: same chain
# without scale), a in 4 (per-mesh fit of the model versus the rigid one), b in 5 (ICP: explicit alignment; the arm
# none). Step 1b uses the plug-ins with the exact landmarks (columns ``plugin:now_original|mm``, ``plugin:now_metrical|mm``).
LADDER = []
_P1 = "1. removing size (per-mesh normalization to cs_ref): ICP mm - ICP cs"
_P1B = "1b. removing size per pair (Procrustes + ICP scale): NoW original - NoW metrical"
for _g in GTS:
    LADDER += [(_g, "mm_rigid_icp_chamfer", "cs_rigid_icp_chamfer", _P1, "main", "b"),
               (_g, "plugin:now_original|mm", "plugin:now_metrical|mm", _P1B, "main", "a"),
               (_g, "cs_rigid_icp_chamfer", "cs_nicp_p2tri", "2. deformazione non rigida per pair, cs: ICP cs - NICP cs",
                "main", "b"),
               (_g, "mm_rigid_icp_chamfer", "mm_nicp_p2tri", "2b. idem in mm: ICP mm - NICP mm (confuso dalla taglia)",
                "secondario", "b"),
               (_g, "mm_nicp_template", "mm_nicp_p2tri",
                "3. per mesh contro per pair, mm: NICP template mm - NICP per pair mm (confuso dalla taglia)",
                "secondario", "b"),
               (_g, "cs_nicp_template", "cs_nicp_p2tri",
                "3b. per mesh contro per pair, cs: NICP template cs - NICP per pair cs", "main", "b")]
    _r, _a = ("fr", "form") if _g == "fr" else ("sr", "shape")
    _refs = (("mm_rigid_icp_chamfer", "ICP mm", "main"),) if _g == "fr" else \
        (("cs_rigid_icp_chamfer", "ICP cs", "main"), ("cs_nicp_p2tri", "NICP cs", "main"),
         ("mm_rigid_icp_chamfer", "ICP mm (riferimento con la taglia)", "secondario"))
    for _b, _lb, _ru in _refs:
        LADDER += [(_g, f"{m}_vb_{_r}", _b, f"4. fit 3DMM vB per mesh (mesh {_r.upper()}) - {_lb}", _ru, "a")
                   for m in ("gnm", "flame2023")]
        LADDER += [(_g, f"factorized_{s}|{_a}", _b,
                    f"5. nostro ({'d_F uncalibrated' if _g == 'fr' else 'd_P'}) - {_lb}", _ru, "b") for s in ("s1234", "s2345")]
NICP = ("mm_nicp_p2tri", "cs_nicp_p2tri")
SYNTH = VIEWS[:4]                                     # synthetic families (crop and perturbations)
# reasons of the known not-applicable cases (column -> {view: reason}); the rest is discovered by the loading
NA_REASON = {
    "factorizedc3m_e123": {"faceverse_neutral": "embedding of C3M e123 never computed on the neutral view (store missing; "
                                                "bp_e3 and faceverse_neutral skip it)"},
    "cs_nicp_template": {"faceverse_neutral": "cs template never enrolled on the neutral view (faceverse_neutral/blmm has mm only)",
                         "famos": "cs template not computed on FaMoS (mm only here)"},
    "arcface_shaded": {v: "shaded render computed only by E12 (HIFI3D, FaceVerse with expressions)"
                       for v in ("facescape", "faceverse_neutral", "famos")},
    "openshape": {v: "OpenShape/Uni3D: only where already present (competitors_hifi3d)" for v in VIEWS[1:]},
    "uni3d": {v: "OpenShape/Uni3D: only where already present (competitors_hifi3d)" for v in VIEWS[1:]},
    "_vb_comp": {}, "_va_": {}, "_orig_": {}}
SET_NA = {"famos": "FaMoS TEST: real scans, no crop nor synthetic perturbation (only the scan gallery -> "
                   "scan block)"}
_J: dict = {}


def label(c: str) -> str:
    return METHODS[c][0] if c in METHODS else c


# ----------------------------------------------------------------------------------------- columns

def log_abs(x) -> np.ndarray:
    return be.log_abs(x)


def cosine(Z: np.ndarray) -> np.ndarray:
    Z = Z / np.linalg.norm(Z, axis=1, keepdims=True)
    return 1.0 - Z @ Z.T


def ordered(keys: list, idx) -> np.ndarray:
    pos = {k: i for i, k in enumerate(keys)}
    if sorted(pos) != sorted(idx.keys):
        raise SystemExit(f"keys different from the expected ones ({len(pos)} against {len(idx.keys)})")
    return np.asarray([pos[k] for k in idx.keys])


def keys_of(z) -> list:
    return list(zip([str(s) for s in z["subjects"]], [str(t) for t in z["topologies"]]))


def geo_columns(view: str, idx) -> dict:
    """Per-pair ICP + Chamfer and NICP (mm, cs), NICP on template (mm, cs), from the matrices of blmm."""
    out = {}
    for mode in ("mm", "cs"):
        root = blmm.view_root(view) / mode
        for m in ("rigid_icp_chamfer", "nicp_p2tri"):
            if (root / "matrices" / m).is_dir():
                out[f"{mode}_{m}"] = be.zes.facebench_distances(root, m, idx)
        same = OUT / "icp_same" / f"{view}_{mode}.npz"     # different subjects, same topology (fm_compute icp-same)
        if same.exists() and f"{mode}_rigid_icp_chamfer" in out:
            M = out[f"{mode}_rigid_icp_chamfer"]
            with np.load(same) as z:
                if [str(x) for x in z["subjects"]] != idx.subjects:
                    raise SystemExit(f"{same}: different subjects")
                iu, ju = np.asarray(z["iu"]), np.asarray(z["ju"])
                for k, t in enumerate(str(x) for x in z["topologies"]):
                    r = idx.rows(t)
                    M[r[iu], r[ju]] = M[r[ju], r[iu]] = np.asarray(z["values_rigid_icp_chamfer"])[k]
        if (root / "template.npz").exists():
            with np.load(root / "template.npz") as z:
                R = np.asarray(z["R"])[ordered(keys_of(z), idx)].astype(np.float64)
            out[f"{mode}_nicp_template"] = be.irt.template_distances(R, R)
    return out


def varifold_column(view: str, idx) -> tuple[np.ndarray, float]:
    """Gram 600: 500 x 500 from the shards of bp_varifold.py + crop rows of fm_varifold.py."""
    G5, k5 = bpp.varifold_gram(view)
    with np.load(OUT / "varifold" / f"{view}.npz") as z:
        G, k6, chk = np.asarray(z["G"]), keys_of(z), float(z["check_rel_max"])
    if k6[:500] != k5:
        raise SystemExit(f"{view}: varifold, different keys without crop")
    G[:, :500, :500] = G5
    if not np.isfinite(G).all():
        raise SystemExit(f"{view}: varifold incomplete")
    o = ordered(k6, idx)
    return bpp.varifold_distances(G[:, o][:, :, o]), chk


def fit_columns(view: str, idx) -> tuple[dict, dict]:
    """Preregistered, vA, vB on the 600 meshes (beta: fit.npz / fit_e1.npz without crop + crop), distances ``bp.mesh_distances``;
    composition of B (k of calib_e2). Check: block without crop against the saved D."""
    out, ctrl, K = {}, {}, bpe2.k_values()
    for m in bp.MODELS:
        root = bp.out_dir(view, m)
        ctx = bpe2.fit_context(view, m)
        for v, srcs in (("orig", ((root / "fit.npz", "beta", "D_"), (OUT / "fits" / f"{view}_{m}_orig_crop.npz", "beta", None))),
                        ("va", ((root / "fit_e1.npz", "va_beta", "D_va_"), (root / "fit_e2_crop.npz", "va_beta", None))),
                        ("vb", ((root / "fit_e1.npz", "vb_beta", "D_vb_"), (root / "fit_e2_crop.npz", "vb_beta", None)))):
            beta = np.full((len(idx.keys), ctx["k_id"]), np.nan)
            ref = None
            for path, key, dpre in srcs:
                with np.load(path) as z:
                    pos = np.asarray([idx.pos[k] for k in keys_of(z)])
                    beta[pos] = np.asarray(z[key])
                    if dpre:
                        ref = (pos, {d: np.asarray(z[f"{dpre}{d}"]) for d in ("coef", "fr", "sr")})
            D = bp.mesh_distances(beta, ctx)
            for d, M in D.items():
                out[f"{m}_{v}_{d}"] = M
                ctrl[f"{m}_{v}_{d}"] = float(np.nanmax(np.abs(M[np.ix_(ref[0], ref[0])] - ref[1][d])))
            if v == "vb" and m in K:
                out[f"{m}_vb_comp"] = bp.composition(bp.identity_sizes(beta, ctx), D["sr"], ctx, K[m])
    return out, ctrl


def arcface_columns(view: str, idx) -> dict:
    """normal map: G0 (``g0/teacher/<view>/teacher.npz``, Z = mean of the 3 views, L2); FaceVerse with expressions:
    ``arcface_render_zs/fv_expr/normals`` (same configuration, G0 does not have the set), Z as in G0. Shaded:
    E12 (HIFI3D, FaceVerse with expressions). Distance 1 - cosine."""
    out = {}
    g0 = EV / "diagnostics" / "g0" / "teacher" / view / "teacher.npz"
    src = {"hifi3d": "hifi3d", "faceverse": "fv_expr"}.get(view)
    if g0.exists():
        with np.load(g0) as z:
            out["arcface_normals"] = cosine(np.asarray(z["Z"], np.float64)[ordered(keys_of(z), idx)])
    elif src:
        with np.load(ARC_FV / src / "normals" / "arcface_views.npz") as z:
            out["arcface_normals"] = cosine(np.asarray(z["E"], np.float64).mean(1)[ordered(keys_of(z), idx)])
    if src and view != "faceverse_neutral":
        with np.load(ARC_FV / src / "shaded" / "arcface_views.npz") as z:
            out["arcface_shaded"] = cosine(np.asarray(z["E"], np.float64).mean(1)[ordered(keys_of(z), idx)])
    return out


def spectral_columns(path: Path, order) -> dict:
    """ShapeDNA k=50 (eigenvalues 1..50), global HKS and WKS, L2 (``comp_summarize.competitor_distances``)."""
    with np.load(path) as z:
        ev = np.asarray(z["evals"], np.float64)[order]
        desc = {"shapedna_k50": ev[:, 1:51], "hks": np.asarray(z["hks"], np.float64)[order],
                "wks": np.asarray(z["wks"], np.float64)[order]}
    return {k: np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1)) for k, X in desc.items()}


def view_columns(view: str, idx) -> tuple[dict, dict]:
    """{column: D (600, 600)} of a view with 6 topologies, checks."""
    ctrl = {}
    arms = fp.model_columns(view, idx)
    D = {c: M for c, M in arms.items() if c in METHODS}
    D.update(geo_columns(view, idx))
    D["varifold"], ctrl["varifold_check_rel_max_vs_shards"] = varifold_column(view, idx)
    F, ctrl["fits_nocrop_vs_saved_max_abs"] = fit_columns(view, idx)
    D.update(F)
    D.update(arcface_columns(view, idx))
    sp = SPEC if view == "hifi3d" else OUT / "spectral" / f"{view}.npz"
    with np.load(sp) as z:
        o = ordered(keys_of(z), idx)
    D.update(spectral_columns(sp, o))
    if view == "hifi3d":
        for name in ("openshape", "uni3d"):
            with np.load(EXPERIMENTS / "runs" / "competitors_hifi3d" / f"emb_{name}.npz") as z:
                D[name] = cosine(np.asarray(z["E"], np.float64)[ordered(keys_of(z), idx)])
    sc = blmm.scalars_of(view)
    D["est_cs"] = log_abs([sc[blmm.rel(blmm.mesh_path(view, s, t))]["cs"] for s, t in idx.keys])
    orc = fp.oracle_S(blmm.VIEWS[view]["gt"])
    D["oracle_size"] = log_abs([orc[s] for s, _ in idx.keys])
    return D, ctrl


# ------------------------------------------------------------------------------------------- FaMoS

def famos_extra(view: str, keys: list) -> dict:
    """``bp_paired.EXTRA`` for FaMoS (15 x 15 on the keys of fit.npz): per-pair NICP in mm (shards of blmm), NICP on
    template in mm and, if computed, in cs (``fm_compute.py famos-template --mode cs``), spectral, ArcFace (fm_compute /
    fm_arcface)."""
    if view != "famos":
        return {}
    rows = blmm.famos_manifest()
    names = [r["name"] for r in rows]
    vid = [s for s, _ in keys]
    with np.load(blmm.DATASETS / "FAMOS" / "test_view" / "gt_matrix.npz") as z:
        gt_names = [str(x) for x in z["names"]]
    s2i = {s: k for k, s in enumerate(gt_names)}
    subj = np.asarray([s2i[r["view_id"]] for r in rows])
    kind, role = np.asarray([r["kind"] for r in rows]), np.asarray([r["role"] for r in rows])
    gal = {k: (lambda g: g[np.argsort(subj[g])])(np.flatnonzero((kind == k) & (role == "gallery"))) for k in ("scan", "reg")}
    gal_all = np.concatenate([gal["scan"], gal["reg"]])
    row_of = {rows[i]["view_id"]: i for i in gal["scan"]}
    col_of = {rows[i]["view_id"]: j for j, i in enumerate(gal_all) if kind[i] == "scan"}
    out = {}
    for mode in ("mm", "cs"):
        M = np.full((len(rows), len(gal_all)), np.nan)
        for p in sorted((blmm.OUT_ROOT / "famos" / mode).glob("nicp_*of*.npz")):
            with np.load(p) as z:
                if [str(x) for x in z["gallery"]] != [names[i] for i in gal_all]:
                    raise SystemExit(f"{p}: different gallery")
                M[z["rows"]] = z["nicp_p2tri"]
        # cs: already in fact_paired.famos_frame; here only as a check (``fmchk_``)
        out[("" if mode == "mm" else "fmchk_") + f"{mode}_nicp_p2tri"] = \
            np.asarray([[M[row_of[a], col_of[b]] for b in vid] for a in vid])
    for mode in ("mm", "cs"):
        p = OUT / "famos_template" / f"{mode}_template.npz"
        if mode == "cs" and not p.exists():
            continue
        with np.load(p) as z:
            pos = {k: i for i, k in enumerate(keys_of(z))}
            R = np.asarray(z["R"], np.float64)[[pos[k] for k in keys]]
        out[f"{mode}_nicp_template"] = be.irt.template_distances(R, R)
    with np.load(OUT / "spectral" / "famos.npz") as z:
        pos = {k: i for i, k in enumerate(keys_of(z))}
    out.update(spectral_columns(OUT / "spectral" / "famos.npz", np.asarray([pos[k] for k in keys])))
    with np.load(OUT / "arcface" / "teacher" / "famos_test" / "teacher.npz") as z:
        pos = {str(s): i for i, s in enumerate(z["subjects"])}
        out["arcface_normals"] = cosine(np.asarray(z["Z"], np.float64)[[pos[s] for s in vid]])
    return out


# ------------------------------------------------------------------------------------------- plug-in

def plugin_dirs(roots: list) -> tuple[list, list]:
    """DECLARED plug-in folders: ``<root>/<method>/`` or ``<root>/<method>/<tag>/`` that contain
    ``fm_plugin.json`` (the marker file). The others (pilot/, prep/, working folders) are ignored and listed."""
    out, ignored = [], []
    for r in roots:
        if not r.is_dir():
            continue
        for d in sorted(x for x in r.iterdir() if x.is_dir() and not x.name.startswith(".")):
            subs = [t for t in sorted(d.iterdir()) if t.is_dir() and not t.name.startswith(".")]
            for name, x in [(d.name, d)] + [(f"{d.name}/{t.name}", t) for t in subs]:
                if (x / "fm_plugin.json").exists():
                    out.append((name, x))
                elif x is d or any(x.glob("*.npz")) or any(x.glob("*.csv")):
                    ignored.append(name)
    return out, ignored


def reading_gts(r: str, info: dict) -> tuple:
    """Declared GTs of a reading: ``fm_plugin.json``, otherwise from the name (``fr`` / ``*_fr`` -> FR, ``sr`` / ``*_sr``
    -> SR), otherwise both."""
    if "gt" in info:
        return tuple(info["gt"])
    if r == "fr" or r.endswith("_fr"):
        return FR
    if r == "sr" or r.endswith("_sr"):
        return SR
    return BOTH


def plugin_columns(view: str, keys: list, pdirs: list) -> tuple[dict, dict, list]:
    """{column: D on the ``keys``} of the plug-ins for a view, {column: (label, family, GT, False)}, plug-ins without
    a file for the view; NaN where the mesh or the pair is missing."""
    D, meta, missing = {}, {}, []
    pos = {k: i for i, k in enumerate(keys)}
    for name, d in pdirs:
        cfg = json.loads((d / "fm_plugin.json").read_text()) if (d / "fm_plugin.json").exists() else {}
        rd = cfg.get("readings", {})
        mats = {}
        csvp = next((q for q in (d / f"{view}.csv", d / f"pairs_{view}.csv") if q.exists()), None)
        if (d / f"{view}.npz").exists():
            with np.load(d / f"{view}.npz", allow_pickle=True) as z:
                kz = keys_of(z)
                sel = [(i, pos[k]) for i, k in enumerate(kz) if k in pos]
                if not sel:
                    raise SystemExit(f"plug-in {name}: {d / f'{view}.npz'} does not contain any mesh of the domain {view} "
                                     f"(e.g. {kz[:2]} against {keys[:2]})")
                a = np.asarray([x for x, _ in sel], dtype=np.int64)
                b = np.asarray([y for _, y in sel], dtype=np.int64)
                for f in z.files:
                    if f == "D" or f.startswith("D_"):
                        M = np.full((len(keys), len(keys)), np.nan)
                        M[np.ix_(b, b)] = np.asarray(z[f], np.float64)[np.ix_(a, a)]
                        mats[f[2:] if f.startswith("D_") else "-"] = M
        elif csvp is not None:
            df = pd.read_csv(csvp, dtype={"subject_a": str, "subject_b": str, "topology_a": str, "topology_b": str})
            ia = df.apply(lambda r: pos.get((r.subject_a, r.topology_a), -1), axis=1).to_numpy()
            ib = df.apply(lambda r: pos.get((r.subject_b, r.topology_b), -1), axis=1).to_numpy()
            ia, ib = ia.astype(np.int64), ib.astype(np.int64)
            ok = (ia >= 0) & (ib >= 0)
            if not ok.any():
                raise SystemExit(f"plug-in {name}: {csvp} does not contain any pair of meshes of the domain {view}")
            for c in df.columns:
                if c in ("subject_a", "topology_a", "subject_b", "topology_b"):
                    continue
                M = np.full((len(keys), len(keys)), np.nan)
                x = df[c].to_numpy(np.float64)
                M[ib[ok], ia[ok]] = x[ok]                    # reversed direction only where the direct one is missing
                M[ia[ok], ib[ok]] = x[ok]
                mats[c] = M
        else:
            missing.append(name)
        for r, M in mats.items():
            col = f"plugin:{name}" + ("" if r == "-" else f"|{r}")
            info = rd.get(r, {})
            D[col] = M
            meta[col] = (info.get("label", f"{cfg.get('label', name)}" + ("" if r == "-" else f", {r}")),
                         cfg.get("family", "plug-in"), reading_gts(r, info), False)
    return D, meta, missing


# ------------------------------------------------------------------------------------------- rows

def rows_view(view: str):
    """(df with GT, idx, crop/same mask) = all_cross + same topology on the same pairs of subjects."""
    df, idx, _ = bpe2.all_cross_rows(view)
    key = ["subject_a", "subject_b"]
    g = df.groupby(key)[["gt_fr", "gt_sr", "oracle_size"]]
    spread = float((g.max() - g.min())[["gt_fr", "gt_sr"]].to_numpy().max())
    pairs = g.first().reset_index()
    same = pd.concat([pairs.assign(topology_a=t, topology_b=t) for t in TOPOS], ignore_index=True)
    cols = key + ["topology_a", "topology_b", "gt_fr", "gt_sr"]
    rows = pd.concat([df[cols], same[cols]], ignore_index=True)
    return rows, idx, spread


def groups_of(ta: np.ndarray, tb: np.ndarray, mask: np.ndarray) -> dict:
    """{(insieme_righe, perturbazione): rows} inside the mask."""
    cross = (ta != tb) & mask
    crop = (ta == "crop") | (tb == "crop")
    G = {("nocrop", "-"): cross & ~crop, ("crop", "crop"): cross & crop, ("all_cross", "-"): cross,
         ("same_topology", "tutte"): (ta == tb) & mask}
    for t in TOPOS:                                       # P without crop: against the others without crop; crop: against all
        G[("with_perturbation", t)] = cross & ((ta == t) | (tb == t)) & (~crop if t != "crop" else True)
        G[("same_topology", t)] = (ta == t) & (tb == t) & mask
    for i, a in enumerate(TOPOS):
        for b in TOPOS[i + 1:]:
            G[("topology_pair", f"{a}~{b}")] = cross & (((ta == a) & (tb == b)) | ((ta == b) & (tb == a)))
    for a in TOPOS:
        for b in TOPOS:
            if a != b:
                G[("ordered_pair", f"{a}>{b}")] = (ta == a) & (tb == b) & mask
    return {k: np.flatnonzero(v) for k, v in G.items()}


def groups_fm(ta: np.ndarray, tb: np.ndarray, mask: np.ndarray) -> dict:
    """``groups_of`` + ``same_topology`` ``without_crop`` (same topology, no crop: the set of the main
    thesis; ``tutte`` includes crop - crop). Only for this matrix: ``groups_of`` stays the one of the Ava-256
    chain."""
    G = groups_of(ta, tb, mask)
    G[("same_topology", "without_crop")] = np.flatnonzero((ta == tb) & (ta != "crop") & mask)
    return G


def plugin_kinds(pdirs: list) -> dict:
    """{plug-in name: type}: ``prereg_declared`` (``declared`` true or absent in fm_plugin.json: the protocols with the exact
    landmarks do not write it), ``lmk_det`` (landmarks of the detector of the protocols: not declared, reported as an additional
    marked column), ``not declared`` (``declared`` false or null)."""
    out = {}
    for name, d in pdirs:
        dec = json.loads((d / "fm_plugin.json").read_text()).get("declared", True)
        out[name] = "prereg_declared" if dec is True else "lmk_det" if name.endswith("/lmk_det") else "not declared"
    return out


def plugin_name(col: str) -> str:
    """``plugin:<name>|<reading>`` -> ``<name>``."""
    return col[len("plugin:"):].split("|")[0]


def exact_of(col: str) -> str:
    """Column with the exact landmarks of a variant of the protocols: ``plugin:now_original/lmk_det|mm`` ->
    ``plugin:now_original|mm``."""
    r = col.split("|", 1)[1] if "|" in col else ""
    return f"plugin:{plugin_name(col).split('/')[0]}" + (f"|{r}" if r else "")


# ----------------------------------------------------------------------------------------- replicates

def _rep(k: int) -> np.ndarray:
    """rho (group, gt, method) of one replicate: ``fact_paired._rep`` (ranks of the repeated rows c_a c_b, Pearson)."""
    from scipy.stats import rankdata
    J = _J
    c = J["counts"][k]
    wt = c[J["sa"]].astype(np.int64) * c[J["sb"]]
    out = np.full((len(J["groups"]), len(GTS), len(J["methods"])), np.nan)
    for gi, rows in enumerate(J["groups"]):
        w = wt[rows]
        keep = w > 0
        if keep.sum() < 3:
            continue
        sel, w = rows[keep], w[keep]
        rg = [rankdata(np.repeat(J["gt"][g][sel], w)) for g in GTS]
        for mi, m in enumerate(J["methods"]):
            r = rankdata(np.repeat(J["cols"][m][sel], w))
            for ti in range(len(GTS)):
                out[gi, ti, mi] = fp._pearson(r, rg[ti])
    return out


def replicas(cols: dict, gt: dict, sa, sb, counts, groups: dict, methods: list, workers: int) -> np.ndarray:
    """V (1 + replicates, groups, gt, methods)."""
    global _J
    _J = {"counts": counts, "sa": sa, "sb": sb, "cols": cols, "gt": gt, "groups": list(groups.values()),
          "methods": methods}
    with mp.get_context("fork").Pool(workers) as pool:
        reps = pool.map(_rep, range(len(counts)), chunksize=2)
    return np.stack(reps)


def ci(x: np.ndarray) -> tuple[float, float]:
    b = x[1:][np.isfinite(x[1:])]
    return tuple(np.percentile(b, [2.5, 97.5])) if len(b) else (np.nan, np.nan)


# ------------------------------------------------------------------------------------------ records

def records(view: str, V: np.ndarray, gkeys: list, groups: dict, methods: list, meta: dict, seed: int,
            n_subj: int, tag: str = "") -> tuple[list, list]:
    """Rows of spearman.csv and deltas.csv from V (with the means of topo_pairs_e3)."""
    S, Dl = [], []
    mi = {m: k for k, m in enumerate(methods)}
    Vd = {g: V[:, k] for k, g in enumerate(gkeys)}
    nrows = {g: len(groups[g]) for g in gkeys}
    xo = [g for g in gkeys if g[0] == "ordered_pair" and "crop" not in g[1]]
    so = [g for g in gkeys if g[0] == "same_topology" and g[1] in NOCROP]
    if len(xo) == 20 and len(so) == 5:
        Vd[("mean_20_ordered_without_crop", "-")] = np.mean([Vd[g] for g in xo], axis=0)
        Vd[("mean_5_same_topology", "-")] = np.mean([Vd[g] for g in so], axis=0)
        nrows[("mean_20_ordered_without_crop", "-")] = sum(nrows[g] for g in xo)
        nrows[("mean_5_same_topology", "-")] = sum(nrows[g] for g in so)

    def base(g, gt):
        return {"dominio": view, "gt": gt, "insieme_righe": g[0], "perturbazione": g[1], "n_righe": nrows[g],
                "n_soggetti": n_subj, "seme": seed, "passo": tag or "common"}

    for g, A in Vd.items():
        for ti, gt in enumerate(GTS):
            for m in methods:
                x = A[:, ti, mi[m]]
                if not np.isfinite(x[0]):
                    continue
                lo, hi = ci(x)
                lab, fam, dec, ours = meta[m]
                S.append({**base(g, gt), "metodo": lab, "colonna": m, "family": fam, "nostro": ours,
                          "prereg_declared": gt in dec, "post_hoc": post_hoc(m, view), "rho": x[0], "ic_lo": lo, "ic_hi": hi})

            def delta(a, b, tipo, conf, ruolo="-", piu="-"):
                if a not in mi or b not in mi:
                    return
                xa, xb = A[:, ti, mi[a]], A[:, ti, mi[b]]
                d = xa - xb
                if not np.isfinite(d[0]):
                    return
                lo, hi = ci(d)
                bb = d[1:][np.isfinite(d[1:])]
                Dl.append({**base(g, gt), "tipo": tipo, "confronto": conf, "ruolo": ruolo, "piu_allineato": piu,
                           "metodo_a": meta[a][0], "colonna_a": a, "post_hoc_a": post_hoc(a, view),
                           "metodo_b": meta[b][0], "colonna_b": b, "post_hoc_b": post_hoc(b, view), "rho_a": xa[0],
                           "rho_b": xb[0], "delta": d[0], "ic_lo": lo, "ic_hi": hi,
                           "p_le0": float((bb <= 0).mean()) if len(bb) else np.nan})

            comps = [m for m in methods if not meta[m][3] and gt in meta[m][2]]
            if g[0] in ("ordered_pair",):
                continue
            for r in REF[gt]:
                for c in comps:
                    delta(r, c, "vs_nostro", f"{meta[r][0]} - {meta[c][0]}")
            for lg, a, b, step, ruolo, piu in LADDER:
                if lg == gt:
                    delta(a, b, "scala_allineamento", step, ruolo, piu)
            ours = [m for m in methods if meta[m][3] and gt in meta[m][2] and np.isfinite(A[0, ti, mi[m]])]
            rivals = [m for m in comps if m not in REFERENCES and np.isfinite(A[0, ti, mi[m]])]
            if ours and rivals:
                bo = max(ours, key=lambda m: A[0, ti, mi[m]])
                bc = max(rivals, key=lambda m: A[0, ti, mi[m]])
                delta(bo, bc, "best_vs_best", f"best nostro ({meta[bo][0]}) - best concorrente "
                                                      f"({meta[bc][0]})")
    return S, Dl


# ----------------------------------------------------------------------------------------- checks

def size_confound(cols: dict, core: list, groups: dict) -> dict:
    """Spearman (point, rows of the mask) of every column with the oracle size and with the estimated size: how much a
    distance follows the size (confounding of the mm steps of the alignment ladder)."""
    from scipy.stats import rankdata
    out = {}
    for g in (("nocrop", "-"), ("crop", "crop"), ("all_cross", "-")):
        if g not in groups:
            continue
        r = groups[g]
        ref = {k: rankdata(cols[k][r]) for k in ("oracle_size", "est_cs") if k in cols}
        out[g[0]] = {c: {k: round(fp._pearson(rankdata(cols[c][r]), v), 4) for k, v in ref.items()} for c in core}
    return out


def t1_control(view: str, my: dict, idx, n_boot: int, workers: int, sens: list) -> dict:
    """C1: the columns from here on the rows, mask and replicates of T1 (``bp_paired.frame`` with the columns of
    ``bp_paired_e2``) against spearman_e2.csv: maximum deviation (point, CI)."""
    bpp.COLS[:] = bpp.NEW + bpp.NEW_E1 + bpe2.COMP + sens
    bpp.EXTRA[:] = [bpe2.extra_matrices]
    cols, M, bl, sa, sb, counts, seed, _ = bpp.frame(view, n_boot)
    mask = (sa != sb) & np.all([np.isfinite(v) for v in cols.values()], axis=0)
    df, idx2, _ = fp.rows_for("faceverse" if view == "faceverse_neutral" else view)
    if idx2.keys != idx.keys:
        raise SystemExit(f"{view}: index of T1 different")
    mapping = {"mm_rigid_icp_chamfer": ("baseline", "ICP + Chamfer in mm"),
               "cs_rigid_icp_chamfer": ("baseline", "ICP + Chamfer (cs)"),
               "cs_nicp_p2tri": ("baseline", "NICP per pair (cs)"),
               "mm_nicp_template": ("baseline", "NICP on template in mm"), "est_cs": ("baseline", "estimated size"),
               "oracle_size": ("baseline", "oracle size"), "varifold": ("baseline", bpp.LABEL["varifold"])}
    for m in bp.MODELS:
        for d in ("coef", "fr", "sr"):
            mapping[f"{m}_orig_{d}"] = ("baseline", bpp.LABEL[f"{m}_{d}"])
            for v in ("va", "vb"):
                mapping[f"{m}_{v}_{d}"] = ("baseline", bpp.LABEL[f"{m}_{v}_{d}"])
        mapping[f"{m}_vb_comp"] = ("baseline", bpe2.LABEL[f"{m}_vb_comp"])
    use = [c for c in my if c in mapping or (c in METHODS and "|" in c)]
    ia = np.asarray([idx.pos[k] for k in zip(df["subject_a"].astype(str), df["topology_a"].astype(str))])
    ib = np.asarray([idx.pos[k] for k in zip(df["subject_b"].astype(str), df["topology_b"].astype(str))])
    sel = np.flatnonzero(mask)
    cc = {c: my[c][ia, ib][sel] for c in use}
    gt = {g: cols[f"gt_{g}"][sel] for g in GTS}
    V = replicas(cc, gt, sa[sel], sb[sel], counts, {"t1": np.arange(len(sel))}, use, workers)
    ref = pd.read_csv(EV / "baselines_param" / "spearman_e2.csv")
    ref = ref[(ref["domain"] == view) & (ref["kind"] == "rho") & ~ref["group"].str.startswith("all_cross")]
    diffs, n = [], 0
    for k, c in enumerate(use):
        arm, dist = mapping[c] if c in mapping else c.split("|")
        for ti, g in enumerate(GTS):
            r = ref[(ref["arm"] == arm) & (ref["distance"] == dist) & (ref["gt"] == g)]
            if not len(r):
                continue
            x = V[:, 0, ti, k]
            lo, hi = ci(x)
            r = r.iloc[0]
            diffs.append(max(abs(x[0] - r.arm_point), abs(lo - r.arm_ci_low), abs(hi - r.arm_ci_high)))
            n += 1
    return {"n_compared": n, "max_abs_diff_point_ci": float(max(diffs)) if diffs else None,
            "rows_t1_mask": int(mask.sum()), "seed": int(seed)}


def point_controls(S: pd.DataFrame) -> dict:
    """C2: points of the matrix (common mask from here) against the previous sources; the deviation measures the effect of the
    mask (and of the seed on the CIs, not compared here)."""
    out = {}
    e2 = pd.read_csv(EV / "baselines_param" / "spearman_e2.csv")
    e2 = e2[(e2["kind"] == "rho") & ~e2["group"].str.startswith("all_cross")]
    e2c = {(r.domain, r.gt, f"{r.arm}|{r.distance}" if r.arm != "baseline" else r.distance): (r.arm_point, r.n_rows)
           for r in e2.itertuples()}
    inv = {"ICP + Chamfer in mm": "mm_rigid_icp_chamfer", "ICP + Chamfer (cs)": "cs_rigid_icp_chamfer",
           "NICP per pair (cs)": "cs_nicp_p2tri", "NICP on template in mm": "mm_nicp_template",
           "estimated size": "est_cs", "oracle size": "oracle_size", bpp.LABEL["varifold"]: "varifold"}
    for m in bp.MODELS:
        for d in ("coef", "fr", "sr"):
            inv[bpp.LABEL[f"{m}_{d}"]] = f"{m}_orig_{d}"
            for v in ("va", "vb"):
                inv[bpp.LABEL[f"{m}_{v}_{d}"]] = f"{m}_{v}_{d}"
        inv[bpe2.LABEL[f"{m}_vb_comp"]] = f"{m}_vb_comp"
    e2c = {(a, b, inv.get(c, c)): v for (a, b, c), v in e2c.items()}
    x = S[(S["insieme_righe"] == "nocrop") & (S["passo"] == "common")]
    d = [(abs(r.rho - e2c[(r.dominio, r.gt, r.colonna)][0]), r.dominio, r.colonna, r.gt, r.n_righe,
          e2c[(r.dominio, r.gt, r.colonna)][1]) for r in x.itertuples() if (r.dominio, r.gt, r.colonna) in e2c]
    out["spearman_e2_nocrop"] = summarize_diffs(d)
    e3 = pd.read_csv(EV / "baselines_param" / "spearman_e3.csv")
    e3 = e3[(e3["kind"] == "rho") & (e3["region"].isin(["intero", "-"]))]
    for mine, theirs in (("crop", "rows with crop"), ("all_cross", "all_cross")):
        ref = {(r.domain, r.gt, r.column): (r.point, r.n_rows) for r in e3[e3["group"] == theirs].itertuples()}
        x = S[(S["insieme_righe"] == mine) & (S["passo"] == "common")]
        d = [(abs(r.rho - ref[(r.dominio, r.gt, r.colonna)][0]), r.dominio, r.colonna, r.gt, r.n_righe,
              ref[(r.dominio, r.gt, r.colonna)][1]) for r in x.itertuples() if (r.dominio, r.gt, r.colonna) in ref]
        out[f"spearman_e3_{mine}"] = summarize_diffs(d)
    g0 = pd.read_csv(EV / "diagnostics" / "g0_spearman.csv")
    for mine, theirs in (("nocrop", "nocrop_cross"), ("crop", "rows with crop")):
        ref = {(r.set, r.gt): (r.rho, r.n_rows) for r in g0[(g0["group"] == theirs) & (g0["column"] == "teacher|d_T") &
                                                              (g0["set"] != "famos")].itertuples()}   # G0 famos = TRAIN
        x = S[(S["insieme_righe"] == mine) & (S["colonna"] == "arcface_normals") & (S["passo"] == "common")]
        d = [(abs(r.rho - ref[(r.dominio, r.gt)][0]), r.dominio, r.colonna, r.gt, r.n_righe, ref[(r.dominio, r.gt)][1])
             for r in x.itertuples() if (r.dominio, r.gt) in ref]
        out[f"g0_arcface_{mine}"] = summarize_diffs(d)
    tp = pd.read_csv(EV / "baselines_param" / "topo_pairs_e3.csv")
    for mine, theirs in (("mean_20_ordered_without_crop", "mean 20 without crop"),
                         ("mean_5_same_topology", "mean 5 same topology")):
        ref = {(r.domain, r.gt, r.method): (r.point, r.n_rows) for r in tp[tp["quantity"] == theirs].itertuples()}
        x = S[(S["insieme_righe"] == mine) & (S["passo"] == "common")]
        d = [(abs(r.rho - ref[(r.dominio, r.gt, r.colonna)][0]), r.dominio, r.colonna, r.gt, r.n_righe,
              ref[(r.dominio, r.gt, r.colonna)][1]) for r in x.itertuples() if (r.dominio, r.gt, r.colonna) in ref]
        out[f"topo_pairs_e3_{mine}"] = summarize_diffs(d)
    e12 = pd.read_csv(EV / "e12" / "methods_spearman.csv")
    e12 = e12[(e12["domain"] == "hifi3d") & (e12["group"] == "nocrop_cross") & (e12["gt"] == "F_rig_rob")]
    ref = {r.method: (r.point, r.n_rows) for r in e12.itertuples()}
    x = S[(S["insieme_righe"] == "nocrop") & (S["dominio"] == "hifi3d") & (S["gt"] == "fr") & (S["passo"] == "common")]
    d = [(abs(r.rho - ref[r.colonna][0]), r.dominio, r.colonna, r.gt, r.n_righe, ref[r.colonna][1])
         for r in x.itertuples() if r.colonna in ref and r.colonna in ("shapedna_k50", "hks", "wks", "openshape", "uni3d")]
    out["e12_hifi3d_fr_spectral_reti"] = summarize_diffs(d)
    return out


def summarize_diffs(d: list) -> dict:
    if not d:
        return {"n": 0}
    w = max(d)
    return {"n": len(d), "max_abs_diff_point": float(w[0]),
            "worst": f"{w[1]} {w[2]} {w[3]}: rows here {w[4]}, source {w[5]}",
            "n_equal_1e-12": int(sum(x[0] < 1e-12 for x in d)), "n_same_rows": int(sum(x[4] == x[5] for x in d))}


# ---------------------------------------------------------------------------------------------- domain

UNDECL = "undeclared variants"


def run_view(view: str, n_boot: int, workers: int, pdirs: list, sens: list, kinds: dict) -> tuple[list, list, list, dict]:
    t0 = time.time()
    NA, info = [], {}
    if view == "famos":
        bpp.COLS[:] = bpp.NEW + bpp.NEW_E1 + bpe2.COMP + sens
        bpp.EXTRA[:] = [bpe2.extra_matrices, famos_extra]
        cols, M, bl, sa, sb, counts, seed, ctrl = bpp.frame("famos", n_boot)
        ren = {**{f"{m}_{d}": f"{m}_orig_{d}" for m in bp.MODELS for d in ("coef", "fr", "sr")}}
        cols = {ren.get(c, c): v for c, v in cols.items()}
        info["famos_controls"] = [f"{k}: {d:.1e}" for k, d in ctrl]
        tj = OUT / "arcface" / "teacher" / "famos_test" / "timing.json"
        info["famos_arcface_detector"] = json.loads(tj.read_text()).get("n_detected_by_yaw") if tj.exists() else None
        info["famos_cs_nicp_vs_famos_frame"] = float(np.nanmax(np.abs(cols.pop("fmchk_cs_nicp_p2tri") -
                                                                      cols["cs_nicp_p2tri"])))
        _, keys = bpp.new_matrices("famos")
        Pd, pmeta, pmiss = plugin_columns("famos", keys, pdirs)
        if Pd:
            with np.load(blmm.DATASETS / "FAMOS" / "test_view" / "gt_matrix.npz") as z:
                gt_names = [str(x) for x in z["names"]]
            order = np.asarray([[s for s, _ in keys].index(n) for n in gt_names])
            cols.update({c: Mx[np.ix_(order, order)][sa, sb] for c, Mx in Pd.items()})
        gt = {g: cols[f"gt_{g}"] for g in GTS}
        n_subj = 15
        groups_all = None
    else:
        rows, idx, spread = rows_view(view)
        D, info["load"] = view_columns(view, idx)
        Pd, pmeta, pmiss = plugin_columns(view, idx.keys, pdirs)
        D.update(Pd)
        ia = np.asarray([idx.pos[k] for k in zip(rows["subject_a"].astype(str), rows["topology_a"].astype(str))])
        ib = np.asarray([idx.pos[k] for k in zip(rows["subject_b"].astype(str), rows["topology_b"].astype(str))])
        cols = {c: Mx[ia, ib] for c, Mx in D.items()}
        gt = {g: rows[f"gt_{g}"].to_numpy(np.float64) for g in GTS}
        subjects = np.array(sorted(set(rows["subject_a"]) | set(rows["subject_b"])))
        s2i = {s: i for i, s in enumerate(subjects)}
        sa, sb = rows["subject_a"].map(s2i).to_numpy(), rows["subject_b"].map(s2i).to_numpy()
        info["t1_control"] = t1_control(view, D, idx, n_boot, workers, sens)
        seed = info["t1_control"]["seed"]
        rng = np.random.default_rng(seed)
        counts = [np.ones(len(subjects), dtype=np.int64)] + \
            [np.bincount(rng.integers(0, len(subjects), len(subjects)), minlength=len(subjects)) for _ in range(n_boot)]
        n_subj = len(subjects)
        info.update(rows=int(len(rows)), gt_spread_within_subject_pair=spread)
        groups_all = (rows["topology_a"].to_numpy(str), rows["topology_b"].to_numpy(str))
    meta = {**{c: METHODS[c] for c in METHODS}, **pmeta}
    NA += [{"dominio": view, "metodo": f"plug-in {n}", "colonna": f"plugin:{n}", "insieme_righe": "tutti",
            "motivo": "no file for this domain at the time of the computation"} for n in pmiss]
    core = [c for c in METHODS if c in cols]
    for c in METHODS:                                     # columns absent or all NaN: not applicable
        if c not in core or not np.isfinite(cols[c][sa != sb]).any():
            why = next((w[view] for k, w in NA_REASON.items() if k in c and view in w), "not computed for this domain")
            NA.append({"dominio": view, "metodo": label(c), "colonna": c, "insieme_righe": "tutti", "motivo": why})
            if c in core:
                core.remove(c)
    gok = np.isfinite(gt["fr"]) & np.isfinite(gt["sr"]) & (sa != sb)
    same = np.zeros(len(sa), bool) if view == "famos" else groups_all[0] == groups_all[1]
    fin = {c: np.isfinite(cols[c]) for c in core}
    # rows with different topologies: all the columns; same topology: the columns defined there (the per-pair distances of
    # blmm do not have different subjects with the same topology; fm_compute icp-same adds ICP, not NICP)
    core_same = [c for c in core if fin[c][same & gok].any()]
    mask = (gok & ~same & np.all(list(fin.values()), axis=0)) | \
        (gok & same & np.all([fin[c] for c in core_same] or [same], axis=0))
    for c in core:
        if same.any() and c not in core_same:
            NA.append({"dominio": view, "metodo": label(c), "colonna": c, "insieme_righe": "same_topology",
                       "motivo": "per-pair distance never computed between different subjects with the same topology (per-pair NICP: "
                                 "2-4 s per pair, about 200 core-hours for the 4 views and the 2 modes; not computed)"})
    info["mask"] = {"rows_mask": int(mask.sum()), "rows_mask_cross": int((mask & ~same).sum()),
                    "rows_mask_same": int((mask & same).sum()), "rows_valid_gt": int(gok.sum()),
                    "columns_missing_on_same": [c for c in core if c not in core_same] if same.any() else [],
                    "rows_dropped_by_column_cross": {c: int((gok & ~same & ~f).sum()) for c, f in fin.items()
                                                     if (gok & ~same & ~f).any()}}
    # plug-ins: the mask stays that of the internal methods; a plug-in covers it if it is finite on all its rows with
    # different topologies and, on the same topology, on all or on none (like the per-pair NICP)
    kind = {c: kinds[plugin_name(c)] for c in Pd}
    mc, ms = mask & ~same, mask & same

    def covers(c):
        f = np.isfinite(cols[c])
        return bool(f[mc].all() and (f[ms].all() or not f[ms].any()))

    pfull = [c for c in Pd if kind[c] == "prereg_declared" and covers(c)]
    ufull = [c for c in Pd if kind[c] != "prereg_declared" and covers(c)]
    ppart = [c for c in Pd if c not in pfull + ufull and np.isfinite(cols[c][mask]).any()]
    for c in Pd:
        if c not in pfull + ufull + ppart:
            NA.append({"dominio": view, "metodo": meta[c][0], "colonna": c, "insieme_righe": "tutti",
                       "motivo": "plug-in without finite rows in the common mask"})
        elif ms.any() and not np.isfinite(cols[c][ms]).any():
            NA.append({"dominio": view, "metodo": meta[c][0], "colonna": c, "insieme_righe": "same_topology",
                       "motivo": "plug-in without distances between different subjects with the same topology"})
    info["plugins"] = {"kind": {c: kind[c] for c in Pd}, "common": pfull, UNDECL: ufull,
                       "rows_lost_cross_in_common": {c: int((mc & ~np.isfinite(cols[c])).sum()) for c in pfull + ufull},
                       "missing_on_same": [c for c in pfull + ufull if ms.any() and not np.isfinite(cols[c][ms]).any()],
                       "righe_proprie": {}}
    if view == "famos":
        groups = {("nocrop", "-"): np.flatnonzero(mask)}
        for s in ("crop", "all_cross", "with_perturbation", "topology_pair", "same_topology"):
            NA.append({"dominio": view, "metodo": "tutti", "colonna": "-", "insieme_righe": s, "motivo": SET_NA["famos"]})
    else:
        groups = groups_fm(*groups_all, mask)
    methods = core + pfull
    allm = methods + ufull                                # same rows and replicates; the undeclared ones in a separate step
    V = replicas({m: cols[m] for m in allm}, gt, sa, sb, counts, groups, allm, workers)
    S, Dl = records(view, V[..., :len(methods)], list(groups), groups, methods, meta, seed, n_subj)
    if ufull:
        s2, d2 = records(view, V, list(groups), groups, allm, meta, seed, n_subj, tag=UNDECL)
        S += [r for r in s2 if r["colonna"] in ufull]
        Dl += [r for r in d2 if r["tipo"] == "vs_nostro" and r["colonna_b"] in ufull]
    info["spearman_with_size"] = size_confound(cols, core, groups)
    if view == "famos":
        det = info.get("famos_arcface_detector") or {}
        NA.append({"dominio": view, "metodo": label("arcface_normals"), "colonna": "arcface_normals",
                   "insieme_righe": "nocrop", "motivo": "CAUTION (computed, not excluded): on the partial scans the "
                   f"detector finds the face in {sum(det.values())}/45 renders ({det}); the crop at +30 degrees is tuned on "
                   f"{det.get('+030.00', '?')} renders out of 15, outside the regime validated in G0"})
    else:                                                 # NICP: selection of the rows by its failures
        others = [c for c in core if c not in NICP]
        m_nf = (gok & ~same & np.all([fin[c] for c in others], axis=0)) | (mask & same)
        lost = m_nf & ~same & ~mask
        ta, tb = groups_all
        info["nicp_failures"] = {"rows_lost": int(lost.sum()), "by_topology": {
            t: {"lost": int((lost & ((ta == t) | (tb == t))).sum()),
                "rows_without_nicp_mask": int((m_nf & ~same & ((ta == t) | (tb == t))).sum())} for t in TOPOS}}
        if lost.any():                                    # sensitivity: failure = maximum distance, all rows
            filled = {c: (np.where(np.isfinite(cols[c]), cols[c], np.nanmax(cols[c][gok]) * (1 + 1e-9))
                          if c in NICP else cols[c]) for c in methods}
            g3 = groups_fm(ta, tb, m_nf)
            V3 = replicas(filled, gt, sa, sb, counts, g3, methods, workers)
            s3, d3 = records(view, V3, list(g3), g3, methods, meta, seed, n_subj,
                             tag="sensitivity: failed NICP = maximum distance")
            S += s3
            Dl += d3
    pats: dict = {}                                       # plug-ins with holes: one step per set of finite rows
    for c in ppart:
        pats.setdefault(np.packbits(mask & np.isfinite(cols[c])).tobytes(), []).append(c)
    refs = sorted({r for g in GTS for r in REF[g] if r in core})
    for cs in pats.values():
        m2 = mask & np.isfinite(cols[cs[0]])
        tag = f"own rows ({int((m2 & ~same).sum())} rows with different topologies)"
        if tag in info["plugins"]["righe_proprie"]:
            tag = f"{tag[:-1]}, {len(info['plugins']['righe_proprie']) + 1})"
        exact = [e for e in dict.fromkeys(exact_of(c) for c in cs) if e in pfull and e not in cs]
        use = refs + exact + cs
        g2 = {("nocrop", "-"): np.flatnonzero(m2)} if view == "famos" else groups_fm(*groups_all, m2)
        V2 = replicas({m: cols[m] for m in use}, gt, sa, sb, counts, g2, use, workers)
        s2, d2 = records(view, V2, list(g2), g2, use, meta, seed, n_subj, tag=tag)
        S += [r for r in s2 if r["colonna"] in cs + exact]
        Dl += [r for r in d2 if r["tipo"] == "vs_nostro" and r["colonna_b"] in cs]
        info["plugins"]["righe_proprie"][tag] = {
            "columns": cs, "exact_landmarks_same_rows": exact, "rows_cross": int((m2 & ~same).sum()),
            "rows_same": int((m2 & same).sum()), "rows_lost_cross_vs_mask": int((mc & ~m2).sum()),
            "rows_lost_same_vs_mask": int((ms & ~m2).sum())}
    und = {c for c in Pd if kind[c] != "prereg_declared"}     # declared variant (fm_plugin.json); the internal methods are
    for r in S:
        r["declared"] = r["colonna"] not in und
        r["prereg_declared"] = bool(r["prereg_declared"]) and r["declared"]
    for r in Dl:
        r["declared_a"], r["declared_b"] = r["colonna_a"] not in und, r["colonna_b"] not in und
    info.update(seed=int(seed), n_methods=len(methods), plugins_full=pfull, plugins_partial=ppart,
                seconds=time.time() - t0)
    print(f"[fm-eval] {view}: {len(methods)} methods, {int(mask.sum())} rows in the mask, {len(groups)} sets, "
          f"seed {seed}, {time.time() - t0:.0f}s", flush=True)
    return S, Dl, NA, info


# ------------------------------------------------------------------------------------------- markdown

def f3(r, lo, hi, sign=False) -> str:
    f = "{:+.3f}" if sign else "{:.3f}"
    return f"{f.format(r)} [{f.format(lo)}, {f.format(hi)}]"


SETS_MD = [("nocrop", "-")] + [("with_perturbation", t) for t in NOCROP] + [("same_topology", "without_crop")]
SETS_CROP = [("crop", "crop"), ("all_cross", "-"), ("same_topology", "crop"), ("same_topology", "tutte")]
COUNT_MD, COUNT_CROP = (("nocrop", "-"),), (("crop", "crop"), ("all_cross", "-"))
SENS = "sensitivity: failed NICP = maximum distance"


def sname(s: str, p: str) -> str:
    return s if p in ("-", "crop") and s in ("nocrop", "crop", "all_cross") else f"{s} {p}"


EXACT_LMK = ("now_original", "now_metrical", "realy", "stirling")   # protocols with the oracle landmarks in the common step


def rival_label(r) -> str:
    """Best competitor of a row of deltas.csv: ``(exact landmarks)`` for the protocols with the oracle landmarks,
    ``*`` if post hoc (vB, compositions)."""
    c = str(r.colonna_b)
    lmk = " (exact landmarks)" if c.startswith("plugin:") and plugin_name(c) in EXACT_LMK else ""
    return f"{r.metodo_b}{lmk}{'*' if bool(r.post_hoc_b) else ''}"


def best_table(S: pd.DataFrame, Dl: pd.DataFrame, views: tuple, sets=SETS_MD) -> list:
    B = Dl[(Dl["tipo"] == "best_vs_best") & (Dl["passo"] == "common")]
    md = ["| domain | GT | set | rows | best ours | rho | best competitor | rho | delta [CI] |",
          "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for v in views:
        for g in GTS:
            for s, p in sets:
                r = B[(B["dominio"] == v) & (B["gt"] == g) & (B["insieme_righe"] == s) & (B["perturbazione"] == p)]
                if not len(r):
                    continue
                r = r.iloc[0]
                x = S[(S["dominio"] == v) & (S["gt"] == g) & (S["insieme_righe"] == s) & (S["perturbazione"] == p) &
                      (S["passo"] == "common")]
                ra, rb = (x[x["colonna"] == c].iloc[0] for c in (r.colonna_a, r.colonna_b))
                md.append(f"| {v} | {g.upper()} | {sname(s, p)} | {int(r.n_righe)} | {r.metodo_a} | "
                          f"{f3(ra.rho, ra.ic_lo, ra.ic_hi)} | {rival_label(r)} | {f3(rb.rho, rb.ic_lo, rb.ic_hi)} | "
                          f"{f3(r.delta, r.ic_lo, r.ic_hi, True)} |")
    return md + [""]


def ours_vs_best(Dl: pd.DataFrame, views: tuple, sets) -> list:
    """Every reference reading of ours (``REF``: cal. d_F, non-cal. d_F, ctrlfr with FR; d_P with SR; two seeds) against
    the best competitor of the point (that of ``best_vs_best``): paired delta ``vs_nostro`` and CI."""
    B = Dl[(Dl["tipo"] == "best_vs_best") & (Dl["passo"] == "common")]
    X = Dl[(Dl["tipo"] == "vs_nostro") & (Dl["passo"] == "common")]
    md = ["| domain | GT | set | best competitor | our reading | rho ours | rho competitor | delta [CI] |",
          "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for v in views:
        for g in GTS:
            for s, p in sets:
                b = B[(B["dominio"] == v) & (B["gt"] == g) & (B["insieme_righe"] == s) & (B["perturbazione"] == p)]
                if not len(b):
                    continue
                y = X[(X["dominio"] == v) & (X["gt"] == g) & (X["insieme_righe"] == s) & (X["perturbazione"] == p) &
                      (X["colonna_b"] == b.iloc[0].colonna_b)]
                for ref in REF[g]:
                    r = y[y["colonna_a"] == ref]
                    if len(r):
                        r = r.iloc[0]
                        md.append(f"| {v} | {g.upper()} | {sname(s, p)} | {rival_label(r)} | {r.metodo_a} | {r.rho_a:.3f} | "
                                  f"{r.rho_b:.3f} | {f3(r.delta, r.ic_lo, r.ic_hi, True)} |")
    return md + [""]


def ladder_table(Dl: pd.DataFrame, views: tuple, ruolo: str, passo: str = "common", sets=SETS_MD) -> list:
    L = Dl[(Dl["tipo"] == "scala_allineamento") & (Dl["passo"] == passo) & (Dl["ruolo"] == ruolo)]
    md = []
    for g in GTS:
        x = L[L["gt"] == g]
        sets_g = [sp for sp in sets if len(x[(x["insieme_righe"] == sp[0]) & (x["perturbazione"] == sp[1])])]
        if x.empty or not sets_g:
            continue
        md += [f"GT {g.upper()}:", "", "| domain | step | " + " | ".join(sname(s, p) for s, p in sets_g) + " |",
               "| --- | --- |" + " --- |" * len(sets_g)]
        for v in views:
            y = x[x["dominio"] == v]
            for (st, a, b) in dict.fromkeys(zip(y["confronto"], y["colonna_a"], y["colonna_b"])):
                cells = []
                for s, p in sets_g:
                    r = y[(y["confronto"] == st) & (y["colonna_a"] == a) & (y["colonna_b"] == b) &
                          (y["insieme_righe"] == s) & (y["perturbazione"] == p)]
                    cells.append(f3(r.iloc[0].delta, r.iloc[0].ic_lo, r.iloc[0].ic_hi, True) if len(r) else "-")
                who = st if not st.startswith(("4.", "5.")) else f"{st} [{label(a)}]"
                md.append(f"| {v} | {who} | " + " | ".join(cells) + " |")
        md.append("")
    return md


def count_table(Dl: pd.DataFrame, sets=COUNT_MD) -> list:
    """Per step (comparison row) and GT, in the sets ``sets``: synthetic families with paired CI that excludes
    0 in the direction "more alignment = worse" / in the opposite direction / not resolved."""
    L = Dl[(Dl["tipo"] == "scala_allineamento") & (Dl["passo"] == "common") & Dl["dominio"].isin(SYNTH)]
    md = ["| GT | step | role | " + " | ".join(f"{s}: worse / better / n.r." for s, _ in sets) + " |",
          "| --- | --- | --- |" + " --- |" * len(sets)]
    for g in GTS:
        x = L[L["gt"] == g]
        for st, a, b, ru, piu in dict.fromkeys(zip(x["confronto"], x["colonna_a"], x["colonna_b"], x["ruolo"],
                                                   x["piu_allineato"])):
            cells = []
            for s, p in sets:
                y = x[(x["confronto"] == st) & (x["colonna_a"] == a) & (x["colonna_b"] == b) &
                      (x["insieme_righe"] == s) & (x["perturbazione"] == p)]
                worse = int(((y.ic_lo > 0) if piu == "b" else (y.ic_hi < 0)).sum())
                better = int(((y.ic_hi < 0) if piu == "b" else (y.ic_lo > 0)).sum())
                cells.append(f"{worse} / {better} / {len(y) - worse - better} (of {len(y)})")
            who = st if not st.startswith(("4.", "5.")) else f"{st} [{label(a)}]"
            md.append(f"| {g.upper()} | {who} | {ru} | " + " | ".join(cells) + " |")
    return md + [""]


def size_table(ctrl: dict, views: tuple) -> list:
    cols = ("mm_rigid_icp_chamfer", "cs_rigid_icp_chamfer", "mm_nicp_p2tri", "cs_nicp_p2tri", "mm_nicp_template",
            "cs_nicp_template", "gnm_vb_fr", "gnm_vb_sr", "factorized_s1234|form", "factorized_s1234|shape")
    md = ["| dominio | " + " | ".join(label(c) for c in cols) + " |", "| --- |" + " --- |" * len(cols)]
    for v in views:
        t = ctrl["views"].get(v, {}).get("spearman_with_size", {}).get("nocrop", {})
        md.append(f"| {v} | " + " | ".join(f"{t[c]['oracle_size']:+.2f} / {t[c]['est_cs']:+.2f}" if c in t else "-"
                                           for c in cols) + " |")
    return md + [""]


def domain_tables(S: pd.DataFrame, Dl: pd.DataFrame, v: str, sets=SETS_MD, head: str = "") -> list:
    x = S[(S["dominio"] == v) & (S["passo"] == "common")]
    if x.empty:
        return []
    vs = [(s, p) for s, p in sets if len(x[(x["insieme_righe"] == s) & (x["perturbazione"] == p)])]
    if not vs:
        return []
    nr = {sp: int(x[(x["insieme_righe"] == sp[0]) & (x["perturbazione"] == sp[1])]["n_righe"].iloc[0]) for sp in vs}
    md = [f"### {DOMAIN[v]}{head}: Spearman per set of rows (seed {int(x['seme'].iloc[0])})", ""]
    for g in GTS:
        md += [f"GT {g.upper()} (bold = declared reading; * = post hoc):", "",
               "| metodo | " + " | ".join(f"{sname(s, p)} ({nr[(s, p)]})" for s, p in vs) + " |",
               "| --- |" + " --- |" * len(vs)]
        for c in dict.fromkeys(x["colonna"]):
            y = x[(x["colonna"] == c) & (x["gt"] == g)]
            if y.empty:
                continue
            b0 = "**" if bool(y["prereg_declared"].iloc[0]) else ""
            ph = "*" if bool(y["post_hoc"].iloc[0]) else ""
            cells = []
            for s, p in vs:
                r = y[(y["insieme_righe"] == s) & (y["perturbazione"] == p)]
                cells.append(f3(r.iloc[0].rho, r.iloc[0].ic_lo, r.iloc[0].ic_hi) if len(r) else "-")
            md.append(f"| {b0}{y['metodo'].iloc[0]}{ph}{b0} | " + " | ".join(cells) + " |")
        md.append("")
    for g, ref in (("fr", "factorized_s1234|form_cal"), ("fr", "factorized_s1234|form"), ("sr", "factorized_s1234|shape")):
        y = Dl[(Dl["dominio"] == v) & (Dl["gt"] == g) & (Dl["tipo"] == "vs_nostro") & (Dl["colonna_a"] == ref) &
               (Dl["passo"] == "common")]
        if y.empty:
            continue
        md += [f"Paired deltas, {label(ref)} - competitor, GT {g.upper()} (all the references in `deltas.csv`):", "",
               "| concorrente | " + " | ".join(sname(s, p) for s, p in vs) + " |", "| --- |" + " --- |" * len(vs)]
        for c in dict.fromkeys(y["colonna_b"]):
            cells = []
            for s, p in vs:
                r = y[(y["colonna_b"] == c) & (y["insieme_righe"] == s) & (y["perturbazione"] == p)]
                cells.append(f3(r.iloc[0].delta, r.iloc[0].ic_lo, r.iloc[0].ic_hi, True) if len(r) else "-")
            md.append(f"| {y[y['colonna_b'] == c]['metodo_b'].iloc[0]} | " + " | ".join(cells) + " |")
        md.append("")
    return md


def nicp_section(S: pd.DataFrame, Dl: pd.DataFrame, ctrl: dict, sets=COUNT_MD, intro: bool = True) -> list:
    md = []
    if intro:
        md += ["## Failures of the per-pair NICP: selection of the rows", "",
               "The common mask removes the rows where the per-pair NICP (mm or cs) fails (singular matrix). The "
               "selection depends on the topology, not on the GT: the lost rows are mostly those with up60k, which "
               "hence weighs less in the nocrop and all_cross sets; and the NICP is not penalized for its own failures. "
               "Rows lost per topology (rows with that topology on one side, without the mask of the NICP):", "",
               "| domain | lost rows | " + " | ".join(TOPOS) + " |", "| --- | --- |" + " --- |" * len(TOPOS)]
        for v in SYNTH:
            nf = ctrl["views"].get(v, {}).get("nicp_failures")
            if nf:
                md.append(f"| {v} | {nf['rows_lost']} | " + " | ".join(
                    f"{b['lost']} / {b['rows_without_nicp_mask']} ({b['lost'] / max(b['rows_without_nicp_mask'], 1):.1%})"
                    for b in (nf["by_topology"][t] for t in TOPOS)) + " |")
        md += ["", f"Sensitivity (`passo` = \"{SENS}\" in both CSVs): same columns, mask without the NICP (the "
                   "lost rows come back for all), failed NICP = maximum distance of the column on the domain (the "
                   "failure counts as the farthest pair). The NICP with and without the substitution and the steps of the "
                   "ladder that use it:", ""]
    md += ["| domain | GT | set | method / step | common mask | failure = maximum distance |",
           "| --- | --- | --- | --- | --- | --- |"]
    for v in SYNTH:
        for g in GTS:
            for s, p in sets:
                for c in NICP:
                    a = [S[(S["dominio"] == v) & (S["gt"] == g) & (S["insieme_righe"] == s) & (S["perturbazione"] == p) &
                           (S["colonna"] == c) & (S["passo"] == ps)] for ps in ("common", SENS)]
                    if len(a[1]):
                        md.append(f"| {v} | {g.upper()} | {s} | {label(c)} | " + " | ".join(
                            f"{f3(z.iloc[0].rho, z.iloc[0].ic_lo, z.iloc[0].ic_hi)} ({int(z.iloc[0].n_righe)})" if len(z)
                            else "-" for z in a) + " |")
                for st in ("2. ", "3b."):
                    a = [Dl[(Dl["dominio"] == v) & (Dl["gt"] == g) & (Dl["insieme_righe"] == s) & (Dl["perturbazione"] == p)
                            & (Dl["tipo"] == "scala_allineamento") & Dl["confronto"].str.startswith(st) &
                            (Dl["passo"] == ps)] for ps in ("common", SENS)]
                    if len(a[1]):
                        md.append(f"| {v} | {g.upper()} | {s} | {a[1].iloc[0].confronto} | " + " | ".join(
                            f3(z.iloc[0].delta, z.iloc[0].ic_lo, z.iloc[0].ic_hi, True) if len(z) else "-" for z in a) + " |")
    return md + [""]


def mask_section(ctrl: dict, views: tuple) -> list:
    """Common mask per domain, rows removed by the internal columns and rows lost by the plug-ins (controls.json)."""
    md = ["## Common mask and lost rows", "",
          "A single mask per domain: the rows with GT where all the internal columns are finite (on the same "
          "topology, those defined there). The plug-ins do not change it: one finite on all its rows with different "
          "topologies (same topology: all or none) enters the step `common` (declared) or the step `" + UNDECL +
          "` (same rows and replicates); one with holes goes into a step `own rows (...)` on its own rows, and here "
          "the rows it loses with respect to the mask are stated. Rows = ordered pairs of meshes of different subjects.", "",
          "| domain | rows with GT | mask: different topologies / same | removed by the internal columns (different "
          "topologies) | plug-ins in the common step / undeclared | rows lost by the plug-ins of these two steps | plug-ins "
          "without same topology | own rows: columns, rows, lost with respect to the mask |",
          "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for v in views:
        m, p = ctrl["views"].get(v, {}).get("mask"), ctrl["views"].get(v, {}).get("plugins", {})
        if not m:
            continue
        drop = ", ".join(f"{c} {n}" for c, n in m["rows_dropped_by_column_cross"].items()) or "0"
        lost = sum(p.get("rows_lost_cross_in_common", {}).values())
        nos = ", ".join(sorted({plugin_name(c) for c in p.get("missing_on_same", [])})) or "-"
        own = "; ".join(f"{', '.join(sorted({plugin_name(c) for c in x['columns']}))} ({len(x['columns'])} columns): "
                        f"{x['rows_cross']} rows with different topologies + {x['rows_same']} same, lost "
                        f"{x['rows_lost_cross_vs_mask']} + {x['rows_lost_same_vs_mask']}"
                        for x in p.get("righe_proprie", {}).values()) or "-"
        md.append(f"| {v} | {m['rows_valid_gt']} | {m['rows_mask_cross']} / {m['rows_mask_same']} | {drop} | "
                  f"{len(p.get('common', []))} / {len(p.get(UNDECL, []))} | {lost} | {nos} | {own} |")
    return md + [""]


def lmk_section(S: pd.DataFrame, views: tuple, sets) -> list:
    """Protocols on the own rows of the subsample: exact landmarks (declared) against detector (``lmk_det``,
    additional marked column) and noise (``lmk_s*``, undeclared), same rows and replicates."""
    x = S[S["passo"].astype(str).str.startswith("own rows") & S["colonna"].astype(str).str.startswith("plugin:")]
    md = []
    for v in views:
        y = x[x["dominio"] == v]
        if y.empty:
            continue
        conds = sorted({plugin_name(c).split("/")[1] for c in y["colonna"] if "/" in plugin_name(c)},
                       key=lambda c: (c != "lmk_det", c))
        bases = [c for c in dict.fromkeys(y["colonna"]) if "/" not in plugin_name(c)]
        if not bases:
            continue
        md += [f"{DOMAIN[v]}:", "", "| GT | set | protocol | rows | exact landmarks (declared) | " +
               " | ".join("**lmk_det (detector)**" if c == "lmk_det" else c for c in conds) + " |",
               "| --- | --- | --- | --- | --- |" + " --- |" * len(conds)]
        for g in GTS:
            for s, p in sets:
                z = y[(y["gt"] == g) & (y["insieme_righe"] == s) & (y["perturbazione"] == p)]
                for b in bases:
                    e = z[z["colonna"] == b]
                    if e.empty:
                        continue
                    nm, r = plugin_name(b), b.split("|", 1)[1]
                    cells = [f3(e.iloc[0].rho, e.iloc[0].ic_lo, e.iloc[0].ic_hi)]
                    for c in conds:
                        q = z[z["colonna"] == f"plugin:{nm}/{c}|{r}"]
                        cells.append(f3(q.iloc[0].rho, q.iloc[0].ic_lo, q.iloc[0].ic_hi) if len(q) else "-")
                    md.append(f"| {g.upper()} | {sname(s, p)} | {nm} | {int(e.iloc[0].n_righe)} | " +
                              " | ".join(cells) + " |")
        md.append("")
    return md


def undecl_section(S: pd.DataFrame, views: tuple, sets) -> list:
    """Undeclared variants (step ``UNDECL``): Spearman on the rows of the common mask, for the GT of the reading
    (label ending with (FR) / (SR); the others with both)."""
    x = S[S["passo"] == UNDECL]
    if x.empty:
        return []
    cols = [(v, s, p) for v in views for s, p in sets
            if len(x[(x["dominio"] == v) & (x["insieme_righe"] == s) & (x["perturbazione"] == p)])]
    md = []
    for g in GTS:
        other = "(SR)" if g == "fr" else "(FR)"
        y = x[(x["gt"] == g) & ~x["metodo"].astype(str).str.endswith(other)]
        if y.empty:
            continue
        md += [f"GT {g.upper()}:", "", "| metodo | " + " | ".join(f"{v} {sname(s, p)}" for v, s, p in cols) + " |",
               "| --- |" + " --- |" * len(cols)]
        for c in dict.fromkeys(y["colonna"]):
            cells = []
            for v, s, p in cols:
                r = y[(y["colonna"] == c) & (y["dominio"] == v) & (y["insieme_righe"] == s) & (y["perturbazione"] == p)]
                cells.append(f3(r.iloc[0].rho, r.iloc[0].ic_lo, r.iloc[0].ic_hi) if len(r) else "-")
            md.append(f"| {y[y['colonna'] == c]['metodo'].iloc[0]} | " + " | ".join(cells) + " |")
        md.append("")
    return md


def write_results(S: pd.DataFrame, Dl: pd.DataFrame, NA: pd.DataFrame, ctrl: dict) -> None:
    md = ["# Full and comparable matrix: Spearman with FR and SR, paired deltas", "",
          "Code `experiments/full_matrix/` (`fm_eval.py`, definitions in the docstring), numbers in this folder. Every method "
          "of a domain is evaluated on the SAME rows (common mask: rows with all the columns of the domain finite), "
          "with the SAME 1000 replicates over subjects (seed of T1 of the domain, the same for all the sets). 95% "
          "percentile CI. Paired deltas = difference replicate by replicate. Plug-ins of `competitors_new/`: in the step "
          "`common` only the declared variants (GW, perceptual, ULRSSM `faces_xyz`, NoW original, NoW metrical, REALY "
          "and Stirling with the exact landmarks); the undeclared ones and the detected landmarks (`lmk_det`, additional "
          "marked column) in separate steps and sections. **The crop is outside the main thesis**: the main sections "
          "use only rows without crop (nocrop, per perturbation without crop, same topology without crop); crop, "
          "all_cross and same topology with the crop are all in the section \"Crop (descriptive, supplementary)\". "
          "FaMoS TEST is in a separate descriptive section at the end. Ava-256 is not touched.", "",
          "## Files and columns (stable names)", "",
          "- `spearman.csv`: `metodo` (label), `colonna` (stable id; plug-in `plugin:<method>[/<variant>]|"
          "<reading>`), `family`, `nostro`, `prereg_declared` (declared reading for that GT of a declared "
          "variant), `post_hoc` (calibrated d_F, variants A and B of the fits and composition, FaMoS template "
          "built here), `declared` (declared variant: `declared` of fm_plugin.json; True for the internal methods), "
          "`dominio`, `gt` (fr, sr), `insieme_righe` (nocrop, crop, all_cross, with_perturbation, "
          "topology_pair, same_topology, ordered_pair, mean_20_ordered_without_crop, mean_5_same_topology), "
          "`perturbazione` (`-`, a topology, `a~b` unordered pair, `a>b` ordered, `tutte`, `without_crop`; "
          "`with_perturbation` P = P against the other topologies WITHOUT crop, the decomposition of nocrop; for P = crop "
          "it coincides with `crop`; `same_topology` = different subjects with the same topology, `tutte` with crop - crop, "
          "`without_crop` without), `rho`, `ic_lo`, `ic_hi`, `n_righe`, `n_soggetti`, `seme`, `passo` (`common`; the "
          f"sensitivity of the NICP; `{UNDECL}`; `own rows (n rows with different topologies)` of the plug-ins with holes).",
          "- `deltas.csv`: the same keys + `tipo` (vs_nostro = arm - competitor; scala_allineamento = a - b; "
          "best_vs_best), `confronto`, `ruolo` (ladder: main or secondario), `piu_allineato` (ladder: a or b), "
          "`metodo_a`, `colonna_a`, `post_hoc_a`, `metodo_b`, `colonna_b`, `post_hoc_b`, `rho_a`, `rho_b`, `delta`, "
          "`ic_lo`, `ic_hi`, `p_le0` (fraction of the replicates with delta <= 0), `declared_a`, `declared_b`.",
          "- `non_applicabili.csv`: `dominio`, `metodo`, `colonna`, `insieme_righe`, `motivo` (also the CAUTIONS on computed "
          "cells).",
          "- `controls.json`: reproduction checks, mask and rows removed per column, failures of the NICP per "
          "topology, Spearman of every column with the oracle and estimated size (`spearman_with_size`), plug-ins (type, "
          "step, lost rows: `views.<domain>.plugins`).", "",
          "Declared readings: ours FR = cal. d_F (post hoc, amendment 4), non-cal. d_F (preregistered), ctrlfr; SR = "
          "d_P (ctrlfr is not an arm for SR: it is in `spearman.csv` but it is not a reference of the SR deltas). 3DMM fit: "
          "coefficients (FR and SR), FR mesh with FR, SR mesh with SR, composition of B with FR (k calibrated only for B: for "
          "preregistered and vA the composition does not exist). Geometric, perceptual, spectral, networks and references: "
          "both GTs. Plug-ins: the GT of `readings` in fm_plugin.json (GW and perceptual: `fr` in mm with FR, `sr` at "
          "CS_ref with SR; ULRSSM: per pair and via template, FR and SR; protocols: `mm` with both). All the readings "
          "are in any case in `spearman.csv` (`prereg_declared` = False).", ""]
    md += ["## How to add a competitor (plug-in)", "",
           "A folder `experiments/runs/evidence/competitors_new/<metodo>/` (or `<metodo>/<tag>/`) with, per domain (`hifi3d`, "
           "`facescape`, `faceverse`, `faceverse_neutral`, `famos`), `<dominio>.npz` (`subjects`, `topologies`, matrices "
           "`D` or `D_<lettura>` (n, n) on the meshes listed; FaMoS: `subjects` = view_id, `topologies` = `scan_gallery`) "
           "or `<dominio>.csv` / `pairs_<dominio>.csv` (`subject_a`, `topology_a`, `subject_b`, `topology_b`, one "
           "column per reading), and the MANDATORY marker file `fm_plugin.json` (even `{}`; the folders without it, e.g. "
           "`pilot/` or `prep/`, are ignored; optional `label`, `family`, `readings`: {reading: {`label`, "
           "`gt`}}, `declared` (absent or true = declared; false or null = undeclared, separate step); without "
           "`gt`, a reading `fr` / `*_fr` is declared for FR, `sr` / `*_sr` for SR, the others for both). "
           "Then only the final stage: `FM_STEP=eval sbatch --cpus-per-task=64 --mem=192G --time=02:00:00 "
           "experiments/full_matrix/fm.sbatch`. A plug-in finite on the whole common mask enters the same step and does not change "
           "the rows of the others; one with holes goes into a separate step (`passo` = own rows), with the reference "
           "arms on its rows.", ""]
    md += mask_section(ctrl, VIEWS)
    if len(NA):
        md += ["## Not applicable and cautions", "", "| domain | method | set | reason |", "| --- | --- | --- | --- |"]
        md += [f"| {r.dominio} | {r.metodo} | {r.insieme_righe} | {r.motivo} |" for r in NA.itertuples()]
        md.append("")
    md += ["## Best ours against best competitor (synthetic families, without crop; declared readings of "
           "declared variants, chosen on the point: post hoc)", ""] + best_table(S, Dl, SYNTH)
    lmk_note = ("Best competitor: * = post hoc reading (vB, composition); \"(exact landmarks)\" = protocol with the "
                "oracle landmarks (NoW original, NoW metrical, REALY, Stirling). The "
                "readings with the detector (`lmk_det`) are in the step `own rows` (HIFI3D and FaceScape subsample), "
                "in the section \"Protocols: exact landmarks and detected landmarks\"")
    md += [lmk_note + ".", ""]
    md += ["Every reference reading of ours against the best competitor of the row above (nocrop; delta "
           "`vs_nostro`, same rows and replicates; the other sets in `deltas.csv`):", ""] + \
        ours_vs_best(Dl, SYNTH, (("nocrop", "-"),))
    ladder_intro = [
        "Paired deltas a - b (same rows, same replicates) along the degrees of freedom of the alignment. MAIN: "
        "1 (removing the size: the cs mode scales every mesh to the cs_ref of the domain, `blmm.work_coords`; it is not a "
        "per-pair scale), 1b (removing the size PER PAIR: NoW original, Procrustes + ICP with scale estimated per "
        "pair, - NoW metrical, the same chain without scale; exact landmarks; more aligned side a), 2 (ICP cs - "
        "NICP cs), 3b (NICP on cs template - per-pair NICP cs), 4 and 5 with FR against "
        "ICP mm, with SR against ICP cs and NICP cs (with SR the correct reference is size-free). SECONDARY: 2b and 3 in "
        "mm, CONFOUNDED BY SIZE (in mm the NICP on template follows the size, the per-pair NICP absorbs it: see the "
        "table below), and 4 and 5 with SR against ICP mm. 4: fit B with the mesh of the GT (FR with FR, SR with SR); 5: ours "
        "preregistered (non-cal. d_F with FR, d_P with SR), both seeds.", ""]
    md += ["## Alignment ladder (without crop)", ""] + ladder_intro + [
           "Spearman (point, nocrop rows of the mask) with the oracle size / the estimated size (`est_cs`) of the "
           "internal columns of the ladder (steps 4 and 5: one model and one seed); all the internal columns and the crop "
           "and all_cross sets in `controls.json`, `spearman_with_size`. The NoW columns of step 1b are plug-ins: "
           "`spearman_with_size` covers only the internal columns, their correlation with the size is not measured "
           "here:", ""] + size_table(ctrl, VIEWS)
    md += ["### Main comparisons", ""] + ladder_table(Dl, SYNTH, "main")
    md += ["### Secondary comparisons (2b and 3 confounded by size; 4 and 5 with SR against a reference with size)", ""] + \
        ladder_table(Dl, SYNTH, "secondario")
    count_intro = ("number of synthetic families (HIFI3D, FaceScape, FaceVerse with expressions, neutral FaceVerse) with "
                   "paired 95% CI that excludes 0 in the direction \"more alignment = worse\" / in the opposite direction / not "
                   "resolved. More aligned side: b in steps 1-3 (cs: size removed per mesh; NICP: deformation; per-pair "
                   "NICP: deformation specific to the pair versus the enrolment on a common template), a "
                   "in 1b (scale estimated per pair), a in 4 (per-mesh fit of the model versus the rigid one), b in 5 "
                   "(ICP: explicit alignment; the arm does not align). Rows 4 and 5 count every model / seed "
                   "separately.")
    md += ["## Count", "", f"For every step and GT, in nocrop: {count_intro}", ""] + count_table(Dl)
    md += nicp_section(S, Dl, ctrl)
    md += ["## Protocols: exact landmarks and detected landmarks (lmk_det, additional marked column)", "",
           "NoW original, NoW metrical, REALY and Stirling: declared reading with the exact landmarks (step `common`). The "
           "detector (`lmk_det`, insightface 1k3d68 on the renders: the variant that is computed on Ava-256) and the noise "
           "on the landmarks (`lmk_s1`-`lmk_s5`, sigma in mm, undeclared) exist only on a subsample of pairs "
           "(HIFI3D and FaceScape): step `own rows`, with the exact landmarks and the reference arms on the same "
           "rows and replicates (the lost rows are in the table of the mask). Spearman (without crop):", ""] + \
        lmk_section(S, SYNTH, SETS_MD)
    md += [f"## Undeclared variants (step `{UNDECL}`, descriptive)", "",
           "Same rows of the common mask and same replicates; never in the best competitor nor in the ladder. GW "
           "`euclid_256_cgw2` and `euclid_256_cg`, perceptual in the render variants not chosen by the pilot, ULRSSM "
           "`faces_wks` and `zeroshot_faust`. The `vs_nostro` deltas are in `deltas.csv` with the same `passo`.", ""] + \
        undecl_section(S, SYNTH, (("nocrop", "-"), ("same_topology", "without_crop")))
    md += ["## Tables per domain (synthetic families, without crop)", ""]
    for v in SYNTH:
        md += domain_tables(S, Dl, v)
    md += ["## Crop (descriptive, supplementary)", "",
           "Outside the main thesis (decision): here, complete, all the sets with the crop: `crop` (one "
           "crop against a different topology), `all_cross` (different topologies, crop included), `same_topology crop` "
           "(crop - crop) and `same_topology tutte`. Same rows of the mask, same replicates, same columns as the "
           "main sections.", "", "### Best ours against best competitor (crop)", ""] + \
        best_table(S, Dl, SYNTH, SETS_CROP) + [lmk_note + " (crop: \"Protocols, exact and detected landmarks (crop)\").", ""]
    md += ["Every reference reading of ours against the best competitor (crop, all_cross):", ""] + \
        ours_vs_best(Dl, SYNTH, COUNT_CROP)
    md += ["### Alignment ladder (crop): main comparisons", ""] + \
        ladder_table(Dl, SYNTH, "main", sets=SETS_CROP)
    md += ["### Alignment ladder (crop): secondary comparisons", ""] + \
        ladder_table(Dl, SYNTH, "secondario", sets=SETS_CROP)
    md += ["### Count (crop)", "", f"For every step and GT, in crop and all_cross: {count_intro}", ""] + \
        count_table(Dl, COUNT_CROP)
    md += ["### Failures of the per-pair NICP (crop)", ""] + nicp_section(S, Dl, ctrl, (("crop", "crop"),), intro=False)
    md += ["### Protocols, exact and detected landmarks (crop)", ""] + lmk_section(S, SYNTH, COUNT_CROP)
    md += ["### Undeclared variants (crop)", ""] + undecl_section(S, SYNTH, COUNT_CROP)
    for v in SYNTH:
        md += domain_tables(S, Dl, v, SETS_CROP, head=" (crop)")
    md += ["## FaMoS TEST (descriptive)", "",
           "**Do not use to choose the Ava-256 setting** nor for any selection: 15 persons, 105 rows (block "
           "scan gallery -> scan), very wide CIs; no crop, no perturbation. Cautions: ArcFace-render (crop "
           "tuned on few renders, see the cautions above), NICP on template with a template built here from the TRAIN "
           "persons (post hoc).", ""] + best_table(S, Dl, ("famos",))
    md += ["Alignment ladder, FaMoS (all the steps, main and secondary):", ""] + \
        ladder_table(Dl, ("famos",), "main") + ladder_table(Dl, ("famos",), "secondario") + \
        domain_tables(S, Dl, "famos") + [f"Undeclared variants, FaMoS (step `{UNDECL}`):", ""] + \
        undecl_section(S, ("famos",), (("nocrop", "-"),))
    md += ["## Controlli", "", "```", json.dumps({k: v for k, v in ctrl.items()}, indent=1, default=str), "```", ""]
    (OUT_W / "results.md").write_text("\n".join(md) + "\n")


# ----------------------------------------------------------------------------------------------- main

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--views", default=",".join(VIEWS))
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--plugins", default=str(PLUGIN_ROOT), help="plug-in root folders, comma-separated")
    p.add_argument("--summary-only", action="store_true")
    p.add_argument("--out", type=Path, default=OUT, help="output folder (tests: outside the evidence)")
    a = p.parse_args()
    global OUT_W
    OUT_W = a.out
    if a.summary_only:
        write_results(pd.read_csv(OUT_W / "spearman.csv"), pd.read_csv(OUT_W / "deltas.csv"),
                      pd.read_csv(OUT_W / "non_applicabili.csv"), json.loads((OUT_W / "controls.json").read_text()))
        return
    fp.VIEWS["faceverse_neutral"] = ("fvn", "mesh_pair_nocrop")
    fp.FORM_DIR["fvn"] = os.path.relpath(bpp.NEUTRAL_EMB, fp.EVAL)
    fp.BASELINES.update(bpe2.LABEL)
    _rows_for, cache = fp.rows_for, {}

    def rows_for(v):                                      # T1 and its row key computed once
        if v not in cache:
            cache[v] = _rows_for(v)
        return cache[v]

    fp.rows_for = rows_for
    sens = [c for c in bpe2.SENS if any((bp.out_dir(v, c.split("_vbs_")[0]) / "fit_e2_sens.npz").exists()
                                        for v in bpp.VIEW_ORDER)]
    pdirs, pignored = plugin_dirs([Path(x) for x in a.plugins.split(",") if x])
    kinds = plugin_kinds(pdirs)
    S, Dl, NA, info = [], [], [], {}
    for view in a.views.split(","):
        s, d, n, info[view] = run_view(view, a.n_boot, a.workers, pdirs, sens, kinds)
        S += s
        Dl += d
        NA += n
    S, Dl, NA = pd.DataFrame(S), pd.DataFrame(Dl), pd.DataFrame(NA)
    OUT_W.mkdir(parents=True, exist_ok=True)
    S.to_csv(OUT_W / "spearman.csv", index=False)
    Dl.to_csv(OUT_W / "deltas.csv", index=False)
    NA.to_csv(OUT_W / "non_applicabili.csv", index=False)
    ctrl = {"views": info, "points_vs_sources": point_controls(S), "plugins": [str(d) for _, d in pdirs],
            "plugin_kinds": kinds, "plugin_dirs_ignored_without_fm_plugin_json": pignored}
    (OUT_W / "controls.json").write_text(json.dumps(ctrl, indent=1, default=str) + "\n")
    print(json.dumps(ctrl["points_vs_sources"], indent=1), flush=True)
    write_results(S, Dl, NA, ctrl)


if __name__ == "__main__":
    main()
