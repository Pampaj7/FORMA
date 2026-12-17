#!/usr/bin/env python3
"""Amendment 3 (POST HOC): deltas of the arms on the input cropped to the region of B (experiment 1) and crop on the
synthetic held-out set (experiment 2), PROTOCOL_amendment_3.md, sect. 1, 2, 5.

    v3_work/unified_gt/run.sh experiments/baselines_param/bp_paired_e3.py paired --workers 48    (READS THE test GTs)
    v3_work/unified_gt/run.sh experiments/baselines_param/bp_paired_e3.py heldout --workers 48   (synthetic training GTs)
    v3_work/unified_gt/run.sh experiments/baselines_param/bp_paired_e3.py topo --workers 48      (sect. 6; test GTs)
    v3_work/unified_gt/run.sh experiments/baselines_param/bp_paired_e3.py summary                (results.md only)
    (after bp_e3.sbatch; ``fact_paired.py`` imported read-only through ``bp_paired``)

``paired``: rows, seed and GT of all_cross of amendment 2 (``bp_paired_e2.all_cross_rows``), 1000 replicates over
subjects. Columns: arms on the whole input (``fact_paired.model_columns``), arms on the input cropped to the
region of model m (``e3/embed/<view>/<m>/<arm>``, distances with ``fact_paired.distances`` and the c of
``fact_paired.calibration``), B (``bp_paired_e2.vb600``), geometric baselines (``blmm_eval.view_distances``), oracle
size. Groups: without crop, all_cross, rows with crop (``fact_paired._rep``), mean within the 15 unordered pairs
of different topologies (crop included) and within the 5 with crop (``_rep_pairs``). Deltas D1 (arm@m - B of m), D2
(arm@m and whole arm - geometric baselines), D3 (arm@m - whole arm). Outputs ``paired_e3.csv``,
``spearman_e3.csv``, ``controls_e3.json``.

``topo`` (sect. 6, descriptive): arms on the whole input, Spearman within each of the 20 ORDERED pairs of different topologies
without crop (rows of all_cross) and of the 5 same-topology pairs (rows built on the same subject
pairs), means, difference, min and max; replicates with the all_cross seed. Output ``topo_pairs_e3.csv`` and the
``topo`` entry of ``controls_e3.json``.

``heldout``: embeddings of ``e3/embed_heldout/<arm>`` (1,500 without crop from the calibration + 300 crops), GT-SR
(``c3f/gt_sr.npz``) and calibrated GT-FR (``c3f/gt_frcal.npz``), per domain: Spearman and verification AUC without crop and with
crop, deltas, shift of log S. Output ``heldout_e3.csv`` and the ``heldout`` entry of ``controls_e3.json``.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np
import pandas as pd

import bp_paired as bpp
import bp_paired_e2 as bpe2
import bp_e3

fp, be, blmm, bp = bpp.fp, bpp.be, bpp.blmm, bpp.bp
OUT = bp.OUT_ROOT
E3 = bp_e3.E3
MODELS_R = bp_e3.REGION_MODELS
GEO = ("mm_rigid_icp_chamfer", "mm_chamfer_pure", "mm_nicp_template")
VB = bpe2.VB
# distances per arm: (with FR, with SR); C3M descriptive
DIST = {"factorized": ("form_cal", "shape"), "ctrlfr": ("z", "z")}
DECLARED = {"fr": ("factorized_s1234|form_cal", "factorized_s2345|form_cal", "ctrlfr_s1234|z", "ctrlfr_s2345|z"),
            "sr": ("factorized_s1234|shape", "factorized_s2345|shape", "ctrlfr_s1234|z", "ctrlfr_s2345|z")}
C3M = {"fr": ("factorizedc3m_e123|form_cal", "factorizedc3m_e205|form_cal"),
       "sr": ("factorizedc3m_e123|shape", "factorizedc3m_e205|shape")}
GROUPS = ("without crop", "all_cross", "rows with crop", "media 15 coppie", "media crop 5 coppie")
_MR = {"gnm": "regione GNM", "flame2023": "regione FLAME"}
_AL = dict(bpp.REF_ARMS)
_AL.update({"factorizedc3m_e123|form_cal": "C3M e123, d_F cal.", "factorizedc3m_e205|form_cal": "C3M e205, d_F cal.",
            "factorizedc3m_e123|shape": "C3M e123, d_P", "factorizedc3m_e205|shape": "C3M e205, d_P"})
_J: dict = {}


def label(c: str) -> str:
    if c in GEO:
        return {"mm_chamfer_pure": "Chamfer pura in mm"}.get(c, fp.BASELINES.get(c, c))
    if c in VB or c == "oracle_size":
        return bpe2.LABEL.get(c, fp.BASELINES.get(c, c))
    pre, _, d = c.partition("|")
    arm, _, m = pre.partition("@")
    return _AL[f"{arm}|{d}"] + (f" @ {_MR[m]}" if m else "")


def region_of(c: str) -> str:
    pre = c.partition("|")[0]
    return pre.partition("@")[2] or ("intero" if "|" in c else "-")


# ------------------------------------------------------------------------------------------ columns

def arm_columns(view: str, idx) -> tuple[dict, dict]:
    """Arms on the whole input and on the cropped one (NaN where the cropped mesh is missing); checks."""
    cal = fp.calibration()
    full = fp.model_columns(view, idx)
    out, ctrl = {}, {}
    n = len(idx.keys)
    i, j = (a.ravel() for a in np.meshgrid(np.arange(n), np.arange(n), indexing="ij"))
    for pre, v, e in bp_e3.ARMS:
        dists = DIST["ctrlfr" if pre.startswith("ctrlfr") else "factorized"]
        if any(f"{pre}|{d}" not in full for d in dists):  # e.g. C3M e123 without store on the neutral view: declared
            ctrl[f"{view}|{pre}"] = "store missing, arm skipped"
            continue
        for d in set(dists):
            out[f"{pre}|{d}"] = full[f"{pre}|{d}"]
        ck_store = Path(str(np.load(bp_e3.store(view, v, e), allow_pickle=True)["checkpoint"]))
        for m in MODELS_R:
            p = E3 / "embed" / view / m / pre / "embeddings.npz"
            with np.load(p, allow_pickle=True) as z:
                Zr = np.asarray(z["Z"], np.float64)
                keys = list(zip([str(x) for x in z["subjects"]], [str(x) for x in z["topologies"]]))
                ckpt = Path(str(z["checkpoint"]))
            if ckpt.resolve() != ck_store.resolve():
                raise SystemExit(f"{p}: checkpoint {ckpt}, store {ck_store}")
            pos = {k: r for r, k in enumerate(keys)}
            Z = np.full((n, Zr.shape[1]), np.nan)
            have = np.asarray([k in pos for k in idx.keys])
            Z[have] = Zr[[pos[k] for k, h in zip(idx.keys, have) if h]]
            ctrl[f"{view}|{m}|{pre}"] = {"meshes": int(have.sum())}
            for d, M in fp.distances(Z, i, j, ckpt, cal.get(pre)).items():
                if d in dists:
                    out[f"{pre}@{m}|{d}"] = M.reshape(n, n)
    return out, ctrl


def geo_columns(view: str, idx) -> tuple[dict, list]:
    """Geometric baselines on the 600 meshes of the view (``blmm_eval.view_distances``); the missing ones are declared."""
    try:
        D, missing = be.view_distances(view, idx, set())
    except Exception as exc:  # noqa: BLE001  (view without geometric baselines: declared, no D2)
        return {}, [f"{view}: {type(exc).__name__}: {exc}"]
    return {c: D[c] for c in GEO if c in D}, missing + [f"{view} {c} assente" for c in GEO if c not in D]


# ------------------------------------------------------------------------------------------ replicates

def _rep_pairs(k: int) -> dict:
    """Group (d) of sect. 1: Spearman within every UNORDERED pair of different topologies (replicate weights over
    subjects). "media 15 coppie" = mean over all 15 pairs, crop INCLUDED (10 without crop + 5 with crop): it is NOT a
    without-crop quantity; "media crop 5 coppie" = mean over the 5 with crop. The without-crop mean (20 ordered pairs) and the
    same topology belong to sect. 6 (``_rep_topo``)."""
    from scipy.stats import rankdata
    J = _J
    c = J["counts"][k]
    wt = c[J["sa"]].astype(np.int64) * c[J["sb"]]
    acc: dict = {}
    for g, rows in J["groups"].items():
        w = wt[rows]
        keep = w > 0
        if keep.sum() < 3:
            continue
        sel, w = rows[keep], w[keep]
        rg = {gt: rankdata(np.repeat(J["cols"][f"gt_{gt}"][sel], w)) for gt in fp.GTS}
        for m in J["methods"]:
            r = rankdata(np.repeat(J["cols"][m][sel], w))
            for gt in fp.GTS:
                acc.setdefault((gt, m), []).append((g in J["crop_groups"], fp._pearson(r, rg[gt])))
    out = {}
    for (gt, m), vals in acc.items():
        out[(gt, "media 15 coppie", m)] = float(np.mean([x for _, x in vals]))
        out[(gt, "media crop 5 coppie", m)] = float(np.mean([x for cr, x in vals if cr]))
    return out


def replicas(cols: dict, sa, sb, mask, methods: list, counts: list, workers: int, topo_pair=None,
             crop_pair=None) -> dict:
    """{(gt, kind, method): array (1 + replicates)}: ``fact_paired._rep`` on the rows of ``mask``, or ``_rep_pairs``."""
    global _J
    if topo_pair is None:
        o = cols["oracle_size"]
        fp._J = {"counts": counts, "sa": sa[mask], "sb": sb[mask], "cols": {k: v[mask] for k, v in cols.items()},
                 "methods": methods, "low": o[mask] <= np.quantile(o[mask], 0.2)}
        fn = fp._rep
    else:
        tp = topo_pair[mask]
        _J = {"counts": counts, "sa": sa[mask], "sb": sb[mask], "cols": {k: v[mask] for k, v in cols.items()},
              "methods": methods, "groups": {g: np.flatnonzero(tp == g) for g in np.unique(tp)},
              "crop_groups": {g for g in np.unique(tp) if crop_pair[g]}}
        fn = _rep_pairs
    with mp.get_context("fork").Pool(workers) as pool:
        reps = pool.map(fn, range(len(counts)), chunksize=4)
    return {key: np.array([r[key] for r in reps]) for key in reps[0]}


def records(V: dict, view: str, group: str, n_rows: int, seed: int, deltas: list) -> list:
    """Rows of the csv: value of every column and delta (column - reference) of the ``deltas`` pairs."""
    recs = []

    def ci(x):
        b = x[1:][np.isfinite(x[1:])]
        return (np.percentile(b, [2.5, 97.5]), b) if len(b) else ((np.nan, np.nan), b)

    kinds = sorted({k[1] for k in V})
    for gt in fp.GTS:
        for kind in kinds:
            for (g, kk, m), a in V.items():
                if g != gt or kk != kind:
                    continue
                (lo, hi), _ = ci(a)
                recs.append({"domain": view, "group": group if kind not in GROUPS else kind, "gt": gt,
                             "kind": "rho" if kind in GROUPS else kind, "column": m, "label": label(m),
                             "region": region_of(m), "ref": "-", "ref_label": "-", "point": a[0], "ci_low": lo,
                             "ci_high": hi, "ref_point": np.nan, "delta": np.nan, "d_ci_low": np.nan,
                             "d_ci_high": np.nan, "p_le0": np.nan, "n_rows": n_rows, "seed": seed})
            for m, ref, fam in deltas:
                if (gt, kind, m) not in V or (gt, kind, ref) not in V or kind not in ("rho",) + GROUPS:
                    continue
                a, r = V[(gt, kind, m)], V[(gt, kind, ref)]
                (alo, ahi), _ = ci(a)
                (lo, hi), b = ci(a - r)
                recs.append({"domain": view, "group": group if kind not in GROUPS else kind, "gt": gt, "kind": "rho",
                             "column": m, "label": label(m), "region": region_of(m), "ref": ref,
                             "ref_label": label(ref), "family": fam, "point": a[0], "ci_low": alo, "ci_high": ahi,
                             "ref_point": r[0], "delta": a[0] - r[0], "d_ci_low": lo, "d_ci_high": hi,
                             "p_le0": float((b <= 0).mean()) if len(b) else np.nan, "n_rows": n_rows, "seed": seed})
    return recs


def delta_pairs(cols: dict) -> list:
    """(column, reference, family): D1, D2 (also from the whole arm), D3, for every declared arm and C3M."""
    out = []
    arms = sorted({a for g in fp.GTS for a in DECLARED[g] + C3M[g]})
    for a in arms:
        pre, _, d = a.partition("|")
        for m in MODELS_R:
            am = f"{pre}@{m}|{d}"
            if am not in cols:
                continue
            out += [(am, f"{m}_vb_{x}", "D1") for x in ("coef", "fr", "sr")]
            out += [(am, g, "D2") for g in GEO if g in cols]
            out.append((am, a, "D3"))
        out += [(a, g, "D2 intero") for g in GEO if g in cols]
    return out


# ------------------------------------------------------------------------------------------ experiment 1

def run_view(view: str, n_boot: int, workers: int) -> tuple[list, dict]:
    df, idx, seed = bpe2.all_cross_rows(view)
    A, ctrl_arms = arm_columns(view, idx)
    D, ctrl_vb = bpe2.vb600(view, idx)
    G, missing = geo_columns(view, idx)
    df = be.add_columns(df, {**A, **D, **G}, idx)
    methods = list(A) + VB + list(G) + ["oracle_size"]
    cols = {m: df[m].to_numpy(np.float64) for m in methods}
    cols.update({f"gt_{g}": df[f"gt_{g}"].to_numpy(np.float64) for g in fp.GTS})
    subjects = np.array(sorted(set(df["subject_a"]) | set(df["subject_b"])))
    s2i = {s: i for i, s in enumerate(subjects)}
    sa, sb = df["subject_a"].map(s2i).to_numpy(), df["subject_b"].map(s2i).to_numpy()
    rng = np.random.default_rng(seed)
    counts = [np.ones(len(subjects), dtype=np.int64)] + \
        [np.bincount(rng.integers(0, len(subjects), len(subjects)), minlength=len(subjects)) for _ in range(n_boot)]
    fin = np.all([np.isfinite(v) for v in cols.values()], axis=0)
    mask = (sa != sb) & fin
    ta, tb = df["topology_a"].to_numpy(str), df["topology_b"].to_numpy(str)
    crop = (ta == "crop") | (tb == "crop")
    pairs = sorted({tuple(sorted(p)) for p in zip(ta, tb)})
    pid = {p: k for k, p in enumerate(pairs)}
    topo_pair = np.asarray([pid[tuple(sorted(p))] for p in zip(ta, tb)])
    crop_pair = {pid[p]: "crop" in p for p in pairs}
    dl = delta_pairs(cols)
    recs = []
    for group, gm in (("without crop", mask & ~crop), ("all_cross", mask), ("rows with crop", mask & crop)):
        V = replicas(cols, sa, sb, gm, methods, counts, workers)
        recs += records(V, view, group, int(gm.sum()), seed, dl)
    V = replicas(cols, sa, sb, mask, methods, counts, workers, topo_pair, crop_pair)
    recs += records(V, view, "media", int(mask.sum()), seed, dl)
    info = {"seed": seed, "rows": int(len(df)), "rows_mask": int(mask.sum()), "rows_mask_crop": int((mask & crop).sum()),
            "topology_pairs": len(pairs), "nan_rows_by_column": {c: int((~np.isfinite(v) & (sa != sb)).sum())
                                                                  for c, v in cols.items() if not np.isfinite(v[sa != sb]).all()},
            "arm_meshes": ctrl_arms, "vb600_vs_fit_e1": ctrl_vb, "geo_missing": missing}
    print(f"[bp-e3-paired] {view}: {int(mask.sum())} rows ({int((mask & crop).sum())} with crop), {len(pairs)} topology "
          f"pairs, {len(methods)} columns, seed {seed}", flush=True)
    return recs, info


def control_e2(P: pd.DataFrame) -> dict:
    """The values of the whole arms and of B on all_cross and rows with crop against ``paired_e2.csv`` (same rows and
    replicates if the mask is the same)."""
    ref = pd.read_csv(OUT / "paired_e2.csv")
    ref = ref[(ref["baseline"] == "-") & ref["group"].isin(["all_cross", "all_cross, rows with crop"])].copy()
    ref["col"] = np.where(ref["arm"] == "baseline", ref["distance"].map({bpe2.LABEL[c]: c for c in VB}),
                          ref["arm"] + "|" + ref["distance"])
    ref["group"] = ref["group"].map({"all_cross": "all_cross", "all_cross, rows with crop": "rows with crop"})
    ref = ref[["domain", "group", "gt", "kind", "col", "arm_point", "arm_ci_low", "arm_ci_high", "n_rows"]].rename(
        columns={"col": "column", "n_rows": "n_rows_ref"})
    mine = P[(P["ref"] == "-") & P["group"].isin(["all_cross", "rows with crop"])]
    j = mine.merge(ref, on=["domain", "group", "gt", "kind", "column"])
    return {"n_matched": int(len(j)), "columns": sorted(set(j["column"])),
            "max_abs_diff_point": float((j["point"] - j["arm_point"]).abs().max()),
            "max_abs_diff_ci": float(max((j["ci_low"] - j["arm_ci_low"]).abs().max(),
                                         (j["ci_high"] - j["arm_ci_high"]).abs().max())),
            "rows_equal": bool((j["n_rows"] == j["n_rows_ref"]).all())}


def counts_e2() -> dict:
    """Sect. 3, missing counts: in favour / against / unresolved of the declared deltas of amendment 2 on all_cross and
    on the rows with crop (``bp_paired_e2.count_cells`` on ``paired_e2.csv``)."""
    E = pd.read_csv(OUT / "paired_e2.csv")
    E = E[E["kind"] == "rho"]
    return {f"{v} | {g}": bpe2.count_cells(E[(E["domain"] == v) & (E["group"] == g)], VB, ("fr", "sr"))
            for v in bp_e3.CROP_VIEWS for g in ("all_cross", "all_cross, rows with crop")}


def control_chain() -> dict:
    """factorized s1234 on the cache of the HIFI3D store (without crop) against the store."""
    p = E3 / "embed_check" / "hifi3d_store_factorized_s1234" / "embeddings.npz"
    if not p.exists():
        return {"missing": str(p)}
    with np.load(p, allow_pickle=True) as z, np.load(bp_e3.store("hifi3d", "factorized", "072"), allow_pickle=True) as r:
        a = dict(zip(zip([str(x) for x in z["subjects"]], [str(x) for x in z["topologies"]]), np.asarray(z["Z"], np.float64)))
        b = dict(zip(zip([str(x) for x in r["subjects"]], [str(x) for x in r["topologies"]]), np.asarray(r["Z"], np.float64)))
    return {"n": len(a), "keys_equal": sorted(a) == sorted(b),
            "max_abs_diff": float(max(np.abs(a[k] - b[k]).max() for k in a))}


# ------------------------------------------------------------------------- sect. 6: topology pairs

TOPO_VIEWS = ("hifi3d", "facescape", "faceverse")
TOPO_ARMS = ("factorized_s1234|form_cal", "factorized_s1234|shape", "factorized_s2345|form_cal",
             "factorized_s2345|shape", "ctrlfr_s1234|z", "ctrlfr_s2345|z")
NOCROP = tuple(t for t in bp_e3.TOPOLOGIES if t != "crop")
# point estimates of the internal review (sect. 6, declared before the computation): (view, column) -> (mean, min, max, same)
AUDIT_TOPO = {("hifi3d", "factorized_s1234|form_cal"): (0.749, 0.730, 0.760, 0.760),
               ("facescape", "factorized_s1234|form_cal"): (0.667, 0.628, 0.706, 0.706)}


def _rep_topo(k: int) -> dict:
    """Spearman within every ordered pair of topologies (sect. 6), weights c_a c_b of the replicates over subjects."""
    from scipy.stats import rankdata
    J = _J
    c = J["counts"][k]
    wt = c[J["sa"]].astype(np.int64) * c[J["sb"]]
    out = {}
    for g, rows in J["groups"].items():
        w = wt[rows]
        keep = w > 0
        sel, w = rows[keep], w[keep]
        rg = {gt: rankdata(np.repeat(J["gt"][gt][sel], w)) for gt in fp.GTS}
        for m, x in J["cols"].items():
            r = rankdata(np.repeat(x[sel], w))
            for gt in fp.GTS:
                out[(gt, m, g)] = fp._pearson(r, rg[gt])
    return out


def run_topo(view: str, n_boot: int, workers: int) -> tuple[list, dict]:
    """Sect. 6: without-crop rows of all_cross (20 ordered pairs) and of same topology (5), whole arms."""
    global _J
    df, idx, seed = bpe2.all_cross_rows(view)
    key = ["subject_a", "subject_b"]
    cross = df[df["topology_a"].ne("crop") & df["topology_b"].ne("crop")].reset_index(drop=True)
    g = cross.groupby(key)[["gt_fr", "gt_sr"]]
    spread = float((g.max() - g.min()).to_numpy().max())          # GT constant within the subject pair
    pairs = g.first().reset_index()
    same = pd.concat([pairs.assign(topology_a=t, topology_b=t) for t in NOCROP], ignore_index=True)
    cols4 = key + ["topology_a", "topology_b", "gt_fr", "gt_sr"]
    rows = pd.concat([cross[cols4], same[cols4]], ignore_index=True)
    Mc = fp.model_columns(view, idx)
    rows = be.add_columns(rows, {m: Mc[m] for m in TOPO_ARMS}, idx)
    cols = {m: rows[m].to_numpy(np.float64) for m in TOPO_ARMS}
    gts = {gt: rows[f"gt_{gt}"].to_numpy(np.float64) for gt in fp.GTS}
    fin = np.all([np.isfinite(v) for v in list(cols.values()) + list(gts.values())], axis=0)
    rows, cols, gts = rows[fin].reset_index(drop=True), {m: v[fin] for m, v in cols.items()}, {k: v[fin] for k, v in gts.items()}
    gid = (rows["topology_a"] + "|" + rows["topology_b"]).to_numpy()
    groups = {x: np.flatnonzero(gid == x) for x in sorted(set(gid))}
    subjects = np.array(sorted(set(rows["subject_a"]) | set(rows["subject_b"])))
    s2i = {s: i for i, s in enumerate(subjects)}
    sa, sb = rows["subject_a"].map(s2i).to_numpy(), rows["subject_b"].map(s2i).to_numpy()
    if (sa == sb).any():
        raise SystemExit(f"{view}: rows with the same subject")
    rng = np.random.default_rng(seed)
    counts = [np.ones(len(subjects), dtype=np.int64)] + \
        [np.bincount(rng.integers(0, len(subjects), len(subjects)), minlength=len(subjects)) for _ in range(n_boot)]
    _J = {"counts": counts, "sa": sa, "sb": sb, "groups": groups, "cols": cols, "gt": gts}
    with mp.get_context("fork").Pool(workers) as pool:
        reps = pool.map(_rep_topo, range(len(counts)), chunksize=4)
    V = {k: np.array([r[k] for r in reps]) for k in reps[0]}
    xg = [x for x in groups if x.split("|")[0] != x.split("|")[1]]
    sg = [x for x in groups if x.split("|")[0] == x.split("|")[1]]
    recs = []

    def add(gt, m, q, a, grp=None, minmax=True):
        grp = grp or [q]
        b = a[1:][np.isfinite(a[1:])]
        lo, hi = np.percentile(b, [2.5, 97.5])
        r = {"domain": view, "gt": gt, "method": m, "label": _AL[m], "quantity": q, "point": a[0], "ci_low": lo,
             "ci_high": hi, "n_pairs": len(grp), "n_rows": int(sum(len(groups[x]) for x in grp)), "seed": seed}
        if minmax and len(grp) > 1:
            pts = {x: V[(gt, m, x)][0] for x in grp}
            lo_p, hi_p = min(pts, key=pts.get), max(pts, key=pts.get)
            r.update(min=pts[lo_p], min_pair=lo_p, max=pts[hi_p], max_pair=hi_p)
        recs.append(r)

    for gt in fp.GTS:
        for m in TOPO_ARMS:
            a20 = np.mean([V[(gt, m, x)] for x in xg], axis=0)
            a5 = np.mean([V[(gt, m, x)] for x in sg], axis=0)
            add(gt, m, "mean 20 without crop", a20, xg)
            add(gt, m, "mean 5 same topology", a5, sg)
            add(gt, m, "differenza 20 - 5", a20 - a5, xg + sg, minmax=False)
            for x in xg + sg:
                add(gt, m, x, V[(gt, m, x)])
    info = {"seed": seed, "rows_cross": int(len(cross)), "rows_same": int(len(same)), "rows_kept": int(fin.sum()),
            "groups": {x: int(len(v)) for x, v in groups.items()}, "gt_spread_within_subject_pair": spread}
    print(f"[bp-e3-topo] {view}: {len(xg)} ordered pairs without crop, {len(sg)} same topology, {int(fin.sum())} rows, "
          f"seed {seed}, GT spread within the subject pair {spread:.1e}", flush=True)
    return recs, info


# ------------------------------------------------------------------------------------------ experiment 2

def _auc(xg, wg, xi, wi) -> float:
    """P(d impostor > d genuine) + 1/2 P(=), weighted."""
    o = np.argsort(xg)
    xg, cw = xg[o], np.concatenate([[0.0], np.cumsum(wg[o])])
    lo, hi = np.searchsorted(xg, xi, "left"), np.searchsorted(xg, xi, "right")
    return float((wi * (cw[lo] + 0.5 * (cw[hi] - cw[lo]))).sum() / (wg.sum() * wi.sum()))


def _rep_heldout(k: int) -> dict:
    from scipy.stats import rankdata
    J = _J
    c = J["counts"][k]
    out = {}
    for s, rows in J["sets"].items():
        w = c[J["sa"][rows]].astype(np.int64) * c[J["sb"][rows]]
        keep = w > 0
        sel, w = rows[keep], w[keep]
        rg = {gt: rankdata(np.repeat(J["gt"][gt][sel], w)) for gt in fp.GTS}
        for m, x in J["cols"].items():
            r = rankdata(np.repeat(x[sel], w))
            for gt in fp.GTS:
                out[(s, f"rho_{gt}", m)] = fp._pearson(r, rg[gt])
    for s, (gen, imp) in J["auc"].items():
        wg = c[J["sa"][gen]].astype(np.float64)
        wi = c[J["sa"][imp]].astype(np.float64) * c[J["sb"][imp]]
        for m, x in J["cols"].items():
            out[(s, "auc", m)] = _auc(x[gen], wg, x[imp], wi) if wg.sum() > 0 and wi.sum() > 0 else np.nan
    for m, (sub, dl) in J["dlogs"].items():
        w = c[sub].astype(np.float64)
        out[("-", "dlogS", m)] = float((w * dl).sum() / w.sum())
    return out


def run_heldout(n_boot: int, workers: int) -> tuple[list, dict]:
    with np.load(bp_e3.HELDOUT_OPS / "scale_table.npz") as z:
        dom_of = {str(n).split("_GTready_")[0]: str(d) for n, d in zip(z["names"], z["domain"])}
    G = {}
    for gt, f in (("sr", "gt_sr.npz"), ("fr", "gt_frcal.npz")):
        with np.load(bp_e3.GT_SR_TRAIN.with_name(f), allow_pickle=True) as z:
            G[gt] = (np.asarray(z["D_orig"], np.float32), {str(n): k for k, n in enumerate(z["names"])})
    cal = fp.calibration()
    recs, info = [], {"embeddings_vs_calib_heldout": {}, "shift": {}}
    emb = {}
    for pre, _, _ in bp_e3.ARMS:
        p = E3 / "embed_heldout" / pre / "embeddings.npz"
        with np.load(p, allow_pickle=True) as z:
            emb[pre] = (np.asarray(z["Z"], np.float64), [str(x) for x in z["subjects"]],
                        np.asarray([str(x) for x in z["topologies"]]), Path(str(z["checkpoint"])))
        ref = fp.EV / "factorized" / "calib_heldout" / pre / "embeddings.npz"
        if ref.exists():
            Z, s, t, _ = emb[pre]
            with np.load(ref, allow_pickle=True) as z:
                rk = dict(zip(zip([str(x) for x in z["subjects"]], [str(x) for x in z["topologies"]]), np.asarray(z["Z"], np.float64)))
            mine = {(a, b): Z[k] for k, (a, b) in enumerate(zip(s, t)) if b != "crop"}
            info["embeddings_vs_calib_heldout"][pre] = {
                "n": len(mine), "keys_equal": sorted(mine) == sorted(rk),
                "max_abs_diff": float(max(np.abs(mine[k] - rk[k]).max() for k in mine)) if sorted(mine) == sorted(rk) else None}
    for dom in bp_e2_doms():
        recs_d, sh = heldout_domain(dom, emb, dom_of, G, cal, n_boot, workers)
        recs += recs_d
        info["shift"][dom] = sh
    return recs, info


def bp_e2_doms() -> tuple:
    return ("bfm", "ict", "gnm")                    # fact_calib.DOMS


def heldout_domain(dom: str, emb: dict, dom_of: dict, G: dict, cal: dict, n_boot: int, workers: int):
    global _J
    _, subj0, topo0, _ = next(iter(emb.values()))
    sel = np.flatnonzero([dom_of[s] == dom for s in subj0])
    keys0 = [(subj0[k], topo0[k]) for k in sel]
    subjects = sorted({s for s, _ in keys0})
    s2i = {s: i for i, s in enumerate(subjects)}
    sid = np.asarray([s2i[s] for s, _ in keys0])
    lab = np.asarray([t for _, t in keys0])
    i, j = np.triu_indices(len(keys0), 1)
    cr_i, cr_j = lab[i] == "crop", lab[j] == "crop"
    diff = sid[i] != sid[j]
    sets = {"without crop": np.flatnonzero(diff & ~cr_i & ~cr_j & (lab[i] != lab[j])),
            "col crop": np.flatnonzero(diff & (cr_i ^ cr_j))}
    same = ~diff
    auc = {"without crop": (np.flatnonzero(same & ~cr_i & ~cr_j), np.flatnonzero(diff & ~cr_i & ~cr_j)),
           "col crop": (np.flatnonzero(same & (cr_i ^ cr_j)), np.flatnonzero(diff & (cr_i ^ cr_j)))}
    gt = {}
    for g, (D, pos) in G.items():
        gi = np.asarray([pos[s] for s in np.asarray(subjects)[sid]])
        gt[g] = D[gi[i], gi[j]].astype(np.float64)
    cols, dlogs, shift = {}, {}, {}
    for pre, (Z, subj, topo, ckpt) in emb.items():
        pos = {(a, b): k for k, (a, b) in enumerate(zip(subj, topo))}
        Zd = Z[[pos[k] for k in keys0]]
        dists = DIST["ctrlfr" if pre.startswith("ctrlfr") else "factorized"]
        for d, M in fp.distances(Zd, i, j, ckpt, cal.get(pre)).items():
            if d in dists:
                cols[f"{pre}|{d}"] = M
        X = Zd if pre.startswith("ctrlfr") else Zd[:, 1:]
        nc = [t for t in bp_e3.TOPOLOGIES if t != "crop"]
        P = {(s, t): Zd_k for s, t, Zd_k in zip(sid, lab, range(len(keys0)))}
        r = {"same_subject_crop_vs_nocrop": float(np.mean([np.linalg.norm(X[P[(s, "crop")]] - X[P[(s, t)]])
                                                           for s in range(len(subjects)) for t in nc])),
             "same_subject_nocrop": float(np.mean([np.linalg.norm(X[P[(s, a)]] - X[P[(s, b)]]) for s in range(len(subjects))
                                                   for k, a in enumerate(nc) for b in nc[k + 1:]])),
             "different_subjects_original_median": float(np.median(
                 np.linalg.norm(X[[P[(s, "original")] for s in range(len(subjects))]][:, None] -
                                X[[P[(s, "original")] for s in range(len(subjects))]][None], axis=-1)[
                     np.triu_indices(len(subjects), 1)]))}
        if not pre.startswith("ctrlfr"):
            ls = np.asarray([[Zd[P[(s, t)], 0] for t in nc] for s in range(len(subjects))]).mean(1)
            lc = np.asarray([Zd[P[(s, "crop")], 0] for s in range(len(subjects))])
            dlogs[pre] = (np.arange(len(subjects)), lc - ls)
            r.update(dlogS_crop_mean=float((lc - ls).mean()), dlogS_crop_sd=float((lc - ls).std()),
                     logS_sd_between_subjects=float(ls.std()))
        shift[pre] = r
    rng = np.random.default_rng(1234)
    counts = [np.ones(len(subjects), dtype=np.int64)] + \
        [np.bincount(rng.integers(0, len(subjects), len(subjects)), minlength=len(subjects)) for _ in range(n_boot)]
    _J = {"counts": counts, "sa": sid[i], "sb": sid[j], "sets": sets, "auc": auc, "gt": gt, "cols": cols, "dlogs": dlogs}
    with mp.get_context("fork").Pool(workers) as pool:
        reps = pool.map(_rep_heldout, range(len(counts)), chunksize=4)
    V = {key: np.array([r[key] for r in reps]) for key in reps[0]}
    recs = []

    def add(s, meas, m, x):
        b = x[1:][np.isfinite(x[1:])]
        lo, hi = np.percentile(b, [2.5, 97.5]) if len(b) else (np.nan, np.nan)
        recs.append({"domain": dom, "set": s, "measure": meas, "method": m, "label": _AL.get(m, m), "point": x[0],
                     "ci_low": lo, "ci_high": hi, "p_le0": float((b <= 0).mean()) if len(b) else np.nan,
                     "n_pairs": int(len(sets[s])) if s in sets else len(subjects)})

    for m in cols:
        for meas in ("rho_fr", "rho_sr", "auc"):
            a, b = V[("without crop", meas, m)], V[("col crop", meas, m)]
            add("without crop", meas, m, a)
            add("col crop", meas, m, b)
            add("col crop - without crop", meas, m, b - a)
    for m in dlogs:
        add("-", "dlogS", m, V[("-", "dlogS", m)])
    print(f"[bp-e3-heldout] {dom}: {len(subjects)} subjects, {len(sets['without crop'])} pairs without crop, "
          f"{len(sets['col crop'])} with crop", flush=True)
    return recs, shift


# ------------------------------------------------------------------------------------------- markdown

def fmt(p, lo, hi, sign=False) -> str:
    return bpp.fmt(p, lo, hi, sign)


def _pair(x) -> str:
    """Ordered topology pair "a|b" as "a -> b" (the "|" breaks the markdown tables)."""
    return str(x).replace("|", " -> ")


def counts_of(P: pd.DataFrame, view: str, group: str, gt: str, fam: str, arms: tuple) -> str:
    x = P[(P["domain"] == view) & (P["group"] == group) & (P["gt"] == gt) & (P["family"] == fam)]
    x = x[x["column"].map(lambda c: c.split("@")[0] + "|" + c.split("|")[1] if "@" in c else c).isin(arms)]
    return f"{int((x.d_ci_low > 0).sum())} / {int((x.d_ci_high < 0).sum())} / " \
           f"{int(((x.d_ci_low <= 0) & (x.d_ci_high >= 0)).sum())}"


def recovery(P: pd.DataFrame, view: str, gt: str, arm: str, m: str) -> dict:
    """Recovery F and reading of sect. 1 per (view, declared arm, region, GT)."""
    def val(group, col):
        r = P[(P["domain"] == view) & (P["group"] == group) & (P["gt"] == gt) & (P["kind"] == "rho") &
              (P["column"] == col) & (P["ref"] == "-")]
        return r.iloc[0] if len(r) else None
    pre, _, d = arm.partition("|")
    am = f"{pre}@{m}|{d}"
    a_full, c_full, c_reg = val("without crop", arm), val("rows with crop", arm), val("rows with crop", am)
    d3 = P[(P["domain"] == view) & (P["group"] == "rows with crop") & (P["gt"] == gt) & (P["column"] == am) &
           (P["ref"] == arm)]
    d3c = P[(P["domain"] == view) & (P["group"] == "media crop 5 coppie") & (P["gt"] == gt) & (P["column"] == am) &
            (P["ref"] == arm)]
    if a_full is None or c_full is None or c_reg is None or not len(d3):
        return {}
    gap = a_full.point - c_full.point
    F = (c_reg.point - c_full.point) / gap if gap >= 0.05 else np.nan
    d3 = d3.iloc[0]
    if not np.isfinite(F):
        read = "drop < 0.05"
    elif d3.d_ci_low > 0 and F >= 0.5:
        read = "support dependence"
    elif not d3.d_ci_low > 0 or F < 0.25:
        read = "descriptor limit"
    else:
        read = "mixed"
    return {"a": a_full.point, "c": c_full.point, "c_reg": c_reg.point, "F": F, "d3": d3, "d3c": d3c.iloc[0] if len(d3c) else None,
            "read": read}


def results_e3() -> list:
    """Sections of amendment 3 at the end of results.md."""
    sha = OUT / "PROTOCOL_amendment_3.sha256"
    sha = sha.read_text().split()[0] if sha.exists() else "?"
    c = json.loads((OUT / "controls_e3.json").read_text())
    md = ["# Amendment 3 (POST HOC): arms on the region of B, crop on the synthetic held-out set", "",
          f"Protocol `PROTOCOL_amendment_3.md` (sha256 `{sha}`), written after the numbers of amendment 2. Numbers in "
          "`paired_e3.csv`, `spearman_e3.csv`, `heldout_e3.csv`, `controls_e3.json`, `e3/crop_stats.json`.", ""]
    st = json.loads((E3 / "crop_stats.json").read_text())
    md += ["## Crop to the region of B (diagnostics, without GT)", "",
           "Coverage of the region = area fraction of the region of B (placed on every mesh) present in the mesh "
           "with the voting rule of `bp.region`; area kept = area of the crop / area of the mesh; crop / original = "
           "log(sqrt(area crop) / sqrt(area original)) per subject, median [IQR], before and after the crop.", "",
           "| view | region | failed | coverage: crop median (p5) | other topologies median | area kept crop / "
           "original | crop / original before | after |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for key, r in st.items():
        v, m = key.split("|")
        bt = r["by_topology"]
        oth = [bt[t]["coverage_median"] for t in bp_e3.TOPOLOGIES if t != "crop"]
        b, a = r["log_sqrt_area_crop_over_original_before"], r["log_sqrt_area_crop_over_original_after"]
        md.append(f"| {v} | {_MR[m]} ({r['n_region_vertices']} vertices) | {len(r['failed'])} | "
                  f"{bt['crop']['coverage_median']:.3f} ({bt['crop']['coverage_p5']:.3f}) | {min(oth):.3f}-{max(oth):.3f} | "
                  f"{bt['crop']['area_kept_median']:.2f} / {bt['original']['area_kept_median']:.2f} | "
                  f"{b['median']:+.3f} [{b['q25']:+.3f}, {b['q75']:+.3f}] | {a['median']:+.3f} [{a['q25']:+.3f}, {a['q75']:+.3f}] |")
    if (OUT / "topo_pairs_e3.csv").exists():
        T = pd.read_csv(OUT / "topo_pairs_e3.csv")
        md += ["", "## Spearman within the topology pairs without crop (sect. 6, descriptive, not blind)", "",
               "Arms on the whole input. Mean over the 20 ordered pairs of different topologies without crop (rows of "
               "all_cross, 4,950 per pair) and over the 5 same-topology pairs (rows built on the same subject "
               "pairs); 95% CI over subjects with the all_cross seed; min and max = point estimates across the pairs. Declared "
               "reading in bold (cal. d_F and ctrlfr with FR, d_P and ctrlfr with SR). Point estimates of the internal review "
               "declared before the computation: " + "; ".join(f"{v} {_AL[m]} FR {a:.3f} [{lo:.3f}, {hi:.3f}], same "
                                                            f"topology {s:.3f}" for (v, m), (a, lo, hi, s) in AUDIT_TOPO.items()) + ".", "",
               "| view | arm | GT | mean 20 without crop | min (pair) | max (pair) | mean 5 same topology | min | "
               "max | 20 - 5 |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for v in TOPO_VIEWS:
            for m in TOPO_ARMS:
                for gt in fp.GTS:
                    y = T[(T["domain"] == v) & (T["method"] == m) & (T["gt"] == gt)]
                    if y.empty:
                        continue
                    a, s, d = (y[y["quantity"] == q].iloc[0] for q in ("mean 20 without crop", "mean 5 same topology",
                                                                         "differenza 20 - 5"))
                    decl = m in DECLARED[gt]
                    b0, b1 = ("**", "**") if decl else ("", "")
                    md.append(f"| {v} | {_AL[m]} | {gt.upper()} | {b0}{fmt(a.point, a.ci_low, a.ci_high)}{b1} | "
                              f"{a['min']:.3f} ({_pair(a.min_pair)}) | {a['max']:.3f} ({_pair(a.max_pair)}) | "
                              f"{b0}{fmt(s.point, s.ci_low, s.ci_high)}{b1} | {s['min']:.3f} ({_pair(s.min_pair)}) | "
                              f"{s['max']:.3f} ({_pair(s.max_pair)}) | {fmt(d.point, d.ci_low, d.ci_high, True)} |")
    if not (OUT / "paired_e3.csv").exists():
        return md
    P = pd.read_csv(OUT / "paired_e3.csv")
    md += ["", "## Recovery of the arms on the rows with crop (criteria of sect. 1)", "",
           "rho without crop and rows with crop of the whole arm, rows with crop of the arm on the region; F = recovered "
           "fraction of the drop; D3 = arm on the region - whole arm (rows with crop; mean within the 5 "
           "pairs with crop). Note (internal review of amendment 3): at equal region rows with crop and without crop coincide "
           "(from -0.070 to +0.045 with FR), so F only measures the cost or the gain of the crop on the rows without crop and "
           "the readings of this table are mechanical; the correct reading is at the top, in the section of amendment 3.",
           "",
           "| view | GT | arm | region | rho without crop | rho with crop | with crop on the region | F | D3 rows with crop | "
           "D3 mean crop 5 | reading |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for v in bp_e3.CROP_VIEWS:
        for gt in fp.GTS:
            for arm in DECLARED[gt] + C3M[gt]:
                for m in MODELS_R:
                    r = recovery(P, v, gt, arm, m)
                    if not r:
                        continue
                    d3, d3c = r["d3"], r["d3c"]
                    md.append(f"| {v} | {gt.upper()} | {_AL[arm]} | {_MR[m]} | {r['a']:.3f} | {r['c']:.3f} | {r['c_reg']:.3f} | "
                              f"{r['F']:.2f} | {fmt(d3.delta, d3.d_ci_low, d3.d_ci_high, True)} | " +
                              (fmt(d3c.delta, d3c.d_ci_low, d3c.d_ci_high, True) if d3c is not None else "-") +
                              f" | {r['read'] if arm in DECLARED[gt] else r['read'] + ' (C3M, descriptive)'} |")
    md += ["", "## Counts of the declared deltas (in favour / against / unresolved)", "",
           "D1 = arm on the region of m - B of m (24 per GT); D2 = arm on the region - geometric baselines (24); "
           "whole D2 = arm on the whole input - geometric baselines (12); D3 = arm on the region - whole "
           "arm (8).", "",
           "| view | group | GT | D1 | D2 | whole D2 | D3 |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for v in bp_e3.CROP_VIEWS:
        for grp in GROUPS:
            for gt in fp.GTS:
                if P[(P["domain"] == v) & (P["group"] == grp)].empty:
                    continue
                md.append(f"| {v} | {grp} | {gt.upper()} | " + " | ".join(
                    counts_of(P, v, grp, gt, f, DECLARED[gt]) for f in ("D1", "D2", "D2 intero", "D3")) + " |")
    for v in bp_e3.CROP_VIEWS:
        x = P[(P["domain"] == v) & (P["ref"] == "-")]
        if x.empty:
            continue
        rows = [a for gt in fp.GTS for a in DECLARED[gt] + C3M[gt]]
        rows = list(dict.fromkeys(rows))
        cols = [r for a in rows for r in [a] + [f"{a.split('|')[0]}@{m}|{a.split('|')[1]}" for m in MODELS_R]] + VB + list(GEO)
        md += ["", f"## {v}: Spearman with the GT per group (rho, 95% CI; {int(x[x['group'] == 'all_cross']['n_rows'].iloc[0])} "
                   f"all_cross rows, seed {int(x['seed'].iloc[0])})", ""]
        for gt in fp.GTS:
            md += [f"GT {gt.upper()}:", "", "| method | " + " | ".join(GROUPS) + " |", "| --- |" + " --- |" * len(GROUPS)]
            for col in cols:
                y = x[(x["column"] == col) & (x["gt"] == gt) & (x["kind"] == "rho")]
                if y.empty:
                    continue
                cells = []
                for grp in GROUPS:
                    r = y[y["group"] == grp]
                    cells.append(fmt(r.iloc[0].point, r.iloc[0].ci_low, r.iloc[0].ci_high) if len(r) else "-")
                md.append(f"| {label(col)} | " + " | ".join(cells) + " |")
            md.append("")
        for grp in ("rows with crop", "media crop 5 coppie", "without crop"):
            md += [f"Paired deltas, {grp} (arm on the region of m - competitor; 95% CI, P(delta <= 0)):", ""]
            for gt in fp.GTS:
                arms = DECLARED[gt]
                md += [f"GT {gt.upper()}:", "", "| competitor | " + " | ".join(_AL[a] for a in arms) + " |",
                       "| --- |" + " --- |" * len(arms)]
                for m in MODELS_R:
                    for ref in [f"{m}_vb_{d}" for d in ("coef", "fr", "sr")] + list(GEO) + ["intero"]:
                        cells = []
                        for a in arms:
                            pre, _, d = a.partition("|")
                            rr = a if ref == "intero" else ref
                            y = P[(P["domain"] == v) & (P["group"] == grp) & (P["gt"] == gt) &
                                  (P["column"] == f"{pre}@{m}|{d}") & (P["ref"] == rr)]
                            cells.append(fmt(y.iloc[0].delta, y.iloc[0].d_ci_low, y.iloc[0].d_ci_high, True) +
                                         f", P {y.iloc[0].p_le0:.3f}" if len(y) else "-")
                        if any(cl != "-" for cl in cells):
                            name = "whole arm" if ref == "intero" else label(ref)
                            md.append(f"| {name} (@ {_MR[m]}) | " + " | ".join(cells) + " |")
                md.append("")
    if (OUT / "heldout_e3.csv").exists():
        H = pd.read_csv(OUT / "heldout_e3.csv")
        md += ["", "## Experiment 2: crop on the synthetic held-out set of the training", "",
               "Per domain, pairs of different subjects: without crop (different labels, both without crop) and with crop "
               "(one side crop); Spearman with calibrated GT-FR (`gt_frcal`) and GT-SR (`gt_sr`); verification AUC (genuine = "
               "same subject). BFM: FR is not read (size of the REMESH originals aligned by similarity).", "",
               "| domain | method | measure | without crop | with crop | with crop - without crop |",
               "| --- | --- | --- | --- | --- | --- |"]
        for dom in bp_e2_doms():
            for m in sorted(set(H[H["domain"] == dom]["method"])):
                for meas in ("rho_fr", "rho_sr", "auc"):
                    y = H[(H["domain"] == dom) & (H["method"] == m) & (H["measure"] == meas)]
                    if y.empty:
                        continue
                    g = {s: y[y["set"] == s].iloc[0] for s in ("without crop", "col crop", "col crop - without crop")}
                    md.append(f"| {dom} | {_AL.get(m, m)} | {meas} | {fmt(g['without crop'].point, g['without crop'].ci_low, g['without crop'].ci_high)} | "
                              f"{fmt(g['col crop'].point, g['col crop'].ci_low, g['col crop'].ci_high)} | "
                              f"{fmt(g['col crop - without crop'].point, g['col crop - without crop'].ci_low, g['col crop - without crop'].ci_high, True)} |")
        sh = c.get("heldout", {}).get("shift", {})
        md += ["", "Shift of the crop (held-out): d log S = log S(crop) - mean of the 5 without crop (mean [95% CI over "
                   "subjects], sd), sd of log S across subjects; distances in the embedding (||u|| or ||z||).", "",
               "| domain | arm | d log S | sd | sd across subjects | d log S / sd across subjects | same subj. crop | "
               "same subj. without crop | different subjects |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for dom, arms in sh.items():
            for a, r in arms.items():
                y = H[(H["domain"] == dom) & (H["method"] == a) & (H["measure"] == "dlogS")]
                ds = fmt(y.iloc[0].point, y.iloc[0].ci_low, y.iloc[0].ci_high, True) if len(y) else "-"
                if "dlogS_crop_mean" in r:
                    md.append(f"| {dom} | {a} | {ds} | {r['dlogS_crop_sd']:.4f} | {r['logS_sd_between_subjects']:.4f} | "
                              f"{r['dlogS_crop_mean'] / r['logS_sd_between_subjects']:+.2f} | {r['same_subject_crop_vs_nocrop']:.3f} | "
                              f"{r['same_subject_nocrop']:.3f} | {r['different_subjects_original_median']:.3f} |")
                else:
                    md.append(f"| {dom} | {a} | - | - | - | - | {r['same_subject_crop_vs_nocrop']:.3f} | "
                              f"{r['same_subject_nocrop']:.3f} | {r['different_subjects_original_median']:.3f} |")
    md += ["", "## Checks of amendment 3", "", "```", json.dumps(c, indent=1, default=str), "```", ""]
    return md


# ----------------------------------------------------------------------------------------------- main

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("step", choices=("paired", "heldout", "topo", "summary"))
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--views", default=",".join(bp_e3.CROP_VIEWS))
    a = p.parse_args()
    fp.VIEWS["faceverse_neutral"] = ("fvn", "mesh_pair_nocrop")
    fp.FORM_DIR["fvn"] = os.path.relpath(bpp.NEUTRAL_EMB, fp.EVAL)
    fp.BASELINES.update(bpe2.LABEL)
    cpath = OUT / "controls_e3.json"
    ctrl = json.loads(cpath.read_text()) if cpath.exists() else {}
    if a.step == "paired":
        recs, info = [], {}
        for view in a.views.split(","):
            r, info[view] = run_view(view, a.n_boot, a.workers)
            recs += r
        P = pd.DataFrame(recs)
        P.to_csv(OUT / "paired_e3.csv", index=False)
        P[P["ref"] == "-"].to_csv(OUT / "spearman_e3.csv", index=False)
        ctrl.update(paired=info, paired_e2_values=control_e2(P), chain=control_chain(), counts_e2=counts_e2(),
                    region=json.loads((E3 / "check_region.json").read_text()))
        print(json.dumps({k: ctrl[k] for k in ("paired_e2_values", "chain", "region")}, indent=1), flush=True)
    elif a.step == "topo":
        recs, info = [], {}
        for view in TOPO_VIEWS:
            r, info[view] = run_topo(view, a.n_boot, a.workers)
            recs += r
        pd.DataFrame(recs).to_csv(OUT / "topo_pairs_e3.csv", index=False)
        ctrl["topo"] = info
    elif a.step == "heldout":
        recs, info = run_heldout(a.n_boot, a.workers)
        pd.DataFrame(recs).to_csv(OUT / "heldout_e3.csv", index=False)
        ctrl["heldout"] = info
        print(json.dumps(info["embeddings_vs_calib_heldout"], indent=1), flush=True)
    cpath.write_text(json.dumps(ctrl, indent=1, default=str) + "\n")
    bpp.write_results(pd.read_csv(OUT / "paired.csv"), *json.loads((OUT / "controls.json").read_text()).values())


if __name__ == "__main__":
    main()
