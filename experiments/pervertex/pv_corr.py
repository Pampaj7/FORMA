#!/usr/bin/env python3
"""Per-vertex CORRESPONDENCE error (POST HOC, DESCRIPTIVE; item j of 29/10) and comparison with C2.

    v3_work/unified_gt/run.sh experiments/pervertex/pv_corr.py --workers 32    (pv.sbatch, corr step; READS THE GT, Ava-256 too)
    v3_work/unified_gt/run.sh experiments/pervertex/pv_corr.py --report        (only results.md and .tex from the csv files)

Per mesh, on the 1,478 canonical points of the FR region: e_k = ||â^c_k - a^c_k|| (mm), with a^c = FR configuration
of the truth (``cgt.Canon.rigid_robust`` towards mu, area weights, no scale; centred on the weighted centroid) and â^c
the method's configuration in the same frame. Distance from the true CORRESPONDING point (same index k), not from the
surface. ``corr_mean`` = mean_k e_k (statistic of item j), ``corr_wmean`` = Σ W_k e_k (FR area weights);
``rms``, ``vmed``, ``shape`` = ``pv_eval.mesh_metrics`` (``shape`` is the "shape-only error" of C2). Then the weighted
per-mesh median and the 95% percentile CI with the per-subject replicates of ``pv_eval.counts`` (1000, seed 1234), as
in ``pv_eval.add_mesh``. Ratio to "size only" (exp(s) z̄ of the same encoder) replicate by replicate, same meshes.

Methods: ``linear`` (linear decoder), ``linear_snap`` and ``linear_snap_smooth`` (``pv_snap.snap_methods``, unchanged),
``size_only``; GNM and FLAME 2023 fits read directly: vb_beta of ``fit_e1.npz``, FULL identity mesh of the model
(``ma_fits.full_model``) on the 1,478 points with ``Space.linear``, ``Canon.to_F``, ``rigid_robust``: the chain of
``ma_fits.canonical`` (checked against ``pv_eval.fit_configs``). Sets: ``nocrop`` (5 variants, the meshes of C2) and
``original``. Domains: HIFI3D, FaceScape, FV neutral, Ava-256 (descriptive). FaMoS excluded (results.md).
Controls: ``rms``/``vmed``/``shape`` rows against ``snap/mesh.csv``; distance of the true points from the surface of each
mesh (``gt_on_mesh.csv``). Outputs in ``experiments/runs/evidence/posthoc/pervertex/corr_error/``; per-mesh values outside git
(``experiments/runs/pervertex/corr_error/mesh_values.csv.gz``). No writes under ``experiments/runs/evidence/ava256_conf``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

THIS = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS))

import pv_eval as pe  # noqa: E402  (truth, embeddings, statistics)
import pv_snap as ps  # noqa: E402  (snap and snap + smoothing)

pt = pe.pt
OUT, RUNS = pe.OUT / "corr_error", pe.RUNS / "corr_error"
DOMS = ("hifi3d", "facescape", "faceverse_neutral", "ava256")
MODELS = ("compact", "open")
DEC_M = ("linear", "linear_snap", "linear_snap_smooth", "size_only")
STATS = ("corr_mean", "corr_wmean", "rms", "vmed", "shape")
SETS = {"nocrop": None, "original": "original"}
LAB = {"linear": "linear", "linear_snap": "+ snap", "linear_snap_smooth": "+ snap + smooth", "size_only": "size only",
       "fit_gnm": "GNM fit", "fit_flame2023": "FLAME 2023 fit"}
MOD = {"compact": "Compact s1", "open": "Open", "-": "-"}
# English labels of the .tex rows (as in the paper)
TEX_LAB = {"linear": "{}, linear decoder", "linear_snap": "+ snap", "linear_snap_smooth": "+ snap + smooth",
           "size_only": "size only", "fit_gnm": "GNM fit, direct", "fit_flame2023": "FLAME 2023 fit, direct"}
TEX_MOD = {"compact": "Compact", "open": "Open"}


# ------------------------------------------------------------------------------------------------ fit

def fit_canonical(dom: str, keys: list, cn) -> dict:
    """{fit: a^c (n, 1478, 3)} with the chain of ``ma_fits.canonical`` (NaN where vb_beta is missing or not finite)."""
    sys.path.insert(0, str(pe.REPO / "experiments/mm_agreement"))
    import ma_fits as mf
    out = {}
    for m in pe.FITS:
        root = pe.AVA_FITS if dom == "ava256" else pe.EV / "baselines_param" / dom
        with np.load(root / m / "fit_e1.npz", allow_pickle=True) as z:
            beta = {(str(s), str(t)): np.asarray(b, np.float64) for s, t, b in zip(z["subjects"], z["topologies"], z["vb_beta"])}
        B = np.stack([beta.get(k, np.full(len(next(iter(beta.values()))), np.nan)) for k in keys])
        ok = np.isfinite(B).all(1)
        fmod = mf.full_model(m)
        M0, Bm = cn.sp.linear(fmod["dom"], {"V": fmod["V"], "basis": fmod["B"]})
        a = cn.rigid_robust(cn.to_F(fmod["dom"], M0[None] + np.einsum("nk,kvd->nvd", B[ok], Bm)))["a"]
        Ac = np.full((len(keys), len(pt.weights()), 3), np.nan)
        Ac[ok] = a - cn.centroid(a)[:, None]
        out[m] = Ac
    return out


# ------------------------------------------------------------------------------------- true points on the mesh

def _gt_dist(task) -> np.ndarray:
    from ugt import Surface
    dom, key, P = task
    V, F = pe._mesh_mm(dom, key)
    return Surface(V, F).closest(P)["dist"]


# ------------------------------------------------------------------------------------------------ domain

def domain(dom: str, decs: dict, ck: dict, cn, workers: int, ctrl: dict) -> tuple[list, pd.DataFrame, list]:
    import multiprocessing as mp
    t0 = time.time()
    T = pe.truth(dom, cn, ctrl)
    emb = {m: pe.embeddings(m, dom) for m in MODELS}
    for m in MODELS:
        if Path(emb[m][1]).resolve() != ck[m]:
            raise SystemExit(f"{dom} {m}: embedding with checkpoint {emb[m][1]}, expected {ck[m]}")
    # the keys of pv_eval.evaluate_domain (crops included: the snap realigns as a block, as in pv_snap)
    keys = [k for k in sorted(set.intersection(*[set(emb[m][0]) for m in MODELS])) if k[0] in T]
    if len({k[0] for k in keys}) != len(T):
        raise SystemExit(f"{dom}: embeddings for {len({k[0] for k in keys})} subjects out of {len(T)}")
    subjects = sorted(T)
    s2i = {s: i for i, s in enumerate(subjects)}
    subj = np.asarray([s2i[k[0]] for k in keys])
    topo = np.asarray([k[1] for k in keys])
    Ac = np.stack([T[k[0]]["a"] - T[k[0]]["c"] for k in keys])
    S = np.asarray([T[k[0]]["S"] for k in keys])
    Wm = pe.counts(len(subjects))[:, subj]
    W = pt.weights()
    X = ps.snap_methods(dom, keys, T, np.zeros((0, 3), np.int64), emb, decs, cn, workers, ctrl, {})
    meth = {}
    for m in MODELS:
        Z = np.stack([emb[m][0][k] for k in keys])
        zb = decs[m]["zbar"]
        Zh = pt.norm_cfg(decs[m]["linear"].raw(Z))
        meth[(m, "linear")] = (np.exp(Z[:, 0])[:, None, None] * Zh, Zh)
        meth[(m, "linear_snap")] = X[m]["linear_snap"]
        meth[(m, "linear_snap_smooth")] = X[m]["linear_snap_smooth"]
        meth[(m, "size_only")] = (pt.size_only(zb, Z), np.broadcast_to(zb[None], Ac.shape))
    FC, FM = pe.fit_configs(dom, keys, ctrl), fit_canonical(dom, keys, cn)
    for f in pe.FITS:
        Af = FM[f]
        ctrl[f"{dom}_fit_{f}_ma_fits_vs_pv_eval_max_abs_mm"] = float(np.nanmax(np.abs(Af - FC[f][0])))
        Sf = np.sqrt(np.einsum("v,nv->n", W, (Af ** 2).sum(-1)))
        meth[("-", f"fit_{f}")] = (Af, Af / Sf[:, None, None])
        meth[("-", f"fit_{f}|pv_eval")] = (FC[f][0], FC[f][0] / FC[f][1][:, None, None])   # check only
    # per-mesh values
    vals = {}
    for (m, me), (Ah, Zh) in meth.items():
        e = np.linalg.norm(Ah - Ac, axis=-1)
        M = pe.mesh_metrics(Ah, Zh, Ac, S)
        vals[(m, me)] = {"corr_mean": e.mean(1), "corr_wmean": e @ W, "rms": M["rms"], "vmed": M["vmed"], "shape": M["shape"]}
    rows = []
    for sname, t in SETS.items():
        base_sel = (topo != "crop") if t is None else (topo == t)
        for (m, me), v in vals.items():
            sel = base_sel & np.isfinite(v["rms"])
            for b in (MODELS if m == "-" else (m,)):
                r = {"dominio": dom, "modello": m, "metodo": me, "insieme": sname, "base": b, "n_mesh": int(sel.sum()),
                     "n_soggetti": int(len(np.unique(subj[sel])))}
                bv = vals[(b, "size_only")]
                for k in STATS:
                    r[k], r[f"{k}_lo"], r[f"{k}_hi"] = pe.med_ci(v[k][sel], Wm[:, sel])
                    q = pe.wmed_rep(v[k][sel], Wm[:, sel]) / pe.wmed_rep(bv[k][sel], Wm[:, sel])
                    r[f"ratio_{k}"], r[f"ratio_{k}_lo"], r[f"ratio_{k}_hi"] = (
                        float(q[0]), float(np.percentile(q[1:], 2.5)), float(np.percentile(q[1:], 97.5)))
                rows.append(r)
    pm = pd.DataFrame([{"dominio": dom, "subject": k[0], "topology": k[1], "modello": m, "metodo": me,
                        **{s: float(v[s][i]) for s in STATS}}
                       for (m, me), v in vals.items() if "|" not in me for i, k in enumerate(keys) if k[1] != "crop"])
    # true points against the surface of each mesh (same mm frame as pv_snap and the ICP baseline)
    nc = [i for i, k in enumerate(keys) if k[1] != "crop"]
    with mp.get_context("fork").Pool(workers) as pool:
        D = pool.map(_gt_dist, [(dom, keys[i], T[keys[i][0]]["P_mm"]) for i in nc], chunksize=4)
    gt = []
    for t in sorted(set(topo[nc])):
        d = [D[j] for j, i in enumerate(nc) if topo[i] == t]
        gt.append({"dominio": dom, "topology": t, "n_mesh": len(d),
                   "mediana_della_media_mm": float(np.median([x.mean() for x in d])),
                   "mediana_della_mediana_mm": float(np.median([np.median(x) for x in d])),
                   "max_del_p95_mm": float(max(np.percentile(x, 95) for x in d)),
                   "max_mm": float(max(x.max() for x in d)),
                   "quota_points_oltre_1mm": float(np.mean(np.concatenate(d) > 1.0))})
    print(f"[pv-corr] {dom}: {len(keys)} meshes in {time.time() - t0:.0f}s", flush=True)
    return rows, pm, gt


def same_as_snap(df: pd.DataFrame) -> dict:
    """Maximum deviation of rms, vmed, shape (and CI) from the nocrop rows of ``snap/mesh.csv`` (fits: pv_eval construction)."""
    old = pd.read_csv(ps.OUT / "mesh.csv")
    new = df[(df["insieme"] == "nocrop") & ((df["modello"] != "-") | df["metodo"].str.endswith("|pv_eval"))].copy()
    new = new.drop_duplicates(["dominio", "modello", "metodo"])
    new["metodo"] = new["metodo"].str.replace("|pv_eval", "", regex=False)
    j = new.merge(old[old["insieme"] == "nocrop"], on=["dominio", "modello", "metodo"], suffixes=("", "_old"))
    cols = [f"{k}{s}" for k in ("rms", "vmed", "shape") for s in ("", "_lo", "_hi")] + ["n_mesh"]
    return {"rows_compared": len(j), "rows_expected": len(new),
            "max_abs_diff": float(max(np.abs(j[c] - j[f"{c}_old"]).max() for c in cols))}


def criteria_check(df: pd.DataFrame) -> dict:
    """shape_ratio of ``criteria.json`` (linear) and ``snap/criteria.json`` against the recomputed ratio_shape."""
    crit = {"linear": json.loads((pe.OUT / "criteria.json").read_text())}
    crit.update(json.loads((ps.OUT / "criteria.json").read_text()))
    d = df[(df["insieme"] == "nocrop") & (df["modello"] != "-")].set_index(["dominio", "modello", "metodo"])
    diff = [abs(v["shape_ratio"] - d.loc[(dom, m, me), "ratio_shape"]) for me, cm in crit.items() for m, c in cm.items()
            for dom, v in c["domains"].items() if dom in set(df["dominio"])]
    return {"n": len(diff), "max_abs_diff": float(max(diff))}


# ------------------------------------------------------------------------------------------------ report

def _c(r, k, nd=2) -> str:
    return f"{r[k]:.{nd}f} [{r[f'{k}_lo']:.{nd}f}, {r[f'{k}_hi']:.{nd}f}]"


def _tex(r, k, nd=2) -> str:
    return f"\\ci{{{r[k]:.{nd}f}}}{{{r[f'{k}_lo']:.{nd}f}}}{{{r[f'{k}_hi']:.{nd}f}}}"


def main_rows(df: pd.DataFrame, sname: str, en: bool = False) -> list:
    """(label, {domain: row}) in table order; fits with the ratio against Compact and against Open. ``en``:
    English labels of the .tex."""
    d = df[(df["insieme"] == sname) & ~df["metodo"].str.contains("|", regex=False)]
    out = []
    for m in MODELS:
        for me in DEC_M:
            g = d[(d["modello"] == m) & (d["metodo"] == me)]
            lab = TEX_LAB[me].format(TEX_MOD[m]) if en else f"{MOD[m]} {LAB[me]}"
            out.append((lab, {r["dominio"]: r for _, r in g.iterrows()}))
    for f in pe.FITS:
        for b in MODELS:
            g = d[(d["metodo"] == f"fit_{f}") & (d["base"] == b)]
            lab = (f"{TEX_LAB['fit_' + f]} (ratio vs {TEX_MOD[b]} size only)" if en else
                   f"{LAB['fit_' + f]} (ratio vs {MOD[b]} size only)")
            out.append((lab, {r["dominio"]: r for _, r in g.iterrows()}))
    return out


def report() -> None:
    df = pd.read_csv(OUT / "corr_error.csv")
    gt = pd.read_csv(OUT / "gt_on_mesh.csv")
    ctrl = json.loads((OUT / "controls.json").read_text())
    NAME = pe.NAME
    L = ["# Per-vertex correspondence error and comparison with C2 (item j, 29/10)", "",
         "**POST HOC, DESCRIPTIVE.** Generated by `experiments/pervertex/pv_corr.py` (definitions in the docstring); numbers in "
         "`corr_error.csv`, `gt_on_mesh.csv`, `controls.json`; per-mesh values in `experiments/runs/pervertex/corr_error/"
         "mesh_values.csv.gz` (outside git). Existing linear decoders, snap and fits (no training, no "
         f"selection). Ava-256 descriptive ONLY. Per-mesh median, 95% percentile CI, {pe.N_BOOT} per-subject replicates "
         f"(seed {pe.BOOT_SEED}, `pv_eval.counts`); ratio = median of the method / median of size only of the same encoder "
         "on the same meshes, replicate by replicate.", "",
         "## Definitions", "",
         "- `corr_mean` (statistic of item j) = mean over the 1,478 points of ||â^c_k - a^c_k|| (mm), a^c = FR truth "
         "(robust rigid towards mu, no scale, centred), â^c = method in the same frame: distance from the true "
         "corresponding point (same k). `corr_wmean` = the same mean, area-weighted (FR weights W).",
         "- `rms` = sqrt(Σ W ||â^c - a^c||²) (mm, with the method's size): `pv_eval.py:341`.",
         "- `shape` (C2) = S_ref sqrt(Σ W ||ẑ - z||²), z = a^c / S_ref, ẑ = method configuration at centroid size 1 "
         "(`pv_eval.py:340-342`): the size error is REMOVED (ẑ and z both have size 1, then multiplied by the "
         "TRUE size S_ref).", "",
         "## True correspondences (facts, with source)", "",
         "- **HIFI3D, FV neutral:** 3DMM weights of the identity -> M0 + B w on the 1,478 points with the barycentric map of the "
         "unified space (`Space.linear`, `v3_work/unified_gt/make_eval_gt.py:74-77`); **FaceScape:** bilinear basis + "
         "`vidx/bary_facescape` (`make_eval_gt.py:87-92`); called from `cgt.native_points` (`v3_work/canonical_gt/cgt.py:"
         "380-383`), then mm frame and robust rigid (`pv_eval.py:122-126, 152-161`).",
         "- **Variants:** ONE truth per identity (`pv_eval.py:369`, index `k[0]` = subject): remesh (2 smoothing + "
         "decimation 0.7x), noisy (noise 0.003 x diagonal), down8k/up60k (`experiments/zs3dmm/make_zs_topologies.py:7-12`) "
         "inherit the points of the original. No per-vertex correspondence tracked through remesh, decimation or "
         "noise: for the variants the truth is the physical point on the original surface. Its distance from the surface "
         "of the variant: table \"True points against the surface\" (measured). This is why the set "
         "`original` is also reported.",
         "- **Ava-256:** `V_neutral` in the registered topology, map `vidx/bary_unified` of `corr/ava256.npz` "
         "(`experiments/ava256/ava_gt.py:122-147`); the views come from the same `V_neutral` subdivided 1-to-4 (surface unchanged, "
         "`experiments/ava256/ava_views.py:14-19`) and then from the variants of `make_zs_topologies`.",
         "- **FaMoS: excluded.** The truth of `pv_eval` is `V_neutral` = mean of the FIRST registered frames of all "
         "sequences (`pv_eval.py:162-169`, `cgt.py:385-398`, `experiments/famos/famos_subsample.py:15-23`), a FLAME registration "
         "(a fit) of captures DIFFERENT from the gallery scan (the frame with minimum `expr_mm`, "
         "`experiments/famos/famos_test_view.py:11`), which is a raw scan, cropped and decimated (`famos_test_view.py:18-26`). "
         "The registration of the same frame exists (`experiments/famos/famos_common.py:8-14`) but it too is a fit, not a "
         "true correspondence; the true points do not even lie in the scan frame (median 59 mm, "
         "`design notes (not included):136-137`).", "",
         "## How it differs from C2 (formula, file:line)", "",
         "- C2: `shape` = S_ref sqrt(Σ_k W_k ||ẑ_k - z_k||²) (`pv_eval.py:340-342`), threshold `shape_linear <= 0.8 "
         "shape_size_only` (`pv_eval.py:647-650`). Linear: ẑ = norm(r(x)) at size 1 (`pv_eval.py:433`, "
         "`pv_train.py:65-69`); size only: ẑ = z̄ (`pv_eval.py:428`); snap: ẑ = norm of the realigned configuration "
         "(`pv_snap.py:107-111`). Hence C2 (1) REMOVES the size error (ẑ and z at size 1, rescaled with the TRUE S) and "
         "(2) aggregates with an area-weighted RMS.",
         "- Item j: `corr_mean` = (1/1478) Σ_k ||â^c_k - a^c_k||, with â^c = exp(s) ẑ (linear, size only; "
         "`pv_train.py:196-202`) or the snap configuration with the mesh's size: (1) KEEPS the size error, "
         "(2) UNWEIGHTED mean of the norms.",
         "- Neither does a Procrustes between method and truth: both in the frame of the robust rigid towards mu "
         "(truth `pv_eval.py:122-126`; snap `pv_snap.py:109`; the linear decoder is trained on targets centred in that "
         "frame, `pv_train.py:9-10`). The intermediate columns `corr_wmean` (weighted mean, with size) and `rms` (weighted RMS, with "
         "size, `pv_eval.py:341`) separate the two effects.", ""]
    for sname, title in (("nocrop", "5 variants without crop (the meshes of C2)"), ("original", "`original` only")):
        L += [f"## Table: `corr_mean`, {title}", "",
              "Cell: median [95% CI] in mm; below, ratio to size only [95% CI].", "",
              "| row | " + " | ".join(NAME[d] for d in DOMS) + " |", "|---|" + "---|" * len(DOMS)]
        for lab, rr in main_rows(df, sname):
            L.append(f"| {lab} | " + " | ".join(f"{_c(rr[d], 'corr_mean')}<br>x{_c(rr[d], 'ratio_corr_mean')}" if d in rr
                                                  else "-" for d in DOMS) + " |")
        L.append("")
    L += ["## Same statistic as C2? Ratios to size only, 5 variants without crop", "",
          "`corr_mean` (item j, with size, mean), `corr_wmean` (with size, weighted mean), `rms` (with size, weighted RMS), "
          "`shape` (C2: without size error, weighted RMS). Point [95% CI].", "",
          "| domain | model | method | corr_mean | corr_wmean | rms | shape (C2) | shape mm | corr_mean mm |",
          "|---|---|---|---|---|---|---|---|---|"]
    d = df[(df["insieme"] == "nocrop") & ~df["metodo"].str.contains("|", regex=False)]
    for _, r in d[(d["modello"] != "-") | (d["base"] == "compact")].iterrows():
        if r["metodo"] == "size_only":
            continue
        tag = " (vs Compact)" if r["modello"] == "-" else ""
        L.append(f"| {NAME[r['dominio']]} | {MOD[r['modello']]} | {LAB[r['metodo']]}{tag} | {_c(r, 'ratio_corr_mean', 3)} | "
                 f"{_c(r, 'ratio_corr_wmean', 3)} | {_c(r, 'ratio_rms', 3)} | {_c(r, 'ratio_shape', 3)} | {_c(r, 'shape')} | "
                 f"{_c(r, 'corr_mean')} |")
    L += ["", "## True points against the surface of each mesh (mm)", "",
          "Distance of each of the 1,478 true points (in the mesh's mm frame) from the closest point of the surface "
          "of the input mesh; per mesh the mean and the median, then the median over the meshes of the variant.", "",
          "| domain | variant | n | median of mean | median of median | max of p95 | max | share of points > 1 mm |",
          "|---|---|---|---|---|---|---|---|"]
    for _, r in gt.iterrows():
        L.append(f"| {NAME[r['dominio']]} | {r['topology']} | {r['n_mesh']} | {r['mediana_della_media_mm']:.3f} | "
                 f"{r['mediana_della_mediana_mm']:.3f} | "
                 f"{r['max_del_p95_mm']:.3f} | {r['max_mm']:.3f} | {r['quota_points_oltre_1mm']:.4f} |")
    L += ["", "## Controls", "", "```", json.dumps(ctrl, indent=1), "```", ""]
    (OUT / "results.md").write_text("\n".join(L) + "\n")
    tex = ["% Generated by experiments/pervertex/pv_corr.py (POST HOC, DESCRIPTIVE); do not edit by hand. Source: "
           "experiments/runs/evidence/posthoc/pervertex/corr_error/corr_error.csv (set nocrop, columns corr_mean and ratio_corr_mean).",
           "% Columns: " + ", ".join(NAME[d] for d in DOMS) + " (mm, median [95% CI]), then the same domains for the ratio "
           "to size only of the same encoder; fits: ratio against Compact and against Open. Ava-256 descriptive only."]
    for lab, rr in main_rows(df, "nocrop", en=True):
        tex.append(f"{lab} & " + " & ".join(_tex(rr[d], "corr_mean") if d in rr else "--" for d in DOMS) + " & " +
                   " & ".join(_tex(rr[d], "ratio_corr_mean") if d in rr else "--" for d in DOMS) + " \\\\")
    (OUT / "corr_error_rows.tex").write_text("\n".join(tex) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--domains", default=",".join(DOMS))
    p.add_argument("--report", action="store_true")
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    RUNS.mkdir(parents=True, exist_ok=True)
    if a.report:
        report()
        return
    cn = ps.pe_cn()
    decs = {m: pt.load_decoders(m) for m in MODELS}
    ck = pe.checkpoints()
    ctrl, R, PM, G = {"checkpoints": {m: str(v) for m, v in ck.items()}}, [], [], []
    for d in a.domains.split(","):
        r, pm, g = domain(d, decs, ck, cn, a.workers, ctrl)
        R += r
        PM.append(pm)
        G += g
    df = pd.DataFrame(R)
    df.to_csv(OUT / "corr_error.csv", index=False)
    pd.DataFrame(G).to_csv(OUT / "gt_on_mesh.csv", index=False)
    pd.concat(PM).to_csv(RUNS / "mesh_values.csv.gz", index=False)
    (OUT / "controls.json").write_text(json.dumps(ctrl, indent=1, default=float) + "\n")
    ctrl["same_as_snap_mesh_csv"] = same_as_snap(df)
    ctrl["shape_ratio_vs_criteria_json"] = criteria_check(df)
    (OUT / "controls.json").write_text(json.dumps(ctrl, indent=1, default=float) + "\n")
    report()


if __name__ == "__main__":
    main()
