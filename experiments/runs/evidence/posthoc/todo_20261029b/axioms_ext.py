#!/usr/bin/env python3
"""Metric axioms on Ava-256, extension of point g (POST HOC, DESCRIPTIVE; only reads the frozen inputs):
the same tests as ``experiments/metric_axioms/axioms_ava.py`` (imported, not modified: triples, seed, threshold, summary) for
  * FORMA-DGCNN-Compact s1/s2/s3: d_F with the c of the seed (``backbone_ablation/compact/calib/<column>/calib.json``
    ``c_median``, as ``dg_ma.ava_view``) and d_P, from the embeddings of ``dgcnn/ava_embed.py``
    (``posthoc/dgcnn/ava/embed/<column>``), ``fact_paired.distances``;
  * composed GNM Head and FLAME 2023 fits, canonical reading: d = sqrt((S_i - S_j)^2 + S_i S_j (k d_P)^2) of
    ``ma_fits.canonical`` from the ``vb_beta`` of ``fit_e1.npz`` (k_can 1.569 / 1.513 of ``fits/k.json``), full matrix
    on the 1,000 non-crop meshes (the crops have no fit); and reading on the model region (the one of tab:main):
    ``bp.composition`` on the ``vb_beta`` with the k of ``bp_e2`` (1.698 / 1.610), as ``ma.ava_view``;
  * FORMA-{Compact s1, Full, Open} (d_F, d_P) recomputed with the same code: reproduction of ``g_axioms.csv``
    (set ``tutte``) and rows on the set ``nocrop`` for the table.
ICP: no ICP recomputed; the saved matrix (assembled as ``axioms_ava.main``) enters only the exhaustive count and the
identity on the nocrop set; symmetry and sampled triples remain those of ``todo_20261029/g_axioms.csv``.
EXHAUSTIVE triangle (main reading of the table): all 166,167,000 unordered triples of the 1,000 no-crop meshes for
every method (``exhaustive``), ICP symmetrized with the mean of the two directions.

    v3_work/unified_gt/run.sh experiments/runs/evidence/posthoc/todo_20261029b/axioms_ext.py run   (axioms_ext.sbatch; READS THE FR GT)
    v3_work/unified_gt/run.sh experiments/runs/evidence/posthoc/todo_20261029b/axioms_ext.py tex   (.tex rows from the CSVs)

Tests (as axioms_ava, main reading): UNORDERED triple, 10^5 triples of distinct meshes per set, seed
``axioms_ava.SEED`` = 20261029 and the same sequence (``tutte`` then ``nocrop``: triples identical to those of
g_axioms.csv), v = max over the three sides of (side - sum of the other two) / side, violation if v > 1e-9; symmetry
|d(a,b) - d(b,a)| / mean of the two directions on all the pairs of distinct meshes of the set; identity max |d(a,a)|,
share of distinct pairs with d = 0, minimum. The fits only on the set ``nocrop``.
Checks: Spearman (point) of d_F of DGCNN and of the composed fits against FR on the 398,000 no-crop rows of ``build_rows`` =
``posthoc/dgcnn/ava/spearman.csv`` and ``fits/canonical_appendix/spearman.csv``; recomputed rows of Compact s1, Full,
Open (set ``tutte``) = ``g_axioms.csv``; number of distinct triples = ``g_controls.json``.
Outputs here: ``g_axioms_ext.csv``, ``g_controls_ext.json``, ``g_axioms_rows.tex``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

THIS = Path(__file__).resolve().parent
REPO = THIS.parents[4]
sys.path.insert(0, str(REPO / "experiments/metric_axioms"))
import axioms_ava as ax  # noqa: E402  (puts tools, baselines_mm, ava256, zs3dmm, mm_agreement on sys.path)

EV = REPO / "experiments/runs/evidence"
OLD = EV / "posthoc/todo_20261029"
DG_EMB = EV / "posthoc/dgcnn/ava/embed"
DG_CAL = EV / "backbone_ablation/compact/calib"
DG = {f"factorizeddgcnnpurenative_s{s}": f"DGCNN-Compact s{k + 1}" for k, s in enumerate((1234, 2345, 3456))}
SRC_DG = EV / "posthoc/dgcnn/ava/spearman.csv"
SRC_FIT = EV / "posthoc/mm_agreement/fits/canonical_appendix/spearman.csv"
TRI_S = "triangle, unordered triple, 10^5 sampled triples (seed 20261029)"
TRI_OLD = "triangle, unordered triple (three sides)"          # the same, with the name of g_axioms.csv
TRI_E = "triangle, unordered triple, exhaustive (all triples)"
ICP = "ICP rigid, mm, symmetrized mean"


def exhaustive(A: np.ndarray) -> dict:
    """All unordered triples {a, b, c} of distinct meshes of the symmetric matrix A. Every triple appears once per
    side (side d(a,c) with a < c, b outside {a, c}): the maximum of v = (d(a,c) - d(a,b) - d(b,c)) / d(a,c) over the
    three sides is that of the triple, and only the longest side can have v > 0, so the entries with v > TOL are the
    violating triples, one per triple."""
    n = len(A)
    vmax, npos, viol = -np.inf, 0, []
    for a in range(n - 1):
        c = np.arange(a + 1, n)
        S = A[a][:, None] + A[:, c]                     # S[b, c] = d(a,b) + d(b,c)
        S[a] = np.inf                                   # b != a
        S[c, np.arange(len(c))] = np.inf                # b != c
        V = (A[a, c][None] - S) / A[a, c][None]
        vmax = max(vmax, float(V.max()))
        npos += int((V > 0).sum())
        viol.append(V[V > ax.TOL])
    v = np.concatenate(viol)
    nt = n * (n - 1) * (n - 2) // 6
    return {"n": nt, "n_excluded": 0, "quota": len(v) / nt, "n_violazioni": int(len(v)), "n_v_pos": npos, **ax.summary(v),
            "v_max_esaustivo": vmax, "seme": np.nan,
            "note": "all unordered triples; median, p99, max of v on the violating triples; v_max_esaustivo = "
                    "maximum of v over all triples (negative = margin: no violation)"}


def tests(lab: str, f, T: dict, pairs: dict, diag: np.ndarray, subj, topo, constr: bool) -> list:
    """The tests of axioms_ava.main for a symmetric distance f(i, j) (same columns as g_axioms.csv)."""
    unit = "dimensionless" if lab.startswith("d_P") else "mm"
    out = []
    for ins, t in T.items():
        L = np.stack([f(t[:, 1], t[:, 2]), f(t[:, 0], t[:, 2]), f(t[:, 0], t[:, 1])], 1)
        ok = np.isfinite(L).all(1) & (L > 0).all(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            v = ((2 * L - L.sum(1, keepdims=True)) / L).max(1)
        bad = ok & (v > ax.TOL)
        three = (subj[t[:, 0]] != subj[t[:, 1]]) & (subj[t[:, 0]] != subj[t[:, 2]]) & (subj[t[:, 1]] != subj[t[:, 2]])
        crop = (topo[t] == "crop").any(1)
        out.append({"metodo": lab, "unita": unit, "prova": TRI_S, "insieme": ins,
                    "n": int(ok.sum()), "n_excluded": int((~ok).sum()), "quota": float(bad[ok].mean()),
                    "n_violazioni": int(bad.sum()), "n_v_pos": int((ok & (v > 0)).sum()), **ax.summary(v[bad]),
                    "per_costruzione": constr,
                    "n_tre_identita": int((ok & three).sum()), "quota_tre_identita": float(bad[ok & three].mean()),
                    "n_identita_ripetuta": int((ok & ~three).sum()),
                    "quota_identita_ripetuta": float(bad[ok & ~three].mean()) if (ok & ~three).any() else np.nan,
                    "n_con_crop": int((ok & crop).sum()),
                    "quota_con_crop": float(bad[ok & crop].mean()) if (ok & crop).any() else np.nan,
                    "quota_violazioni_fra_tre_identita": float(three[bad].mean()) if bad.any() else np.nan,
                    "quota_violazioni_con_crop": float(crop[bad].mean()) if bad.any() else np.nan,
                    "v_max_campione": float(np.nanmax(v[ok])), "seme": ax.SEED,
                    "note": "as g_axioms.csv, on the 10^5 sampled triples; v_max_campione = maximum of v on the sampled "
                            "triples (also without violation)"})
    for ins, (i, j) in pairs.items():
        fw, bw = f(i, j), f(j, i)
        ok = np.isfinite(fw) & np.isfinite(bw)
        r = np.abs(fw[ok] - bw[ok]) / ((fw[ok] + bw[ok]) / 2)
        out.append({"metodo": lab, "unita": unit, "prova": "symmetry", "insieme": ins, "n": int(ok.sum()),
                    "n_excluded": int((~ok).sum()), "quota": float((r > 0).mean()), **ax.summary(r),
                    "max_abs": float(np.abs(fw[ok] - bw[ok]).max()),
                    "mediana_abs": float(np.median(np.abs(fw[ok] - bw[ok]))),
                    "mediana_d": float(np.median((fw[ok] + bw[ok]) / 2)), "per_costruzione": True,
                    "note": "|d(a,b) - d(b,a)| / mean of the two directions; quota = pairs with a difference > 0"})
        x = fw[np.isfinite(fw)]
        dd = f(diag[ins], diag[ins])
        out.append({"metodo": lab, "unita": unit, "prova": "identita'", "insieme": ins, "n": int(len(x)),
                    "quota": float((x == 0).mean()), "n_violazioni": int((x == 0).sum()), "min": float(x.min()),
                    "max_abs_daa": float(np.nanmax(np.abs(dd))), "n_daa_finite": int(np.isfinite(dd).sum()),
                    "per_costruzione": True, "note": "quota = pairs of distinct meshes (a < b) with d = 0; max_abs_daa = "
                                                     "max |d(a,a)| over the meshes of the set"})
    return out


def run() -> None:
    import conf_common as cc
    import conf_eval as ce
    import fact_paired as fp
    from scipy.stats import spearmanr
    import ma
    import ma_fits
    import bp
    import bp_paired_e2 as bpe2
    import cgt
    be = fp.be
    s0, s = cc.load(ma.AVA_SPEC0), cc.load(ma.AVA_SPEC)
    if not all(s0[k] == s[k] for k in ("subjects", "topologies", "gt", "boot_seed", "name")):
        raise SystemExit("descriptive spec different from the test")
    R = ce.build_rows(s, be.zes)
    idx, n = R["idx"], len(R["idx"].keys)
    topo = np.asarray([t for _, t in idx.keys])
    subj = np.asarray([x for x, _ in idx.keys])
    dist, ctrl = {}, {"stamp": ma.stamp(), "mesh": n}
    # --- FORMA of the paper (reproduction of g_axioms.csv) and DGCNN-Compact, from the embeddings
    models = {"factorized_s1234": s["columns"]["models"]["factorized_s1234"],
              **{m: s["columns"]["desc_models"][m] for m in ("massive_main", "massive_open")}}
    for pre, m in models.items():
        Z, ck = ce.embeddings(cc.rp(m["embeddings"]), idx)
        if ck.resolve() != cc.rp(m["checkpoint"]).resolve():
            raise SystemExit(f"{pre}: embeddings with checkpoint {ck}, expected {m['checkpoint']}")
        for k, lab in (("form_cal", f"d_F {ax.FORMA[pre]}"), ("shape", f"d_P {ax.FORMA[pre]}")):
            dist[lab] = (lambda i, j, Z=Z, ck=ck, c=float(m["c"]), k=k: fp.distances(Z, i, j, ck, (c, c))[k], pre, k)
    for pre, lab0 in DG.items():
        e = json.loads((DG_EMB / pre / "embed.json").read_text())
        Z, ck = ce.embeddings(Path(e["npz"]), idx)
        if Path(ck).resolve() != Path(e["checkpoint"]).resolve():
            raise SystemExit(f"{pre}: embeddings with checkpoint {ck}, embed.json {e['checkpoint']}")
        if not np.isfinite(Z).all():
            raise SystemExit(f"{pre}: {int((~np.isfinite(Z).all(1)).sum())} non-finite embeddings")
        c = float(json.loads((DG_CAL / pre / "calib.json").read_text())["c_median"])
        ctrl[f"{pre}|c"] = c
        for k, lab in (("form_cal", f"d_F {lab0}"), ("shape", f"d_P {lab0}")):
            dist[lab] = (lambda i, j, Z=Z, ck=ck, c=c, k=k: fp.distances(Z, i, j, ck, (c, c))[k], pre, k)
    # --- composed fits, canonical reading (ma_fits.canonical on the vb_beta; crops: beta NaN) and model region
    name = bp.register_spec(s["_path"])
    cn = cgt.Canon()
    kk = json.loads((ma_fits.OUT / "k.json").read_text())
    K = bpe2.k_values()
    fits = {}
    for m, lab0 in ma_fits.FITS.items():
        fmod = ma_fits.full_model(m)
        ctx = bpe2.fit_context(name, m)
        beta = ma_fits.betas(name, m, list(idx.keys))
        can = ma_fits.canonical(cn, fmod, beta, ctx["used"], kk[m]["k_canonica"])
        ok = np.isfinite(can["S"])
        ctrl[m] = {**can["ctrl"], "k_canonica": kk[m]["k_canonica"], "mesh_con_fit": int(ok.sum()),
                   "mesh_con_fit_crop": int((ok & (topo == "crop")).sum())}
        if ok.sum() != (topo != "crop").sum() or (ok & (topo == "crop")).any():
            raise SystemExit(f"{m}: fit on {ok.sum()} meshes, expected the {(topo != 'crop').sum()} non-crop ones")
        Dm = bp.mesh_distances(beta, ctx)                 # as ma.ava_view (column <m>_vb_comp of tab:main)
        Fm = bp.composition(bp.identity_sizes(beta, ctx), Dm["sr"], ctx, K[m])
        ctrl[m]["k_modello"] = K[m]
        fits[f"{lab0}, canonical S + k d_P"] = (can["comp"], m, "canonica")
        fits[f"{lab0}, model region S + k d_P"] = (Fm, m, "modello")
    for lab, (F, m, reg) in fits.items():
        dist[lab] = (lambda i, j, F=F: F[i, j], m, f"comp_{reg}")
    # --- saved ICP, assembled as axioms_ava.main (no ICP recomputed): only exhaustive and identity nocrop
    import blmm
    Dicp = be.zes.facebench_distances(blmm.view_root(name) / "mm", "rigid_icp_chamfer", idx)
    with np.load(cc.work(s) / "desc" / "icp_same_mm.npz") as z:
        if [str(x) for x in z["subjects"]] != idx.subjects:
            raise SystemExit("icp_same_mm: different subjects")
        iu, ju = np.asarray(z["iu"]), np.asarray(z["ju"])
        for k, t in enumerate(str(x) for x in z["topologies"]):
            r = idx.rows(t)
            Dicp[r[iu], r[ju]] = Dicp[r[ju], r[iu]] = np.asarray(z["values_rigid_icp_chamfer"])[k]
    # --- check: Spearman on the no-crop rows against the sources
    G = ce.gt_columns(s, R, be.zsum)["fr"]
    rows = np.flatnonzero((R["ta"] != "crop") & (R["tb"] != "crop") & np.isfinite(G))
    ia, ib = R["ia"][rows], R["ib"][rows]
    qd, qf = pd.read_csv(SRC_DG), pd.read_csv(SRC_FIT)
    sp = {}
    for lab, (f, pre, k) in dist.items():
        if k == "shape" or pre in ax.FORMA:        # FORMA of the paper: check already in g_controls.json
            continue
        if pre in DG:
            q = qd[(qd["gt"] == "fr") & (qd["insieme_righe"] == "nocrop") & (qd["colonna"] == f"{pre}|form_cal")]
        else:
            q = qf[(qf["dominio"] == "ava256") & (qf["gt"] == "fr") & (qf["colonna"] == f"{pre}|{k[5:]}|comp")]
        x = f(ia, ib)
        rho = float(spearmanr(x, G[rows]).correlation)
        sp[lab] = {"rho": rho, "fonte": float(q["rho"].iloc[0]), "righe": int(len(rows)), "righe_fonte": int(q["n_righe"].iloc[0]),
                   "abs": abs(rho - float(q["rho"].iloc[0])), "non_finite": int((~np.isfinite(x)).sum())}
    ctrl["spearman_vs_fonti"] = sp
    # --- tests: same triples as axioms_ava (same rng, same sets in the same order)
    rng = np.random.default_rng(ax.SEED)
    pools = {"tutte": np.arange(n), "nocrop": np.flatnonzero(topo != "crop")}
    T = {k: ax.triplets(p, rng) for k, p in pools.items()}
    pairs = {}
    for k, p in pools.items():
        a, b = np.triu_indices(len(p), 1)
        pairs[k] = (p[a], p[b])
    names = {"tutte": "all distinct pairs", "nocrop": "coppie distinte nocrop"}
    out = []
    for lab, (f, pre, k) in dist.items():
        sel = ("nocrop",) if pre in ma_fits.FITS else ("tutte", "nocrop")
        rr = tests(lab, f, {x: T[x] for x in sel}, {names[x]: pairs[x] for x in sel},
                   {names[x]: pools[x] for x in sel}, subj, topo, k == "shape")
        out += [{**r, "fonte_colonna": f"{pre}|{k}"} for r in rr]
        print(f"[axioms-ext] {lab}: done", flush=True)
    # --- exhaustive triangle on the 1,000 no-crop meshes (symmetric matrices; ICP: mean of the two directions)
    P = pools["nocrop"]
    I, J = (x.ravel() for x in np.meshgrid(P, P, indexing="ij"))
    Ds = (Dicp + Dicp.T) / 2                          # NaN diagonal (d(a,a) never computed): exhaustive does not read it
    mats = {**{lab: (f(I, J).reshape(len(P), len(P)), f"{pre}|{k}", k == "shape") for lab, (f, pre, k) in dist.items()},
            ICP: (Ds[np.ix_(P, P)], "icp|mean of the directions", False)}
    ex = {}
    for lab, (A, col, constr) in mats.items():
        off = ~np.eye(len(P), dtype=bool)
        ex[lab] = {"finite": bool(np.isfinite(A[off]).all()), "asimmetria_max_abs": float(np.abs(A - A.T)[off].max()),
                   "min_fuori_diagonale": float(A[off].min())}
        if not (ex[lab]["finite"] and ex[lab]["asimmetria_max_abs"] == 0 and ex[lab]["min_fuori_diagonale"] > 0):
            raise SystemExit(f"{lab}: no-crop matrix not finite, not symmetric or with d = 0 ({ex[lab]})")
        out.append({"metodo": lab, "unita": "dimensionless" if lab.startswith("d_P") else "mm", "prova": TRI_E,
                    "insieme": "nocrop", **exhaustive(A), "per_costruzione": constr, "fonte_colonna": col})
        print(f"[axioms-ext] {lab}: exhaustive {out[-1]['n_violazioni']} / {out[-1]['n']}, v max "
              f"{out[-1]['v_max_esaustivo']:.4f}", flush=True)
    # ICP: identity on the ordered no-crop pairs (d(a,a) never computed) and sampled triples against g_axioms.csv
    x = Dicp[np.ix_(P, P)][~np.eye(len(P), dtype=bool)]
    out.append({"metodo": "ICP rigid, mm", "unita": "mm", "prova": "identita'", "insieme": "distinct ordered pairs nocrop",
                "n": int(np.isfinite(x).sum()), "quota": float((x == 0).mean()), "n_violazioni": int((x == 0).sum()),
                "min": float(np.nanmin(x)), "max_abs_daa": np.nan, "n_daa_finite": 0, "per_costruzione": False,
                "fonte_colonna": "icp", "note": "ordered pairs of distinct no-crop meshes; d(a,a) never computed for ICP"})
    t = T["nocrop"]
    L = np.stack([Ds[t[:, 1], t[:, 2]], Ds[t[:, 0], t[:, 2]], Ds[t[:, 0], t[:, 1]]], 1)
    ctrl["icp_campione_nocrop_violazioni"] = int((((2 * L - L.sum(1, keepdims=True)) / L).max(1) > ax.TOL).sum())
    ctrl["matrici_esaustivo"] = ex
    D = pd.DataFrame(out)
    # --- check: recomputed rows of FORMA of the paper (set tutte) against g_axioms.csv
    old = pd.read_csv(OLD / "g_axioms.csv")
    cmp = {}
    for lab in [x for x in dist if dist[x][1] in ax.FORMA]:
        for prova, ins, cols in ((TRI_OLD, "tutte", ("n", "quota", "n_violazioni", "n_v_pos")),
                                 ("symmetry", "all distinct pairs", ("n", "max_abs")),
                                 ("identita'", "all distinct pairs", ("n", "n_violazioni", "min", "max_abs_daa"))):
            o = old[(old["metodo"] == lab) & (old["prova"] == prova) & (old["insieme"] == ins)]
            q = D[(D["metodo"] == lab) & (D["prova"] == (TRI_S if prova == TRI_OLD else prova)) & (D["insieme"] == ins)]
            cmp[f"{lab} | {prova}"] = float(max(abs(float(o[c].iloc[0]) - float(q[c].iloc[0])) for c in cols)) \
                if len(o) == 1 and len(q) == 1 else np.inf
    gc = json.loads((OLD / "g_controls.json").read_text())
    icp_old = int(old[(old["metodo"] == ICP) & (old["prova"] == TRI_OLD) & (old["insieme"] == "nocrop")]["n_violazioni"].iloc[0])
    ctrl["icp_campione_nocrop_g_axioms"] = icp_old
    ctrl.update(seme=ax.SEED, n_terne=ax.N_TRI, tol=ax.TOL, vs_g_axioms=cmp, max_abs_vs_g_axioms=max(cmp.values()),
                terne_distinte={k: int(len(np.unique(t, axis=0))) for k, t in T.items()},
                terne_distinte_g_controls=gc["terne_distinte"], k_json=str((ma_fits.OUT / "k.json").relative_to(REPO)))
    D.to_csv(THIS / "g_axioms_ext.csv", index=False)
    (THIS / "g_controls_ext.json").write_text(json.dumps(ctrl, indent=1, default=str) + "\n")
    print(f"[axioms-ext] {json.dumps(ctrl, default=str)}", flush=True)
    # 1e-12: the minimum of d_F changes by 1.4e-15 across CPU types (job <job> on <host> against <job> on <host>)
    if ctrl["max_abs_vs_g_axioms"] > 1e-12 or max(x["abs"] for x in sp.values()) > 1e-9 or \
            ctrl["terne_distinte"] != gc["terne_distinte"] or ctrl["icp_campione_nocrop_violazioni"] != icp_old:
        raise SystemExit("[axioms-ext] checks NOT passed (g_controls_ext.json)")


def tex() -> None:
    """Rows of the appendix table (set nocrop, 1,000 meshes): method | violations % | median v | max v |
    asymmetry | max |d(a,a)| | pairs at d = 0. EXHAUSTIVE triangle (166,167,000 triples); v max = exhaustive maximum
    (negative = margin); symmetry of ICP from g_axioms.csv (only the 2,000 no-crop pairs in both directions)."""
    D = pd.read_csv(THIS / "g_axioms_ext.csv")
    old = pd.read_csv(OLD / "g_axioms.csv")
    ins = "coppie distinte nocrop"

    def g(T, lab, p, i):
        return T[(T["metodo"] == lab) & (T["prova"] == p) & (T["insieme"] == i)].iloc[0]

    def num(x, d=3) -> str:
        return "--" if not np.isfinite(x) else f"{x:.{d}f}".replace("-", "$-$")

    lines = [("FORMA-Compact", "d_F Compact s1"), ("FORMA-Full", "d_F Full"), ("FORMA-Open", "d_F Open")] + \
        [(f"FORMA-DGCNN s{k}", f"d_F DGCNN-Compact s{k}") for k in (1, 2, 3)]
    body = []
    for name, lab in lines:
        for kind, l2 in (("$d_F$", lab), ("$d_P$", lab.replace("d_F", "d_P"))):
            body.append((f"{name}, {kind}", g(D, l2, TRI_E, "nocrop"), g(D, l2, "symmetry", ins), g(D, l2, "identita'", ins)))
    for m in ("GNM Head fit", "FLAME 2023 fit"):
        for reg, rl in (("canonical", "canonical"), ("model region", "model region")):
            lab = f"{m}, {reg} S + k d_P"
            body.append((f"{m}, {rl} $S + k\\,d_P$", g(D, lab, TRI_E, "nocrop"), g(D, lab, "symmetry", ins),
                         g(D, lab, "identita'", ins)))
    body.append(("Rigid ICP (mm), mean of both directions", g(D, ICP, TRI_E, "nocrop"),
                 g(old, "ICP rigid, mm", "symmetry", "same subject, different topologies, nocrop"),
                 g(D, "ICP rigid, mm", "identita'", "distinct ordered pairs nocrop")))
    L = ["% Generated by experiments/runs/evidence/posthoc/todo_20261029b/axioms_ext.py tex (POST HOC, DESCRIPTIVE); do not edit "
         "by hand. Ava-256 (descr.), 1,000 no-crop meshes, ALL 166,167,000 UNORDERED triples, violation v > 1e-9,",
         "% v = max over the sides of (side - sum of the other two) / side. Columns: violations %; median of v on the "
         "violating triples (-- = none); v max over all triples (positive = largest violation, negative = margin);",
         "% asymmetry = max |d(a,b) - d(b,a)| / mean of the directions (FORMA, fits: 499,500 pairs; ICP: only the 2,000 pairs "
         "same subject / different topologies computed in both directions, from g_axioms.csv); max |d(a,a)| (ICP: never computed);",
         "% pairs at d = 0 over distinct pairs (ICP: 999,000 ordered pairs). ICP symmetrized with the mean of the two directions. "
         "Sources: g_axioms_ext.csv, ../todo_20261029/g_axioms.csv."]
    for name, t, sy, idn in body:
        cells = [f"{100 * t['quota']:.3f}", num(t["mediana"]), num(t["v_max_esaustivo"], 4), num(sy["max"]),
                 num(idn["max_abs_daa"], 1), f"{int(idn['n_violazioni'])}/{int(idn['n']):,}".replace(",", "{,}")]
        L.append(f"{name} & " + " & ".join(cells) + " \\\\")
    (THIS / "g_axioms_rows.tex").write_text("\n".join(L) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("stage", choices=("run", "tex"))
    a = p.parse_args()
    if a.stage == "run":
        run()
    tex()


if __name__ == "__main__":
    main()
