#!/usr/bin/env python3
"""Triangle inequality on Ava-256 for the Metric column of tab:capabilities (POST HOC, DESCRIPTIVE; only reads
distances ALREADY SAVED, no registration recomputed).

    v3_work/unified_gt/run.sh experiments/runs/evidence/posthoc/capabilities/triangle/triangle.py run   (triangle.sbatch; READS THE GT)
    v3_work/unified_gt/run.sh experiments/runs/evidence/posthoc/capabilities/triangle/triangle.py tex   (metric_column.tex from the json)

Same test as App. axioms (``todo_20261029b/axioms_ext.py``, imported, not modified): 1,000 no-crop meshes of
``conf_eval.build_rows``, ALL 166,167,000 unordered triples, v = (d_max - d_mid - d_min) / d_max, violation if
v > ``axioms_ava.TOL`` = 1e-9; non-symmetric distances symmetrized with the mean of the two directions (as ICP in
axioms_ext). No sampling. Methods (1,000 x 1,000 matrix):
  * rigid ICP, mm: the matrix of axioms_ext (blmm ``mm`` + ``icp_same_mm.npz``), mean of the directions;
  * rigid ICP + composition: ``ma.comp_rows`` (row of tab:main, ``comp_est`` of ``ma.ava_view``) on each direction, with
    S = cs of ``blmm.scalars_of``, k = ``fact_paired.calibration_bl()['icp_cs']``, CS_ref of ``blmm.params``, distance
    cs of blmm ``cs`` + ``icp_same_cs.npz`` (as mm in axioms_ext); then mean of the directions;
  * NoW metrical (lmk_det, mm), pairwise ULRSSM in mm (``pair_fr``, the FR reading of tab:main, in the table) and at
    CS_ref (``pair_sr``, size-normalized, secondary), LPIPS depth (reading ``fr``, render in mm, the row of tab:main):
    ``fm_eval.plugin_columns`` on the folders of the spec as ``conf_eval.geo_and_protocols`` and ``conf_desc``; pairs
    not saved = NaN, mean of the directions. LPIPS: in addition the triples of 3 distinct subjects (pairs of the same
    subject removed);
  * composed GNM and FLAME fits, canonical reading; FORMA-Open d_F and d_P: as axioms_ext (exact reproduction required);
  * FORMA-DGCNN-Open s1234 and s2345 d_F: embeddings of ``ava_embed.py --open``, c of the run (``ava_embed.calib_path``,
    as ``dg_ma.ava_view``), ``fact_paired.distances``.
Missing pairs: a triple enters only if its three sides are finite (no +inf); coverage = evaluated triples /
166,167,000. Checks (the outputs are written anyway, then exit != 0 if they fail): Spearman on the 398,000 no-crop rows
against the sources for the new columns; exhaustive rows of ``g_axioms_ext.csv`` reproduced for ICP, Open, fits;
``exhaustive_nan`` = ``axioms_ext.exhaustive`` on the ICP matrix. Outputs here: ``results.json``, ``results.md``,
``metric_column.tex``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

THIS = Path(__file__).resolve().parent
REPO = THIS.parents[5]
for _p in ("experiments/runs/evidence/posthoc/todo_20261029b", "experiments/full_matrix", "experiments/point_variants/dgcnn"):
    sys.path.insert(0, str(REPO / _p))
import axioms_ext as axe  # noqa: E402  (imports axioms_ava and adds tools, baselines_mm, ava256, zs3dmm, mm_agreement)

ax = axe.ax
EV = REPO / "experiments/runs/evidence"
N_TRI = 1000 * 999 * 998 // 6
SRC_ME = EV / "massive_eval/ava256/desc/spearman.csv"
SRC_COMP = EV / "posthoc/mm_agreement/fits/canonical_comp/icp_vs_fit.csv"      # row 2: rho_a of comp_est
# seed -> (source of the FR Spearman of dgcnnopen_s<seed>|form_cal, column rho_a, first row with colonna_a = the seed)
SRC_DGO = {1234: EV / "dgcnn_open/ava/s1234/deltas.csv", 2345: EV / "dgcnn_open/ava/s1234_s2345/deltas.csv"}
ULR_SR = "ULRSSM pairwise, size-normalized (pair_sr)"
# method -> (row of g_axioms_ext.csv to reproduce or None, reading)
METHODS = {
    "Rigid ICP, mm": (axe.ICP, "mm, mean of the two directions"),
    "Rigid ICP + composition": (None, "mesh cs S + k 1.708 x ICP cs / CS_ref, per direction, then mean of the directions"),
    "NoW metrical": (None, "lmk_det, mm, mean of the two directions"),
    "ULRSSM pairwise (pair_fr)": (None, "pair_fr (mm), saved symmetric"),
    ULR_SR: (None, "pair_sr (each mesh x CS_ref / CS_i), saved symmetric; secondary reading, outside the column"),
    "LPIPS (depth)": (None, "fr reading (render in mm), mean of the two directions"),
    "GNM fit + composition": ("GNM Head fit, canonical S + k d_P", "canonical, k_can"),
    "FLAME fit + composition": ("FLAME 2023 fit, canonical S + k d_P", "canonical, k_can"),
    "FORMA-Open d_F": ("d_F Open", "calibrated c of the spec"),
    "FORMA-Open d_P": ("d_P Open", "Euclidean norm of the codes"),
    "FORMA-DGCNN-Open d_F s1234": (None, "s1234, c of the run (calib_e230)"),
    "FORMA-DGCNN-Open d_F s2345": (None, "s2345, c of the run (calib_e230)"),
}
# cell of the Metric column -> (methods of METHODS, coverage note)
CELLS = {"Rigid ICP, mm": (["Rigid ICP, mm"], False), "Rigid ICP + composition": (["Rigid ICP + composition"], False),
         "NoW metrical": (["NoW metrical"], True), "ULRSSM pairwise": (["ULRSSM pairwise (pair_fr)"], True),
         "LPIPS (depth)": (["LPIPS (depth)"], False), "GNM fit + composition": (["GNM fit + composition"], False),
         "FLAME fit + composition": (["FLAME fit + composition"], False), "FORMA-Open d_F": (["FORMA-Open d_F"], False),
         "FORMA-Open d_P": (["FORMA-Open d_P"], False),
         "FORMA-DGCNN-Open d_F": (["FORMA-DGCNN-Open d_F s1234", "FORMA-DGCNN-Open d_F s2345"], False)}


def exhaustive_nan(A: np.ndarray) -> dict:
    """``axioms_ext.exhaustive`` with missing sides: a triple counts only if its three sides are finite. Every valid
    triple appears once per side (side d(a,c), a < c, b outside {a, c}) with a finite v, so valid triples = finite
    entries / 3; only the longest side can have v > 0, so the entries with v > TOL are the violating triples."""
    n = len(A)
    vmax, nfin, viol = -np.inf, 0, []
    for a in range(n - 1):
        c = np.arange(a + 1, n)
        S = A[a][:, None] + A[:, c]
        S[a] = np.nan                                   # b != a
        S[c, np.arange(len(c))] = np.nan                # b != c
        with np.errstate(invalid="ignore"):
            V = (A[a, c][None] - S) / A[a, c][None]
        f = np.isfinite(V)
        nfin += int(f.sum())
        if f.any():
            vmax = max(vmax, float(V[f].max()))
        with np.errstate(invalid="ignore"):
            viol.append(V[V > ax.TOL])
    assert nfin % 3 == 0, nfin
    v = np.concatenate(viol)
    nt = nfin // 3
    return {"n_terne": nt, "copertura": nt / N_TRI, "n_violazioni": int(len(v)), "quota": len(v) / nt if nt else np.nan,
            "v_max": vmax, **{f"v_{k}_violazioni": x for k, x in ax.summary(v).items()}}


def sym(M: np.ndarray) -> np.ndarray:
    """Mean of the two directions (NaN if one is missing), as ICP in axioms_ext."""
    return (M + M.T) / 2


def matrices() -> dict:
    """The n x n NOT symmetrized matrices (direction i -> j) of all methods, on the 1,200 meshes of ``build_rows`` (crops
    included, P = no-crop indices), and what the checks of ``run`` need (also used by ``capabilities/min_d``)."""
    import conf_common as cc
    import conf_eval as ce
    import fact_paired as fp
    import ma
    import ma_fits
    import bp
    import cgt
    import blmm
    import fm_eval as fm
    import ava_embed as aemb
    be = fp.be
    s0, s = cc.load(ma.AVA_SPEC0), cc.load(ma.AVA_SPEC)
    if not all(s0[k] == s[k] for k in ("subjects", "topologies", "gt", "boot_seed", "name")):
        raise SystemExit("descriptive spec different from the test")
    R = ce.build_rows(s, be.zes)
    idx, n = R["idx"], len(R["idx"].keys)
    topo = np.asarray([t for _, t in idx.keys])
    P = np.flatnonzero(topo != "crop")
    I, J = (x.ravel() for x in np.meshgrid(np.arange(n), np.arange(n), indexing="ij"))
    name = bp.register_spec(s["_path"])
    ctrl = {"stamp": ma.stamp(), "mesh": n, "mesh_nocrop": int(len(P)), "view": name}
    M = {}                                              # method -> n x n matrix NOT symmetrized (direction i -> j)
    # --- saved ICP (mm and cs), assembled as axioms_ext / axioms_ava.main
    icp = {}
    for mode in ("mm", "cs"):
        D = be.zes.facebench_distances(blmm.view_root(name) / mode, "rigid_icp_chamfer", idx)
        with np.load(cc.work(s) / "desc" / f"icp_same_{mode}.npz") as z:
            if [str(x) for x in z["subjects"]] != idx.subjects:
                raise SystemExit(f"icp_same_{mode}: different subjects")
            iu, ju = np.asarray(z["iu"]), np.asarray(z["ju"])
            for k, t in enumerate(str(x) for x in z["topologies"]):
                r = idx.rows(t)
                D[r[iu], r[ju]] = D[r[ju], r[iu]] = np.asarray(z["values_rigid_icp_chamfer"])[k]
        icp[mode] = D
    M["Rigid ICP, mm"] = icp["mm"]
    sc = blmm.scalars_of(name)
    S_est = np.asarray([sc[blmm.rel(blmm.mesh_path(name, x, t))]["cs"] for x, t in idx.keys])
    cs_ref = blmm.params()["domains"][blmm.VIEWS[name]["domain"]]["cs_ref"]
    k_icp = fp.calibration_bl()["icp_cs"]
    M["Rigid ICP + composition"] = ma.comp_rows(S_est[:, None], S_est[None, :], icp["cs"], k_icp, cs_ref)
    ctrl.update(k_icp_cs=k_icp, cs_ref=cs_ref)
    # --- plug-ins: NoW metrical protocol and descriptive ULRSSM, LPIPS (folders of the spec)
    pr, gp = s["columns"]["protocols"], s["columns"]["desc_plugins"]
    Pn, _, miss_n = fm.plugin_columns(pr.get("view", s["name"]), idx.keys,
                                      [("now_metrical", cc.rp(pr["root"]) / "now_metrical" / pr.get("variant", ""))])
    dirs = [(f"{m}/{gp['variants'][m]}", cc.rp(gp["root"]) / m / gp["variants"][m]) for m in ("ulrssm", "lpips")]
    Pg, _, miss_g = fm.plugin_columns(gp.get("view", name), idx.keys, dirs)
    if miss_n or miss_g:
        raise SystemExit(f"plug-ins without files: {miss_n + miss_g}")
    M["NoW metrical"] = Pn["plugin:now_metrical|mm"]
    M["ULRSSM pairwise (pair_fr)"] = Pg[f"plugin:ulrssm/{gp['variants']['ulrssm']}|pair_fr"]
    M[ULR_SR] = Pg[f"plugin:ulrssm/{gp['variants']['ulrssm']}|pair_sr"]
    M["LPIPS (depth)"] = Pg[f"plugin:lpips/{gp['variants']['lpips']}|fr"]
    # --- composed fits, canonical reading (as axioms_ext)
    import bp_paired_e2 as bpe2
    cn = cgt.Canon()
    kk = json.loads((ma_fits.OUT / "k.json").read_text())
    for m, lab in (("gnm", "GNM fit + composition"), ("flame2023", "FLAME fit + composition")):
        if m not in ma_fits.FITS:
            raise SystemExit(f"{m}: not in ma_fits.FITS {list(ma_fits.FITS)}")
        ctx = bpe2.fit_context(name, m)
        beta = ma_fits.betas(name, m, list(idx.keys))
        can = ma_fits.canonical(cn, ma_fits.full_model(m), beta, ctx["used"], kk[m]["k_canonica"])
        M[lab] = can["comp"]
        ctrl[f"{m}|k_canonica"] = kk[m]["k_canonica"]
    # --- FORMA-Open (spec) and FORMA-DGCNN-Open s1234 (embeddings of ava_embed.py --open, c of the run as dg_ma.ava_view)
    m = s["columns"]["desc_models"]["massive_open"]
    Z, ck = ce.embeddings(cc.rp(m["embeddings"]), idx)
    if ck.resolve() != cc.rp(m["checkpoint"]).resolve():
        raise SystemExit(f"massive_open: embeddings with checkpoint {ck}, expected {m['checkpoint']}")
    d = fp.distances(Z, I, J, ck, (float(m["c"]), float(m["c"])))
    M["FORMA-Open d_F"], M["FORMA-Open d_P"] = d["form_cal"].reshape(n, n), d["shape"].reshape(n, n)
    ctrl["open_c"] = float(m["c"])
    for seed in SRC_DGO:
        pre = f"dgcnnopen_s{seed}"
        e = json.loads((aemb.OUT_OPEN / pre / "embed.json").read_text())
        cal = json.loads(aemb.calib_path(seed, True).read_text())
        Z, ck = ce.embeddings(Path(e["npz"]), idx)
        if Path(ck).resolve() != Path(cal["checkpoint"]).resolve():
            raise SystemExit(f"{pre}: embeddings with checkpoint {ck}, the calibration is of {cal['checkpoint']}")
        if not np.isfinite(Z).all():
            raise SystemExit(f"{pre}: {int((~np.isfinite(Z).all(1)).sum())} non-finite embeddings")
        c = float(cal["c_median"])
        M[f"FORMA-DGCNN-Open d_F s{seed}"] = fp.distances(Z, I, J, ck, (c, c))["form_cal"].reshape(n, n)
        ctrl[f"{pre}|c"] = c
        ctrl[f"{pre}|c_embed_json"] = float(e.get("c_median", np.nan))
    return {"M": M, "P": P, "idx": idx, "R": R, "s": s, "gp": gp, "ctrl": ctrl, "icp": icp, "S_est": S_est,
            "k_icp": k_icp, "cs_ref": cs_ref}


def run() -> None:
    import conf_eval as ce
    import fact_paired as fp
    from scipy.stats import spearmanr
    import ma
    be = fp.be
    X = matrices()
    M, P, idx, R, s, gp, ctrl = (X[k] for k in ("M", "P", "idx", "R", "s", "gp", "ctrl"))
    icp, S_est, k_icp, cs_ref = (X[k] for k in ("icp", "S_est", "k_icp", "cs_ref"))
    # --- check: Spearman on the 398,000 no-crop rows (direction a -> b as the sources, non-finite = +inf) against the sources
    G = ce.gt_columns(s, R, be.zsum)
    rows = np.flatnonzero((R["ta"] != "crop") & (R["tb"] != "crop") & np.isfinite(G["fr"]))
    ia, ib = R["ia"][rows], R["ib"][rows]
    q = pd.read_csv(SRC_ME)
    q = q[(q["insieme_righe"] == "nocrop") & (q["passo"] == "confirmatory (+inf)")]
    src = {"Rigid ICP + composition": ("fr", float(pd.read_csv(SRC_COMP).iloc[0]["rho_a"]), f"{SRC_COMP.name}:2 rho_a")}
    if pd.read_csv(SRC_COMP).iloc[0]["colonna_a"] != "comp_est":
        raise SystemExit("check row of the composed ICP different from the expected one")
    for seed, f in SRC_DGO.items():
        dl = pd.read_csv(f)
        k = int(np.flatnonzero((dl["colonna_a"] == f"dgcnnopen_s{seed}|form_cal").to_numpy())[0])
        if not (dl.iloc[k]["gt"] == "fr" and dl.iloc[k]["insieme_righe"] == "nocrop"):
            raise SystemExit(f"{f}: row {k + 2} is not FR no-crop")
        src[f"FORMA-DGCNN-Open d_F s{seed}"] = ("fr", float(dl.iloc[k]["rho_a"]),
                                                f"{f.relative_to(EV)}:{k + 2} rho_a")
    for lab, col, gt in (("NoW metrical", "now_metrical", "fr"),
                         ("ULRSSM pairwise (pair_fr)", f"plugin:ulrssm/{gp['variants']['ulrssm']}|pair_fr", "fr"),
                         (ULR_SR, f"plugin:ulrssm/{gp['variants']['ulrssm']}|pair_sr", "sr"),
                         ("LPIPS (depth)", f"plugin:lpips/{gp['variants']['lpips']}|fr", "fr")):
        r = q[(q["colonna"] == col) & (q["gt"] == gt)]
        src[lab] = (gt, float(r["rho"].iloc[0]), f"{SRC_ME.relative_to(EV)} column {col}, gt {gt}")
    sp = {}
    for lab, (gt, ref, where) in src.items():
        x = M[lab][ia, ib]
        rho = float(spearmanr(np.where(np.isfinite(x), x, np.inf), G[gt][rows]).correlation)
        sp[lab] = {"gt": gt, "rho": rho, "fonte": ref, "fonte_dove": where, "abs": abs(rho - ref), "righe": int(len(rows)),
                   "non_finite": int((~np.isfinite(x)).sum())}
    ctrl["spearman_vs_fonti"] = sp
    # --- exhaustive triangle on the 1,000 no-crop meshes
    old = pd.read_csv(axe.THIS / "g_axioms_ext.csv")
    old = old[(old["prova"] == axe.TRI_E) & (old["insieme"] == "nocrop")].set_index("metodo")
    off = ~np.eye(len(P), dtype=bool)
    out, rep = [], {}
    for lab, (ref, reading) in METHODS.items():
        A0 = M[lab][np.ix_(P, P)]
        A = sym(A0)
        x = A[off]
        if np.isinf(x).any() or (np.isfinite(x) & (x <= 0)).any():
            raise SystemExit(f"{lab}: infinite or <= 0 distances off the diagonal")
        fin0 = np.isfinite(A0[off])
        both = fin0 & np.isfinite(A0.T[off])
        r = {"metodo": lab, "lettura": reading, **exhaustive_nan(A),
             "coppie_finite": int(np.isfinite(x).sum()) // 2, "coppie_totali": int(off.sum()) // 2,
             "asimmetria_max_rel": float(np.nanmax(np.abs(A0 - A0.T)[off][both] / A[off][both])) if both.any() else np.nan,
             "min_d": float(np.nanmin(x)), "post_hoc": "POST HOC / descriptive"}
        out.append(r)
        if ref is not None:
            o = old.loc[ref]
            rep[lab] = {"riga": ref, "n_violazioni": [r["n_violazioni"], int(o["n_violazioni"])],
                        "v_max": [r["v_max"], float(o["v_max_esaustivo"])], "n_terne": [r["n_terne"], int(o["n"])],
                        "ok": r["n_violazioni"] == int(o["n_violazioni"]) and r["n_terne"] == int(o["n"])
                        and abs(r["v_max"] - float(o["v_max_esaustivo"])) <= 1e-12}
        print(f"[triangle] {lab}: {r['n_violazioni']} / {r['n_terne']} ({100 * r['quota']:.4f}%), v max {r['v_max']:.4f}, "
              f"coverage {r['copertura']:.4f}", flush=True)
    ctrl["reproduction_g_axioms_ext"] = rep
    # LPIPS: the same triples split into 3 distinct subjects (pairs of the same subject removed) and the rest
    sP = np.asarray([x for x, _ in idx.keys])[P]
    A = sym(M["LPIPS (depth)"][np.ix_(P, P)])
    A[sP[:, None] == sP[None, :]] = np.nan
    r3 = exhaustive_nan(A)
    lp = next(r for r in out if r["metodo"] == "LPIPS (depth)")
    lp["triples_of_3_distinct_subjects"] = {k: r3[k] for k in ("n_terne", "n_violazioni", "quota", "v_max")}
    lp["triples_with_a_pair_of_the_same_subject"] = {"n_terne": lp["n_terne"] - r3["n_terne"],
                                                  "n_violazioni": lp["n_violazioni"] - r3["n_violazioni"]}
    lp["note_violazioni"] = (f"violations in triples with a pair of the same subject: "
                             f"{lp['n_violazioni'] - r3['n_violazioni']} of {lp['n_violazioni']}; in triples of 3 distinct "
                             f"subjects: {r3['n_violazioni']} of {r3['n_terne']}")
    # exhaustive_nan = axioms_ext.exhaustive on the full ICP matrix
    e_old = axe.exhaustive(sym(M["Rigid ICP, mm"][np.ix_(P, P)]))
    e_new = next(r for r in out if r["metodo"] == "Rigid ICP, mm")
    ctrl["exhaustive_nan_vs_axioms_ext"] = {"n_violazioni": [e_new["n_violazioni"], e_old["n_violazioni"]],
                                            "v_max": [e_new["v_max"], e_old["v_max_esaustivo"]],
                                            "ok": e_new["n_violazioni"] == e_old["n_violazioni"]
                                            and e_new["n_terne"] == e_old["n"] and e_new["v_max"] == e_old["v_max_esaustivo"]}
    # sensitivity (not in the table): composed ICP with the cs distance symmetrized BEFORE the composition
    Cs = ma.comp_rows(S_est[:, None], S_est[None, :], sym(icp["cs"]), k_icp, cs_ref)[np.ix_(P, P)]
    ctrl["sensibilita_icp_composto_cs_simmetrizzata_prima"] = exhaustive_nan(Cs)
    ctrl.update(tol=ax.TOL, terne_totali=N_TRI, simmetrizzazione="mean of the two directions (as ICP in axioms_ext)",
                campionamento="none (exhaustive)")
    res = {"label": "POST HOC / descriptive", "dominio": "Ava-256, 1,000 no-crop meshes (200 subjects x 5 topologies)",
           "prova": "triangle, unordered triple, exhaustive; v = (d_max - d_mid - d_min) / d_max; violation v > 1e-9",
           "methods": out, "controlli": ctrl}
    (THIS / "results.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    bad = [k for k, v in sp.items() if not v["abs"] <= 1e-9] + [k for k, v in rep.items() if not v["ok"]] + \
        ([] if ctrl["exhaustive_nan_vs_axioms_ext"]["ok"] else ["exhaustive_nan"])
    print(f"[triangle] {json.dumps(ctrl, default=str)}", flush=True)
    if bad:
        raise SystemExit(f"[triangle] checks NOT passed: {bad} (results.json)")


def pct(q: float) -> str:
    """Rounded cell: 2 decimals; below 0.005% 3 decimals; below 0.001% "<0.001" (never 0.00 with violations)."""
    p = 100 * q
    return f"{p:.2f}" if p >= 0.005 else (f"{p:.3f}" if p >= 0.001 else "<0.001")


def tex() -> None:
    """metric_column.tex (one cell per row of ``CELLS``: \\checkmark if 0 violations in all the methods of the cell,
    otherwise % of violated triples, with the coverage where the cell asks for it) and results.md (all methods)."""
    res = json.loads((THIS / "results.json").read_text())
    R = {r["metodo"]: r for r in res["methods"]}
    L = ["% Generated by experiments/runs/evidence/posthoc/capabilities/triangle/triangle.py tex (POST HOC, descriptive); do not "
         "edit by hand.",
         "% Metric column of tab:capabilities: Ava-256, 1,000 no-crop meshes, unordered triples with the three sides saved "
         "(exhaustive), violation v > 1e-9.",
         "% \\checkmark = 0 violations; otherwise % of violated triples; (cov.) = triples with the three sides saved / 166,167,000. "
         "Comment: methods, violated / evaluated, v max."]
    for cell, (meths, note) in CELLS.items():
        rs = [R[m] for m in meths]
        if len(rs) > 1 and any(r["n_violazioni"] for r in rs):
            raise SystemExit(f"{cell}: seeds with violations, a single cell is not enough")
        r = rs[0]
        txt = "$\\checkmark$" if r["n_violazioni"] == 0 else f"{pct(r['quota'])}\\%"
        if note and r["copertura"] < 1:
            txt += f" (cov.\\ {100 * r['copertura']:.0f}\\%)"
        L.append(f"{cell} & {txt} \\\\  % " + "; ".join(
            f"{x['metodo']}: {x['n_violazioni']:,} / {x['n_terne']:,}, v max {x['v_max']:+.4f}" for x in rs))
    md = ["# Triangle inequality on Ava-256 (POST HOC / descriptive)", "",
          "Data: `results.json` (generated by `triangle.py run`). 1,000 no-crop meshes, exhaustive, violation v > 1e-9. "
          "Cells of the Metric column in `metric_column.tex`; ULRSSM pair_sr is a secondary reading, outside the column.",
          "", "| method | reading | violated triples | % | v max | evaluated triples | coverage |", "|---|---|---|---|---|---|---|"]
    for r in res["methods"]:
        md.append(f"| {r['metodo']} | {r['lettura']} | {r['n_violazioni']:,} | {100 * r['quota']:.5g} | {r['v_max']:+.4f} | "
                  f"{r['n_terne']:,} | {100 * r['copertura']:.2f}% |")
    lp = R["LPIPS (depth)"]
    md += ["", f"LPIPS (depth): {lp['note_violazioni']}; v max on the triples of 3 distinct subjects "
               f"{lp['triples_of_3_distinct_subjects']['v_max']:+.4f}."]
    (THIS / "metric_column.tex").write_text("\n".join(L) + "\n")
    (THIS / "results.md").write_text("\n".join(md) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("stage", choices=("run", "tex"))
    a = p.parse_args()
    if a.stage == "run":
        run()
    tex()


if __name__ == "__main__":
    main()
