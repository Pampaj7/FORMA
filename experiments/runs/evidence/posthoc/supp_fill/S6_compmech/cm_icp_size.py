#!/usr/bin/env python3
"""Cells "--" of Rigid ICP in the lower block of supp:tab:compmech: estimated size against true size (POST HOC,
descriptive; only ALREADY SAVED quantities, no distance recomputed).

    v3_work/unified_gt/run.sh experiments/runs/evidence/posthoc/supp_fill/S6_compmech/cm_icp_size.py   (READS THE GT of Ava-256)

The composition of rigid ICP (``comp_est``, ``ma.comp_rows`` with k ICP cs 1.708) uses as size the centroid size
estimated from the mesh (``blmm.scalars_of(...)["cs"]``, the column est_cs). The three size columns of the block (S/S
median, OLS slope, RMS ratio dS/dS) are computed for that size with the code of the block "3a taglia" of
``composition_mech/cm.py run`` (same nocrop meshes, same 1,000 replicates per subject of ``ma.load``, seed 20261011).
Check, before the new numbers: the same three quantities for the GNM and FLAME 2023 fits (S of ``ma_fits.canonical``)
against ``composition_mech/shrink.csv``; the size used by ``comp_est``, captured from the arguments of ``ma.comp_rows``
(as cm.py), must coincide with the one read here. Outputs here: ``results.json``, ``rows.tex``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

THIS = Path(__file__).resolve().parent
REPO = THIS.parents[5]
CM = REPO / "experiments/runs/evidence/posthoc/composition_mech"
TEX = REPO / "paper/main_paper_20261118.tex"
sys.path.insert(0, str(CM))
sys.path.insert(0, str(REPO / "experiments/mm_agreement"))
import cm  # noqa: E402  (read only)

NAMES = ("S_fit/S_vero mediana", "S_fit~S_vero pendenza OLS", "rapporto RMS dS_fit / dS")
TOL = 1e-9          # the fits change by ~1e-11 across CPU types (capabilities/min_d)


def size_stats(Sx: np.ndarray, X: dict, W: list) -> dict:
    """Block "3a taglia" of cm.run for a per-mesh size Sx (nocrop rows, replicates per subject)."""
    import ma
    M, cnt = X["mesh"], X["counts"]
    rows = X["rows"]
    ia, ib = X["ia"][rows], X["ib"][rows]
    Si, Sj = M["S_ref"][ia], M["S_ref"][ib]
    sel = (M["topo"] != "crop") & np.isfinite(Sx)
    xs, ys, sub = M["S_ref"][sel], Sx[sel], M["subj"][sel]
    Wm = [cc_[sub].astype(np.float64) for cc_ in cnt]
    r = ys / xs

    def ols(w):
        mx, my = w @ xs / w.sum(), w @ ys / w.sum()
        sl = (w @ ((xs - mx) * (ys - my))) / (w @ ((xs - mx) ** 2))
        return sl, my - sl * mx
    OL = np.asarray([ols(w) for w in Wm])
    dSf2, dS2 = (Sx[ia] - Sx[ib]) ** 2, (Si - Sj) ** 2
    G_ = np.asarray([(w @ dSf2) / (w @ dS2) for w in W])
    out = {"n_mesh": int(sel.sum())}
    for nm, x in zip(NAMES, (cm.boot_med(r, Wm), OL[:, 0], np.sqrt(G_))):
        lo, hi = ma.ci(x)
        out[nm] = {"valore": float(x[0]), "lo": float(lo), "hi": float(hi)}
    return out


def ci3(r: dict) -> str:
    f = lambda v: f"{v:.3f}".replace("-", "$-$")  # noqa: E731  (as cm.tex, 3 decimals)
    return f"\\ci{{{f(r['valore'])}}}{{{f(r['lo'])}}}{{{f(r['hi'])}}}"


def main() -> None:
    import pandas as pd
    import ma
    import ma_fits as mf
    import bp_paired_e2 as bpe2
    import cgt
    ma.selftest()
    cn = cgt.Canon()
    cap, _cr = {}, ma.comp_rows

    def comp_rows(Sa, Sb, dcs, k, cs_ref):                # as cm.run: arguments of comp_est captured
        cap.setdefault(float(k), (np.asarray(Sa, np.float64), np.asarray(Sb, np.float64)))
        return _cr(Sa, Sb, dcs, k, cs_ref)

    ma.comp_rows = comp_rows
    ns = ma.setup()
    Kc = {m: v["k_canonica"] for m, v in json.loads((mf.OUT / "k.json").read_text()).items() if m in cm.FITS}
    X = ma.load("ava256", ns)
    rows, cnt = X["rows"], X["counts"]
    a, b = X["sa"][rows], X["sb"][rows]
    W = [c[a] * c[b] for c in cnt]
    res = {"seme": X["seed"], "n_righe": int(len(rows)), "n_soggetti": X["n_subj"], "methods": {}, "controlli": {}}
    # check: GNM and FLAME 2023 fits (canonical size) against shrink.csv
    S = pd.read_csv(CM / "shrink.csv").set_index(["chi", "grandezza"])
    dev = {}
    for m, lab in cm.FITS.items():
        bpv = X["bp_view"]
        fmod, ctx = mf.full_model(m), bpe2.fit_context(bpv, m)
        beta = mf.betas(bpv, m, X["keys"])
        Sf = mf.canonical(cn, fmod, beta, ctx["used"], Kc[m])["S"]
        st = size_stats(Sf, X, W)
        res["methods"][lab] = st
        dev[lab] = max(abs(st[g][k] - S.loc[(lab, g), k]) for g in NAMES for k in ("valore", "lo", "hi"))
    res["controlli"]["fit_vs_shrink_csv_max_abs"] = dev
    # ICP: centroid size estimated from the mesh, the one of comp_est
    blmm = ns["fm"].blmm
    sc = blmm.scalars_of(X["bp_view"])
    S_est = np.asarray([sc[blmm.rel(blmm.mesh_path(X["bp_view"], x, t))]["cs"] for x, t in X["keys"]], np.float64)
    k_icp = float(ns["fp"].calibration_bl()["icp_cs"])
    Sa, Sb = cap[k_icp]
    res["controlli"]["S_est_vs_comp_est_max_abs"] = float(max(np.abs(Sa - S_est[X["ia"]]).max(), np.abs(Sb - S_est[X["ib"]]).max()))
    res["controlli"]["k_icp_cs"] = k_icp
    res["methods"]["Rigid ICP (estimated size della composition)"] = size_stats(S_est, X, W)
    ok = max(dev.values()) <= TOL and res["controlli"]["S_est_vs_comp_est_max_abs"] == 0.0
    res["reproduction_superata"] = bool(ok)
    (THIS / "results.json").write_text(json.dumps(res, indent=1) + "\n")
    print(f"[cm-icp-size] checks {json.dumps(res['controlli'])}", flush=True)
    if not ok:
        raise SystemExit("[cm-icp-size] reproduction NOT passed: no row written")
    # row of the lower block: the three "--" cells replaced, the rest of the printed row unchanged
    lines = TEX.read_text().splitlines()
    st_ = next(k for k, x in enumerate(lines) if "\\label{supp:tab:compmech}" in x)
    line = next(x for x in lines[st_:] if x.lstrip().startswith("Rigid ICP & -- & -- & -- & "))
    icp = res["methods"]["Rigid ICP (estimated size della composition)"]
    new = line.replace("Rigid ICP & -- & -- & -- & ", "Rigid ICP & " + " & ".join(ci3(icp[g]) for g in NAMES) + " & ", 1)
    (THIS / "rows.tex").write_text(new + "\n")
    for lab in cm.FITS.values():
        print(f"[cm-icp-size] {lab}: " + " & ".join(ci3(res['methods'][lab][g]) for g in NAMES), flush=True)
    print(f"[cm-icp-size] {new}", flush=True)


if __name__ == "__main__":
    main()
