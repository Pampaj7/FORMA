#!/usr/bin/env python3
"""Mechanism of the fit composition (POST HOC, DESCRIPTIVE): k = 1, direct reading x alpha, shrinkage, shares of FR^2.

    experiments/run.sh v3_work/trainer/tools/fact_calib.py stage --in-dir <tmp>/in --table <tmp>/scale_table.npz
    experiments/outlineB/run_o3d.sh <this> icp --in-dir <tmp>/in --table <tmp>/scale_table.npz --workers 64   (cm_icp.sbatch)
    v3_work/unified_gt/run.sh <this> run --workers 8      (cm.sbatch; READS THE Ava-256 GT, descriptive only)
    v3_work/unified_gt/run.sh <this> tex                  (rows.tex from the CSVs)

``icp``: ICP + Chamfer in mm (``blmm.pair_metrics`` mm mode, fast step) on the SAME 297.000 synthetic held-out pairs
of ``fact_calib.baselines`` (same meshes staged by ``fact_calib.stage``, same seed = index of the pair),
coordinates of ``blmm.work_coords`` mm mode (center / L_d, distance x L_d = mm). Check: the same ICP in cs mode on
``N_CHECK`` pairs against ``factorized/calib_heldout_bl/fast.npz``. Output ``icp_heldout_mm.npz`` (outside git).

``run``:
  * alpha (synthetic held-out, the rule of k and c): alpha = median(FR GT, mm) / median(direct reading, mm) over the
    pairs of ``calib_e2/<model>.npz`` (fit: FR between the canonical identity meshes of the held-out vb_beta, the chain of
    ``ma_fits.canonical``) and of ``icp_heldout_mm.npz`` (ICP mm). FR GT = ``c3f/gt_frcal.npz`` x ``mm_per_unit_by_domain``
    (pairs of the same domain). Checks: recomputed k_can (``ma_fits.k_canonical``) = ``fits/k.json``; recomputed
    ICP k = ``factorized_calibration_bl.csv``; identity FR^2 = |dc|^2 + dS^2 + S_i S_j d_P^2 on the held-out GT
    (centroids and sizes from ``centroid_size_bfm_ict_gnm.npz``, d_P = ``c3f/gt_sr.npz``), i.e. FR GT really in mm.
  * Ava-256, nocrop rows, per-subject replicas (``ma.load``, ``ma.Pair``, ``ma.boot``; Spearman ``fm.replicas``):
    fit readings direct (FR on the canonical identity meshes), direct x alpha, k = 1 (sqrt(dS^2 + S_i S_j d_P^2)),
    composed (k_can); ICP mm, ICP mm x alpha, ICP composed (``comp_est``, k 1,708). Paired differences (``ma_fits.Paired``,
    ``dae_med`` = per-pair median of |e_a| - |e_b|) and replica-by-replica differences of MdAE and Spearman.
  * shares of FR^2 of the GT (rho = S_i S_j SR^2 / FR^2, size dS^2 / FR^2, translation = the rest) and of the fit
    (|dc|^2 / FR_fit^2); size shrinkage (S_fit against the centroid size of FR, per mesh) and shape shrinkage (fit d_P, and
    ICP cs / CS_ref, against d_SR = GT SR as Procrustes distance at size 1, the scale of k); prediction of the ratio
    d / FR of the composition from rho, shrinkage and k (formulas in ``predict``).
Outputs in ``experiments/runs/evidence/posthoc/composition_mech/``: ``alpha.json``, ``agreement.csv``, ``paired.csv``,
``shares.csv``, ``shrink.csv``, ``predict.csv``, ``controls.json``; ``rows.tex`` with ``tex``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

THIS = Path(__file__).resolve().parent
REPO = THIS.parents[4]
OUT = THIS
EV = REPO / "experiments/runs/evidence"
C3F = EV / "trainer_v3/ablations/c3f"
CS_TRAIN = REPO / "datasets/CANONICAL_GT/train/centroid_size_bfm_ict_gnm.npz"
ICP_NPZ = OUT / "icp_heldout_mm.npz"
N_CHECK = 500
FITS = {"gnm": "GNM Head fit", "flame2023": "FLAME 2023 fit"}
_C: dict = {}           # mode -> {name: (coordinates, offset)}; inherited by the workers (fork)


# ---------------------------------------------------------------------------------------------- icp held-out

def _icp_chunk(task):
    import blmm
    mode, items = task
    return [blmm.pair_metrics(_C[mode][a], _C[mode][b], s, mode, "fast")["rigid_icp_chamfer"] for a, b, s in items]


def icp_heldout(in_dir: Path, table: Path, workers: int) -> None:
    import multiprocessing as mp
    sys.path.insert(0, str(REPO / "v3_work/trainer/tools"))
    import fact_calib as fc
    with np.load(fc.OUT_BL / "fast.npz") as z:
        names, q, i, j = [str(x) for x in z["names"]], z["q"], z["i"], z["j"]
        dP_cs = np.asarray(z["dP"], np.float64)
    with np.load(table) as z:
        if sorted(str(x) for x in z["names"]) != names:
            raise SystemExit(f"{table}: meshes differ from fast.npz")
    i0, j0, dom = fc.heldout_pairs(names)
    if not (np.array_equal(q, np.arange(len(i0))) and np.array_equal(i0, i) and np.array_equal(j0, j)):
        raise SystemExit("pairs differ from fast.npz")
    prm = json.loads((fc.OUT_BL / "params.json").read_text())["domains"]
    with np.load(fc.OUT_BL / "scalars.npz") as z:
        if [str(x) for x in z["names"]] != names:
            raise SystemExit("scalars.npz: names differ")
        cs = np.asarray(z["cs"], np.float64)
    _C["mm"], _C["cs"] = {}, {}
    for k, (n, d) in enumerate(zip(names, dom)):
        Vmm, _ = fc.mesh_mm(in_dir / n, d)
        c = Vmm.mean(0)
        X = (Vmm - c) / prm[d]["L"]
        _C["mm"][n] = (X, c / prm[d]["L"])                                  # blmm.work_coords, mm mode
        _C["cs"][n] = ((Vmm - Vmm.mean(0)) / prm[d]["L"] * (prm[d]["cs_ref"] / cs[k]), np.zeros(3))   # fact_calib.baselines
    L = np.asarray([prm[d]["L"] for d in dom[i]])
    chk = np.sort(np.random.default_rng(1234).choice(len(i), N_CHECK, replace=False))
    out = {}
    with mp.get_context("fork").Pool(workers) as pool:
        for mode, sel in (("cs", chk), ("mm", np.arange(len(i)))):
            t0 = time.time()
            items = [(names[i[k]], names[j[k]], int(k)) for k in sel]
            res = pool.map(_icp_chunk, [(mode, items[s:s + 16]) for s in range(0, len(items), 16)], chunksize=1)
            out[mode] = np.asarray([v for block in res for v in block], np.float64) * L[sel]
            print(f"[cm-icp] {mode}: {len(sel)} pairs in {time.time() - t0:.0f}s, failed "
                  f"{int((~np.isfinite(out[mode])).sum())}", flush=True)
    cs_ref = np.asarray([prm[d]["cs_ref"] for d in dom[i[chk]]])
    dev = float(np.nanmax(np.abs(out["cs"] / cs_ref - dP_cs[chk])))
    print(f"[cm-icp] cs check against fast.npz on {N_CHECK} pairs: max {dev:.2e}", flush=True)
    np.savez(ICP_NPZ, names=np.asarray(names), i=i, j=j, domain=dom, icp_mm=out["mm"], check_idx=chk,
             check_dP_cs=out["cs"] / cs_ref, check_max_abs=dev, n_failed=int((~np.isfinite(out["mm"])).sum()))


# ---------------------------------------------------------------------------------------------- alpha

def by_domain(fr_gt, fr_m, dP_gt, dP_m, dom, q) -> dict:
    """Held-out, all pairs and per domain: alpha, k = median GT d_P / median d_P of the method, 1/k, LS slope
    through the origin of the method's d_P on GT d_P (the Ava slope estimator) and median of the per-pair ratio."""
    out = {}
    for d in ("tutti", "bfm", "ict", "gnm"):
        s = q & ((dom == d) if d != "tutti" else True)
        g, m = dP_gt[s], dP_m[s]
        k = float(np.median(g) / np.median(m))
        out[d] = {"n": int(s.sum()), "alpha": float(np.median(fr_gt[s]) / np.median(fr_m[s])), "k": k, "uno_su_k": 1 / k,
                  "pendenza_LS_dP_su_dPgt": float((g * m).sum() / (g * g).sum()), "rapporto_mediana": float(np.median(m / g))}
    return out


def alpha_heldout(cn) -> dict:
    """alpha of the fits and of ICP on the held-out pairs, checks of k and of the GT FR in mm."""
    import bp
    import ma_fits as mf
    kk = json.loads((mf.OUT / "k.json").read_text())
    with np.load(C3F / "gt_frcal.npz", allow_pickle=True) as z:
        G = np.asarray(z["D_orig"], np.float64)
        gpos = {str(n): k for k, n in enumerate(z["names"])}
    mpu = json.loads((C3F / "gt_frcal.json").read_text())["mm_per_unit_by_domain"]
    with np.load(C3F / "gt_sr.npz", allow_pickle=True) as z:
        Gs = np.asarray(z["D_orig"], np.float64)
        spos = {str(n): k for k, n in enumerate(z["names"])}
    dpu = float(json.loads((C3F / "gt_sr.json").read_text())["dP_per_unit"])
    with np.load(CS_TRAIN, allow_pickle=True) as z:
        cpos = {str(n): k for k, n in enumerate(z["names"])}
        S_gt, c_gt = np.asarray(z["S"], np.float64), np.asarray(z["centroid_mm"], np.float64)
    out, ctrl = {}, {}
    knew = mf.k_canonical(cn)
    ctrl["k_canonica_vs_k_json_max_abs"] = float(max(abs(knew[m]["k_canonica"] - kk[m]["k_canonica"]) for m in FITS))
    ref = None
    for m in FITS:
        with np.load(bp.OUT_ROOT / "calib_e2" / f"{m}.npz") as z:
            names, dom = [str(x) for x in z["names"]], np.asarray([str(x) for x in z["domain"]])
            beta, i, j = np.asarray(z["beta"], np.float64), z["pair_i"], z["pair_j"]
            dP_gt, dB = np.asarray(z["dP_gt"], np.float64), np.asarray(z["dP_B"], np.float64)
        if not (dom[i] == dom[j]).all():
            raise SystemExit("held-out pairs across different domains")
        sid = [n[:-4].split("_GTready_", 1)[0] for n in names]
        g, gs, gc = (np.asarray([p[s] for s in sid]) for p in (gpos, spos, cpos))
        fr_gt = G[g[i], g[j]] * np.asarray([mpu[d] for d in dom[i]])
        if ref is None:                                  # GT: equal for the two models (same pairs)
            ref = (names, i, j, fr_gt)
            rhs = ((c_gt[gc[i]] - c_gt[gc[j]]) ** 2).sum(1) + (S_gt[gc[i]] - S_gt[gc[j]]) ** 2 + \
                S_gt[gc[i]] * S_gt[gc[j]] * dP_gt ** 2
            ctrl["gt_heldout"] = {
                "dP_gt_vs_gt_sr_max_abs": float(np.abs(Gs[gs[i], gs[j]] * dpu - dP_gt).max()),
                "identita_FR2_rel_max": float(np.abs(fr_gt ** 2 - rhs).max() / np.median(fr_gt ** 2)),
                "identita_FR2_rel_mediana": float(np.median(np.abs(fr_gt ** 2 - rhs) / fr_gt ** 2)),
                "quota_forma_mediana": float(np.median(S_gt[gc[i]] * S_gt[gc[j]] * dP_gt ** 2 / fr_gt ** 2)),
                "FR_gt_mediana_mm": float(np.median(fr_gt))}
        elif not (ref[0] == names and np.array_equal(ref[1], i) and np.array_equal(ref[2], j)):
            raise SystemExit(f"{m}: held-out pairs differ from {list(FITS)[0]}")
        fmod = mf.full_model(m)
        M0, Bm = cn.sp.linear(fmod["dom"], {"V": fmod["V"], "basis": fmod["B"]})
        ok = np.isfinite(beta).all(1)
        a = cn.rigid_robust(cn.to_F(fmod["dom"], M0[None] + np.einsum("nk,kvd->nvd", beta[ok], Bm)))["a"]
        loc = -np.ones(len(beta), np.int64)
        loc[ok] = np.arange(ok.sum())
        D = cn.distances(a)
        fr_fit = np.where(ok[i] & ok[j], D[loc[i], loc[j]], np.nan)
        Z = (a - cn.centroid(a)[:, None]) / cn.centroid_size(a)[:, None, None]      # pre-shapes, as in k_canonical
        Dp = cn.distances(Z)
        dp_fit = np.where(ok[i] & ok[j], Dp[loc[i], loc[j]], np.nan)
        q = np.isfinite(fr_fit) & np.isfinite(fr_gt) & np.isfinite(dP_gt) & np.isfinite(dB)   # the pairs of k_canonical
        out[m] = {"alpha": float(np.median(fr_gt[q]) / np.median(fr_fit[q])), "mediana_FR_gt_mm": float(np.median(fr_gt[q])),
                  "mediana_diretta_mm": float(np.median(fr_fit[q])), "n_coppie": int(q.sum()),
                  "n_coppie_k": knew[m]["n_coppie"], "k_canonica": kk[m]["k_canonica"],
                  **by_domain(fr_gt, fr_fit, dP_gt, dp_fit, dom[i], q)}
        ctrl[f"{m}|k_can_da_dp_gram_vs_k_json"] = abs(out[m]["tutti"]["k"] - kk[m]["k_canonica"])
    z = np.load(ICP_NPZ)
    names, i, j, icp = [str(x) for x in z["names"]], z["i"], z["j"], np.asarray(z["icp_mm"], np.float64)
    if not (names == ref[0] and np.array_equal(i, ref[1]) and np.array_equal(j, ref[2])):
        raise SystemExit("icp_heldout_mm.npz: pairs differ from calib_e2")
    q = np.isfinite(icp) & np.isfinite(ref[3])
    import csv
    k0 = {r["key"]: float(r["k_median"]) for r in csv.DictReader(open(EV / "trainer_v3/factorized_calibration_bl.csv"))}
    with np.load(EV / "trainer_v3/factorized/calib_heldout_bl/fast.npz") as zz:
        dP_icp = np.asarray(zz["dP"], np.float64)
    kicp = float(np.median(dP_gt) / np.median(dP_icp))
    ctrl["k_icp_recomputed_vs_csv"] = abs(kicp - k0["icp_cs"])
    ctrl["icp_cs_controllo_vs_fast_npz_max_abs"] = float(z["check_max_abs"])
    out["icp"] = {"alpha": float(np.median(ref[3][q]) / np.median(icp[q])), "mediana_FR_gt_mm": float(np.median(ref[3][q])),
                  "mediana_diretta_mm": float(np.median(icp[q])), "n_coppie": int(q.sum()),
                  "n_fallite": int(z["n_failed"]), "k_icp": k0["icp_cs"],
                  **by_domain(ref[3], icp, dP_gt, dP_icp, np.asarray([str(x) for x in z["domain"]])[i], q)}
    out["definition"] = ("alpha = median(FR GT, mm) / median(direct reading, mm) over the synthetic held-out pairs of "
                          "k (fact_calib.heldout_pairs: same domain, different subjects and labels); FR GT = "
                          "c3f/gt_frcal.npz x mm_per_unit_by_domain; fit: FR between the canonical identity meshes of the "
                          "vb_beta of calib_e2/<model>.npz (cgt: to_F, rigid_robust, weights W); ICP: rigid_icp_chamfer "
                          "mm mode (cm.py icp)")
    return {"alpha": out, "ctrl": ctrl}


# ---------------------------------------------------------------------------------------------- Ava-256

def boot_med(x: np.ndarray, W: list) -> np.ndarray:
    """Weighted median of x per replica (W: weights per replica, the first = point)."""
    import ma
    o = np.argsort(x, kind="stable")
    return np.asarray([ma.wmed(x, o, w.astype(np.float64)) for w in W])


def rec(base: dict, name: str, x: np.ndarray) -> dict:
    import ma
    lo, hi = ma.ci(x)
    return {**base, "grandezza": name, "valore": float(x[0]), "lo": lo, "hi": hi}


def predict(rho, zeta, s, g, rS, k):
    """Predicted ratio d / FR per pair. A (the authors's formula): sqrt(rho (k s)^2 + (1 - rho) g), the rest of FR^2
    (size + translation) with the factor g on the size term. B (without translation, like the composition):
    sqrt(rho rS^2 (k s)^2 + zeta g), rS = median of S_fit / S_true (S_i S_j of the fit ~ rS^2 S_i S_j). Two g: b^2 (b =
    OLS slope of S_fit on S_true: only the systematic part, E[dS_fit^2] = b^2 dS^2 + 2 sigma^2 does not see the noise
    sigma of S_fit) and g_rms = sum w dS_fit^2 / sum w dS^2 over the pairs (systematic + noise)."""
    return np.sqrt(rho * (k * s) ** 2 + (1 - rho) * g), np.sqrt(rho * rS ** 2 * (k * s) ** 2 + zeta * g)


def run(workers: int) -> None:
    import pandas as pd
    sys.path.insert(0, str(REPO / "experiments/mm_agreement"))
    import ma
    import ma_fits as mf
    import bp_paired_e2 as bpe2
    import cgt
    ma.selftest()
    cn = cgt.Canon()
    t0 = time.time()
    AL = alpha_heldout(cn)
    al = AL["alpha"]
    print(f"[cm] alpha {json.dumps(al)}; {time.time() - t0:.0f}s", flush=True)
    (OUT / "alpha.json").write_text(json.dumps(al, indent=1) + "\n")
    ctrl = {"stamp": ma.stamp(), "heldout": AL["ctrl"]}
    # Ava ICP cs / CS_ref from the arguments of ma.comp_rows (ma.ava_view, called with k icp_cs and nicp_cs)
    cap, _cr = {}, ma.comp_rows

    def comp_rows(Sa, Sb, dcs, k, cs_ref):
        cap.setdefault(float(k), (np.asarray(dcs, np.float64), float(cs_ref)))
        return _cr(Sa, Sb, dcs, k, cs_ref)

    ma.comp_rows = comp_rows
    ns = ma.setup()
    Kc = {m: v["k_canonica"] for m, v in json.loads((mf.OUT / "k.json").read_text()).items() if m in FITS}
    X = ma.load("ava256", ns)
    import conf_common as cc                              # on sys.path via ma.ava_view
    sj = json.loads(cc.rp(cc.load(ma.AVA_SPEC)["gt"]["sr"]).with_suffix(".json").read_text())
    if sj.get("gt") != "sr" or "Procrustes" not in sj.get("units", ""):
        raise SystemExit(f"Ava GT SR: {sj}")
    dpu_sr = float(sj["dP_per_unit"])
    k_icp = ns["fp"].calibration_bl()["icp_cs"]
    rows = X["rows"]
    a, b, y, cnt = X["sa"][rows], X["sb"][rows], X["gt"][rows], X["counts"]
    ia, ib = X["ia"][rows], X["ib"][rows]
    W = [c[a] * c[b] for c in cnt]
    sr = X["gt_sr"][rows] * dpu_sr
    M = X["mesh"]
    Si, Sj = M["S_ref"][ia], M["S_ref"][ib]
    base = {"dominio": "ava256", "seme": X["seed"], "n_righe": int(len(rows)), "n_soggetti": X["n_subj"]}
    ctrl.update(n_righe=int(len(rows)), dP_per_unit_sr=dpu_sr, k_icp=k_icp, k_can=Kc)
    # shares of FR^2 of the GT (identity of train_fr_sr; translation = the rest, the Ava centroids are not saved)
    rho, zeta = Si * Sj * sr ** 2 / y ** 2, (Si - Sj) ** 2 / y ** 2
    tau = 1 - rho - zeta
    Sh, Sr, Pr = [], [], []
    for nm, x in (("rho_forma", rho), ("taglia", zeta), ("traslazione", tau)):
        Sh.append({**rec({**base, "chi": "GT (reference FR)"}, nm, boot_med(x, W)),
                   "q25": float(np.percentile(x, 25)), "q75": float(np.percentile(x, 75)), "fraction_neg": float((x < 0).mean())})
    cols, shrink, pm = {}, {}, {}
    for m, lab in FITS.items():
        bpv = X["bp_view"]
        fmod, ctx = mf.full_model(m), bpe2.fit_context(bpv, m)
        beta = mf.betas(bpv, m, X["keys"])
        can = mf.canonical(cn, fmod, beta, ctx["used"], Kc[m])
        # canonical centroids (same chain as ma_fits.canonical) for the translational term
        M0, Bm = cn.sp.linear(fmod["dom"], {"V": fmod["V"], "basis": fmod["B"]})
        ok = np.isfinite(beta).all(1)
        A_ = cn.rigid_robust(cn.to_F(fmod["dom"], M0[None] + np.einsum("nk,kvd->nvd", beta[ok], Bm)))["a"]
        c = np.full((len(beta), 3), np.nan)
        c[ok] = cn.centroid(A_)
        Sf = can["S"]
        ctrl[f"{m}|S_vs_ma_fits_max_abs"] = float(np.abs(cn.centroid_size(A_) - Sf[ok]).max())
        fr, dp = can["fr"][ia, ib], can["dp"][ia, ib]
        k1 = np.sqrt((Sf[ia] - Sf[ib]) ** 2 + Sf[ia] * Sf[ib] * dp ** 2)
        dc2 = ((c[ia] - c[ib]) ** 2).sum(1)
        ctrl[f"{m}|identita_FR2_max_abs"] = float(np.abs(fr ** 2 - dc2 - k1 ** 2).max())
        ctrl[f"{m}|k1_vs_comp_kcan_1"] = float(np.abs(np.sqrt((Sf[ia] - Sf[ib]) ** 2 + Sf[ia] * Sf[ib] * (Kc[m] * dp) ** 2)
                                                      - can["comp"][ia, ib]).max())
        cols.update({f"{m}|diretta": fr, f"{m}|diretta_alpha": al[m]["alpha"] * fr, f"{m}|k1": k1,
                     f"{m}|composta": can["comp"][ia, ib]})
        ch = {**base, "chi": lab}
        for nm, x in (("traslazione_fit", dc2 / fr ** 2), ("scarto_diretta_meno_k1_mm", fr - k1),
                      ("traslazione_fit_mm", np.sqrt(dc2))):
            Sh.append({**rec(ch, nm, boot_med(x, W)), "q25": float(np.percentile(x, 25)),
                       "q75": float(np.percentile(x, 75)), "fraction_neg": float((x < 0).mean())})
        # 3a size, per nocrop mesh
        sel = (M["topo"] != "crop") & np.isfinite(Sf)
        xs, ys, sub = M["S_ref"][sel], Sf[sel], M["subj"][sel]
        Wm = [cc_[sub].astype(np.float64) for cc_ in cnt]
        r = ys / xs

        def ols(w):
            mx, my = w @ xs / w.sum(), w @ ys / w.sum()
            sl = (w @ ((xs - mx) * (ys - my))) / (w @ ((xs - mx) ** 2))
            return sl, my - sl * mx
        OL = np.asarray([ols(w) for w in Wm])
        sh = {"n_mesh": int(sel.sum())}
        for nm, x, extra in (("S_fit/S_vero mediana", boot_med(r, Wm), {"q25": float(np.percentile(r, 25)),
                                                                         "q75": float(np.percentile(r, 75))}),
                             ("S_fit~S_vero pendenza OLS", OL[:, 0], {}), ("S_fit~S_vero intercetta OLS mm", OL[:, 1], {})):
            Sr.append({**rec({**base, "chi": lab, "n": int(sel.sum())}, nm, x), **extra})
            sh[nm] = float(x[0])
        # g_rms: sum w dS_fit^2 / sum w dS^2 over the pairs (the size term of the composition, noise included)
        dSf2, dS2 = (Sf[ia] - Sf[ib]) ** 2, (Si - Sj) ** 2
        G_ = np.asarray([(w @ dSf2) / (w @ dS2) for w in W])
        for nm, x in (("g_rms = sum dS_fit^2 / sum dS^2", G_), ("rapporto RMS dS_fit / dS", np.sqrt(G_))):
            Sr.append(rec({**base, "chi": lab, "n": int(len(rows))}, nm, x))
            sh[nm] = float(x[0])
        pm[m] = {"dSf2": dSf2, "Pf": Sf[ia] * Sf[ib], "dp": dp}
        # 3b shape, per pair: fit d_P against d_SR
        Sr += shape_shrink({**base, "chi": lab}, dp, sr, W, Kc[m], sh)
        shrink[m] = sh
    # ICP
    for c_ in ("mm_rigid_icp_chamfer", "comp_est"):
        if not np.isfinite(X["cols"][c_][rows]).all():
            raise SystemExit(f"{c_}: non-finite nocrop rows")
    dcs, cs_ref = cap[float(k_icp)]
    icp_dp = dcs[rows] / cs_ref
    cols.update({"icp|diretta": X["cols"]["mm_rigid_icp_chamfer"][rows],
                 "icp|diretta_alpha": al["icp"]["alpha"] * X["cols"]["mm_rigid_icp_chamfer"][rows],
                 "icp|composta": X["cols"]["comp_est"][rows]})
    sh = {}
    Sr += shape_shrink({**base, "chi": "rigid ICP (cs / CS_ref)"}, icp_dp, sr, W, k_icp, sh)
    shrink["icp"] = sh
    # agreement in mm
    Ag, V = [], {}
    for c_, x in cols.items():
        V[c_] = ma.boot(ma.Pair(x, y), a, b, cnt)
        Ag += ma.records(V[c_], {**base, "colonna": c_})
    # Spearman (alpha: invariant, not computed)
    sp_cols = [c_ for c_ in cols if not c_.endswith("_alpha")]
    Vs = ns["fm"].replicas({c_: cols[c_] for c_ in sp_cols}, {"fr": y, "sr": sr}, a, b, cnt,
                           {("nocrop", "-"): np.arange(len(rows))}, sp_cols, workers)[:, 0, 0]
    for mi, c_ in enumerate(sp_cols):
        lo, hi = ma.ci(Vs[:, mi])
        Ag.append({**base, "colonna": c_, "stat": "spearman_fr", "valore": float(Vs[0, mi]), "lo": lo, "hi": hi})
    # paired differences
    si = {s: k for k, s in enumerate(ma.STATS)}
    Pd = []
    pairs = [(f"{m}|k1", f"{m}|diretta") for m in FITS] + [(f"{m}|composta", f"{m}|diretta_alpha") for m in FITS] + \
            [(f"{m}|composta", f"{m}|k1") for m in FITS] + [("icp|composta", "icp|diretta_alpha")]
    for ca, cb in pairs:
        P = mf.Paired(cols[ca] - y, cols[cb] - y)
        T = np.array([P.stats(w) for w in W])
        dd = {"dae_med": T[:, 0], "dae_mean": T[:, 1]}
        for st in ("mdae", "bias_med", "ccc", "ratio_med"):
            dd[f"d{st}"] = V[ca][:, si[st]] - V[cb][:, si[st]]
        if ca in sp_cols and cb in sp_cols:
            dd["dspearman"] = Vs[:, sp_cols.index(ca)] - Vs[:, sp_cols.index(cb)]
        for st, x in dd.items():
            lo, hi = ma.ci(x)
            Pd.append({**base, "a": ca, "b": cb, "stat": st, "delta": float(x[0]), "lo": lo, "hi": hi,
                       "p_le0": float((x[1:] <= 0).mean())})
    # prediction of the ratio d / FR (per pair, then median; s, b, rS = point estimates, conditional CIs)
    for m, lab in FITS.items():
        s_, b_, rS = shrink[m]["d_P,fit~d_SR pendenza per l'origine"], shrink[m]["S_fit~S_vero pendenza OLS"], \
            shrink[m]["S_fit/S_vero mediana"]
        gr = shrink[m]["g_rms = sum dS_fit^2 / sum dS^2"]
        for lett, k in (("k1", 1.0), ("composta", Kc[m])):
            pa, pb = predict(rho, zeta, s_, b_ ** 2, rS, k)
            pa2, pb2 = predict(rho, zeta, s_, gr, rS, k)
            plug = float(np.sqrt(np.median(rho) * (k * s_) ** 2 + (1 - np.median(rho)) * b_ ** 2))
            plug2 = float(np.sqrt(np.median(rho) * (k * s_) ** 2 + (1 - np.median(rho)) * gr))
            obs = V[f"{m}|{lett}"]
            pp = {**base, "chi": lab, "lettura": lett, "k": k, "s": s_, "b": b_, "g": b_ ** 2, "g_rms": gr, "rS": rS}
            # substitution: B (g = b^2) with one term at a time replaced by the fit value on the pair
            P_ = pm[m]
            terms = {"taglia": (zeta * b_ ** 2, P_["dSf2"] / y ** 2), "prodotto": (rS ** 2 * Si * Sj, P_["Pf"]),
                     "forma": ((k * s_ * sr) ** 2, (k * P_["dp"]) ** 2)}

            def sub(*act):
                t = {n: v[1] if n in act else v[0] for n, v in terms.items()}
                return np.sqrt(t["taglia"] + t["prodotto"] * t["forma"] / y ** 2)
            ctrl[f"{m}|{lett}|sostituzione_tutte_vs_osservato_max_abs"] = float(
                np.abs(sub("taglia", "prodotto", "forma") - cols[f"{m}|{lett}"] / y).max())
            for nm, x in (("A' (g_rms) predicted ratio (per-pair median)", boot_med(pa2, W)),
                          ("A' (g_rms) predicted relative bias %", 100 * (boot_med(pa2, W) - 1)),
                          ("A' (g_rms) predicted bias mm (per-pair median)", boot_med((pa2 - 1) * y, W)),
                          ("B' (g_rms) predicted ratio (per-pair median)", boot_med(pb2, W)),
                          ("substitution B: fit size only", boot_med(sub("taglia"), W)),
                          ("substitution B: fit shape only", boot_med(sub("forma"), W)),
                          ("substitution B: product of the fit sizes only", boot_med(sub("prodotto"), W)),
                          ("substitution B: fit size and shape", boot_med(sub("taglia", "forma"), W))):
                Pr.append(rec(pp, nm, x))
            Pr.append({**pp, "grandezza": "A' (g_rms) predicted ratio, plug-in with the median of rho", "valore": plug2,
                       "lo": np.nan, "hi": np.nan})
            for nm, x in (("A predicted ratio (per-pair median)", boot_med(pa, W)),
                          ("A predicted relative bias %", 100 * (boot_med(pa, W) - 1)),
                          ("A predicted bias mm (per-pair median)", boot_med((pa - 1) * y, W)),
                          ("B predicted ratio (per-pair median)", boot_med(pb, W)),
                          ("B predicted relative bias %", 100 * (boot_med(pb, W) - 1)),
                          ("B predicted bias mm (per-pair median)", boot_med((pb - 1) * y, W)),
                          ("observed median ratio", obs[:, si["ratio_med"]]),
                          ("observed relative bias %", 100 * (obs[:, si["ratio_med"]] - 1)),
                          ("observed bias mm", obs[:, si["bias_med"]]),
                          ("observed MdRE %", obs[:, si["mdre_pct"]])):
                Pr.append(rec(pp, nm, x))
            Pr.append({**pp, "grandezza": "A predicted ratio, plug-in with the median of rho", "valore": plug,
                       "lo": np.nan, "hi": np.nan})
            if lett == "k1":                               # the direct one: same prediction A (the authors: direct = k = 1)
                o2 = V[f"{m}|diretta"]
                for nm, x in (("observed direct median ratio", o2[:, si["ratio_med"]]),
                              ("observed direct relative bias %", 100 * (o2[:, si["ratio_med"]] - 1)),
                              ("observed direct bias mm", o2[:, si["bias_med"]]),
                              ("observed direct MdRE %", o2[:, si["mdre_pct"]])):
                    Pr.append(rec(pp, nm, x))
    # checks against the sources
    agr = pd.read_csv(mf.OUT / "agreement.csv").query("dominio == 'ava256'").set_index(["colonna", "stat"])
    spc = pd.read_csv(mf.OUT / "canonical_appendix/spearman.csv").query("dominio == 'ava256' and gt == 'fr'").set_index("colonna")
    aus = pd.read_csv(EV / "posthoc/fit_audit/composition/ava_spearman.csv").query(
        "gt == 'fr' and insieme_righe == 'nocrop' and colonna == 'comp_icp_cs_est'")
    A = pd.DataFrame(Ag).set_index(["colonna", "stat"])
    dev = []
    for m in FITS:
        for mine, src in (("diretta", "canonica|fr"), ("composta", "canonica|comp")):
            for st in ("mdae", "bias_med", "ccc"):
                dev.append(max(abs(A.loc[(f"{m}|{mine}", st), k] - agr.loc[(f"{m}|{src}", st), k]) for k in ("valore", "lo", "hi")))
            r = spc.loc[f"{m}|{src}"]
            dev.append(max(abs(A.loc[(f"{m}|{mine}", "spearman_fr"), k] - r[kk]) for k, kk in
                           (("valore", "rho"), ("lo", "ic_lo"), ("hi", "ic_hi"))))
    if len(aus) != 1:
        raise SystemExit(f"ava_spearman.csv: {len(aus)} rows of comp_icp_cs_est")
    r = aus.iloc[0]
    dev.append(max(abs(A.loc[("icp|composta", "spearman_fr"), k] - r[kk]) for k, kk in
                   (("valore", "rho"), ("lo", "ic_lo"), ("hi", "ic_hi"))))
    old = pd.read_csv(ma.OUT / "agreement.csv").query("dominio == 'ava256' and colonna == 'mm_rigid_icp_chamfer' and stat == 'ratio_med'").iloc[0]
    dev.append(max(abs(A.loc[("icp|diretta", "ratio_med"), k] - old[k]) for k in ("valore", "lo", "hi")))
    ctrl["vs_fonti"] = {"celle": len(dev), "max_abs": float(max(dev)),
                        "fonti": ["fits/agreement.csv", "fits/canonical_appendix/spearman.csv",
                                  "fit_audit/composition/ava_spearman.csv", "mm_agreement/agreement.csv"]}
    ctrl["secondi"] = time.time() - t0
    for n, T in (("agreement", Ag), ("paired", Pd), ("shares", Sh), ("shrink", Sr), ("predict", Pr)):
        pd.DataFrame(T).to_csv(OUT / f"{n}.csv", index=False)
    (OUT / "controls.json").write_text(json.dumps(ctrl, indent=1, default=str) + "\n")
    print(f"[cm] controls {json.dumps(ctrl, default=str)}", flush=True)
    if ctrl["vs_fonti"]["max_abs"] > 1e-9:
        raise SystemExit("[cm] checks against the sources NOT passed (controls.json)")


def shape_shrink(base: dict, dp: np.ndarray, sr: np.ndarray, W: list, k: float, sh: dict) -> list:
    """Per-pair ratio d_P / d_SR (median, IQR), ratio of the medians (the estimator of 1/k) and slope through
    the origin sum w x y / sum w x^2, against 1 / k; ``k_x_valore`` = k x estimate (1 = shrinkage compensated by k)."""
    q = sr > 0
    r = dp[q] / sr[q]
    Wq = [w[q] for w in W]
    sl = np.asarray([(w @ (sr[q] * dp[q])) / (w @ (sr[q] ** 2)) for w in Wq])
    out = []
    for nm, x, extra in (("d_P,fit/d_SR mediana", boot_med(r, Wq), {"q25": float(np.percentile(r, 25)),
                                                                     "q75": float(np.percentile(r, 75))}),
                         ("d_P,fit/d_SR rapporto delle mediane", boot_med(dp[q], Wq) / boot_med(sr[q], Wq), {}),
                         ("d_P,fit~d_SR pendenza per l'origine", sl, {})):
        lo, hi = np.percentile(x[1:], [2.5, 97.5])
        out.append({**base, "grandezza": nm, "valore": float(x[0]), "lo": float(lo), "hi": float(hi), "n": int(q.sum()),
                    "uno_su_k": 1.0 / k, "k": k, "k_x_valore": k * float(x[0]), "k_x_lo": k * float(lo),
                    "k_x_hi": k * float(hi), **extra})
        sh[nm] = float(x[0])
    return out


# ---------------------------------------------------------------------------------------------- tex

def tex() -> None:
    import pandas as pd
    A = pd.read_csv(OUT / "agreement.csv").set_index(["colonna", "stat"])
    S = pd.read_csv(OUT / "shrink.csv").set_index(["chi", "grandezza"])
    Pr = pd.read_csv(OUT / "predict.csv").set_index(["chi", "lettura", "grandezza"])
    Sh = pd.read_csv(OUT / "shares.csv").set_index(["chi", "grandezza"])
    al = json.loads((OUT / "alpha.json").read_text())
    kk = json.loads((REPO / "experiments/runs/evidence/posthoc/mm_agreement/fits/k.json").read_text())

    def ci(r, d=2, sign=False):
        f = (lambda v: f"{v:+.{d}f}".replace("-", "$-$")) if sign else (lambda v: f"{v:.{d}f}".replace("-", "$-$"))
        return f"\\ci{{{f(r['valore'])}}}{{{f(r['lo'])}}}{{{f(r['hi'])}}}"

    lab = {"gnm": "GNM Head fit", "flame2023": "FLAME 2023 fit", "icp": "Rigid ICP"}
    reads = {"diretta": "direct (FR on fit / ICP mm)", "diretta_alpha": "direct $\\times\\,\\alpha$", "k1": "$k{=}1$",
             "composta": "composed"}
    L = ["% Generated by experiments/runs/evidence/posthoc/composition_mech/cm.py tex (POST HOC, DESCRIPTIVE); do not edit by hand.",
         "% Ava-256 (descr.), 398.000 nocrop pairs, 200 subjects, 1000 per-subject replicas (seed 20261011), 95% percentile CI.",
         "% Fit: canonical reading (1.478 points). alpha = median GT FR / median direct reading over the 297.000 synthetic "
         "held-out pairs (alpha.json); composed k: fit k_can (fits/k.json), ICP 1,708 (estimated size + ICP cs k).",
         "% Spearman of direct x alpha = that of direct (invariant by construction, --). Sources: agreement.csv, shrink.csv, shares.csv, predict.csv.",
         "% Block 1: method & reading & factor & Spearman & MdAE (mm) & bias (mm) & CCC \\\\"]
    for m in ("gnm", "flame2023", "icp"):
        for r_, rl in reads.items():
            c_ = f"{m}|{r_}"
            if (c_, "mdae") not in A.index:
                continue
            fac = {"diretta": "--", "k1": "$k{=}1$", "diretta_alpha": f"$\\alpha{{=}}{al[m]['alpha']:.3f}$",
                   "composta": f"$k{{=}}{(kk[m]['k_canonica'] if m != 'icp' else al['icp']['k_icp']):.3f}$"}[r_]
            sp = "--" if r_ == "diretta_alpha" else ci(A.loc[(c_, "spearman_fr")], 3)
            L.append(f"{lab[m]} & {rl} & {fac} & {sp} & {ci(A.loc[(c_, 'mdae')])} & {ci(A.loc[(c_, 'bias_med')], sign=True)} & "
                     f"{ci(A.loc[(c_, 'ccc')], 3)} \\\\")
    L.append("% Block 2 (shrinkage, Ava; fit and ICP): method & S_fit/S_true median [CI] & OLS slope S_fit~S_true [CI] & RMS ratio dS_fit/dS [CI] & "
             "d_P/d_SR per-pair median [CI] & d_P/d_SR ratio of the medians [CI] & slope through the origin d_P~d_SR [CI] & "
             "k x ratio of the medians & k x slope & 1/k (held-out) & held-out LS slope \\\\")
    for m, chi in (("gnm", "GNM Head fit"), ("flame2023", "FLAME 2023 fit"), ("icp", "rigid ICP (cs / CS_ref)")):
        size = [ci(S.loc[(chi, g)], 3) if (chi, g) in S.index else "--"
                for g in ("S_fit/S_vero mediana", "S_fit~S_vero pendenza OLS", "rapporto RMS dS_fit / dS")]
        shp = [ci(S.loc[(chi, g)], 3) for g in ("d_P,fit/d_SR mediana", "d_P,fit/d_SR rapporto delle mediane",
                                                "d_P,fit~d_SR pendenza per l'origine")]
        kx = [f"{S.loc[(chi, g), 'k_x_valore']:.3f}" for g in ("d_P,fit/d_SR rapporto delle mediane",
                                                               "d_P,fit~d_SR pendenza per l'origine")]
        L.append(f"{lab[m]} & " + " & ".join(size + shp + kx) + f" & {al[m]['tutti']['uno_su_k']:.3f} & "
                 f"{al[m]['tutti']['pendenza_LS_dP_su_dPgt']:.3f} \\\\")
    L.append("% Block 3 (synthetic held-out per domain): method & domain & n pairs & alpha & 1/k & LS slope d_P~d_P,GT \\\\")
    for m in ("gnm", "flame2023", "icp"):
        for d in ("tutti", "bfm", "ict", "gnm"):
            r = al[m][d]
            L.append(f"{lab[m]} & {d if d != 'tutti' else 'all'} & {r['n']:,}".replace(",", "{,}") +
                     f" & {r['alpha']:.3f} & {r['uno_su_k']:.3f} & {r['pendenza_LS_dP_su_dPgt']:.3f} \\\\")
    L.append("% Block 4 (shares of FR^2 of the GT and prediction d/FR): method & reading & median rho [CI] & size share & translation share & "
             "predicted A (g=b^2) [CI] & predicted A' (g=g_rms) [CI] & predicted B (g=b^2) [CI] & observed ratio [CI] \\\\")
    sh = [ci(Sh.loc[("GT (reference FR)", g)], 3) for g in ("rho_forma", "taglia", "traslazione")]
    for m in FITS:
        for lett, rl in (("k1", "$k{=}1$"), ("composta", "composed")):
            p = Pr.loc[(lab[m], lett)]
            L.append(f"{lab[m]} & {rl} & " + " & ".join(sh) + " & " + " & ".join(
                ci(p.loc[g], 3) for g in ("A predicted ratio (per-pair median)",
                                          "A' (g_rms) predicted ratio (per-pair median)",
                                          "B predicted ratio (per-pair median)", "observed median ratio")) + " \\\\")
    L.append("% Block 5 (substitution, base B with g=b^2; one term at a time with the fit value on the pair): method & reading & B & "
             "size only & shape only & product of the sizes only & size and shape & observed \\\\")
    for m in FITS:
        for lett, rl in (("k1", "$k{=}1$"), ("composta", "composed")):
            p = Pr.loc[(lab[m], lett)]
            L.append(f"{lab[m]} & {rl} & " + " & ".join(ci(p.loc[g], 3) for g in (
                "B predicted ratio (per-pair median)", "substitution B: fit size only",
                "substitution B: fit shape only", "substitution B: product of the fit sizes only",
                "substitution B: fit size and shape", "observed median ratio")) + " \\\\")
    (OUT / "rows.tex").write_text("\n".join(L) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("stage", choices=("icp", "run", "tex"))
    p.add_argument("--in-dir", type=Path)
    p.add_argument("--table", type=Path)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    if a.stage == "icp":
        icp_heldout(a.in_dir, a.table, a.workers)
        return
    if a.stage == "run":
        run(a.workers)
    tex()


if __name__ == "__main__":
    main()
