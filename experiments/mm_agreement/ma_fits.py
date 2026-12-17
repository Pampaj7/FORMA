#!/usr/bin/env python3
"""3DMM fits vB (GNM Head, FLAME 2023) against FR in mm, next to FORMA (POST HOC, DESCRIPTIVE): supp:tab:mm.

    v3_work/unified_gt/run.sh experiments/mm_agreement/ma_fits.py run      (ma_fits.sbatch; READS THE GT, also of Ava-256)
    v3_work/unified_gt/run.sh experiments/mm_agreement/ma_fits.py report   (results.md from the CSVs)

Rows, masks, seeds, replicates and FORMA columns: those of ``ma.py`` (``ma.setup`` / ``ma.load``: the nocrop rows
of supp:tab:mm, Ava-256 with rows and replicates of the frozen run). Coefficients: ``vb_beta`` of ``fit_e1.npz``
(variant B of tab:main), no new fit. Two regions, four readings per model:
  * ``modello`` (those of tab:main): on the model region voted on the domain (``bp.region``; FaMoS: voted on the 15
    evaluated scans), area weights of the model's mu (``bp.mesh_distances``):
      ``fr``   = weighted RMS after the weighted rigid LS towards mu, mm;
      ``comp`` = sqrt((S_i - S_j)^2 + S_i S_j (k d_P)^2), S = centroid size of the identity mesh on the region (mm),
                 d_P = SR / S(mu) (SR in mm at the size of mu, hence d_P dimensionless): mm. k = ``calib_e2/k.json``
                 (synthetic held-out sets: GNM 1.698, FLAME 2023 1.610).
  * ``canonica``: the WHOLE identity mesh (mean + bases of the model file, +1 sigma as the loader) brought onto the
    1,478 points of the unified region with the barycentric map of the reference space (``Space.map``: ``gnm`` on the
    GNM head, ``flame`` on the FLAME topology, the same as FLAME 2023), GT-F frame (``Canon.to_F``), robust
    rigid alignment towards mu (``Canon.rigid_robust``) and weights w: the ``train_fr_sr`` chain that produces the GT FR.
      ``fr``   = sqrt(sum_v W_v ||a_i - a_j||^2), mm (the definition of FR);
      ``comp`` = the same composition with canonical S and d_P (d_P = distance of the pre-shapes at size 1, as SR) and
                 k_can recalibrated on the CANONICAL d_P with the same rule and the same held-out sets as the model's k
                 (``k_canonical``: ``calib_e2/<model>.npz``, k = median(GT d_P) / median(canonical d_P of the fit) on the
                 pairs with both finite; no evaluation data). The k values and their definition in ``k.json``.
    Coverage: area (weights W) of the canonical points whose three map vertices fall in the fit region (the rest is
    extrapolated from the model prior).
Statistics (``ma.Pair``, subject-level replicate weights, 95% percentile CI) and, paired on the same replicates for
FORMA (Compact s1, Full, Open; calibrated c) - fit: ``dmdae`` = MdAE(FORMA) - MdAE(fit); ``dae_med`` = weighted median of
|e_FORMA| - |e_fit| per pair; ``dae_mean`` = mean (= delta MAE). Negative = FORMA closer to FR. Rows: nocrop
with all fit readings finite (check: = nocrop). Checks: reading ``modello`` = columns of ``ma.py``;
exact identity FR^2 = |c_i - c_j|^2 + (S_i - S_j)^2 + S_i S_j d_P^2 on the canonical readings; whole mean and bases
restricted to the loader's region = those of the loader. Outputs in ``experiments/runs/evidence/posthoc/mm_agreement/fits/``:
``agreement.csv``, ``deltas.csv``, ``size.csv`` (canonical S of the fits against the centroid size of FR), ``controls.json``,
``k.json``, ``results.md`` (the "Reading" section is generated from the CSVs: verdicts per cell, CIs excluding 0).
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np
import pandas as pd

import ma

REPO, EXPERIMENTS = ma.REPO, ma.EXPERIMENTS
OUT = ma.OUT / "fits"
FITS = {"gnm": "GNM Head fit", "flame2023": "FLAME 2023 fit"}
OURS = {"factorized_s1234": "Compact s1", "massive_main": "Full", "massive_open": "Open"}
READ = {"modello": "model region", "canonica": "canonical region"}
for _p in ("v3_work/canonical_gt", "v3_work/unified_gt", "experiments/baselines_param", "experiments/zs3dmm", "v2_work/genflame", "."):
    if str(REPO / _p) not in sys.path:
        sys.path.append(str(REPO / _p))


# ------------------------------------------------------------------------------------------------- models

def full_model(name: str) -> dict:
    """Mean and identity bases on the WHOLE mesh of the file (native units, +1 sigma as the loader), loader region,
    key of the reference-space map."""
    import bp
    from v3_work.mm import loaders
    loader, dom = bp.MODELS[name][0], bp.MODELS[name][1]
    mm = loaders.LOADERS[loader](loader)
    if name == "gnm":
        import gnm_model
        g = gnm_model.load_gnm(loaders.model_path(loader))
        V, B = np.asarray(g["v_template"], np.float64), np.asarray(g["shapedirs"], np.float64)
    else:
        from flame_model import load_flame
        f = load_flame(str(loaders.model_path(loader)))
        V, B = np.asarray(f["v_template"], np.float64), np.asarray(f["shapedirs"], np.float64)[:, :, :mm.id_basis.shape[2]]
    reg = np.asarray(mm.region_vertices, np.int64)
    import domains                                      # the mesh on which the reference-space map is built
    Vd = domains.template(dom)["V"]
    if name == "gnm":                                   # gnm_model adds the quad centers after the file vertices
        if float(np.abs(V[:len(Vd)] - Vd).max()) > 1e-9:
            raise SystemExit("gnm: gnm_model vertices differ from the map template")
    elif len(V) != len(Vd):                             # FLAME 2023 and the FLAME 2020 of the map: same topology
        raise SystemExit(f"{name}: {len(V)} vertices against {len(Vd)} of the map")
    chk = max(float(np.abs(V[reg] - mm.mean).max()), float(np.abs(B[reg] - mm.id_basis).max()))
    if chk > 1e-9:
        raise SystemExit(f"{name}: whole mean or bases differ from those of the loader ({chk:.2e})")
    return {"V": V, "B": B, "reg": reg, "dom": dom, "check_vs_loader": chk}


def betas(bp_view: str, name: str, keys: list) -> np.ndarray:
    """vb_beta of fit_e1.npz on the keys (crop and missing: NaN)."""
    import bp
    with np.load(bp.out_dir(bp_view, name) / "fit_e1.npz") as z:
        pos = {(str(s), str(t)): k for k, (s, t) in enumerate(zip(z["subjects"], z["topologies"]))}
        b = np.asarray(z["vb_beta"], np.float64)
    out = np.full((len(keys), b.shape[1]), np.nan)
    for k, key in enumerate(keys):
        if key in pos:
            out[k] = b[pos[key]]
    return out


def canonical(cn, fmod: dict, beta: np.ndarray, region_used: np.ndarray, k: float) -> dict:
    """Canonical (n, n) readings on the meshes with finite beta, coverage of the fit region, canonical S per mesh."""
    M0, Bm = cn.sp.linear(fmod["dom"], {"V": fmod["V"], "basis": fmod["B"]})
    ok = np.isfinite(beta).all(1)
    P = M0[None] + np.einsum("nk,kvd->nvd", beta[ok], Bm)
    a = cn.rigid_robust(cn.to_F(fmod["dom"], P))["a"]
    c = cn.centroid(a)
    S = cn.centroid_size(a)
    z = (a - c[:, None]) / S[:, None, None]
    Dfr, Dp = cn.distances(a), cn.distances(z)
    n = len(beta)
    out = {key: np.full((n, n), np.nan) for key in ("fr", "comp", "dp")}
    ix = np.ix_(np.flatnonzero(ok), np.flatnonzero(ok))
    out["fr"][ix], out["dp"][ix] = Dfr, Dp
    out["comp"][ix] = np.sqrt((S[:, None] - S[None]) ** 2 + S[:, None] * S[None] * (k * Dp) ** 2)
    out["S"] = np.full(n, np.nan)
    out["S"][ok] = S
    # exact identity of train_fr_sr (normalized weights): FR^2 = |dc|^2 + dS^2 + S_i S_j d_P^2
    rhs = ((c[:, None] - c[None]) ** 2).sum(-1) + (S[:, None] - S[None]) ** 2 + S[:, None] * S[None] * Dp ** 2
    full_used = fmod["reg"][region_used]
    inside = np.isin(cn.sp.z[f"vidx_{fmod['dom']}"], full_used).all(1)
    out["ctrl"] = {"identita_FR2_max_abs": float(np.abs(Dfr ** 2 - rhs).max()), "copertura_area": float(cn.W[inside].sum()),
                   "points_inside": int(inside.sum()), "mesh": int(ok.sum()), "S_mediana_mm": float(np.median(S))}
    return out


def k_canonical(cn) -> dict:
    """k of ``bp_e2.py heldout`` (k = median(GT d_P) / median(d_P of fit B) on the held-out pairs) recomputed with the
    CANONICAL d_P of the saved held-out betas (``calib_e2/<model>.npz``), plus the model's k recomputed (check
    against ``calib_e2/k.json``)."""
    import bp
    import bp_paired_e2 as bpe2
    K0 = bpe2.k_values()
    out = {"definition": {
        "k_modello": "bp_e2.py heldout (PROTOCOL_amendment_2 sec. 2): median(GT-SR d_P x dP_per_unit) / median(SR of "
                     "B / S(mu)) on the synthetic held-out pairs (fact_calib.heldout_pairs), model region",
        "k_canonica": "same rule, same pairs and same held-out vb_beta (calib_e2/<model>.npz), d_P of the fit = "
                      "distance of the canonical pre-shapes (ma_fits.canonical: 1,478 points, Canon.to_F, rigid_robust, "
                      "weights W), pairs with GT d_P, model d_P and canonical d_P finite"}}
    for m in FITS:
        with np.load(bp.OUT_ROOT / "calib_e2" / f"{m}.npz") as z:
            beta, i, j, gt, dB = (np.asarray(z[k]) for k in ("beta", "pair_i", "pair_j", "dP_gt", "dP_B"))
        fmod = full_model(m)
        M0, Bm = cn.sp.linear(fmod["dom"], {"V": fmod["V"], "basis": fmod["B"]})
        ok = np.isfinite(beta).all(1)
        a = cn.rigid_robust(cn.to_F(fmod["dom"], M0[None] + np.einsum("nk,kvd->nvd", beta[ok], Bm)))["a"]
        S = cn.centroid_size(a)
        Z = np.full((len(beta),) + a.shape[1:], np.nan)
        Z[ok] = (a - cn.centroid(a)[:, None]) / S[:, None, None]
        dc = np.sqrt(np.einsum("v,nv->n", cn.W, ((Z[i] - Z[j]) ** 2).sum(-1)))
        q = np.isfinite(dc) & np.isfinite(gt) & np.isfinite(dB)
        out[m] = {"k_modello": float(np.median(gt[q]) / np.median(dB[q])), "k_modello_calib_e2": K0[m],
                  "k_canonica": float(np.median(gt[q]) / np.median(dc[q])), "mediana_dP_gt": float(np.median(gt[q])),
                  "mediana_dP_modello": float(np.median(dB[q])), "mediana_dP_canonica": float(np.median(dc[q])),
                  "n_coppie": int(q.sum()), "n_mesh": int(ok.sum())}
        if abs(out[m]["k_modello"] - K0[m]) > 1e-9:
            raise SystemExit(f"{m}: recomputed model k {out[m]['k_modello']} against calib_e2/k.json {K0[m]}")
    return out


# ------------------------------------------------------------------------------------------------- analysis

class Paired:
    """Per-pair difference d = |e_a| - |e_b| with the fixed ordering: per replicate weighted median and mean."""

    def __init__(self, ea: np.ndarray, eb: np.ndarray):
        self.d = np.abs(ea) - np.abs(eb)
        self.o = np.argsort(self.d, kind="stable")

    def stats(self, w: np.ndarray) -> tuple[float, float]:
        w = w.astype(np.float64)
        return ma.wmed(self.d, self.o, w), float(w @ self.d / w.sum())


def run_view(v: str, X: dict, ns: dict, Kc: dict) -> tuple[list, list, list, dict]:
    import bp
    import bp_paired_e2 as bpe2
    import cgt
    t0 = time.time()
    cn = cgt.Canon()
    bpv = X.get("bp_view", v)
    K = bpe2.k_values()
    cols, gt, cnt, sa, sb, ia, ib = X["cols"], X["gt"], X["counts"], X["sa"], X["sb"], X["ia"], X["ib"]
    ctrl = {"k_modello": K, "k_canonica": Kc, "fr_mm_per_unit": X["ctrl"].get("fr_mm_per_unit")}
    R, Sz = {}, []
    base = {"dominio": v, "seme": X["seed"], "n_soggetti": X["n_subj"]}
    M = X["mesh"]
    for m, lab in FITS.items():
        fmod = full_model(m)
        ctx = bpe2.fit_context(bpv, m)
        beta = betas(bpv, m, X["keys"])
        can = canonical(cn, fmod, beta, ctx["used"], Kc[m])
        R[f"{m}|modello|fr"], R[f"{m}|modello|comp"] = cols[f"{m}_vb_fr"], cols[f"{m}_vb_comp"]
        R[f"{m}|canonica|fr"], R[f"{m}|canonica|comp"] = can["fr"][ia, ib], can["comp"][ia, ib]
        ctrl[m] = {**can["ctrl"], "loader_check": fmod["check_vs_loader"], "regione_fit_vertici": int(len(ctx["used"]))}
        # the "modello" reading recomputed from the betas (same function as tab:main) against the column of ma.py
        Dm = bp.mesh_distances(beta, ctx)
        ctrl[m]["modello_fr_vs_colonna_max_abs"] = float(np.nanmax(np.abs(Dm["fr"][ia, ib] - cols[f"{m}_vb_fr"])))
        # canonical size of the fit against the centroid size of FR (per mesh, without crop)
        sel = (M["topo"] != "crop") & np.isfinite(can["S"])
        Vs = ma.boot(ma.Pair(can["S"][sel], M["S_ref"][sel]), M["subj"][sel], None, cnt)
        Sz += ma.records(Vs, {**base, "colonna": m, "modello": lab, "livello": "per_mesh", "n": int(sel.sum())})
    rows = X["rows"][np.all([np.isfinite(R[c][X["rows"]]) for c in R], axis=0)]
    ctrl.update(n_righe_nocrop=int(len(X["rows"])), n_righe=int(len(rows)))
    a, b, y = sa[rows], sb[rows], gt[rows]
    A, Dl, V = [], [], {}
    for p, lab in OURS.items():
        R[f"{p}|form_cal"] = cols[f"{p}|form_cal"]
    for c, x in R.items():
        V[c] = ma.boot(ma.Pair(x[rows], y), a, b, cnt)
        m, reg, kind = (c.split("|") + ["", ""])[:3]
        fam = "FORMA" if m in OURS else "fit"
        A += ma.records(V[c], {**base, "colonna": c, "metodo": f"FORMA-{OURS[m]}" if m in OURS else FITS[m],
                               "family": fam, "regione": READ.get(reg, "-"), "lettura": kind or "form_cal",
                               "n_righe": int(len(rows))})
    si = {s: k for k, s in enumerate(ma.STATS)}
    for p, lab in OURS.items():
        ef = R[f"{p}|form_cal"][rows] - y
        for c in [c for c in R if c.split("|")[0] in FITS]:
            P = Paired(ef, R[c][rows] - y)
            T = np.array([P.stats(cc[a] * cc[b]) for cc in cnt])
            dm = V[f"{p}|form_cal"][:, si["mdae"]] - V[c][:, si["mdae"]]
            m, reg, kind = c.split("|")
            for st, x in (("dmdae", dm), ("dae_med", T[:, 0]), ("dae_mean", T[:, 1])):
                lo, hi = ma.ci(x)
                Dl.append({**base, "nostro": f"FORMA-{lab}", "colonna_nostro": f"{p}|form_cal", "fit": FITS[m],
                           "colonna_fit": c, "regione": READ[reg], "lettura": kind, "stat": st, "delta": float(x[0]),
                           "lo": lo, "hi": hi, "p_le0": float((x[1:] <= 0).mean()), "n_righe": int(len(rows))})
    ctrl["secondi"] = time.time() - t0
    return A, Dl, Sz, ctrl


# ---------------------------------------------------------------------------------------------------- report

def verdict(r) -> str:
    """Verdict of a paired difference FORMA - fit: CI entirely below 0 = FORMA closer to FR."""
    return "FORMA ahead" if r["hi"] < 0 else "FORMA behind" if r["lo"] > 0 else "pari"


def f3s(r) -> str:
    return f"{r['delta']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}]"


def lettura(Dl: pd.DataFrame, ctrl: dict, kk: dict) -> list:
    """The "Reading" section from the CSVs: facts of the checks, verdicts per cell (dae_med), cells behind and tied, verdicts
    that change with the region or with the statistic (dmdae)."""
    views = [v for v in ma.VIEWS if v in ctrl]
    cal = pd.read_csv(REPO / "experiments/runs/evidence/trainer_v3/factorized_calibration.csv")
    cc = cal.loc[cal["key"] == "factorized_s1234"].iloc[0]
    me = {k: json.loads((REPO / f"experiments/runs/evidence/massive_eval/calib/{k}.json").read_text()) for k in ("main", "open")}
    c_note = (f"the same set as the c of FORMA-Compact (`factorized_calibration.csv`: {int(cc['n_pairs'])} pairs, "
              f"median GT d_P {cc['median_dP_gt']:.4f}). Same rule, different held-out sets for FORMA-Full and FORMA-Open: the "
              "neutral views of the held-out sets of their generators (`massive_eval/calib/{main,open}.json`, MASSIVE_HELDOUT: " +
              "; ".join(f"{lab} {me[k]['n_pairs']} pairs over {len(me[k]['generators'])} generators, median GT d_P "
                        f"{me[k]['median_dP_gt']:.4f}" for k, lab in (("main", "Full"), ("open", "Open"))) + ")")
    cov = [ctrl[v][m]["copertura_area"] for v in views for m in FITS]
    lo_cov = min((ctrl[v][m]["copertura_area"], v, m) for v in views for m in FITS)
    L = ["## Reading (generated from the CSVs)", "",
         "S + k d_P is in mm: S = centroid size of the fit's identity mesh (mm), d_P dimensionless (SR / S(mu) on the "
         "model region, distance between pre-shapes at size 1 on the canonical points), k dimensionless. k (`k.json`): "
         + "; ".join(f"{FITS[m]} model region {kk[m]['k_modello']:.3f}, canonical {kk[m]['k_canonica']:.3f} "
                     f"({kk[m]['n_coppie']} held-out pairs)" for m in FITS) + ". Canonical region = definition of FR "
         f"(1,478 points, robust rigid, weights w); coverage of the fit region {100 * min(cov):.1f}-{100 * max(cov):.1f}% "
         f"of the canonical area (minimum {FITS[lo_cov[2]]} on {ma.DOMAIN[lo_cov[1]]}), the rest extrapolated from the prior of the "
         "model. Identity FR^2 = |dc|^2 + dS^2 + S_i S_j d_P^2: max "
         f"{max(ctrl[v][m]['identita_FR2_max_abs'] for v in views for m in FITS):.1e}; model-region reading "
         f"recomputed against the tab:main columns: max "
         f"{max(ctrl[v][m]['modello_fr_vs_colonna_max_abs'] for v in views for m in FITS):.1e}.", "",
         "**Correction of k (28/10/2026).** In the version of commit <commit> the canonical composition used the k of the "
         "model region (" + ", ".join(f"{FITS[m]} {kk[m]['k_modello']:.3f}" for m in FITS) + "), calibrated on the "
         "model-region d_P (SR / S(mu)) and applied to the canonical d_P, which has another scale: on the held-out "
         "fits the median of the canonical d_P is " + ", ".join(
             f"{kk[m]['mediana_dP_canonica']:.4f} against {kk[m]['mediana_dP_modello']:.4f} ({FITS[m]}, "
             f"{100 * (kk[m]['mediana_dP_canonica'] / kk[m]['mediana_dP_modello'] - 1):+.1f}%)" for m in FITS) + ". "
         "Now k_can = median(GT d_P) / median(canonical d_P of the fit) = " + ", ".join(
             f"{FITS[m]} {kk[m]['k_canonica']:.3f}" for m in FITS) + "; the composition on the model region "
         "(the one of tab:main) keeps its own k. Calibration population: the synthetic held-out sets of training "
         f"(BFM, ICT, GNM; {kk['gnm']['n_mesh']} meshes, {kk['gnm']['n_coppie']} pairs of different subjects with different "
         "labels, `fact_calib.heldout_pairs`), the same vb_beta of `calib_e2/<modello>.npz` and " + c_note +
         "; no evaluation data, never Ava-256. Definitions in `k.json`.", "",
         "Verdict of a cell = paired difference `dae_med` (per-pair median of |e_FORMA| - |e_fit|, mm) with 95% CI: "
         "entirely below 0 = FORMA ahead (ahead), entirely above 0 = FORMA behind (behind), otherwise pari (tie).", ""]
    D = Dl[Dl["stat"] == "dae_med"].set_index(["dominio", "nostro", "fit", "lettura", "regione"])
    M = Dl[Dl["stat"] == "dmdae"].set_index(["dominio", "nostro", "fit", "lettura", "regione"])
    can, mod = READ["canonica"], READ["modello"]
    lab = {"fr": "FR on the fits", "comp": "S + k d_P"}
    for kind in ("fr", "comp"):
        cells = [(v, o, f) for v in views for o in [f"FORMA-{x}" for x in OURS.values()] for f in FITS.values()]
        vc = {c: verdict(D.loc[(*c, kind, can)]) for c in cells}
        vm = {c: verdict(D.loc[(*c, kind, mod)]) for c in cells}
        cnt = {x: sum(1 for c in cells if vc[c] == x) for x in ("FORMA ahead", "pari", "FORMA behind")}
        L += [f"### {lab[kind]} (canonical region, the one of supp:tab:mm)", "",
              f"{len(cells)} cells: " + ", ".join(f"{x} {n}" for x, n in cnt.items()) + ".", "",
              "| domain | ours | fit | canonical dae_med | verdict | model-region dae_med | verdict |",
              "|---|---|---|---|---|---|---|"]
        for c in cells:
            L.append(f"| {ma.DOMAIN[c[0]]} | {c[1]} | {c[2]} | {f3s(D.loc[(*c, kind, can)])} | {vc[c]} | "
                     f"{f3s(D.loc[(*c, kind, mod)])} | {vm[c]} |")
        for title, sel in (("FORMA behind (CI excluding 0)", [c for c in cells if vc[c] == "FORMA behind"]),
                           ("Pari (CI including 0)", [c for c in cells if vc[c] == "pari"])):
            L += ["", f"**{title}, canonical region:** " + ("; ".join(
                f"{ma.DOMAIN[v]}, {o} against {f} {f3s(D.loc[(v, o, f, kind, can)])}" for v, o, f in sel) or "none") + "."]
        ch = [c for c in cells if vc[c] != vm[c]]
        L += ["", "**Verdicts that change with the region (canonical -> model region):** " + ("; ".join(
            f"{ma.DOMAIN[v]}, {o} against {f}: {vc[(v, o, f)]} -> {vm[(v, o, f)]}" for v, o, f in ch) or "none") + "."]
        dm = [c for c in cells if verdict(M.loc[(*c, kind, can)]) != vc[c]]
        L += ["", "**Different verdicts with dmdae (MdAE(FORMA) - MdAE(fit)) instead of dae_med, canonical region:** " +
              ("; ".join(f"{ma.DOMAIN[v]}, {o} against {f}: {vc[(v, o, f)]} -> {verdict(M.loc[(v, o, f, kind, can)])} "
                         f"({f3s(M.loc[(v, o, f, kind, can)])})" for v, o, f in dm) or "none") + ".", ""]
    return L


def write_md(A: pd.DataFrame, Dl: pd.DataFrame, Sz: pd.DataFrame, ctrl: dict, kk: dict) -> None:
    st = ctrl.get("stamp", {})
    views = [v for v in ma.VIEWS if v in set(A["dominio"])]
    L = ["# 3DMM fits vB against FR in mm, next to FORMA (supp:tab:mm)", "",
         f"**POST HOC, DESCRIPTIVE.** Date {st.get('data', '?')}, code commit {st.get('commit', '?')}. Generated by "
         "`experiments/mm_agreement/ma_fits.py` (definitions in the docstring); numbers in `agreement.csv`, `deltas.csv`, `size.csv`, "
         "`controls.json`. Nocrop rows, masks and replicates of supp:tab:mm (`../results.md`); Ava-256 descriptive only. "
         "95% percentile CI.", "", "Checks per domain: " + "; ".join(
             f"{ma.DOMAIN[v]} rows {ctrl[v]['n_righe']}/{ctrl[v]['n_righe_nocrop']}, " + ", ".join(
                 f"{m}: recomputed model {ctrl[v][m]['modello_fr_vs_colonna_max_abs']:.1e}, identity FR^2 "
                 f"{ctrl[v][m]['identita_FR2_max_abs']:.1e}, coverage {100 * ctrl[v][m]['copertura_area']:.1f}% of the area "
                 f"({ctrl[v][m]['points_inside']}/1478 points)" for m in FITS) for v in views) + ".", "",
         "## Agreement with FR", "", "| domain | method | region | reading | MdAE mm | MdRE % | bias mm | CCC |",
         "|---|---|---|---|---|---|---|---|"]
    for v in views:
        for c in dict.fromkeys(A[A["dominio"] == v]["colonna"]):
            q = ma.pick(A, dominio=v, colonna=c)
            r = q["mdae"]
            L.append(f"| {ma.DOMAIN[v]} | {r['metodo']} | {r['regione']} | {r['lettura']} | {ma.f2(q['mdae'])} | "
                     f"{ma.f2(q['mdre_pct'], d=1)} | {ma.f2(q['bias_med'])} | {ma.f2(q['ccc'], d=3)} |")
    L += ["", "## Paired differences FORMA - fit (same replicates)", "",
          "`dae_med` = per-pair median of |e_FORMA| - |e_fit| (mm); `dmdae` = MdAE(FORMA) - MdAE(fit). Negative = "
          "FORMA closer to FR.", "", "| domain | ours | fit | region | reading | dae_med mm | dmdae mm |",
          "|---|---|---|---|---|---|---|"]
    for v in views:
        T = Dl[Dl["dominio"] == v]
        for (o, c), g in T.groupby(["nostro", "colonna_fit"], sort=False):
            r = {x["stat"]: x for _, x in g.iterrows()}
            q = r["dae_med"]
            L.append(f"| {ma.DOMAIN[v]} | {o} | {q['fit']} | {q['regione']} | {q['lettura']} | {ma.f2(q, 'delta')} | "
                     f"{ma.f2(r['dmdae'], 'delta')} |")
    L += ["", "## Canonical size of the fits against the centroid size of FR (per mesh)", "",
          "| domain | fit | MAE mm | MdRE % | bias mm |", "|---|---|---|---|---|"]
    for v in views:
        for m, lab in FITS.items():
            q = ma.pick(Sz, dominio=v, colonna=m)
            L.append(f"| {ma.DOMAIN[v]} | {lab} | {ma.f2(q['mae'])} | {ma.f2(q['mdre_pct'], d=1)} | {ma.f2(q['bias_med'])} |")
    L += [""] + lettura(Dl, {v: ctrl[v] for v in views}, kk)
    (OUT / "results.md").write_text("\n".join(L) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("stage", choices=("run", "report", "recheck-ava"))
    p.add_argument("--views", default=",".join(ma.VIEWS))
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.stage == "recheck-ava":
        # Ava-256 recomputed from scratch (same functions, k_can from k.json) against deltas.csv: no CSV rewritten
        ns = ma.setup()
        Kc = {m: v["k_canonica"] for m, v in json.loads((OUT / "k.json").read_text()).items() if m in FITS}
        _, Dl, _, _ = run_view("ava256", ma.load("ava256", ns), ns, Kc)
        new = pd.DataFrame(Dl).set_index(["nostro", "colonna_fit", "stat"])
        old = pd.read_csv(OUT / "deltas.csv").query("dominio == 'ava256'").set_index(["nostro", "colonna_fit", "stat"])
        keys = [(o, f"{m}|canonica|comp", s) for o, m in (("FORMA-Open", "gnm"), ("FORMA-Open", "flame2023"),
                                                          ("FORMA-Full", "gnm")) for s in ("dae_med", "dae_mean", "dmdae")]
        out = {"stamp": ma.stamp(), "righe": {f"{o} - {c} ({s})": {k: float(new.loc[(o, c, s), k]) for k in ("delta", "lo", "hi")}
                                              for o, c, s in keys},
               "max_abs_vs_deltas_csv": float(max(abs(new.loc[x, k] - old.loc[x, k]) for x in keys for k in ("delta", "lo", "hi"))),
               "max_abs_tutte_le_righe_ava": float((new[["delta", "lo", "hi"]] - old.loc[new.index, ["delta", "lo", "hi"]]).abs().max().max())}
        (OUT / "ava_recheck.json").write_text(json.dumps(out, indent=1) + "\n")
        print(f"[ma-fits] recheck Ava: {out}", flush=True)
        return
    if a.stage == "run":
        ma.selftest()
        import cgt
        ns = ma.setup()
        kk = k_canonical(cgt.Canon())
        (OUT / "k.json").write_text(json.dumps(kk, indent=1) + "\n")
        Kc = {m: kk[m]["k_canonica"] for m in FITS}
        print(f"[ma-fits] k: {kk}", flush=True)
        A, Dl, Sz, ctrl = [], [], [], {"stamp": ma.stamp()}
        for v in a.views.split(","):
            X = ma.load(v, ns)
            ag, d, s, ctrl[v] = run_view(v, X, ns, Kc)
            A, Dl, Sz = A + ag, Dl + d, Sz + s
            print(f"[ma-fits] {v}: {ctrl[v]['secondi']:.0f}s, rows {ctrl[v]['n_righe']}/{ctrl[v]['n_righe_nocrop']}, "
                  f"{ {m: {k: x for k, x in ctrl[v][m].items()} for m in FITS} }", flush=True)
            del X
        pd.DataFrame(A).to_csv(OUT / "agreement.csv", index=False)
        pd.DataFrame(Dl).to_csv(OUT / "deltas.csv", index=False)
        pd.DataFrame(Sz).to_csv(OUT / "size.csv", index=False)
        (OUT / "controls.json").write_text(json.dumps(ctrl, indent=1, default=str) + "\n")
    write_md(*(pd.read_csv(OUT / f"{n}.csv") for n in ("agreement", "deltas", "size")),
             json.loads((OUT / "controls.json").read_text()), json.loads((OUT / "k.json").read_text()))


if __name__ == "__main__":
    main()
