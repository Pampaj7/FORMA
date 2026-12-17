#!/usr/bin/env python3
"""Standard fit of GNM Head and FLAME 2023 (NICP to the template of the model, then coefficients on the fixed correspondences:
``bp_fit.py``, the fit originally specified, NOT vB): FR and SR readings on all the domains, Ava-256 included, and agreement in
mm on Ava-256 (POST HOC, DESCRIPTIVE; item k of 29/10/2026).

    v3_work/unified_gt/run.sh experiments/fit_standard/std_read.py run --workers 8   (std_read.sbatch; READS THE GTs, Ava-256 too)
    v3_work/unified_gt/run.sh experiments/fit_standard/std_read.py report            (results.md and rows.tex from the CSVs)

No new fit: ``beta`` of ``fit.npz`` (``bp.out_dir``). Development: ``experiments/runs/evidence/baselines_param/<view>/<m>``.
Ava-256: ``experiments/runs/ava256_conf/baselines_param/ava256/<m>``, step ``bp-fit`` of the frozen chain (``AVA_LOG``: job
<job> of 13/10/2026, node <host>, frozen commit <commit>), never read before. ``bp_fit_e1.py`` takes from it
region, order of the meshes and parameters (surface error of the original fit), but vB starts from variant A on the same
NICP points (recomputed), not from the standard ``beta``.
Region of the fit = ``region_vertices`` of fit.npz, the same as vB (Ava-256: ``bp.region`` voted on the mean of the
originals of the 56 calibration subjects of the spec, ``bp.references``: this is also what the specification prescribes).
Rows, masks, seeds and replicates: ``ma.load`` (nocrop of supp:tab:mm, FaMoS scan gallery -> scan, Ava-256 nocrop rows and
replicates of the frozen run), restricted to the rows with all the columns finite. Columns per model:
  * ``canonica|fr`` (the reading of the fits in the paper): FR between the WHOLE identity meshes brought onto the 1,478 points
    (``ma_fits.canonical``: Canon.to_F, robust rigid, weights W), mm, against the FR GT;
  * ``canonica|dp`` (SR, pre-shape): distance between the pre-shapes at size 1 on the same points, against the SR GT;
  * ``modello|fr`` / ``modello|sr`` / ``modello|coef``: ``bp.mesh_distances`` on the region of the model = columns
    ``<m>_orig_fr`` / ``<m>_orig_sr`` / ``<m>_orig_coef`` of the matrix (the cells of supp:tab:fit_ladder, full_fr and
    full_sr). ``sr`` (bp.py:355) = distance between pre-shapes for the constant S(mu): same ranks as the pre-shape at size 1;
    it differs from ``canonica|dp`` by region (of the model versus the 1,478 points), rigid (LS weighted towards mu versus
    robust) and weights (area of mu on the region versus W). ``coef`` = ||beta_i - beta_j||, read against FR and against SR.
    Checks: Spearman and CI against ``full_matrix/spearman.csv`` (common step) and matrices against ``D_fr`` / ``D_sr`` /
    ``D_coef`` saved in fit.npz.
Spearman and CI with ``fm_eval.replicas`` (like ma_tabmain.py). mm (Ava-256 only, the direct reading of Tab. 4):
``ma.Pair`` / ``ma.boot`` of ``canonica|fr`` against the FR GT in mm (MdAE, bias, CCC and the others of ``ma.STATS``).
Check of the chain: the same canonical readings on the ``vb_beta`` (``ma_fits.betas``) against ``fits/agreement.csv``
(mm) and ``fits/canonical_comp/spearman.csv`` (canonical SR).
Outputs in ``experiments/runs/evidence/posthoc/fit_standard/``: ``spearman.csv``, ``agreement.csv``, ``timing.csv``,
``controls.json``, ``rows.tex``, ``results.md``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mm_agreement"))
import ma  # noqa: E402
import ma_fits as mf  # noqa: E402

REPO, EV = ma.REPO, ma.EV
OUT = EV / "posthoc" / "fit_standard"
SRC_FM = EV / "full_matrix/spearman.csv"
SRC_VB_MM, SRC_VB_SR = mf.OUT / "agreement.csv", mf.OUT / "canonical_comp/spearman.csv"
AVA_LOG = "experiments/logs/ava-bp-<job>.out"
READ = {"canonica": "canonical region", "modello": "model region", "vb_canonica": "vB, canonical (control)"}
ROW = {"gnm": "GNM fit, original development fit", "flame2023": "FLAME 2023 fit, original development fit"}
TABMAIN = {"gnm": "GNM fit, standard", "flame2023": "FLAME 2023 fit, standard"}            # labels of tab:main
TAB = ("hifi3d", "facescape", "faceverse", "famos", "ava256")      # columns requested for tab:main (FV neutral separately)
# current cells of supp:tab:full_fr (paper/main_paper.tex:600,603): HIFI3D, FaceScape, FaceVerse, FV neutral, FaMoS
PAPER = {"gnm": (0.608, 0.465, 0.227, 0.232, 0.586), "flame2023": (0.639, 0.449, 0.211, 0.214, 0.565)}
MM_STATS = ("mdae", "bias_med", "ccc", "mae", "mdre_pct", "bias_mean", "slope", "intercept", "y_med")


def gt_of(c: str) -> str:
    return "fr" if c.endswith("|fr") else "sr"


def std_fit(bpv: str, m: str, keys: list) -> tuple[np.ndarray, dict]:
    """beta of fit.npz on the keys (crop and missing: NaN) and the data of the fit (keys, failures, seconds, node, D)."""
    import bp
    with np.load(bp.out_dir(bpv, m) / "fit.npz") as z:
        k = list(zip([str(s) for s in z["subjects"]], [str(t) for t in z["topologies"]]))
        b = np.asarray(z["beta"], np.float64)
        info = {"keys": k, "failed": [str(x) for x in z["failed"]], "seconds": np.asarray(z["seconds"], np.float64),
                "host": str(z["host"]) if "host" in z.files else "n/a (not saved)", "D_fr": np.asarray(z["D_fr"], np.float64),
                "D_sr": np.asarray(z["D_sr"], np.float64), "D_coef": np.asarray(z["D_coef"], np.float64),
                "file": str((bp.out_dir(bpv, m) / "fit.npz").resolve())}
    pos = {key: i for i, key in enumerate(k)}
    out = np.full((len(keys), b.shape[1]), np.nan)
    for i, key in enumerate(keys):
        if key in pos:
            out[i] = b[pos[key]]
    return out, info


def run_view(v: str, X: dict, ns: dict, workers: int) -> tuple[list, list, list, dict]:
    import bp
    import bp_paired_e2 as bpe2
    import cgt
    t0 = time.time()
    fm, cn = ns["fm"], cgt.Canon()
    bpv = X.get("bp_view", v)
    ia, ib, keys = X["ia"], X["ib"], X["keys"]
    kpos = {k: i for i, k in enumerate(keys)}
    cols, ctrl, Tm = {}, {}, []
    for m in mf.FITS:
        ctx = bpe2.fit_context(bpv, m)
        fmod = mf.full_model(m)
        beta, info = std_fit(bpv, m, keys)
        can = mf.canonical(cn, fmod, beta, ctx["used"], 1.0)        # k = 1: the composition is not read here
        Dm = bp.mesh_distances(beta, ctx)
        vb = mf.canonical(cn, fmod, mf.betas(bpv, m, keys), ctx["used"], 1.0)
        cols[f"{m}|canonica|fr"], cols[f"{m}|canonica|dp"] = can["fr"][ia, ib], can["dp"][ia, ib]
        cols[f"{m}|modello|fr"], cols[f"{m}|modello|sr"] = Dm["fr"][ia, ib], Dm["sr"][ia, ib]
        cols[f"{m}|modello|coef"] = Dm["coef"][ia, ib]
        cols[f"{m}|vb_canonica|fr"], cols[f"{m}|vb_canonica|dp"] = vb["fr"][ia, ib], vb["dp"][ia, ib]
        p = np.asarray([kpos[k] for k in info["keys"]])
        s = info["seconds"]
        ctrl[m] = {**can["ctrl"], "fit_npz": info["file"], "host": info["host"], "mesh_fit": int(len(p)),
                   "fallite": len(info["failed"]), "fallite_esempi": info["failed"][:5],
                   "regione_fit_vertici": int(len(ctx["used"])),
                   "D_salvate_max_abs": {d: float(np.nanmax(np.abs(Dm[d][np.ix_(p, p)] - info[f"D_{d}"])))
                                         for d in ("fr", "sr", "coef")}}
        Tm.append({"dominio": v, "modello": m, "n_mesh": int(len(s)), "fallite": len(info["failed"]),
                   "s_mediana": float(np.median(s)), "s_media": float(s.mean()), "s_p95": float(np.percentile(s, 95)),
                   "s_max": float(s.max()), "s_somma": float(s.sum()), "host": info["host"]})
    rows = X["rows"][np.all([np.isfinite(c[X["rows"]]) for c in cols.values()], axis=0)]
    ctrl.update(n_righe_nocrop=int(len(X["rows"])), n_righe=int(len(rows)), seme=X["seed"])
    meth = list(cols)
    gt = {"fr": X["gt"], "sr": X["gt_sr"]}
    V = fm.replicas(cols, gt, X["sa"], X["sb"], X["counts"], {("nocrop", "-"): rows}, meth, workers)[:, 0]
    gi = {g: k for k, g in enumerate(fm.GTS)}
    base = {"dominio": v, "seme": X["seed"], "n_righe": int(len(rows)), "n_soggetti": X["n_subj"]}
    S = []
    for k, c in enumerate(meth):
        m, reg, kind = c.split("|")
        for g in (fm.GTS if kind == "coef" else (gt_of(c),)):          # the coefficients are read against FR and SR
            x = V[:, gi[g], k]
            lo, hi = fm.ci(x)
            S.append({**base, "colonna": c, "modello": m, "regione": reg, "lettura": kind, "gt": g,
                      "rho": float(x[0]), "ic_lo": float(lo), "ic_hi": float(hi)})
    ctrl["reproduction"] = repro(v, S)
    A = []
    if v == "ava256":                    # Tab. 4: |d - FR| in mm, direct reading (canonical FR on the identity meshes)
        a, b, y = X["sa"][rows], X["sb"][rows], X["gt"][rows]
        for m in mf.FITS:
            for reg in ("canonica", "vb_canonica"):
                c = f"{m}|{reg}|fr"
                Vm = ma.boot(ma.Pair(cols[c][rows], y), a, b, X["counts"])
                A += ma.records(Vm, {**base, "colonna": c, "modello": m, "regione": reg, "lettura": "fr"}, keep=MM_STATS)
        ctrl["reproduction_mm_vb"] = repro_mm(A)
    ctrl["secondi"] = time.time() - t0
    return S, A, Tm, ctrl


def repro(v: str, S: list) -> dict:
    """Maximum deviation (rho, CI) against the sources: region of the model of the standard fit against ``<m>_orig_<d>`` of
    full_matrix (development only: on Ava-256 the standard fit had never been read), canonical SR of vB against
    canonical_comp/spearman.csv."""
    fmx = pd.read_csv(SRC_FM, dtype={"perturbazione": str})
    fmx = fmx[(fmx["dominio"] == v) & (fmx["passo"] == "common") & (fmx["insieme_righe"] == "nocrop")]
    cc = pd.read_csv(SRC_VB_SR)
    cc = cc[cc["dominio"] == v]
    out = {}
    for r in S:
        if r["regione"] == "modello" and v != "ava256":
            q = fmx[(fmx["colonna"] == f"{r['modello']}_orig_{r['lettura']}") & (fmx["gt"] == r["gt"])]
        elif r["regione"] == "vb_canonica" and r["lettura"] == "dp":
            q = cc[(cc["colonna"] == f"{r['modello']}|canonica|dp") & (cc["gt"] == "sr")]
        else:
            continue
        out[f"{r['colonna']}|{r['gt']}"] = (
            float(max(abs(r["rho"] - q["rho"].iloc[0]), abs(r["ic_lo"] - q["ic_lo"].iloc[0]),
                      abs(r["ic_hi"] - q["ic_hi"].iloc[0]))) if len(q) == 1 else f"{len(q)} righe")
    return out


def repro_mm(A: list) -> dict:
    """mm of vB (canonical, fr) against fits/agreement.csv of ma_fits (Ava-256): maximum deviation of value and CI."""
    ref = pd.read_csv(SRC_VB_MM)
    ref = ref[(ref["dominio"] == "ava256")]
    out = {}
    for r in A:
        if r["regione"] != "vb_canonica":
            continue
        q = ref[(ref["colonna"] == f"{r['modello']}|canonica|fr") & (ref["stat"] == r["stat"])]
        out[f"{r['modello']}|{r['stat']}"] = (float(max(abs(r[k] - q[k].iloc[0]) for k in ("valore", "lo", "hi")))
                                             if len(q) == 1 else f"{len(q)} righe")
    return out


# ---------------------------------------------------------------------------------------------------- report

def num(x: float) -> str:
    return f"{x:.3f}".replace("-", "$-$")


def ci_tex(r) -> str:
    return f"\\ci{{{num(r['rho'])}}}{{{num(r['ic_lo'])}}}{{{num(r['ic_hi'])}}}"


def write(S: pd.DataFrame, A: pd.DataFrame, T: pd.DataFrame, ctrl: dict) -> None:
    st = ctrl.get("stamp", {})
    S = S.assign(fonte=[f"spearman.csv:{i + 2}" for i in range(len(S))])
    A = A.assign(fonte=[f"agreement.csv:{i + 2}" for i in range(len(A))])
    views = [v for v in ma.VIEWS if v in set(S["dominio"])]

    def cell(m, reg, kind, v, g=None):
        q = S[(S["dominio"] == v) & (S["colonna"] == f"{m}|{reg}|{kind}") & (S["gt"] == (g or gt_of("|" + kind)))]
        return q.iloc[0] if len(q) == 1 else None

    # .tex rows: tab:main (10 columns, bare numbers) and supp:tab:full_fr / full_sr (six domains, \ci)
    L = ["% Generated by experiments/fit_standard/std_read.py report (POST HOC, DESCRIPTIVE); do not edit by hand.",
         f"% Standard fit (bp_fit.py: NICP to the template, then coefficients), NOT vB. Date {st.get('data', '?')}, "
         f"code commit {st.get('commit', '?')}. Sources: experiments/runs/evidence/posthoc/fit_standard/spearman.csv "
         "(rows indicated). Ava-256 descriptive only.", "%",
         "% (1) tab:main: Distance & FR HIFI3D & FaceScape & FaceVerse & FaMoS & Ava-256 & SR HIFI3D & FaceScape & "
         "FaceVerse & FaMoS & Ava-256; canonical region (FR: identity mesh; SR: pre-shape), rho only (colours: authors)."]
    for m, lab in TABMAIN.items():
        c = [cell(m, "canonica", "fr", v) for v in TAB] + [cell(m, "canonica", "dp", v) for v in TAB]
        L += [f"% fonti: " + ", ".join(r["fonte"] for r in c),
              f"{lab} & " + " & ".join(num(r["rho"]) for r in c) + " \\\\"]
    L += ["%", "% (2) supp:tab:full_fr / full_sr, six columns (HIFI3D, FaceScape, FaceVerse, FV neutral, FaMoS, Ava-256),"
          " canonical region:"]
    for kind, gtab, suf in (("fr", "full_fr", "identity mesh"), ("dp", "full_sr", "identity mesh (pre-shape)")):
        for m, lab in ROW.items():
            c = [cell(m, "canonica", kind, v) for v in views]
            L += [f"% {gtab}; fonti: " + ", ".join(r["fonte"] for r in c),
                  f"{lab}, {suf} & " + " & ".join(ci_tex(r) for r in c) + " \\\\"]
    L += ["%", "% (3) Same six columns, region of the MODEL (the reading of the current cells of supp:tab:full_fr, "
          "rows 600 and 603; SR: pre-shapes at the size of mu, bp.py:355, same ranks as size 1):"]
    for kind, gtab, suf in (("fr", "full_fr", "identity mesh"), ("sr", "full_sr", "identity mesh (pre-shape)")):
        for m, lab in ROW.items():
            c = [cell(m, "modello", kind, v) for v in views]
            L += [f"% {gtab}; fonti: " + ", ".join(r["fonte"] for r in c),
                  f"% {lab}, {suf}, model region & " + " & ".join(ci_tex(r) for r in c) + " \\\\"]
    L += ["%", "% (4) Coefficients (||beta_i - beta_j||, no region), six columns: rows 601 and 604 of "
          "supp:tab:full_fr (Ava-256 cell so far --) and, against SR, for full_sr:"]
    for g, gtab in (("fr", "full_fr"), ("sr", "full_sr")):
        for m, lab in ROW.items():
            c = [cell(m, "modello", "coef", v, g) for v in views]
            L += [f"% {gtab}; fonti: " + ", ".join(r["fonte"] for r in c),
                  f"{lab}, coefficients & " + " & ".join(ci_tex(r) for r in c) + " \\\\"]
    (OUT / "rows.tex").write_text("\n".join(L) + "\n")


    f3 = lambda r: f"{r['rho']:.3f} [{r['ic_lo']:.3f}, {r['ic_hi']:.3f}]"  # noqa: E731
    R = ["# Standard fit of GNM Head and FLAME 2023 (not vB): FR, SR and mm, Ava-256 included", "",
         f"**POST HOC, DESCRIPTIVE.** Date {st.get('data', '?')}, code commit {st.get('commit', '?')}, job "
         f"{st.get('job', '?')}. Generated by `experiments/fit_standard/std_read.py` (definitions in the docstring); numbers in "
         "`spearman.csv`, `agreement.csv`, `timing.csv`, `controls.json`; .tex rows in `rows.tex`. Weighted Spearman and 95% "
         "percentile CI, 1000 replicates over subjects; rows and replicates of supp:tab:mm (`ma.load`). Ava-256 descriptive only.",
         "", "## Source of the fits (no new fit)", "",
         "- Development: `fit.npz` of `experiments/runs/evidence/baselines_param/<view>/<modello>/` (bp_fit.py, 10/10/2026).",
         f"- Ava-256: `fit.npz` of `experiments/runs/ava256_conf/baselines_param/ava256/<modello>/`, step `bp-fit` of the frozen "
         f"chain (`{AVA_LOG}`, lines 3-8: job <job>, 13/10/2026, node <host>, frozen commit <commit>, 48 "
         "processes): the standard fit on Ava-256 EXISTED (bp_fit_e1.py takes from it region and order of the meshes; vB instead starts from variant A on the same NICP points, not from the standard beta) but had never been read. "
         "Reused, not rerun. Same code and settings as development (sigma 1 mm, 30 rounds, failure RMS "
         "5 mm, 4096 points); region voted on the mean of the originals of the 56 calibration subjects of the spec "
         "(`bp.references`), the same as the vB fit: this is also what the specification prescribes (`blmm.register_spec`).", "",
         "| domain | model | meshes | failed | s/mesh median | mean | p95 | max | node |", "|---|---|---|---|---|---|---|---|---|"]
    for r in T.itertuples():
        R.append(f"| {ma.DOMAIN[r.dominio]} | {mf.FITS[r.modello]} | {r.n_mesh} | {r.fallite} | {r.s_mediana:.1f} | "
                 f"{r.s_media:.1f} | {r.s_p95:.1f} | {r.s_max:.1f} | {getattr(r, 'host', '-')} |")   # host is not in the public copy of timing.csv
    R += ["", "Seconds per mesh = `seconds` of fit.npz (NICP + regression of one worker, one BLAS thread, process pool; "
          "time per mesh of one worker, not wall time of the job). On Ava-256 the job took 153 s "
          f"(GNM) and 488 s (FLAME) of wall time for 1,000 meshes with 48 processes (`{AVA_LOG}`, lines 6 and 8).", "",
          "## Controlli", ""]
    for v in views:
        c = ctrl[v]
        rp = c["reproduction"]
        R.append(f"- {ma.DOMAIN[v]}: righe {c['n_righe']}/{c['n_righe_nocrop']}; " + "; ".join(
            f"{mf.FITS[m]}: {c[m]['mesh_fit']} meshes, failed {c[m]['fallite']}, region {c[m]['regione_fit_vertici']} "
            f"vertices, canonical coverage {100 * c[m]['copertura_area']:.1f}% ({c[m]['points_inside']}/1478 points), D "
            f"recomputed against fit.npz fr {c[m]['D_salvate_max_abs']['fr']:.1e} / sr {c[m]['D_salvate_max_abs']['sr']:.1e} / coef "
            f"{c[m]['D_salvate_max_abs']['coef']:.1e}"
            for m in mf.FITS) + "; reproduction (max deviation rho/CI) " + ", ".join(
            f"{k} {x:.1e}" if isinstance(x, float) else f"{k} {x}" for k, x in rp.items()) + ".")
    if "ava256" in ctrl and "reproduction_mm_vb" in ctrl["ava256"]:
        R.append("- Ava-256, mm of canonical vB (same chain) against `fits/agreement.csv`: max deviation " + ", ".join(
            f"{k} {x:.1e}" if isinstance(x, float) else f"{k} {x}" for k, x in ctrl["ava256"]["reproduction_mm_vb"].items())
                 + ".")
    R += ["", "## FR identity mesh cells of supp:tab:fit_ladder / full_fr (region of the model) reproduced", "",
          "The current cells (paper/main_paper.tex:600, 603) are in the reading of the REGION OF THE MODEL (`<m>_orig_fr` of "
          "`full_matrix/spearman.csv`), not in the canonical one. Both below.", "",
          "| model | reading | " + " | ".join(ma.DOMAIN[v] for v in views) + " |", "|---|---|" + "---|" * len(views)]
    for m in mf.FITS:
        R.append(f"| {mf.FITS[m]} | paper (rounded) | " + " | ".join(
            f"{PAPER[m][k]:.3f}" for k in range(len(PAPER[m]))) + " | -- |")
        for reg in ("modello", "canonica"):
            R.append(f"| {mf.FITS[m]} | {READ[reg]} | " + " | ".join(
                f"{f3(cell(m, reg, 'fr', v))} ({cell(m, reg, 'fr', v)['fonte']})" for v in views) + " |")
    R += ["", "## Spearman (rho [95% CI]), all the readings", "",
          "| model | region | reading | GT | " + " | ".join(ma.DOMAIN[v] for v in views) + " |",
          "|---|---|---|---|" + "---|" * len(views)]
    for (m, reg, kind, g), _ in S.groupby(["modello", "regione", "lettura", "gt"], sort=False):
        R.append(f"| {mf.FITS[m]} | {READ[reg]} | {kind} | {g.upper()} | " + " | ".join(
            f"{f3(cell(m, reg, kind, v, g))} ({cell(m, reg, kind, v, g)['fonte']})" for v in views) + " |")
    R += ["", "## Ava-256: |d - FR| in mm, direct reading (canonical FR on the identity meshes), Tab. 4", "",
          f"Finite nocrop rows ({ctrl.get('ava256', {}).get('n_righe', '?')}), replicates of the frozen run, "
          "`ma.Pair` / `ma.boot` (the code of posthoc/mm_agreement). MdAE = median |d - FR|; bias = median d - FR; "
          "Lin's CCC.", "", "| fit | region | MdAE mm | bias mm | CCC | MAE mm | MdRE % | source (MdAE) |",
          "|---|---|---|---|---|---|---|---|"]
    for (m, reg), g in A.groupby(["modello", "regione"], sort=False):
        q = {r["stat"]: r for _, r in g.iterrows()}
        R.append(f"| {mf.FITS[m]} | {READ[reg]} | {ma.f2(q['mdae'])} | {ma.f2(q['bias_med'])} | "
                 f"{ma.f2(q['ccc'], d=3)} | {ma.f2(q['mae'])} | {ma.f2(q['mdre_pct'], d=1)} | {q['mdae']['fonte']} |")
    R += ["", "## Post hoc choices and notes", "",
          "- Everything is POST HOC and descriptive; on Ava-256 the standard fit was not a declared reading.",
          "- Canonical reading applied to the standard fit: it is the choice of 28/10/2026 for the vB fits (same 1,478 points, robust "
          "rigid and FR weights W); the original specification read the region of the model, reported alongside.",
          "- SR pre-shape = canonical `dp` (pre-shapes at size 1). The SR of the region of the model (`<m>_orig_sr`, "
          "\"identity mesh (pre-shape)\" in the paper) is also a distance between pre-shapes: bp.py:355 brings them to the size S(mu), "
          "a constant, hence same ranks as size 1. The two readings differ by region (of the model versus "
          "the 1,478 points), rigid (LS weighted towards mu versus robust) and weights (area of mu on the region versus W).",
          "- Coefficients (`modello|coef` = `<m>_orig_coef`, ||beta_i - beta_j||): read against FR and SR; on Ava-256 "
          "they fill the -- cells of the coefficients rows.",
          "- Ava-256 fits reused from the frozen chain (not rerun): same settings, region of the 56 "
          "calibration subjects.",
          "- Rows: nocrop with all the columns finite; no failed fit, hence equal to the nocrop ones (see checks).",
          ""]
    (OUT / "results.md").write_text("\n".join(R) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("stage", choices=("run", "report"))
    p.add_argument("--views", default=",".join(ma.VIEWS))
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.stage == "run":
        ns = ma.setup()
        ctrl = {"stamp": {**ma.stamp(), "job": os.environ.get("SLURM_JOB_ID", "none")}}
        S, A, T = [], [], []
        for v in a.views.split(","):
            X = ma.load(v, ns)
            s, ag, t, ctrl[v] = run_view(v, X, ns, a.workers)
            S, A, T = S + s, A + ag, T + t
            print(f"[std-read] {v}: {ctrl[v]['secondi']:.0f}s, rows {ctrl[v]['n_righe']}/{ctrl[v]['n_righe_nocrop']}, "
                  f"reproduction {ctrl[v]['reproduction']}, failed "
                  f"{ {m: ctrl[v][m]['fallite'] for m in mf.FITS} }", flush=True)
            del X
        pd.DataFrame(S).to_csv(OUT / "spearman.csv", index=False)
        pd.DataFrame(A).to_csv(OUT / "agreement.csv", index=False)
        pd.DataFrame(T).to_csv(OUT / "timing.csv", index=False)
        (OUT / "controls.json").write_text(json.dumps(ctrl, indent=1, default=str) + "\n")
    write(pd.read_csv(OUT / "spearman.csv"), pd.read_csv(OUT / "agreement.csv"), pd.read_csv(OUT / "timing.csv"),
          json.loads((OUT / "controls.json").read_text()))


if __name__ == "__main__":
    main()
