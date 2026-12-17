#!/usr/bin/env python3
"""Rows "GNM fit" / "FLAME 2023 fit" of tab:main with the CANONICAL composition (POST HOC, DESCRIPTIVE).

    v3_work/unified_gt/run.sh experiments/mm_agreement/ma_tabmain.py run --workers 8   (ma_tabmain.sbatch; READS THE GT, also Ava)
    v3_work/unified_gt/run.sh experiments/mm_agreement/ma_tabmain.py report           (results.md and tabmain_fit_rows.csv from the CSVs)
    v3_work/unified_gt/run.sh experiments/mm_agreement/ma_tabmain.py icp --workers 8   (FR on Ava-256: composite ICP - composite
        fit, canonical and model region; icp_vs_fit.csv; MA_STAGE=icp in ma_tabmain.sbatch)

Decision of the authors (28/10/2026): throughout the paper the size + shape reading of the vB fits of GNM Head and FLAME 2023 uses the
canonical FR region and k recalibrated on the canonical d_P (``ma_fits.canonical``, k_can from ``fits/k.json``). Cells:
  * FR = Spearman of the canonical composition sqrt((S_i - S_j)^2 + S_i S_j (k_can d_P)^2) with the GT FR;
  * SR = Spearman of the canonical d_P (distance between pre-shapes at size 1 on the 1,478 points, weights w) with the GT SR.
Before (current tab:main): FR = ``<m>_vb_comp``, SR = ``<m>_vb_sr`` on the model region (reproduced here as a check
against ``full_matrix/spearman.csv`` and ``ava256_conf/desc/spearman.csv``). Rows, masks and replicates of supp:tab:mm
(``ma.load``: nocrop of the matrix, FaMoS scan gallery -> scan, Ava-256 nocrop rows and replicates of the frozen run,
confirmatory reading with mask = all rows); Spearman and CI with ``fm_eval.replicas`` (Spearman weighted c_a c_b),
paired deltas replicate by replicate: FORMA-Full and FORMA-Open (FR: d_F cal.; SR: d_P) - fit, canonical and model region.
Full is in-domain on the development domains (marked). Domains: HIFI3D, FaceScape, FaceVerse, FV neutral, FaMoS, Ava-256.

Check of the calibration GT (point b): the GT SR of the held-out sets (``c3f/gt_sr.npz`` x ``dP_per_unit``, used for FORMA's
c, the k of the composite ICP and the k of the fits) recomputed on a sample of pairs from the canonical training pre-shapes
(``CANONICAL_GT/train/sr_train.npz``: ``train_fr_sr._factor_chunk``, the same chain as the evaluation GT).

Outputs in ``experiments/runs/evidence/posthoc/mm_agreement/fits/canonical_comp/``: ``spearman.csv``, ``deltas.csv``,
``tabmain_fit_rows.csv`` (new and old cells for the generator), ``controls.json``, ``results.md``.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

import ma
import ma_fits as mf

REPO = ma.REPO
OUT = mf.OUT / "canonical_comp"
EV = REPO / "experiments/runs/evidence"
ROW = {"gnm": "GNM fit$^{\\dagger *}$", "flame2023": "FLAME 2023 fit$^{\\dagger *}$"}
OURS = {"massive_main": "Full", "massive_open": "Open"}
READ = {"fr": "form_cal", "sr": "shape"}
SRC = {"dev": EV / "full_matrix/spearman.csv", "ava": EV / "ava256_conf/desc/spearman.csv"}
N_CHECK = 5000


def columns(v: str, X: dict, Kc: dict) -> tuple[dict, dict]:
    """{column: vector over the rows of X}: canonical (comp, dp) and model-region (vb_comp, vb_sr) readings of the fits,
    FORMA-Full/Open (form_cal, shape)."""
    import bp_paired_e2 as bpe2
    import cgt
    cn = cgt.Canon()
    bpv = X.get("bp_view", v)
    cols, ctrl = {}, {}
    for m in mf.FITS:
        ctx = bpe2.fit_context(bpv, m)
        can = mf.canonical(cn, mf.full_model(m), mf.betas(bpv, m, X["keys"]), ctx["used"], Kc[m])
        cols[f"{m}|canonica|comp"] = can["comp"][X["ia"], X["ib"]]
        cols[f"{m}|canonica|dp"] = can["dp"][X["ia"], X["ib"]]
        cols[f"{m}|modello|comp"] = X["cols"][f"{m}_vb_comp"]
        cols[f"{m}|modello|sr"] = X["cols"][f"{m}_vb_sr"]
        ctrl[m] = can["ctrl"]
    for p in OURS:
        for g, r in READ.items():
            cols[f"{p}|{r}"] = X["cols"][f"{p}|{r}"]
    return cols, ctrl


# column -> GT that reads it
GT_OF = {**{f"{m}|canonica|comp": "fr" for m in mf.FITS}, **{f"{m}|canonica|dp": "sr" for m in mf.FITS},
         **{f"{m}|modello|comp": "fr" for m in mf.FITS}, **{f"{m}|modello|sr": "sr" for m in mf.FITS},
         **{f"{p}|form_cal": "fr" for p in OURS}, **{f"{p}|shape": "sr" for p in OURS}}


def run_view(v: str, X: dict, ns: dict, Kc: dict, workers: int) -> tuple[list, list, dict]:
    t0 = time.time()
    fm = ns["fm"]
    cols, ctrl = columns(v, X, Kc)
    rows = X["rows"][np.all([np.isfinite(c[X["rows"]]) for c in cols.values()], axis=0)]
    ctrl.update(n_righe_nocrop=int(len(X["rows"])), n_righe=int(len(rows)), seme=X["seed"])
    gt = {"fr": X["gt"], "sr": X["gt_sr"]}
    meth = list(cols)
    V = fm.replicas(cols, gt, X["sa"], X["sb"], X["counts"], {("nocrop", "-"): rows}, meth, workers)[:, 0]  # (1+B, gt, m)
    gi = {g: k for k, g in enumerate(fm.GTS)}
    mi = {m: k for k, m in enumerate(meth)}
    base = {"dominio": v, "seme": X["seed"], "n_righe": int(len(rows)), "n_soggetti": X["n_subj"]}
    S, D = [], []
    for c in meth:
        x = V[:, gi[GT_OF[c]], mi[c]]
        lo, hi = fm.ci(x)
        S.append({**base, "colonna": c, "gt": GT_OF[c], "rho": float(x[0]), "ic_lo": lo, "ic_hi": hi})
    for p, lab in OURS.items():
        for m in mf.FITS:
            for reg, rd in (("canonica", {"fr": "comp", "sr": "dp"}), ("modello", {"fr": "comp", "sr": "sr"})):
                for g in ("fr", "sr"):
                    a, b = f"{p}|{READ[g]}", f"{m}|{reg}|{rd[g]}"
                    d = V[:, gi[g], mi[a]] - V[:, gi[g], mi[b]]
                    lo, hi = fm.ci(d)
                    bb = d[1:][np.isfinite(d[1:])]
                    D.append({**base, "nostro": f"FORMA-{lab}", "in_domain": p == "massive_main" and v != "ava256",
                              "fit": mf.FITS[m], "regione": reg, "gt": g, "colonna_a": a, "colonna_b": b,
                              "rho_a": float(V[0, gi[g], mi[a]]), "rho_b": float(V[0, gi[g], mi[b]]), "delta": float(d[0]),
                              "ic_lo": lo, "ic_hi": hi, "p_le0": float((bb <= 0).mean())})
    ctrl["reproduction_tabmain"] = repro(v, S)
    ctrl["secondi"] = time.time() - t0
    return S, D, ctrl


def repro(v: str, S: list) -> dict:
    """The current cells of tab:main (model region) against the sources: maximum point and CI gap."""
    src, passo, dom = (SRC["ava"], "confirmatory (+inf)", "ava256") if v == "ava256" else (SRC["dev"], "common", v)
    s = pd.read_csv(src, dtype={"perturbazione": str})
    s = s[(s["dominio"] == dom) & (s["passo"] == passo) & (s["insieme_righe"] == "nocrop")]
    out = {}
    for r in S:
        if "|modello|" not in r["colonna"]:
            continue
        m, _, k = r["colonna"].split("|")
        q = s[(s["colonna"] == f"{m}_vb_{k}") & (s["gt"] == r["gt"])]
        out[r["colonna"]] = (float(max(abs(r["rho"] - q["rho"].iloc[0]), abs(r["ic_lo"] - q["ic_lo"].iloc[0]),
                                       abs(r["ic_hi"] - q["ic_hi"].iloc[0]))) if len(q) == 1 else f"{len(q)} rows")
    return out


ICP = "comp_est"   # estimated size + k ICP cs (ma.ava_view: fact_paired.calibration_bl, k = icp_cs), row of tab:main
SRC_ICP = EV / "posthoc/fit_audit/composition"


def icp_vs_fits(v: str, X: dict, ns: dict, Kc: dict, workers: int) -> tuple[list, dict]:
    """FR: composite ICP (``comp_est``) - composite fit (canonical, k_can; and model region), weighted Spearman and delta
    replicate by replicate on the SAME rows and replicates as ``run_view`` (rows finite on all columns of ``columns``
    and on ``comp_est``). Checks against ``fit_audit/composition/ava_*.csv`` (composite ICP and delta against the model
    region, confirmatory reading) and ``spearman.csv`` (canonical fits)."""
    fm = ns["fm"]
    cols, _ = columns(v, X, Kc)
    cols[ICP] = X["cols"][ICP]
    rows = X["rows"][np.all([np.isfinite(c[X["rows"]]) for c in cols.values()], axis=0)]
    gt = {"fr": X["gt"], "sr": X["gt_sr"]}
    meth = [ICP] + [f"{m}|{r}|comp" for m in mf.FITS for r in ("canonica", "modello")]
    V = fm.replicas({c: cols[c] for c in meth}, gt, X["sa"], X["sb"], X["counts"], {("nocrop", "-"): rows}, meth,
                    workers)[:, 0, fm.GTS.index("fr")]                       # (1 + B, method)
    base = {"dominio": v, "seme": X["seed"], "n_righe": int(len(rows)), "n_soggetti": X["n_subj"], "gt": "fr"}
    out = []
    for k, b in enumerate(meth[1:], 1):
        d = V[:, 0] - V[:, k]
        lo, hi = fm.ci(d)
        bb = d[1:][np.isfinite(d[1:])]
        out.append({**base, "colonna_a": ICP, "colonna_b": b, "fit": mf.FITS[b.split("|")[0]], "regione": b.split("|")[1],
                    "rho_a": float(V[0, 0]), "rho_b": float(V[0, k]), "delta": float(d[0]), "ic_lo": lo, "ic_hi": hi,
                    "p_le0": float((bb <= 0).mean())})
    # checks: maximum point and CI gap against the sources
    ci_of = lambda x: (float(x[0]),) + tuple(float(y) for y in fm.ci(x))  # noqa: E731
    ctrl = {"n_righe": int(len(rows)), "n_righe_nocrop": int(len(X["rows"]))}
    if v == "ava256":
        sp = pd.read_csv(SRC_ICP / "ava_spearman.csv")
        q = sp[(sp["colonna"] == "comp_icp_cs_est") & (sp["gt"] == "fr") & (sp["insieme_righe"] == "nocrop")].iloc[0]
        ctrl["icp_vs_composition"] = float(np.max(np.abs(np.subtract(ci_of(V[:, 0]), (q["rho"], q["ic_lo"], q["ic_hi"])))))
        dl = pd.read_csv(SRC_ICP / "ava_deltas.csv")
        for r in out:
            if r["regione"] == "modello":
                q = dl[(dl["colonna_a"] == "comp_icp_cs_est") & (dl["colonna_b"] == r["colonna_b"].split("|")[0] + "_vb_comp")
                       & (dl["gt"] == "fr")].iloc[0]
                ctrl[f"delta_vs_composition|{r['colonna_b']}"] = float(np.max(np.abs(np.subtract(
                    (r["delta"], r["ic_lo"], r["ic_hi"]), (q["delta"], q["ic_lo"], q["ic_hi"])))))
    sp = pd.read_csv(OUT / "spearman.csv")
    for k, b in enumerate(meth[1:], 1):
        q = sp[(sp["dominio"] == v) & (sp["colonna"] == b) & (sp["gt"] == "fr")]
        if len(q) == 1:
            ctrl[f"fit_vs_spearman.csv|{b}"] = float(np.max(np.abs(np.subtract(
                ci_of(V[:, k]), (q["rho"].iloc[0], q["ic_lo"].iloc[0], q["ic_hi"].iloc[0])))))
    return out, ctrl


def check_calib_gt(rng) -> dict:
    """c3f/gt_sr.npz x dP_per_unit (the held-out GT SR of c and k) against the d_P recomputed from the canonical training
    pre-shapes (sr_train.npz: z weighted by sqrt(w), d = sqrt(sum ||dz||^2 / A)), on N_CHECK random pairs."""
    import cgt
    gp = EV / "trainer_v3/ablations/c3f/gt_sr.npz"
    info = json.loads(gp.with_suffix(".json").read_text())
    with np.load(gp, allow_pickle=True) as z:
        G, names = np.asarray(z["D_orig"]), [str(n) for n in z["names"]]
    with np.load(REPO / "datasets/CANONICAL_GT/train/sr_train.npz") as z:
        pos = {str(n): k for k, n in enumerate(z["names"])}
        sel = np.asarray([pos[n] for n in names])
        Z = np.asarray(z["z"][sel], np.float64)
    i, j = rng.integers(0, len(names), N_CHECK), rng.integers(0, len(names), N_CHECK)
    keep = i != j
    i, j = i[keep], j[keep]
    A = cgt.Canon().sp.A
    d = np.sqrt(((Z[i] - Z[j]) ** 2).sum(1) / A)
    g = G[i, j].astype(np.float64) * float(info["dP_per_unit"])
    return {"gt_sr": str(gp.relative_to(REPO)), "scale": info["scale"], "dP_per_unit": info["dP_per_unit"],
            "n_coppie": int(len(i)), "max_abs": float(np.abs(d - g).max()), "max_rel": float(np.abs(d - g).max() / g.max()),
            "mediana_dP": float(np.median(g))}


# ---------------------------------------------------------------------------------------------------- report

def ava_note(D: pd.DataFrame) -> str:
    """History of the choice of the region and its effect on Ava-256, from the CSVs (Spearman: deltas.csv; mm:
    ../deltas.csv, dae_med = per-pair median of |e_FORMA| - |e_fit|)."""
    s = D[(D["dominio"] == "ava256") & (D["nostro"] == "FORMA-Full") & (D["fit"] == mf.FITS["gnm"]) & (D["gt"] == "fr")]
    s = s.set_index("regione")
    M = pd.read_csv(mf.OUT / "deltas.csv")
    M = M[(M["dominio"] == "ava256") & (M["nostro"] == "FORMA-Full") & (M["fit"] == mf.FITS["flame2023"]) &
          (M["lettura"] == "comp") & (M["stat"] == "dae_med")].set_index("regione")
    f = lambda r, lo, hi: f"{r['delta']:+.3f} [{r[lo]:+.3f}, {r[hi]:+.3f}]"  # noqa: E731
    return ("**History (Ava-256 descriptive only).** The results on Ava-256 for both regions existed since "
            "27/10/2026 19:35 UTC (commit <commit>, with the model-region k also on the canonical one); the choice of the "
            "canonical region for tab:main and supp:tab:mm is of 28/10/2026, motivated by the definition of FR (same 1,478 "
            "points, robust rigid alignment and weights w), with k recalibrated on the canonical d_P (same rule and held-out sets as the "
            "model's k). Effect on Ava-256: Spearman FR FORMA-Full - GNM fit from " +
            f(s.loc["modello"], "ic_lo", "ic_hi") + " (model region) to " + f(s.loc["canonica"], "ic_lo", "ic_hi") +
            " (canonical); paired difference in mm FORMA-Full - FLAME 2023 fit (S + k d_P, per-pair median of "
            "|e_FORMA| - |e_fit|) from " + f(M.loc[mf.READ["modello"]], "lo", "hi") + " to " +
            f(M.loc[mf.READ["canonica"]], "lo", "hi") + " mm.")

def write(S: pd.DataFrame, D: pd.DataFrame, ctrl: dict) -> None:
    st = ctrl.get("stamp", {})
    views = [v for v in ma.VIEWS if v in set(S["dominio"])]
    rows = []
    for m, lab in ROW.items():
        for g, (new, old) in {"fr": ("canonica|comp", "modello|comp"), "sr": ("canonica|dp", "modello|sr")}.items():
            for v in views:
                n = S[(S["dominio"] == v) & (S["colonna"] == f"{m}|{new}") & (S["gt"] == g)].iloc[0]
                o = S[(S["dominio"] == v) & (S["colonna"] == f"{m}|{old}") & (S["gt"] == g)].iloc[0]
                rows.append({"riga": lab, "modello": m, "gt": g, "dominio": v, "rho": n["rho"], "ic_lo": n["ic_lo"],
                             "ic_hi": n["ic_hi"], "rho3": round(float(n["rho"]), 3), "rho_before": o["rho"],
                             "rho3_before": round(float(o["rho"]), 3), "colonna": n["colonna"], "column_before": o["colonna"],
                             "n_righe": n["n_righe"], "seme": n["seme"]})
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "tabmain_fit_rows.csv", index=False)
    f = lambda r, k="rho", a="ic_lo", b="ic_hi": f"{r[k]:.3f} [{r[a]:.3f}, {r[b]:.3f}]"  # noqa: E731
    fs = lambda r: f"{r['delta']:+.3f} [{r['ic_lo']:+.3f}, {r['ic_hi']:+.3f}]"  # noqa: E731
    cg = ctrl.get("gt_calibration", {})
    L = ["# Fit rows of tab:main with the canonical composition", "",
         f"**POST HOC, DESCRIPTIVE.** Date {st.get('data', '?')}, code commit {st.get('commit', '?')}. Generated by "
         "`experiments/mm_agreement/ma_tabmain.py` (definitions in the docstring); numbers in `spearman.csv`, `deltas.csv`, "
         "`tabmain_fit_rows.csv`, `controls.json`. Canonical k from `../k.json`: " + ", ".join(
             f"{mf.FITS[m]} {ctrl['k_canonica'][m]:.4f}" for m in mf.FITS) + ". 95% percentile CI, 1000 subject-level "
         "replicates (Ava-256: those of the frozen run, descriptive only).", "",
         "Checks: current cells of tab:main (model region) reproduced against the sources, maximum gap " + "; ".join(
             f"{ma.DOMAIN[v]} {max((x for x in ctrl[v]['reproduction_tabmain'].values() if isinstance(x, float)), default=np.nan):.1e}"
             for v in views) + f". Calibration GT SR (`{cg.get('gt_sr')}`, scale {cg.get('scale')}) against the d_P "
         f"recomputed from the canonical training pre-shapes on {cg.get('n_coppie')} pairs: maximum gap "
         f"{cg.get('max_abs', np.nan):.1e} (relative {cg.get('max_rel', np.nan):.1e}).", "",
         ava_note(D), "",
         "## Cells of tab:main (rho [95% CI]; before = model region, model k)", "",
         "| row | GT | " + " | ".join(ma.DOMAIN[v] for v in views) + " |", "|---|---|" + "---|" * len(views)]
    for (lab, g), q in T.groupby(["riga", "gt"], sort=False):
        q = q.set_index("dominio")
        L.append(f"| {lab} | {g.upper()} | " + " | ".join(f"{f(q.loc[v])} (before {q.loc[v, 'rho_before']:.3f})"
                                                            for v in views) + " |")
    L += ["", "## Paired deltas FORMA - fit (Spearman, same replicates)", "",
          "Full in-domain on the development domains (marked *). Positive = FORMA ahead.", "",
          "| domain | ours | fit | GT | canonical | model region |", "|---|---|---|---|---|---|"]
    for v in views:
        for (o, ft, g), q in D[D["dominio"] == v].groupby(["nostro", "fit", "gt"], sort=False):
            q = q.set_index("regione")
            star = "*" if bool(q["in_domain"].iloc[0]) else ""
            L.append(f"| {ma.DOMAIN[v]} | {o}{star} | {ft} | {g.upper()} | {fs(q.loc['canonica'])} | "
                     f"{fs(q.loc['modello'])} |")
    if (OUT / "icp_vs_fit.csv").exists():      # icp step
        I = pd.read_csv(OUT / "icp_vs_fit.csv")
        L += ["", "## FR: composite ICP (estimated size + k ICP cs) - composite fit (step `icp`, same rows and replicates)", "",
              "Positive = composite ICP ahead. Numbers in `icp_vs_fit.csv`, checks in `icp_vs_fit_controls.json`.", "",
              "| domain | fit | region | rho composite ICP | rho fit | delta [95% CI] | share of replicates <= 0 |",
              "|---|---|---|---|---|---|---|"]
        L += [f"| {ma.DOMAIN[r.dominio]} | {r.fit} | {r.regione} | {r.rho_a:.3f} | {r.rho_b:.3f} | "
              f"{r.delta:+.3f} [{r.ic_lo:+.3f}, {r.ic_hi:+.3f}] | {r.p_le0:.3f} |" for r in I.itertuples()]
    (OUT / "results.md").write_text("\n".join(L) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("stage", choices=("run", "report", "icp"))
    p.add_argument("--views", default=None, help="default: all (run), ava256 (icp)")
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    a.views = a.views or ("ava256" if a.stage == "icp" else ",".join(ma.VIEWS))
    OUT.mkdir(parents=True, exist_ok=True)
    if a.stage == "icp":
        ns = ma.setup()
        kk = json.loads((mf.OUT / "k.json").read_text())
        Kc = {m: kk[m]["k_canonica"] for m in mf.FITS}
        I, ctrl = [], {"stamp": ma.stamp(), "k_canonica": Kc, "k_icp_cs": ns["fp"].calibration_bl()["icp_cs"]}
        for v in a.views.split(","):
            X = ma.load(v, ns)
            i, ctrl[v] = icp_vs_fits(v, X, ns, Kc, a.workers)
            I += i
            print(f"[ma-tabmain] icp {v}: {ctrl[v]}", flush=True)
            del X
        pd.DataFrame(I).to_csv(OUT / "icp_vs_fit.csv", index=False)
        (OUT / "icp_vs_fit_controls.json").write_text(json.dumps(ctrl, indent=1, default=str) + "\n")
    elif a.stage == "run":
        ns = ma.setup()
        kk = json.loads((mf.OUT / "k.json").read_text())
        Kc = {m: kk[m]["k_canonica"] for m in mf.FITS}
        ctrl = {"stamp": ma.stamp(), "k_canonica": Kc, "gt_calibration": check_calib_gt(np.random.default_rng(0))}
        print(f"[ma-tabmain] calibration GT: {ctrl['gt_calibration']}", flush=True)
        S, D = [], []
        for v in a.views.split(","):
            X = ma.load(v, ns)
            s, d, ctrl[v] = run_view(v, X, ns, Kc, a.workers)
            S, D = S + s, D + d
            print(f"[ma-tabmain] {v}: {ctrl[v]['secondi']:.0f}s, rows {ctrl[v]['n_righe']}/{ctrl[v]['n_righe_nocrop']}, "
                  f"reproduction {ctrl[v]['reproduction_tabmain']}", flush=True)
            del X
        pd.DataFrame(S).to_csv(OUT / "spearman.csv", index=False)
        pd.DataFrame(D).to_csv(OUT / "deltas.csv", index=False)
        (OUT / "controls.json").write_text(json.dumps(ctrl, indent=1, default=str) + "\n")
    write(pd.read_csv(OUT / "spearman.csv"), pd.read_csv(OUT / "deltas.csv"),
          json.loads((OUT / "controls.json").read_text()))


if __name__ == "__main__":
    main()
