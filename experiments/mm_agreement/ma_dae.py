#!/usr/bin/env python3
"""A single statistic in mm on Ava-256 (POST HOC, DESCRIPTIVE): ``dae_med`` = pair-weighted median of
|e_FORMA| - |e_fit| (``ma_fits.Paired``), FORMA-{Compact s1, Full, Open, DGCNN s1/s2/s3 and mean of the 3 seeds} against the
composite fits S + k d_P of GNM and FLAME 2023, in the two readings (model region, k 1.698 / 1.610; canonical, k_can
1.569 / 1.513 from ``fits/k.json``). Negative = FORMA closer to FR.

    v3_work/unified_gt/run.sh experiments/mm_agreement/ma_dae.py run     (ma_dae.sbatch; READS THE Ava-256 GT)
    v3_work/unified_gt/run.sh experiments/mm_agreement/ma_dae.py tex     (.tex rows of supp:tab:fit_readings from the CSV)

Rows, replicates, fit columns and readings: ``ma_fits.run_view`` unchanged (nocrop rows of ``ma.ava_view``, 1000
subject-level replicates ``default_rng(boot_seed)``), with the FORMA-DGCNN columns added by ``dg_ma.ava_view``
(embeddings from ``ava_embed.py``, c of the seed) and the three seeds in ``ma_fits.OURS``. DGCNN mean: the dae_med of the 3 seeds
averaged replicate by replicate (as ``dg_ma.seed_mean``), 95% percentile CI of the mean. Checks: the rows of Compact
s1, Full, Open against ``fits/deltas.csv``; MdAE of DGCNN (per seed and mean replicate by replicate) on the same rows
against ``posthoc/dgcnn/mm`` (``agreement.csv``, ``mean.csv``). Outputs in
``experiments/runs/evidence/posthoc/todo_20261029/``: ``f_dae_med.csv``, ``f_controls.json``, ``f_supp_tab_fit_readings.tex``.
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import pandas as pd

import ma
import ma_fits

REPO = ma.REPO
OUT = ma.EV / "posthoc/todo_20261029"
DGM = ma.EV / "posthoc/dgcnn/mm"
MEAN = "dgcnn_media3"


class Rec(ma_fits.Paired):
    """``ma_fits.Paired`` that keeps the dae_med of each replicate (in the creation order of run_view)."""
    T: list = []

    def __init__(self, ea, eb):
        super().__init__(ea, eb)
        self.t = []
        Rec.T.append(self.t)

    def stats(self, w):
        r = super().stats(w)
        self.t.append(r[0])
        return r


def run() -> None:
    sys.path.insert(0, str(REPO / "experiments/point_variants/dgcnn"))
    import dg_ma
    dg_ma.SET["name"] = "compact"
    dg_ma.DG.update(dg_ma.SETS["compact"])
    ma.ava_view = dg_ma.ava_view                     # ma.load("ava256") + columns of the 3 DGCNN seeds
    ma_fits.OURS.update(dg_ma.DG)
    ma_fits.Paired = Rec
    ma.selftest()
    ns = ma.setup()
    Kc = {m: v["k_canonica"] for m, v in json.loads((ma_fits.OUT / "k.json").read_text()).items() if m in ma_fits.FITS}
    X = ma.load("ava256", ns)
    A, Dl, _, ctrl = ma_fits.run_view("ava256", X, ns, Kc)
    if ctrl["n_righe"] != ctrl["n_righe_nocrop"]:
        raise SystemExit(f"fit rows {ctrl['n_righe']} against nocrop {ctrl['n_righe_nocrop']}")
    # Dl: per (ours, fit column) three rows (dmdae, dae_med, dae_mean), in the same order as the Paired
    assert len(Dl) == 3 * len(Rec.T)
    for k, t in enumerate(Rec.T):
        assert Dl[3 * k + 1]["stat"] == "dae_med" and Dl[3 * k + 1]["delta"] == t[0], (k, Dl[3 * k + 1])
    D = pd.DataFrame(Dl)
    T = {(Dl[3 * k]["colonna_nostro"].split("|")[0], Dl[3 * k]["colonna_fit"]): np.asarray(t) for k, t in enumerate(Rec.T)}
    k_of = {(m, r): (json.loads((ma_fits.OUT / "k.json").read_text())[m]["k_modello" if r == "modello" else "k_canonica"])
            for m in ma_fits.FITS for r in ma_fits.READ}
    rows = []
    for (o, c), g in D[D["stat"] == "dae_med"].set_index(["colonna_nostro", "colonna_fit"]).iterrows():
        m, reg, _ = c.split("|")
        rows.append({**g.to_dict(), "colonna_nostro": o, "colonna_fit": c, "k": k_of[(m, reg)], "n_seeds": 1})
    for c in dict.fromkeys(D["colonna_fit"]):        # mean of the 3 DGCNN seeds, replicate by replicate
        x = np.mean([T[(p, c)] for p in dg_ma.DG], axis=0)
        lo, hi = ma.ci(x)
        m, reg, kind = c.split("|")
        rows.append({**{k: rows[0][k] for k in ("dominio", "seme", "n_soggetti")}, "nostro": "FORMA-DGCNN mean",
                     "colonna_nostro": f"{MEAN}|form_cal", "fit": ma_fits.FITS[m], "colonna_fit": c,
                     "regione": ma_fits.READ[reg], "lettura": kind, "stat": "dae_med", "delta": float(x[0]), "lo": lo,
                     "hi": hi, "p_le0": float((x[1:] <= 0).mean()), "n_righe": ctrl["n_righe"], "k": k_of[(m, reg)],
                     "n_seeds": len(dg_ma.DG)})
    R = pd.DataFrame(rows)
    # checks: rows of the paper's models = fits/deltas.csv; MdAE of DGCNN = posthoc/dgcnn/mm
    old = pd.read_csv(ma_fits.OUT / "deltas.csv").query("dominio == 'ava256'")
    mg = D.merge(old, on=["nostro", "colonna_fit", "stat"], suffixes=("", "_old"), validate="one_to_one")
    chk = {"vs_fits_deltas": {"righe_compared": int(len(mg)), "righe_vecchie": int(len(old)),
                              "max_abs": float(max((mg[c] - mg[c + "_old"]).abs().max() for c in ("delta", "lo", "hi")))}}
    rr, y = X["rows"], X["gt"][X["rows"]]
    a, b, si = X["sa"][rr], X["sb"][rr], ma.STATS.index("mdae")
    ag = pd.read_csv(DGM / "agreement.csv").query("dominio == 'ava256' and righe == 'nocrop' and stat == 'mdae'")
    md = pd.read_csv(DGM / "mean.csv").query("dominio == 'ava256' and insieme == 'nocrop' and stat == 'mdae'")
    V, dev = {}, []
    for p in dg_ma.DG:
        V[p] = ma.boot(ma.Pair(X["cols"][f"{p}|form_cal"][rr], y), a, b, X["counts"])[:, si]
        r = ag[ag["colonna"] == f"{p}|form_cal"].iloc[0]
        dev.append(max(abs(V[p][0] - r["valore"]), *(abs(u - v) for u, v in zip(ma.ci(V[p]), (r["lo"], r["hi"])))))
    x = np.mean(list(V.values()), axis=0)
    r = md[md["colonna"] == f"{MEAN}|form_cal"].iloc[0]
    dev.append(max(abs(x[0] - r["valore"]), *(abs(u - v) for u, v in zip(ma.ci(x), (r["lo"], r["hi"])))))
    chk["dgcnn_mdae_vs_posthoc_dgcnn_mm"] = {"righe_compared": len(dev), "max_abs": float(max(dev))}
    chk.update(stamp=ma.stamp(), n_righe=ctrl["n_righe"], k_canonica=Kc, controlli_ma_fits={
        k: v for k, v in ctrl.items() if k in ("n_righe", "n_righe_nocrop", "k_modello", "k_canonica")})
    OUT.mkdir(parents=True, exist_ok=True)
    R.to_csv(OUT / "f_dae_med.csv", index=False)
    (OUT / "f_controls.json").write_text(json.dumps(chk, indent=1, default=str) + "\n")
    print(f"[ma-dae] {json.dumps(chk, default=str)}", flush=True)
    # 1e-9 mm: the recomputed fit columns give 3.8e-11 (8 threads, job <job>) and 4.3e-11 (1 thread, job <job>)
    if chk["vs_fits_deltas"]["max_abs"] > 1e-9 or chk["dgcnn_mdae_vs_posthoc_dgcnn_mm"]["max_abs"] > 1e-12:
        raise SystemExit("[ma-dae] checks NOT passed (gaps in f_controls.json)")


def tex() -> None:
    """supp:tab:fit_readings as ``ma_appendix.transparency``, with the last column of the differences = dae_med (in place
    of dmdae) and the FORMA-DGCNN mean rows (Spearman not computed: --)."""
    import ma_appendix as mapp
    S = pd.read_csv(mapp.OUT / "spearman.csv").set_index(["dominio", "colonna", "gt"])
    D = pd.read_csv(mapp.OUT / "deltas.csv").set_index(["dominio", "nostro", "fit", "regione", "gt"])
    A = pd.read_csv(mapp.FITS_DIR / "agreement.csv").query("dominio == 'ava256' and stat == 'mdae'").set_index("colonna")
    M = pd.read_csv(OUT / "f_dae_med.csv").set_index(["nostro", "colonna_fit"])
    kk = json.loads((mapp.FITS_DIR / "k.json").read_text())
    doms = ("hifi3d", "facescape", "faceverse", "famos", "ava256")
    reads = {"modello": ("model region", "k_modello"), "canonica": ("canonical", "k_canonica")}
    fit_name = {"gnm": "GNM Head fit", "flame2023": "FLAME 2023 fit"}
    L = ["% Generated by experiments/mm_agreement/ma_dae.py tex (POST HOC, DESCRIPTIVE); do not edit by hand. As "
         "supp_tab_fit_readings.tex of ma_appendix.py, but the last column of the FORMA - fit rows is dae_med = per-pair "
         "median of |e_FORMA| - |e_fit| (mm, todo_20261029/f_dae_med.csv), no longer dmdae; fit rows: MdAE of the fit "
         "(fits/agreement.csv, unchanged). FORMA-DGCNN mean: mean of the 3 seeds replicate by replicate; Spearman not computed (--).",
         "% Spearman: positive delta = FORMA ahead; mm: negative delta = FORMA closer to FR. FORMA-Full: in-domain "
         "on the development domains and FaMoS ($^{\\mathrm{in}}$). Ava-256 descriptive only.",
         "\\begin{table*}[t]", "  \\centering", "  \\scriptsize", "  % CAPTION: authors", "  \\label{supp:tab:fit_readings}",
         "  \\setlength{\\tabcolsep}{2pt}", "  \\begin{adjustbox}{max width=\\textwidth}",
         "\\begin{tabular}{@{}ll" + "c" * 11 + "@{}}", "\\toprule",
         " & & \\multicolumn{5}{c}{FR} & \\multicolumn{5}{c}{SR} & MdAE (mm) \\\\",
         "\\cmidrule(lr){3-7}\\cmidrule(lr){8-12}\\cmidrule(lr){13-13}",
         " & Reading & " + " & ".join(["HIFI3D", "FaceScape", "FaceVerse", "FaMoS", "Ava-256"] * 2) + " & Ava-256 \\\\",
         "\\midrule"]
    for m in mapp.FITS:
        for reg, (lab, kkey) in reads.items():
            cells = [mapp.ci(S.loc[(v, mapp.Rows.col(m, reg, {"fr": "comp", "sr": "sr"}[g]), g)]) for g in ("fr", "sr")
                     for v in doms]
            cells.append(mapp.ci(A.loc[f"{m}|{reg}|comp"], "valore", "lo", "hi", lambda x: f"{x:.2f}"))
            L.append(f"{mapp.FITS[m]}$^\\dagger$ & {lab}, $k{{=}}{kk[m][kkey]:.3f}$ & " + " & ".join(cells) + " \\\\")
    L.append("\\midrule")
    ours = (("FORMA-Compact s1", "FORMA-Compact"), ("FORMA-Full", "FORMA-Full"), ("FORMA-Open", "FORMA-Open"),
            ("FORMA-DGCNN mean", "FORMA-DGCNN (mean of 3 seeds)"))
    for p, lab in ours:
        for m in mapp.FITS:
            for reg, (rl, _) in reads.items():
                ind = "$^{\\mathrm{in}}$" if p == "FORMA-Full" else ""
                cells = ["--"] * 10 if p == "FORMA-DGCNN mean" else \
                    [mapp.ci(D.loc[(v, p, fit_name[m], reg, g)], "delta", "ic_lo", "ic_hi", mapp.s3) +
                     (ind if v != "ava256" else "") for g in ("fr", "sr") for v in doms]
                cells.append(mapp.ci(M.loc[(p, f"{m}|{reg}|comp")], "delta", "lo", "hi",
                                     lambda x: f"{x:+.2f}".replace("-", "$-$")))
                L.append(f"{lab} $-$ {mapp.FITS[m]} & {rl} & " + " & ".join(cells) + " \\\\")
        L.append("\\addlinespace[2pt]" if p != ours[-1][0] else "\\bottomrule")
    L += ["\\end{tabular}", "  \\end{adjustbox}", "\\end{table*}", ""]
    (OUT / "f_supp_tab_fit_readings.tex").write_text("\n".join(L))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("stage", choices=("run", "tex"))
    a = p.parse_args()
    if a.stage == "run":
        run()
    tex()


if __name__ == "__main__":
    main()
