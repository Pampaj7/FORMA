#!/usr/bin/env python3
"""Sensitivity of the composition to k on Ava-256 (POST HOC, DESCRIPTIVE; request of the authors of 5/11/2026, against
the circularity objection).

    v3_work/unified_gt/run.sh experiments/runs/evidence/posthoc/k_sensitivity/ks.py run --workers 32   (ks.sbatch; READS THE Ava-256 GT)
    v3_work/unified_gt/run.sh experiments/runs/evidence/posthoc/k_sensitivity/ks.py tex                (table.tex and fig_k.pdf/png from results.json)

Methods (no-crop rows of ``ma.load('ava256')``, 398,000 pairs, 200 subjects, per-subject replicates of tab:mm), no new
registration: d(k) = sqrt((S^_i - S^_j)^2 + S^_i S^_j (k d^_P)^2) from the saved components, for every k.
  * composed GNM and FLAME fits, canonical reading: ``ma_fits.canonical`` on the saved vb_beta (S^ = canonical centroid size,
    d^_P = distance of the pre-shapes), as ``composition_mech/cm.py``; direct = FR on the canonical identity meshes;
  * composed rigid ICP: arguments of ``ma.comp_rows`` (S^ = estimated centroid size of the mesh, d^_P = d_cs / CS_ref),
    captured as in cm.py; direct = ICP + Chamfer in mm.
k: grid 1.0-2.2 step 0.1, plus the calibrated k (fits: k_can of ``fits/k.json``; ICP: ``icp_cs``, 1.708).
Statistics: Spearman with FR (``fm_eval.replicas``) and MdAE = weighted median of |d - FR| (``cm.boot_med``, = ``ma.Pair``
mdae), 95% percentile CI; paired differences replicate by replicate against the direct reading (Spearman, MdAE) and against the direct
x alpha (MdAE; alpha of ``composition_mech/alpha.json``). "Valid" gain at a k = 95% CI of the difference entirely on the
favorable side (Spearman > direct, MdAE < reference).
k per generator: the k rule of cm.py (``cm.by_domain``: k = median GT d_P / median d_P of the method) on the three
subsets BFM, ICT, GNM of the 297,000 synthetic held-out pairs, recomputed by ``cm.alpha_heldout`` (check
against ``composition_mech/alpha.json``).
Gate (before every new number): Spearman and MdAE [CI] of direct, k = 1 (fits) and calibrated k against
``composition_mech/agreement.csv`` <= 1e-9, rounded as in supp:tab:compmech; rebuilt d(k_cal) = column.
Outputs here: ``results.json``; ``table.tex``, ``fig_k.pdf``, ``fig_k.png`` with ``tex``.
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
EV = REPO / "experiments/runs/evidence"
CM_DIR = EV / "posthoc/composition_mech"
for _p in ("experiments/mm_agreement", "experiments/runs/evidence/posthoc/composition_mech"):
    sys.path.insert(0, str(REPO / _p))
TOL = 1e-9
GRID = [round(1.0 + 0.1 * i, 1) for i in range(13)]
TAB_K = (1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2)
METHODS = {"gnm": "GNM fit", "flame2023": "FLAME fit", "icp": "Rigid ICP"}
GEN = ("bfm", "ict", "gnm")
# values printed in the draft, supp:tab:compmech (main.tex:1262-1272; direct and composed also in tab:mm, 951-955):
# reading -> method -> (Spearman, MdAE); column of composition_mech/agreement.csv
DRAFT = {"diretta": {"gnm": (0.604, 2.04), "flame2023": (0.612, 2.16), "icp": (0.624, 3.29)},
         "k=1.0": {"gnm": (0.603, 2.07), "flame2023": (0.611, 2.20)},
         "k_cal": {"gnm": (0.657, 1.11), "flame2023": (0.658, 1.16), "icp": (0.712, 0.82)}}
CM_COL = {"diretta": "diretta", "k=1.0": "k1", "k_cal": "composta"}


def comp(Si, Sj, dp, k: float) -> np.ndarray:
    return np.sqrt((Si - Sj) ** 2 + Si * Sj * (k * dp) ** 2)


def rec(x: np.ndarray) -> dict:
    import ma
    lo, hi = ma.ci(x)
    return {"valore": float(x[0]), "lo": lo, "hi": hi}


def drec(x: np.ndarray) -> dict:
    return {**rec(x), "p_le0": float((x[1:] <= 0).mean())}


def interval(ks: list) -> dict:
    """k of the grid that satisfy a criterion: extremes and contiguity on the grid."""
    if not ks:
        return {"k": [], "min": None, "max": None, "contiguo": None}
    i = [GRID.index(k) for k in ks]
    return {"k": ks, "min": min(ks), "max": max(ks), "contiguo": bool(max(i) - min(i) + 1 == len(i))}


def run(workers: int) -> None:
    import pandas as pd
    import ma
    import ma_fits as mf
    import bp_paired_e2 as bpe2
    import cgt
    import cm
    ma.selftest()
    t0 = time.time()
    cn = cgt.Canon()
    # k per generator: rule of cm.py on the three held-out subsets (recomputed, check against alpha.json)
    al = cm.alpha_heldout(cn)["alpha"]
    al0 = json.loads((CM_DIR / "alpha.json").read_text())
    dev_al = max(abs(al[m][d][q] - al0[m][d][q]) for m in METHODS for d in ("tutti",) + GEN for q in ("k", "alpha"))
    print(f"[ks] held-out k recomputed, difference from alpha.json {dev_al:.1e}; {time.time() - t0:.0f}s", flush=True)
    cap, _cr = {}, ma.comp_rows

    def comp_rows(Sa, Sb, dcs, k, cs_ref):
        cap.setdefault(float(k), (Sa, Sb, dcs, k, cs_ref))
        return _cr(Sa, Sb, dcs, k, cs_ref)

    ma.comp_rows = comp_rows
    ns = ma.setup()
    X = ma.load("ava256", ns)
    rows = X["rows"]
    a, b, cnt = X["sa"][rows], X["sb"][rows], X["counts"]
    ia, ib = X["ia"][rows], X["ib"][rows]
    W = [c_[a] * c_[b] for c_ in cnt]
    y = X["gt"][rows]
    Kc = {m: v["k_canonica"] for m, v in json.loads((mf.OUT / "k.json").read_text()).items() if m in mf.FITS}
    kcal = {**Kc, "icp": float(ns["fp"].calibration_bl()["icp_cs"])}
    # saved components (S^_i, S^_j, d^_P), direct reading and reference composed column
    C, direct, ref = {}, {}, {}
    for m in mf.FITS:
        fmod, ctx = mf.full_model(m), bpe2.fit_context(X["bp_view"], m)
        can = mf.canonical(cn, fmod, mf.betas(X["bp_view"], m, X["keys"]), ctx["used"], Kc[m])
        C[m] = (can["S"][ia], can["S"][ib], can["dp"][ia, ib])
        direct[m], ref[m] = can["fr"][ia, ib], can["comp"][ia, ib]
    Sa, Sb, dcs, _, cs_ref = cap[kcal["icp"]]
    C["icp"] = (np.asarray(Sa, np.float64)[rows], np.asarray(Sb, np.float64)[rows],
                np.asarray(dcs, np.float64)[rows] / cs_ref)
    direct["icp"], ref["icp"] = X["cols"]["mm_rigid_icp_chamfer"][rows], X["cols"]["comp_est"][rows]
    cols, rebuilt = {}, {}
    for m in METHODS:
        cols[f"{m}|diretta"] = direct[m]
        for k in GRID:
            cols[f"{m}|k={k:.1f}"] = comp(*C[m], k)
        cols[f"{m}|k_cal"] = comp(*C[m], kcal[m])
        for d in GEN:                                     # k of each held-out generator, exact value
            cols[f"{m}|k_{d}"] = comp(*C[m], al[m][d]["k"])
        rebuilt[m] = float(np.abs(cols[f"{m}|k_cal"] - ref[m]).max())
    for c_, x in cols.items():
        if not np.isfinite(x).all():
            raise SystemExit(f"{c_}: non-finite values on the no-crop rows")
    ctrl = {"stamp": ma.stamp(), "n_righe": int(len(rows)), "n_soggetti": X["n_subj"], "seme_replicates": X["seed"],
            "replicates": len(cnt) - 1, "k_cal": kcal, "k_heldout_vs_alpha_json_max_abs": dev_al,
            "d_kcal_ricostruita_max_abs": rebuilt, "secondi_caricamento": time.time() - t0}
    # MdAE and Spearman of all columns, on the same replicates
    Md = {c_: cm.boot_med(np.abs(x - y), W) for c_, x in cols.items()}
    Md.update({f"{m}|diretta_alpha": cm.boot_med(np.abs(al0[m]["alpha"] * direct[m] - y), W) for m in METHODS})
    Md.update({f"{m}|diretta_alpha_{d}": cm.boot_med(np.abs(al0[m][d]["alpha"] * direct[m] - y), W)
               for m in METHODS for d in GEN})
    fm = ns["fm"]
    if fm.GTS[0] != "fr":
        raise SystemExit(f"fm_eval.GTS {fm.GTS}")
    names = list(cols)
    V = fm.replicas(cols, {"fr": y, "sr": y}, a, b, cnt, {("nocrop", "-"): np.arange(len(rows))}, names, workers)[:, 0, 0]
    Sp = {c_: V[:, i] for i, c_ in enumerate(names)}
    print(f"[ks] statistics: {time.time() - t0:.0f}s", flush=True)
    # 0. reproduction gate, before any new number
    src = pd.read_csv(CM_DIR / "agreement.csv").query("dominio == 'ava256'").set_index(["colonna", "stat"])
    R, bad = {}, []
    for lett, per in DRAFT.items():
        for m, (sp_d, md_d) in per.items():
            c_, s_ = f"{m}|{lett}", f"{m}|{CM_COL[lett]}"
            mine = {"spearman_fr": rec(Sp[c_]), "mdae": rec(Md[c_])}
            dev = max(abs(mine[st][q] - src.loc[(s_, st), kk]) for st in mine
                      for q, kk in (("valore", "valore"), ("lo", "lo"), ("hi", "hi")))
            ok_d = f"{mine['spearman_fr']['valore']:.3f}" == f"{sp_d:.3f}" and f"{mine['mdae']['valore']:.2f}" == f"{md_d:.2f}"
            R[c_] = {**mine, "fonte": f"composition_mech/agreement.csv {s_}", "scarto_vs_fonte": float(dev),
                     "draft": [sp_d, md_d], "draft_arrotondato_ok": bool(ok_d)}
            if dev > TOL or not ok_d:
                bad.append(c_)
            print(f"[ks] reproduction {c_}: Spearman {mine['spearman_fr']['valore']:.4f}, MdAE {mine['mdae']['valore']:.4f}, "
                  f"difference {dev:.1e}, draft {sp_d}/{md_d} {'ok' if ok_d else 'NO'}", flush=True)
    if max(rebuilt.values()) > TOL:
        bad.append(f"rebuilt d(k_cal) {rebuilt}")
    if bad:
        (THIS / "results.json").write_text(json.dumps({"ctrl": ctrl, "reproduction": R, "esito": "REPRODUCTION FAILED",
                                                       "falliti": bad}, indent=1, default=float) + "\n")
        raise SystemExit(f"[ks] reproduction NOT passed: {bad}; no new numbers")
    # 1. curves in k, paired differences, k per generator, interval of the gain
    out = {}
    for m, lab in METHODS.items():
        dS, dM, dMa = Sp[f"{m}|diretta"], Md[f"{m}|diretta"], Md[f"{m}|diretta_alpha"]

        def row(c_, k):
            return {"k": k, "spearman": rec(Sp[c_]), "mdae": rec(Md[c_]), "d_spearman_vs_diretta": drec(Sp[c_] - dS),
                    "d_mdae_vs_diretta": drec(Md[c_] - dM), "d_mdae_vs_diretta_alpha": drec(Md[c_] - dMa)}
        curve = [row(f"{m}|k={k:.1f}", k) for k in GRID]
        kg = {d: al[m][d]["k"] for d in GEN}
        lo_g, hi_g = min(kg.values()), max(kg.values())
        crit = {"spearman_vs_diretta": lambda r: r["d_spearman_vs_diretta"]["lo"] > 0,
                "mdae_vs_diretta": lambda r: r["d_mdae_vs_diretta"]["hi"] < 0,
                "mdae_vs_diretta_alpha": lambda r: r["d_mdae_vs_diretta_alpha"]["hi"] < 0}
        pnt = {"spearman_vs_diretta": lambda r: r["d_spearman_vs_diretta"]["valore"] > 0,
               "mdae_vs_diretta": lambda r: r["d_mdae_vs_diretta"]["valore"] < 0,
               "mdae_vs_diretta_alpha": lambda r: r["d_mdae_vs_diretta_alpha"]["valore"] < 0}
        in_band = [r["k"] for r in curve if lo_g <= r["k"] <= hi_g]
        gain = {}
        for n, f in crit.items():
            ks = [r["k"] for r in curve if f(r)]
            gain[n] = {"ic_favorevole": interval(ks), "punto_favorevole": interval([r["k"] for r in curve if pnt[n](r)]),
                       "griglia_nella_banda_tutta_favorevole": bool(set(in_band) <= set(ks))}
        # matched alpha: composed with the k of the generator against direct x alpha of the SAME generator (alpha.json)
        gen = {}
        for d in GEN:
            dMg = Md[f"{m}|diretta_alpha_{d}"]
            gen[d] = {**row(f"{m}|k_{d}", kg[d]), "alpha_gen": al0[m][d]["alpha"], "mdae_diretta_alpha_gen": rec(dMg),
                      "d_mdae_vs_diretta_alpha_gen": drec(Md[f"{m}|k_{d}"] - dMg)}
        out[m] = {"label": lab, "k_cal": kcal[m], "alpha": al0[m]["alpha"],
                  "diretta": {"spearman": rec(dS), "mdae": rec(dM)}, "diretta_alpha": {"mdae": rec(dMa)},
                  "k_cal_riga": row(f"{m}|k_cal", kcal[m]), "curva": curve,
                  "k_per_generatore": kg, "banda_generators": [lo_g, hi_g], "griglia_nella_banda": in_band,
                  "guadagno": gain, "per_generatore": gen}
        print(f"[ks] {m}: band {lo_g:.3f}-{hi_g:.3f}, gain {json.dumps(gain)}", flush=True)
    res = {"label": "POST HOC, DESCRIPTIVE", "ctrl": {**ctrl, "secondi": time.time() - t0},
           "definizioni": __doc__, "esito": "OK", "reproduction": R, "griglia": GRID, "methods": out}
    (THIS / "results.json").write_text(json.dumps(res, indent=1, default=float) + "\n")


def tex() -> None:
    res = json.loads((THIS / "results.json").read_text())
    if res["esito"] != "OK":
        raise SystemExit(f"results.json: {res['esito']}")
    M = res["methods"]

    def ci(r, d):
        f = lambda v: f"{v:.{d}f}"
        return f"\\ci{{{f(r['valore'])}}}{{{f(r['lo'])}}}{{{f(r['hi'])}}}"

    def cells(r):
        return " & ".join(f"{ci(r[m]['spearman'], 3)} & {ci(r[m]['mdae'], 2)}" for m in METHODS)

    lab = {"gnm": "GNM fit$^\\dagger$", "flame2023": "FLAME fit$^\\dagger$", "icp": "Rigid ICP"}
    band = "; ".join(f"{lab[m]} {M[m]['banda_generators'][0]:.2f}--{M[m]['banda_generators'][1]:.2f}" for m in METHODS)
    L = ["\\begin{table*}[t]", "  \\centering", "  \\scriptsize",
         "  \\caption{\\textbf{Sensitivity of the composition to $k$} (Ava-256, 200 subjects, 398{,}000 pairs; post hoc, "
         "descriptive). Spearman correlation with FR and median $|d-\\mathrm{FR}|$ of the composed reading "
         "$d=\\sqrt{(\\hat S_i-\\hat S_j)^2+\\hat S_i\\hat S_j(k\\hat d_P)^2}$ for fixed $k$, recomputed from the stored "
         "components, against the direct reading and the calibrated $k$ (" + ", ".join(
             f"{lab[m]} {M[m]['k_cal']:.3f}" for m in METHODS) + "). Calibrating $k$ with the same rule on the held-out "
         f"synthetic pairs of each generator (BFM, ICT, GNM) separately gives: {band}. Bottom: with the $k$ and the "
         "$\\alpha$ of each generator, paired difference of median $|d-\\mathrm{FR}|$ (mm) between the composed reading "
         "and the direct reading rescaled by the $\\alpha$ of the same generator (matched) or of all held-out pairs "
         "(global); negative favors the composition. 95\\% subject-bootstrap intervals.}", "  \\label{supp:tab:ksens}", "  \\setlength{\\tabcolsep}{3pt}",
         "  \\begin{tabular*}{\\textwidth}{@{}l@{\\extracolsep{\\fill}}cccccc@{}}", "  \\toprule",
         "  & \\multicolumn{2}{c}{" + "} & \\multicolumn{2}{c}{".join(lab[m] for m in METHODS) + "} \\\\",
         "  \\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}",
         "  Reading & " + " & ".join("Spearman FR $\\uparrow$ & $|d-\\mathrm{FR}|$, mm $\\downarrow$" for _ in METHODS)
         + " \\\\", "  \\midrule",
         "  direct & " + cells({m: M[m]["diretta"] for m in METHODS}) + " \\\\", "  \\midrule"]
    for k in TAB_K:
        L.append(f"  $k{{=}}{k:.1f}$ & " + cells({m: next(r for r in M[m]["curva"] if r["k"] == k) for m in METHODS}) + " \\\\")
    L += ["  \\midrule", "  calibrated $k$ & " + cells({m: M[m]["k_cal_riga"] for m in METHODS}) + " \\\\",
          "  \\bottomrule", "  \\end{tabular*}"]

    def pd_(r):
        f = lambda v: f"{v:+.2f}"
        return f"\\pd{{{f(r['valore'])}}}{{{f(r['lo'])}}}{{{f(r['hi'])}}}"

    # block 2: k and alpha of the same held-out generator (matched alpha) and global alpha
    L += ["", "  \\vspace{4pt}", "  \\begin{tabular*}{\\textwidth}{@{}l@{\\extracolsep{\\fill}}" + "cccc" * 3 + "@{}}",
          "  \\toprule", "  & " + " & ".join(f"\\multicolumn{{4}}{{c}}{{{lab[m]}}}" for m in METHODS) + " \\\\",
          "  \\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\\cmidrule(lr){10-13}",
          "  Generator & " + " & ".join("$k$ & $\\alpha$ & $\\Delta$, matched $\\alpha$ & $\\Delta$, global $\\alpha$"
                                       for _ in METHODS) + " \\\\", "  \\midrule"]
    for d, dl in (("bfm", "BFM"), ("ict", "ICT"), ("gnm", "GNM")):
        L.append(f"  {dl} & " + " & ".join(
            f"{M[m]['per_generatore'][d]['k']:.2f} & {M[m]['per_generatore'][d]['alpha_gen']:.2f} & "
            f"{pd_(M[m]['per_generatore'][d]['d_mdae_vs_diretta_alpha_gen'])} & "
            f"{pd_(M[m]['per_generatore'][d]['d_mdae_vs_diretta_alpha'])}" for m in METHODS) + " \\\\")
    L += ["  \\bottomrule", "  \\end{tabular*}", "\\end{table*}"]
    (THIS / "table.tex").write_text("\n".join(L) + "\n")
    figure(res)


def figure(res: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sys.path.insert(0, str(REPO / "figures/scripts"))
    import style
    style.apply()
    M = res["methods"]
    col = {"gnm": style.PAL["fit"], "flame2023": style.PAL["fit"], "icp": style.PAL["icp"]}
    fig, axs = plt.subplots(2, 3, figsize=(style.PAGE_W, 3.3), sharex=True)
    for j, m in enumerate(METHODS):
        r, c_ = M[m], col[m]
        x = [q["k"] for q in r["curva"]]
        for i, (st, yl) in enumerate((("spearman", "Spearman with FR"), ("mdae", "median $|d-\\mathrm{FR}|$, mm"))):
            ax = axs[i, j]
            ax.axvspan(*r["banda_generators"], color=style.PAL["context"], alpha=0.25, lw=0,
                       label="$k$ per held-out generator")
            # only the point of the direct reading: the gain is judged on the paired CIs (results.json), not on the marginal ones
            ax.axhline(r["diretta"][st]["valore"], color=style.PAL["fr"], lw=0.8, label="direct")
            if st == "mdae":
                ax.axhline(r["diretta_alpha"]["mdae"]["valore"], color=style.PAL["fr"], lw=0.8, ls="--",
                           label="direct $\\times\\,\\alpha$")
            ax.fill_between(x, [q[st]["lo"] for q in r["curva"]], [q[st]["hi"] for q in r["curva"]], color=c_,
                            alpha=0.25, lw=0)
            ax.plot(x, [q[st]["valore"] for q in r["curva"]], color=c_, marker=style.MARK["fit" if m != "icp" else "icp"],
                    ms=2.5, label="composed, fixed $k$")
            kc = r["k_cal_riga"][st]
            ax.errorbar([r["k_cal"]], [kc["valore"]], yerr=[[kc["valore"] - kc["lo"]], [kc["hi"] - kc["valore"]]],
                        color=style.PAL["text"], marker="D", ms=3, lw=0.8, capsize=1.5, label="calibrated $k$")
            ax.grid(True, axis="y")
            ax.set_xticks(GRID[::2])
            ax.set_xlim(0.95, 2.25)
            if i == 0:
                ax.set_title(r["label"])
            else:
                ax.set_xlabel("$k$")
            if j == 0:
                ax.set_ylabel(yl)
    h, l_ = axs[1, 0].get_legend_handles_labels()
    order = [l_.index(n) for n in ("composed, fixed $k$", "calibrated $k$", "direct", "direct $\\times\\,\\alpha$",
                                   "$k$ per held-out generator")]
    fig.legend([h[i] for i in order], [l_[i] for i in order], loc="lower center", ncol=5, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(pad=0.3, rect=(0, 0.07, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(THIS / f"fig_k.{ext}")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("stage", choices=("run", "tex"))
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    if a.stage == "run":
        run(a.workers)
    tex()


if __name__ == "__main__":
    main()
