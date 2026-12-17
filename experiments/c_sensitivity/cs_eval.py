#!/usr/bin/env python3
"""Sensitivity to c, the only FORMA constant at inference: Spearman with FR of d_F(c) = sqrt((S_i - S_j)^2 + S_i S_j
(c d_P)^2) as c varies, for the four models of the paper (Compact s1 and s2, Full, Open), on the development domains.

    v3_work/unified_gt/run.sh experiments/c_sensitivity/cs_eval.py --workers 32     (cs.sbatch; READS THE GTs)
    v3_work/unified_gt/run.sh experiments/c_sensitivity/cs_eval.py --summary-only   (results.md and figure from the CSVs)

Rows, common mask, seeds and 1000 replicates over subjects of the matrix: HIFI3D, FaceScape, FaceVerse, FV neutral from
``experiments/cross_discretization/cd_eval.view_data`` (= ``fm_eval``; massive models like ``me_matrix``, FaceVerse without
flip), pooled ``nocrop`` set (the cell of the main table of the paper); FaMoS TEST from the scan gallery ->
scan block of ``fact_paired.famos_frame`` (105 rows, replicates ``famos_eval.bootstrap_counts(15, 1000, 1234)``). Ava-256
excluded. The two parts of d_F, (S_i - S_j)^2 and S_i S_j, come out of ``fact_paired.distances`` (hooked here, on the
same pairs and with the same embeddings as the ``form_cal`` column); d_P = the ``shape`` column.

Values of c: the grid ``C_GRID``, the calibrated c of the model (``c_median`` of ``fact_paired.calibration``: the
``form_cal`` column) and the oracle per (model, domain) = argmax of the point (Spearman without replicates) on the fine
grid ``C_FINE``. On these the replicates (95% percentile CI) and the paired delta rho(oracle) - rho(calibrated).
The oracle is chosen with the evaluation GTs on the point: optimistic by construction. Descriptive and **post hoc** analysis.
Check: rho and CI of the calibrated c = those of ``form_cal`` in the sources of the matrix (``full_matrix``,
``massive_eval/matrix``, ``matrix_fv_noflip``), and d_F(calibrated c) rebuilt = ``form_cal`` column.

Outputs in ``experiments/runs/evidence/c_sensitivity/``: ``curve.csv`` (grid, calibrated, oracle; with CI), ``fine.csv``
(fine grid, point), ``oracle.csv``, ``controls.json``, ``results.md``, ``csens.pdf`` / ``.png``.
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
EXPERIMENTS = THIS.parent
REPO = EXPERIMENTS.parent
sys.path.insert(0, str(EXPERIMENTS / "cross_discretization"))

import cd_eval as cd  # noqa: E402  (read-only: fm_eval, me_matrix, fact_paired)

fm, fp = cd.fm, cd.fp
EV = REPO / "experiments/runs/evidence"
OUT = EV / "c_sensitivity"
MODELS = {"factorized_s1234": "Compact s1", "factorized_s2345": "Compact s2", "massive_main": "Full",
          "massive_open": "Open"}
VIEWS = ("hifi3d", "facescape", "faceverse", "faceverse_neutral", "famos")
DOMAIN = {**cd.DOMAIN, "famos": "FaMoS"}
C_GRID = (0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0, 1.5, 2.0)
C_FINE = np.round(np.arange(0.01, 3.0 + 1e-9, 0.01), 2)
PLATEAU = 0.01                                   # c within PLATEAU of the maximum of the point (descriptive)
SRC_ME = {**cd.SRC_ME, "famos": EV / "massive_eval/matrix/spearman.csv"}
PARTS = ("sdiff2", "sprod")


def hook() -> None:
    """``fact_paired.distances`` + the two parts of d_F for the factorized models (same pairs, same S)."""
    _dist = fp.distances

    def distances(Z, i, j, ckpt, cal=None, grid=()):
        out = _dist(Z, i, j, ckpt, cal, grid)
        if "shape" in out:
            S = np.exp(Z[:, 0])
            out["sdiff2"], out["sprod"] = (S[i] - S[j]) ** 2, S[i] * S[j]
        return out

    fp.distances = distances


def d_f(cols: dict, pre: str, c: float) -> np.ndarray:
    return np.sqrt(cols[f"{pre}|sdiff2"] + cols[f"{pre}|sprod"] * (c * cols[f"{pre}|shape"]) ** 2)


def frame(view: str, pdirs: list) -> dict:
    """{cols, gt, sa, sb, counts, rows (nocrop within the mask), seed} of a domain, like the matrix."""
    if view == "famos":
        cols, gt, sa, sb, counts, _ = fp.famos_frame(1000)
        ok = np.isfinite(gt["fr"]) & np.isfinite(gt["sr"]) & (sa != sb)
        for pre in MODELS:
            ok &= np.all([np.isfinite(cols[f"{pre}|{k}"]) for k in PARTS + ("shape", "form_cal")], axis=0)
        return {"cols": cols, "gt": gt, "sa": sa, "sb": sb, "counts": counts, "rows": np.flatnonzero(ok), "seed": 1234}
    X = cd.view_data(view, pdirs)
    rows = fm.groups_fm(X["ta"], X["tb"], X["mask"])[("nocrop", "-")]
    return {"cols": X["cols"], "gt": X["gt"], "sa": X["sa"], "sb": X["sb"], "counts": X["counts"], "rows": rows,
            "seed": X["seed"]}


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    from scipy.stats import rankdata
    return fp._pearson(rankdata(x), rankdata(y))


def run_view(view: str, pdirs: list, cal: dict, workers: int) -> tuple[list, list, list, dict]:
    t0 = time.time()
    X = frame(view, pdirs)
    cols, gt, rows = X["cols"], X["gt"], X["rows"]
    fine, ctrl, cvals = [], {"n_righe": int(len(rows)), "seme": X["seed"]}, {}
    for pre in MODELS:
        ctrl[f"{pre}|dF_cal_ricostruita_vs_form_cal"] = float(np.nanmax(np.abs(d_f(cols, pre, cal[pre]) -
                                                                              cols[f"{pre}|form_cal"])))
        rho = np.array([spearman(d_f(cols, pre, c)[rows], gt["fr"][rows]) for c in C_FINE])
        fine += [{"dominio": view, "colonna": pre, "c": c, "rho": r} for c, r in zip(C_FINE, rho)]
        k = int(np.nanargmax(rho))
        near = C_FINE[rho >= rho[k] - PLATEAU]
        cvals[pre] = {"griglia": list(C_GRID), "calibrated": cal[pre], "oracolo": float(C_FINE[k]),
                      "plateau": (float(near.min()), float(near.max())),
                      "bordo": bool(k in (0, len(C_FINE) - 1))}
    # replicates: grid, calibrated, oracle, and the form_cal column of the matrix (check)
    meth, Xc = [], {}
    for pre, cv in cvals.items():
        for kind, cs in (("griglia", cv["griglia"]), ("calibrated", [cv["calibrated"]]), ("oracolo", [cv["oracolo"]])):
            for c in cs:
                key = f"{pre}|{kind}|{c:.4f}"
                Xc[key] = d_f(cols, pre, c)
                meth.append(key)
        Xc[f"{pre}|form_cal"] = cols[f"{pre}|form_cal"]
        meth.append(f"{pre}|form_cal")
    V = fm.replicas(Xc, gt, X["sa"], X["sb"], X["counts"], {("nocrop", "-"): rows}, meth, workers)[:, 0, 0]  # FR
    mi = {m: k for k, m in enumerate(meth)}
    curve, orc = [], []
    for m in meth:
        pre, kind, c = (m.split("|") + ["", ""])[:3]
        if kind == "form_cal":
            continue
        x = V[:, mi[m]]
        lo, hi = fm.ci(x)
        curve.append({"dominio": view, "colonna": pre, "modello": MODELS[pre], "tipo": kind, "c": float(c),
                      "rho": x[0], "ic_lo": lo, "ic_hi": hi, "n_righe": len(rows), "seme": X["seed"]})
    for pre, cv in cvals.items():
        a = V[:, mi[f"{pre}|oracolo|{cv['oracolo']:.4f}"]]
        b = V[:, mi[f"{pre}|calibrated|{cv['calibrated']:.4f}"]]
        d = a - b
        lo, hi = fm.ci(d)
        orc.append({"dominio": view, "colonna": pre, "modello": MODELS[pre], "c_cal": cv["calibrated"],
                    "c_oracolo": cv["oracolo"], "oracolo_al_bordo": cv["bordo"], "c_cal_su_oracolo":
                    cv["calibrated"] / cv["oracolo"], "rho_cal": b[0], "rho_oracolo": a[0], "delta": d[0],
                    "delta_lo": lo, "delta_hi": hi, "plateau_lo": cv["plateau"][0], "plateau_hi": cv["plateau"][1],
                    "c_cal_nel_plateau": cv["plateau"][0] <= cv["calibrated"] <= cv["plateau"][1]})
        # check: the calibrated c = form_cal of the matrix (point and CI, same replicates)
        f = V[:, mi[f"{pre}|form_cal"]]
        ctrl[f"{pre}|rho_cal_vs_form_cal_stesse_replicates"] = float(np.nanmax(np.abs(b - f)))
    ctrl["reproduction"] = repro(view, V, mi)
    ctrl["secondi"] = time.time() - t0
    print(f"[cs] {view}: {ctrl['secondi']:.0f}s, rows {len(rows)}, reproduction {ctrl['reproduction']}", flush=True)
    return curve, fine, orc, ctrl


def repro(view: str, V: np.ndarray, mi: dict) -> dict:
    """rho and CI of ``form_cal`` (nocrop, common step) against the sources of the matrix: maximum deviation."""
    out = {}
    for pre in MODELS:
        src = SRC_ME[view] if pre.startswith("massive_") else cd.SRC_FM
        s = pd.read_csv(src)
        s = s[(s["dominio"] == view) & (s["passo"] == "common") & (s["gt"] == "fr") & (s["insieme_righe"] == "nocrop")
              & (s["colonna"] == f"{pre}|form_cal")]
        if len(s) != 1:
            out[pre] = f"assente in {src.relative_to(REPO)}"
            continue
        x = V[:, mi[f"{pre}|form_cal"]]
        lo, hi = fm.ci(x)
        s = s.iloc[0]
        out[pre] = float(max(abs(x[0] - s["rho"]), abs(lo - s["ic_lo"]), abs(hi - s["ic_hi"])))
    return out


# ------------------------------------------------------------------------------------------- outputs

def figure(F: pd.DataFrame, C: pd.DataFrame, O: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix",
                         "font.size": 7, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
    col = dict(zip(VIEWS, ("#1f77b4", "#ff7f0e", "#2ca02c", "#98df8a", "#9467bd")))
    fig, axs = plt.subplots(1, len(MODELS), figsize=(6.875, 1.9), sharey=True)
    for ax, (pre, lab) in zip(axs, MODELS.items()):
        for v in VIEWS:
            f = F[(F["colonna"] == pre) & (F["dominio"] == v)]
            g = C[(C["colonna"] == pre) & (C["dominio"] == v) & (C["tipo"] == "griglia")]
            o = O[(O["colonna"] == pre) & (O["dominio"] == v)]
            if not len(f):
                continue
            ax.plot(f["c"], f["rho"], color=col[v], lw=0.9, label=DOMAIN[v])
            ax.errorbar(g["c"], g["rho"], yerr=[g["rho"] - g["ic_lo"], g["ic_hi"] - g["rho"]], fmt="o", ms=1.8,
                        lw=0.5, color=col[v], capsize=0)
            ax.plot(o["c_oracolo"], o["rho_oracolo"], "*", ms=5, color=col[v], mec="k", mew=0.3)
        ax.axvline(O[O["colonna"] == pre]["c_cal"].iloc[0], color="0.3", lw=0.7, ls="--")
        ax.set_xscale("log")
        ax.set_xlim(0.05, C_FINE[-1])
        ax.set_xticks([0.1, 0.2, 0.5, 1, 2]); ax.set_xticklabels(["0.1", "0.2", "0.5", "1", "2"])
        ax.set_title(f"FORMA-{lab}", fontsize=7)
        ax.set_xlabel("$c$", labelpad=1)
        ax.grid(True, lw=0.3, alpha=0.4)
    axs[0].set_ylabel("Spearman with FR")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=len(VIEWS), fontsize=6, frameon=False,
               handlelength=1.5)
    fig.tight_layout(pad=0.3, w_pad=0.5, rect=(0, 0.07, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"csens.{ext}", dpi=300)
    plt.close(fig)


def write_md(C: pd.DataFrame, O: pd.DataFrame, ctrl: dict) -> None:
    def f3(x, lo=None, hi=None, sign=False):
        s = f"{x:+.3f}" if sign else f"{x:.3f}"
        return s if lo is None else f"{s} [{lo:+.3f}, {hi:+.3f}]" if sign else f"{s} [{lo:.3f}, {hi:.3f}]"
    L = ["# Sensitivity to c (d_F), four models, development domains", "",
         "Generated by `experiments/c_sensitivity/cs_eval.py` (definitions in the docstring); numbers in `curve.csv`, `fine.csv`, "
         "`oracle.csv`, `controls.json`. Descriptive and **post hoc**. Rows `nocrop` (pooled: the cell of the main "
         "table), common mask, seeds and 1000 replicates over subjects of the matrix; FaMoS TEST: scan "
         "gallery -> scan block (105 rows). Ava-256 excluded. 95% percentile CI.", "",
         "Checks: " + "; ".join(
             f"{DOMAIN[v]} {c['n_righe']} rows, form_cal against the matrix max "
             f"{max(x for x in c['reproduction'].values() if isinstance(x, float)):.1e}, rebuilt d_F(cal. c) max "
             f"{max(c[f'{p}|dF_cal_ricostruita_vs_form_cal'] for p in MODELS):.1e}" for v, c in ctrl.items()) + ".", ""]
    L += ["## Spearman with FR as c varies", "", "rho [95% CI]; `cal.` = calibrated c of the model.", ""]
    for pre, lab in MODELS.items():
        cc = sorted(set(C[(C["colonna"] == pre) & (C["tipo"] != "oracolo")]["c"]))
        L += [f"### {lab} (`{pre}`)", "", "| dominio | " + " | ".join(
            f"{c:.3f} (cal.)" if (C[(C["colonna"] == pre) & (C["c"] == c)]["tipo"] == "calibrated").any() else f"{c:g}"
            for c in cc) + " |", "|---|" + "---|" * len(cc)]
        for v in VIEWS:
            x = C[(C["colonna"] == pre) & (C["dominio"] == v) & (C["tipo"] != "oracolo")].set_index("c")
            if not len(x):
                continue
            L.append(f"| {DOMAIN[v]} | " + " | ".join(f3(x.loc[c, "rho"], x.loc[c, "ic_lo"], x.loc[c, "ic_hi"])
                                                       for c in cc) + " |")
        L.append("")
    L += ["## Oracle per domain and distance of the calibrated c", "",
          f"Oracle = argmax of the point on the fine grid {C_FINE[0]:g}-{C_FINE[-1]:g} (step 0.01), chosen with the evaluation "
          "GTs: optimistic by construction. Delta = rho(oracle) - rho(calibrated), paired on the same "
          f"replicates. Plateau = the c values of the fine grid with rho within {PLATEAU} of the maximum of the point.", "",
          "| model | domain | cal. c | oracle c | cal. c / oracle | cal. rho | oracle rho | delta [CI] | "
          f"plateau (-{PLATEAU}) | cal. c in the plateau |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in O.itertuples():
        L.append(f"| {r.modello} | {DOMAIN[r.dominio]} | {r.c_cal:.3f} | {r.c_oracolo:.2f}"
                 f"{' (border)' if r.oracolo_al_bordo else ''} | {r.c_cal_su_oracolo:.2f} | {r.rho_cal:.3f} | "
                 f"{r.rho_oracolo:.3f} | {f3(r.delta, r.delta_lo, r.delta_hi, True)} | {r.plateau_lo:.2f}-"
                 f"{r.plateau_hi:.2f} | {'si' if r.c_cal_nel_plateau else 'no'} |")
    L += ["", "Figure: `csens.pdf` (one curve per domain from the fine grid, points with CI on the grid, star = "
          "oracle, dashes = calibrated c).", ""]
    old = (OUT / "results.md").read_text() if (OUT / "results.md").exists() else ""
    tail = old[old.index("\n## Lettura"):] if "\n## Lettura" in old else ""
    (OUT / "results.md").write_text("\n".join(L) + tail + ("" if tail.endswith("\n") or not tail else "\n"))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--views", default=",".join(VIEWS))
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--summary-only", action="store_true")
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if not a.summary_only:
        hook()
        pdirs = cd.setup()                                  # me_matrix.register: once only
        # the parts of d_F as "our" columns (fm_eval.view_columns keeps only METHODS): finite where the model is,
        # so the common mask does not change (check: reproduction of form_cal)
        for pre in MODELS:
            for k in PARTS:
                fm.METHODS[f"{pre}|{k}"] = (f"{pre} {k}", "ours", fm.FR, True)
            cd.COLS.extend(c for c in (f"{pre}|{k}" for k in PARTS + ("shape",)) if c not in cd.COLS)
        cal = {pre: fp.calibration()[pre][0] for pre in MODELS}
        print(f"[cs] c calibrate: {cal}", flush=True)
        C, F, O, ctrl = [], [], [], {}
        for v in a.views.split(","):
            c, f, o, ctrl[v] = run_view(v, pdirs, cal, a.workers)
            C, F, O = C + c, F + f, O + o
        pd.DataFrame(C).to_csv(OUT / "curve.csv", index=False)
        pd.DataFrame(F).to_csv(OUT / "fine.csv", index=False)
        pd.DataFrame(O).to_csv(OUT / "oracle.csv", index=False)
        (OUT / "controls.json").write_text(json.dumps(ctrl, indent=1, default=str) + "\n")
    C, F, O = (pd.read_csv(OUT / f"{n}.csv") for n in ("curve", "fine", "oracle"))
    ctrl = json.loads((OUT / "controls.json").read_text())
    write_md(C, O, ctrl)
    figure(F, C, O)


if __name__ == "__main__":
    main()
