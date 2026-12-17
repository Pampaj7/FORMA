#!/usr/bin/env python3
"""supp:tab:csens, columns FORMA-DGCNN-Open (seed 1234; 2345 in the caption) and FORMA-DGCNN (Compact recipe, mean of the
3 seeds) (POST HOC / descriptive). ``experiments/c_sensitivity/cs_eval.py`` imported and unchanged, with the DGCNN models registered
as in ``xdisc_dgcnn.setup_xdisc`` (= ``dg_ma.main``: ``bb_compact.register`` and ``dg_ma.register_open``, native dev
embeddings already saved); same no-crop rows, common mask, 1000 replicates per subject, fine grid 0.01-3 and plateau.

    v3_work/unified_gt/run.sh experiments/runs/evidence/posthoc/gapfill/csens/csens_dg.py run --workers 32   (READS THE GT)
    v3_work/unified_gt/run.sh experiments/runs/evidence/posthoc/gapfill/csens/csens_dg.py report             (results.json, rows.tex)

Per seed (Compact s1/s2, Full, Open, DGCNN-Open s1/s2, DGCNN s1/s2/s3): ``cs_eval.run_view`` unchanged (``cs/oracle.csv``).
Mean of the 3 seeds of DGCNN (``cs/oracle_mean.csv``): c* = argmax of the fine curve averaged over the seeds, plateau on the same
curve; Delta = mean over the seeds of rho_s(c*) - rho_s(calibrated c_s), replicate by replicate (same replicates), 95%
percentile CI. Reproduction check: the rows of Compact s1/s2, Full, Open against ``c_sensitivity/oracle.csv``.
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
for _p in ("experiments/c_sensitivity", "experiments/runs/evidence/posthoc/xdisc_dgcnn"):
    sys.path.insert(0, str(REPO / _p))

import cs_eval as cs  # noqa: E402
import cs_tex  # noqa: E402  (only the format of the cells)

OUT = THIS / "cs"
PAPER = REPO / "experiments/runs/evidence/c_sensitivity/oracle.csv"
MEAN = "dgcnn_media3"
TOL = 1e-12


def run(workers: int) -> None:
    import xdisc_dgcnn as xd
    import dg_ma
    xd.setup_xdisc()                                   # registers DGCNN Compact (3 seeds) and DGCNN-Open (2 seeds)
    seeds = list(xd.cols_c())
    cs.MODELS.update({m: dg_ma.SETS["open"][m] for m in xd.cols_o()})
    cs.MODELS.update({m: dg_ma.SETS["compact"][m] for m in seeds})
    cs.OUT = OUT
    cache, means = {}, []
    _frame, _run_view = cs.frame, cs.run_view

    def frame(view, pdirs):
        cache["X"] = _frame(view, pdirs)
        return cache["X"]

    def run_view(view, pdirs, cal, w):
        out = _run_view(view, pdirs, cal, w)
        X = cache.pop("X")
        F = pd.DataFrame(out[1])
        m = np.mean([F[F["colonna"] == p].sort_values("c")["rho"].to_numpy() for p in seeds], axis=0)
        k = int(np.nanargmax(m))
        near = cs.C_FINE[m >= m[k] - cs.PLATEAU]
        cstar = float(cs.C_FINE[k])
        Xc = {**{f"{p}|o": cs.d_f(X["cols"], p, cstar) for p in seeds},
              **{f"{p}|c": cs.d_f(X["cols"], p, cal[p]) for p in seeds}}
        meth = list(Xc)
        V = cs.fm.replicas(Xc, X["gt"], X["sa"], X["sb"], X["counts"], {("nocrop", "-"): X["rows"]}, meth, w)[:, 0, 0]
        a = np.mean([V[:, meth.index(f"{p}|o")] for p in seeds], axis=0)
        b = np.mean([V[:, meth.index(f"{p}|c")] for p in seeds], axis=0)
        lo, hi = cs.fm.ci(a - b)
        c_mean = float(np.mean([cal[p] for p in seeds]))
        means.append({"dominio": view, "colonna": MEAN, "modello": "DGCNN mean of 3 seeds", "c_cal": c_mean,
                      "c_oracolo": cstar, "oracolo_al_bordo": k in (0, len(cs.C_FINE) - 1),
                      "c_cal_su_oracolo": c_mean / cstar, "rho_cal": b[0], "rho_oracolo": a[0], "delta": a[0] - b[0],
                      "delta_lo": lo, "delta_hi": hi, "plateau_lo": float(near.min()), "plateau_hi": float(near.max()),
                      "c_cal_nel_plateau": bool(near.min() <= c_mean <= near.max()),
                      "c_cal_seeds": json.dumps({p: cal[p] for p in seeds}), "n_righe": int(len(X["rows"]))})
        return out

    cs.frame, cs.run_view = frame, run_view
    sys.argv = [sys.argv[0], "--workers", str(workers)]
    cs.main()
    pd.DataFrame(means).to_csv(OUT / "oracle_mean.csv", index=False)


def report() -> None:
    O = pd.read_csv(OUT / "oracle.csv")
    M = pd.read_csv(OUT / "oracle_mean.csv")
    P = pd.read_csv(PAPER)
    key, nums = ["dominio", "colonna"], ["c_oracolo", "delta", "delta_lo", "delta_hi", "plateau_lo", "plateau_hi",
                                         "rho_cal", "rho_oracolo"]
    mg = P.merge(O, on=key, suffixes=("_paper", ""), validate="one_to_one")
    dev = float(max((mg[c] - mg[c + "_paper"]).abs().max() for c in nums))
    ctrl = json.loads((OUT / "controls.json").read_text())
    repro = {"vs_c_sensitivity_oracle": {"rows": int(len(mg)), "rows_ref": int(len(P)), "max_abs": dev},
             "form_cal_vs_matrix_max_abs": float(max(x for c in ctrl.values() for x in c["reproduction"].values()
                                                     if isinstance(x, float))),
             "dF_cal_rebuilt_max_abs": float(max(v for c in ctrl.values() for k, v in c.items()
                                                 if k.endswith("dF_cal_ricostruita_vs_form_cal")))}
    if not (dev <= TOL and repro["form_cal_vs_matrix_max_abs"] <= TOL and repro["dF_cal_rebuilt_max_abs"] <= TOL):
        raise SystemExit(f"reproduction NOT passed: {repro}")
    # rows: the 12 existing columns (recomputed here) + DGCNN-Open s1234 + DGCNN mean
    R = pd.concat([O, M]).set_index(key)
    cols = [*cs_tex.LABEL, "dgcnnopen_s1234", MEAN]
    lines = []
    for d, dl in cs_tex.DOMAIN.items():
        cells = [dl]
        for m in cols:
            r = R.loc[(d, m)]
            star = "$^\\ast$" if str(r["oracolo_al_bordo"]) == "True" else ""
            cells += [f"{r['c_oracolo']:.2f}{star}", f"\\ci{{{cs_tex.f3(r['delta'], True)}}}"
                      f"{{{cs_tex.f3(r['delta_lo'], True)}}}{{{cs_tex.f3(r['delta_hi'], True)}}}",
                      f"{r['plateau_lo']:.2f}--{r['plateau_hi']:.2f}"]
        lines.append(" & ".join(cells) + " \\\\")
    (THIS / "rows.tex").write_text("\n".join(lines) + "\n")
    pick = lambda m: {d: {k: (bool(v) if k == "oracolo_al_bordo" else float(v)) for k, v in R.loc[(d, m)].items()  # noqa: E731
                          if k in ["c_cal", *nums, "oracolo_al_bordo"]} for d in cs_tex.DOMAIN}
    out = {"label": "POST HOC / descriptive", "table": "supp:tab:csens",
           "reproduction": repro,
           "c_cal": {m: float(O[O["colonna"] == m]["c_cal"].iloc[0]) for m in O["colonna"].unique()},
           "FORMA-DGCNN-Open_s1234": pick("dgcnnopen_s1234"), "FORMA-DGCNN-Open_s2345": pick("dgcnnopen_s2345"),
           "FORMA-DGCNN_mean3": pick(MEAN),
           **{f"FORMA-DGCNN_{m[-5:]}": pick(m) for m in O["colonna"].unique() if m.startswith("factorizeddgcnn")},
           "mean_rule": "c* = argmax of the fine-grid Spearman curve averaged over the 3 seeds; Delta = mean over seeds "
                        "of rho_s(c*) - rho_s(c_s calibrated), replicate by replicate; range on the averaged curve"}
    (THIS / "results.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"[gapfill-csens] reproduction {repro}; wrote rows.tex, results.json", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("step", choices=("run", "report"))
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    if a.step == "run":
        run(a.workers)
    report()


if __name__ == "__main__":
    main()
