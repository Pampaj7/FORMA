#!/usr/bin/env python3
"""App. supp:tab:xdisc_inv for FORMA-DGCNN (Compact recipe, mean of 3 seeds, "ind") and FORMA-DGCNN-Open (seed 1234;
2345 in the caption) (POST HOC / descriptive). No new computation of distances: ``invariance.csv`` written by
``cd_eval.main`` (unchanged) in the run of ``posthoc/xdisc_dgcnn`` (job <job>), which also contains the rows of the
paper. Summary as the table: minimum AUC and median ratio (median of the 10 ratios) over the 10 unordered pairs
of variants without crop, d_F cal. and d_P.

    v3_work/unified_gt/run.sh experiments/runs/evidence/posthoc/gapfill/xdisc_inv/gf_xdisc_inv.py   (gf_xdisc_inv.sbatch)

Check before the numbers: the rows of FORMA-Open (and of all the columns of the paper) of that run against
``cross_discretization/invariance.csv`` of the paper, and the summary of FORMA-Open against the printed values.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

THIS = Path(__file__).resolve().parent
REPO = THIS.parents[5]
EV = REPO / "experiments/runs/evidence"
SRC = EV / "posthoc/xdisc_dgcnn/xdisc/invariance.csv"
PAPER = EV / "cross_discretization/invariance.csv"
VIEWS = ("hifi3d", "facescape", "faceverse", "faceverse_neutral")
# printed in the draft (supp:tab:xdisc_inv, FORMA-Open d_F cal. and d_P): min AUC, ratio per view
PRINTED = {"massive_open|form_cal": (0.999, 0.248, 0.951, 0.579, 0.958, 0.515, 1.000, 0.409),
           "massive_open|shape": (1.000, 0.309, 0.994, 0.484, 0.971, 0.498, 1.000, 0.356)}
DG = {f"factorizeddgcnnpurenative_s{s}": s for s in (1234, 2345, 3456)}
DO = {"dgcnnopen_s1234": 1234, "dgcnnopen_s2345": 2345}


def summary(I: pd.DataFrame, col: str) -> list:
    out = []
    for v in VIEWS:
        x = I[(I["dominio"] == v) & (I["colonna"] == col)]
        if len(x) != 10:
            raise SystemExit(f"{v} {col}: {len(x)} pairs")
        out += [float(x["auc"].min()), float(x["rapporto_median"].median())]
    return out


def main() -> None:
    I, P = pd.read_csv(SRC), pd.read_csv(PAPER)
    J = I.merge(P, on=["dominio", "colonna", "coppia"], suffixes=("", "_p"))
    dev = float(np.nanmax(np.abs(J[["auc", "rapporto_median"]].to_numpy(float) -
                                 J[["auc_p", "rapporto_median_p"]].to_numpy(float))))
    rep = {"paper_rows": len(J), "paper_rows_ref": len(P), "max_abs": dev,
           "open_printed": {c: {"computed": [round(x, 3) for x in summary(I, c)], "printed": list(p)}
                            for c, p in PRINTED.items()}}
    ok = dev <= 1e-9 and all(r["computed"] == r["printed"] for r in rep["open_printed"].values())  # Ava-256 rows excluded from the run
    rep["ok"] = ok
    if not ok:
        (THIS / "results.json").write_text(json.dumps({"reproduction": rep}, indent=1) + "\n")
        raise SystemExit(f"reproduction failed: {rep}")
    res = {"label": "POST HOC / descriptive", "source": "posthoc/xdisc_dgcnn/xdisc/invariance.csv (job <job>)",
           "columns": [f"{v}|{k}" for v in VIEWS for k in ("auc_min", "ratio_median")], "reproduction": rep, "rows": {}}
    for rd in ("form_cal", "shape"):
        per = {s: summary(I, f"{c}|{rd}") for c, s in DG.items()}
        res["rows"][f"FORMA-DGCNN|{rd}"] = {"per_seed": per, "mean_3_seeds": list(np.mean(list(per.values()), axis=0))}
        res["rows"][f"FORMA-DGCNN-Open|{rd}"] = {"per_seed": {s: summary(I, f"{c}|{rd}") for c, s in DO.items()}}
    (THIS / "results.json").write_text(json.dumps(res, indent=1) + "\n")
    f = lambda xs: " & ".join(f"{x:.3f}" for x in xs)  # noqa: E731
    R = res["rows"]
    L = [f"FORMA-DGCNN$^{{\\mathrm{{ind}}}}$, $d_F$ cal. & {f(R['FORMA-DGCNN|form_cal']['mean_3_seeds'])} \\\\",
         f"FORMA-DGCNN-Open, $d_F$ cal. & {f(R['FORMA-DGCNN-Open|form_cal']['per_seed'][1234])} \\\\",
         f"FORMA-DGCNN$^{{\\mathrm{{ind}}}}$, $d_P$ & {f(R['FORMA-DGCNN|shape']['mean_3_seeds'])} \\\\",
         f"FORMA-DGCNN-Open, $d_P$ & {f(R['FORMA-DGCNN-Open|shape']['per_seed'][1234])} \\\\"]
    (THIS / "rows.tex").write_text("\n".join(L) + "\n")
    s2 = {rd: R[f"FORMA-DGCNN-Open|{rd}"]["per_seed"][2345] for rd in ("form_cal", "shape")}
    cap = ("$^{\\mathrm{ind}}$Compact recipe with a DGCNN encoder, mean of three seeds. FORMA-DGCNN-Open: seed 1; "
           "seed 2 gives minimum AUC " + ", ".join(f"{x:.3f}" for x in s2["form_cal"][0::2]) + " ($d_F$) and "
           + ", ".join(f"{x:.3f}" for x in s2["shape"][0::2]) + " ($d_P$) on HIFI3D, FaceScape, FaceVerse and FV neutral.")
    (THIS / "caption.md").write_text("# Caption (1 sentence)\n\n" + cap + "\n\nColumns colored by rank: "
                                     "none (the table has no colors).\n")
    print(json.dumps(rep, indent=1))
    print("\n".join(L))
    print(cap)


if __name__ == "__main__":
    main()
