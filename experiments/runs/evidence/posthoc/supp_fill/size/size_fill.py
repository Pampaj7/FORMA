#!/usr/bin/env python3
"""supp:tab:size: row FORMA-DGCNN-Open (seed 1234) in the MAE and bias blocks (POST HOC / descriptive). No recomputation:
cells read with ``cells`` of ``posthoc/gapfill/size/size_rows.py`` (unchanged) from the CSVs of the size head already
computed (``dgcnn_open/mm/s1234/size.csv``, ``dg_ma.py --set open``, code of ``mm_agreement/ma.py``).

    experiments/run.sh experiments/runs/evidence/posthoc/supp_fill/size/size_fill.py

Before the new rows: the four rows printed in ``paper/main_paper_20261118.tex`` (Compact, Full, Open,
DGCNN$^{ind}$; MAE [CI] and bias, colors removed) against the sources, cell by cell with the same roundings, and the rows
of the models of the paper recomputed in the run of DGCNN-Open against ``posthoc/mm_agreement/size.csv``. The new rows
are without color: the color is a rank per column and block done by hand, the ranks with DGCNN-Open are in results.json.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd

THIS = Path(__file__).resolve().parent
REPO = THIS.parents[5]
EV = REPO / "experiments/runs/evidence"
TEX = REPO / "paper/main_paper_20261118.tex"
sys.path.insert(0, str(EV / "posthoc/gapfill/size"))
import size_rows as G  # noqa: E402  (DOMS, SRC, ROW, cells)

NAMES = ("HIFI3D", "FaceScape", "FaceVerse", "FaceVerse neutral", "FaMoS", "Ava-256")


def printed() -> dict:
    """{model: [MAE cells, bias cells]} of supp:tab:size, without \\cellcolor and without the grey of the in-domain."""
    blk = TEX.read_text()
    blk = blk[blk.index("\\label{supp:tab:size}"):]
    blk = blk[:blk.index("\\end{tabular*}")]
    out: dict = {}
    for line in blk.splitlines():
        m = re.match(r"\s*\\ours\{([^}]*)\}(?:\$\^\{\\mathrm\{ind\}\}\$)?\s*&(.*)\\\\", line)
        if m:
            c = [re.sub(r"\\textcolor\{gray\}\{(.*)\}$", r"\1", re.sub(r"\\cellcolor\{[^}]*\}", "", x).strip())
                 for x in m.group(2).split("&")]
            out.setdefault(m.group(1), []).append(c)
    return out


def main() -> None:
    P = printed()
    repro = {}
    for lab, (src, col) in G.ROW.items():
        mae, bias = G.cells(src, col)
        repro[lab] = {"cells": 12, "equal": int(sum(a == b for a, b in zip(mae + bias, P[lab][0] + P[lab][1])))}
    A, B = (pd.read_csv(G.SRC[k]) for k in ("paper", "open1"))
    mg = A[A["colonna"].isin(["factorized_s1234", "factorized_s2345", "massive_main", "massive_open"])].merge(
        B, on=["dominio", "colonna", "livello", "stat"], suffixes=("_paper", ""), validate="one_to_one")
    dev = max(float((mg[c] - mg[c + "_paper"]).abs().max()) for c in ("valore", "lo", "hi"))
    repro["paper_models_in_dgcnn_open_run_vs_mm_agreement"] = {"rows": int(len(mg)), "max_abs": dev}
    bad = [k for k, v in repro.items() if v.get("equal", 12) != 12] + ([] if dev <= 1e-6 else ["max_abs"])
    if bad:
        raise SystemExit(f"reproduction NOT passed: {repro}")
    mae, bias = G.cells("open1", "dgcnnopen_s1234")
    name = "  \\ours{FORMA-DGCNN-Open} & "
    (THIS / "rows.tex").write_text(
        "% supp:tab:size (POST HOC, descriptive): FORMA-DGCNN-Open, Open recipe with a DGCNN encoder, seed 1234.\n"
        "% Row 1 in the block 'Mean absolute error (mm)', row 2 in the block 'Bias (mm)', after FORMA-DGCNN; without color\n"
        "% (the rank per column changes with the new row: see results.json, 'ranks').\n"
        + name + " & ".join(mae) + " \\\\\n" + name + " & ".join(bias) + " \\\\\n")
    T = B.query("colonna == 'dgcnnopen_s1234' and livello == 'per_mesh'")
    val = {d: {s: [float(T[(T.dominio == d) & (T.stat == s)][k].iloc[0]) for k in ("valore", "lo", "hi")]
               for s in ("mae", "bias_med")} for d in G.DOMS}
    n = {d: int(T[(T.dominio == d) & (T.stat == "mae")]["n"].iloc[0]) if "n" in T else None for d in G.DOMS}
    # ranks per column (MAE; bias by |bias|) of the models not in-domain, as the colors of the table
    pts = {lab: G.cells(src, col) for lab, (src, col) in G.ROW.items()} | {"FORMA-DGCNN-Open": (mae, bias)}
    num = lambda s: float(re.match(r"\\ci\{([^}]*)\}", s).group(1).replace("$-$", "-")) if s.startswith("\\ci") \
        else float(s.replace("$-$", "-"))  # noqa: E731
    ranks = {}
    for j, d in enumerate(NAMES):
        for b, key in ((0, "mae"), (1, "bias")):
            ranked = [lab for lab in pts if not (lab == "FORMA-Full" and d != "Ava-256")]   # Full: in-domain, grey
            ranks[f"{key}|{d}"] = sorted(ranked, key=lambda lab: abs(num(pts[lab][b][j])))
    out = {"label": "POST HOC / descriptive", "table": "supp:tab:size", "computed_here": False,
           "reproduction": repro, "FORMA-DGCNN-Open_s1234": val, "n_per_mesh": n, "ranks": ranks,
           "sources": {k: str(v.relative_to(REPO)) for k, v in G.SRC.items()}}
    (THIS / "results.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(repro), flush=True)
    print((THIS / "rows.tex").read_text(), flush=True)


if __name__ == "__main__":
    main()
