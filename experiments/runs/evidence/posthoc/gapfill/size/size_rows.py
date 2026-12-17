#!/usr/bin/env python3
"""supp:tab:size, row FORMA-DGCNN-Open (seed 1234; 2345 in the caption) (POST HOC / descriptive). Nothing recomputed: the
size head of DGCNN-Open is already in ``dgcnn_open/mm/s1234/size.csv`` (``dg_ma.py --set open``, code of
``mm_agreement/ma.py`` unchanged; same run that recomputes Compact, Full and Open with an identity check against
``posthoc/mm_agreement`` within 1e-8 relative) and that of seed 2345 in ``dgcnn_open/mm/s1234_s2345/size.csv``.
FORMA-DGCNN (mean of the 3 seeds) is already in the table (``posthoc/dgcnn/mm/mean.csv``).

    experiments/run.sh experiments/runs/evidence/posthoc/gapfill/size/size_rows.py

Reproduction check, before the new rows: the rows printed in the draft (MAE [CI] and bias, per mesh) of
FORMA-Compact, Full, Open and DGCNN against the sources, cell by cell with the same rounding; and the Open row of the
DGCNN-Open run against ``posthoc/mm_agreement/size.csv``. Statistics: ``mae`` [95% CI] and ``bias_med`` (median of
S_pred - S_ref), level ``per_mesh``, as the table.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

THIS = Path(__file__).resolve().parent
REPO = THIS.parents[5]
EV = REPO / "experiments/runs/evidence"
DRAFT = Path("<local-path>")
DOMS = ("hifi3d", "facescape", "faceverse", "faceverse_neutral", "famos", "ava256")
SRC = {"paper": EV / "posthoc/mm_agreement/size.csv", "open1": EV / "dgcnn_open/mm/s1234/size.csv",
       "open2": EV / "dgcnn_open/mm/s1234_s2345/size.csv", "dgcnn": EV / "posthoc/dgcnn/mm/mean.csv"}
ROW = {"FORMA-Compact": ("paper", "factorized_s1234"), "FORMA-Full": ("paper", "massive_main"),
       "FORMA-Open": ("paper", "massive_open"), "FORMA-DGCNN": ("dgcnn", "dgcnn_media3")}


def num(x: float) -> str:
    return f"{x:.2f}".replace("-", "$-$")


def cells(src: str, col: str) -> tuple[list, list]:
    """(MAE [CI], bias) per domain, in the format of the table (without the grey)."""
    T = pd.read_csv(SRC[src])
    lev = "insieme" if src == "dgcnn" else "livello"
    T = T[(T["colonna"] == col) & (T[lev] == "per_mesh")].set_index(["dominio", "stat"])
    mae = [f"\\ci{{{num(T.loc[(d, 'mae'), 'valore'])}}}{{{num(T.loc[(d, 'mae'), 'lo'])}}}{{{num(T.loc[(d, 'mae'), 'hi'])}}}"
           for d in DOMS]
    return mae, [num(T.loc[(d, "bias_med"), "valore"]) for d in DOMS]


def printed() -> dict:
    """Rows of the draft in supp:tab:size: {model: (MAE, bias)} with the grey removed."""
    tex = DRAFT.read_text()
    blk = tex[tex.index("\\label{supp:tab:size}"):]
    blk = blk[:blk.index("\\end{tabular*}")]
    out: dict = {}
    for line in blk.splitlines():
        m = re.match(r"\s*\\ours\{([^}]*)\}(?:\$\^\{\\mathrm\{ind\}\}\$)?\s*&(.*)\\\\", line)
        if m:
            c = [re.sub(r"\\textcolor\{gray\}\{(.*)\}$", r"\1", x.strip()) for x in m.group(2).split("&")]
            out.setdefault(m.group(1), []).append(c)
    return out


def main() -> None:
    P = printed()
    repro = {}
    for lab, (src, col) in ROW.items():
        mae, bias = cells(src, col)
        repro[lab] = {"cells": 12, "equal": int(sum(a == b for a, b in zip(mae + bias, P[lab][0] + P[lab][1])))}
    # the Open row recomputed in the DGCNN-Open run = that of the paper (value, lo, hi)
    A, B = (pd.read_csv(SRC[k]) for k in ("paper", "open1"))
    key = ["dominio", "colonna", "livello", "stat"]
    mg = A[A["colonna"].isin(["factorized_s1234", "factorized_s2345", "massive_main", "massive_open"])].merge(
        B, on=key, suffixes=("_paper", ""), validate="one_to_one")
    dev = max(float((mg[c] - mg[c + "_paper"]).abs().max()) for c in ("valore", "lo", "hi"))
    repro["paper_models_in_dgcnn_open_run_vs_mm_agreement"] = {"rows": int(len(mg)), "max_abs": dev}
    bad = [k for k, v in repro.items() if v.get("equal", 12) != 12] + ([] if dev <= 1e-6 else ["max_abs"])   # dg_ma.TOL_REL 1e-8 x |valore| (<= ~60)
    if bad:
        raise SystemExit(f"reproduction NOT passed: {repro}")
    mae1, bias1 = cells("open1", "dgcnnopen_s1234")
    mae2, bias2 = cells("open2", "dgcnnopen_s2345")
    name = "  \\ours{FORMA-DGCNN-Open} & "
    (THIS / "rows.tex").write_text(name + " & ".join(mae1) + " \\\\\n" + name + " & ".join(bias1) + " \\\\\n")
    T1 = pd.read_csv(SRC["open1"]).query("colonna == 'dgcnnopen_s1234' and livello == 'per_mesh'")
    T2 = pd.read_csv(SRC["open2"]).query("colonna == 'dgcnnopen_s2345' and livello == 'per_mesh'")
    pick = lambda T: {d: {s: [float(T[(T.dominio == d) & (T.stat == s)][k].iloc[0]) for k in ("valore", "lo", "hi")]  # noqa: E731
                          for s in ("mae", "bias_med")} for d in DOMS}
    out = {"label": "POST HOC / descriptive", "table": "supp:tab:size", "computed_here": False,
           "reproduction": repro, "FORMA-DGCNN-Open_s1234": pick(T1), "FORMA-DGCNN-Open_s2345": pick(T2),
           "sources": {k: str(v.relative_to(REPO)) for k, v in SRC.items()},
           "rows_tex_s2345": {"mae": mae2, "bias": bias2}}
    (THIS / "results.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(repro), flush=True)
    print((THIS / "rows.tex").read_text() + "s2345: " + " & ".join(mae2) + " | " + " & ".join(bias2), flush=True)


if __name__ == "__main__":
    main()
