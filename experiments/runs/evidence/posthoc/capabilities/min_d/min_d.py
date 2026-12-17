#!/usr/bin/env python3
"""Column "min d (mm)" of supp:tab:axioms for the new methods (POST HOC, DESCRIPTIVE; only distances ALREADY SAVED).

    v3_work/unified_gt/run.sh experiments/runs/evidence/posthoc/capabilities/min_d/min_d.py      (min_d.sbatch; no GT read)

Definition of App. axioms (``todo_20261029b/axioms_ext.py``, test ``identita'``): minimum of the distance over the
pairs of DISTINCT meshes among the 1,000 no-crop meshes (same subject with different topologies included), in the
reading of the row, without symmetrizing: symmetric methods on a < b (``tests``, set ``coppie distinte nocrop``), ICP on
the ORDERED pairs of both directions (row ``distinct ordered pairs nocrop``). Here a single rule that coincides with
both: minimum over the finite off-diagonal entries of the saved matrix of ``triangle.matrices`` (direction i -> j, not
symmetrized); unsaved pairs excluded, coverage = unordered pairs with at least one saved direction / 499,500.
New methods: FORMA-DGCNN-Open d_F s1234 and s2345 (mm, c of the run), rigid ICP + composition (mm, per direction),
NoW metrical (lmk_det, mm), ULRSSM pair_fr (mm). Check: the cells already in the table (ICP mm, Open d_F and d_P,
canonical fits) = ``min`` of the ``identita'`` rows of ``g_axioms_ext.csv`` (difference <= 1e-9). In addition
(descriptive, to read the coverages): the minimum of each method restricted to the pairs saved by NoW and by ULRSSM,
and the minimum on the symmetrized matrix (mean of the two directions). Outputs here: ``results.json``,
``mind_cells.tex``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

THIS = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS.parent / "triangle"))
import triangle as tri  # noqa: E402  (imports axioms_ext and the repository paths)

axe = tri.axe
NEW = {"FORMA-DGCNN-Open d_F s1234": "mm, d_F with the c of the run (form_cal), as the FORMA-DGCNN rows",
       "FORMA-DGCNN-Open d_F s2345": "mm, d_F with the c of the run (form_cal), as the FORMA-DGCNN rows",
       "Rigid ICP + composition": "mm, mesh cs S + k 1.708 x ICP cs / CS_ref, per direction (ordered pairs, as ICP)",
       "NoW metrical": "mm, lmk_det (ordered pairs)",
       "ULRSSM pairwise (pair_fr)": "mm, pair_fr"}
# method of triangle -> (method and set of the identita' row of g_axioms_ext.csv)
OLD = {"Rigid ICP, mm": ("ICP rigid, mm", "distinct ordered pairs nocrop"),
       "FORMA-Open d_F": ("d_F Open", "coppie distinte nocrop"), "FORMA-Open d_P": ("d_P Open", "coppie distinte nocrop"),
       "GNM fit + composition": ("GNM Head fit, canonical S + k d_P", "coppie distinte nocrop"),
       "FLAME fit + composition": ("FLAME 2023 fit, canonical S + k d_P", "coppie distinte nocrop")}
CELLS = {"FORMA-DGCNN-Open, $d_F$": ["FORMA-DGCNN-Open d_F s1234", "FORMA-DGCNN-Open d_F s2345"],
         "Rigid ICP + composition": ["Rigid ICP + composition"], "NoW metrical": ["NoW metrical"],
         "ULRSSM, pairwise (pair\\_fr)": ["ULRSSM pairwise (pair_fr)"]}


def main() -> None:
    X = tri.matrices()
    M, P = X["M"], X["P"]
    off = ~np.eye(len(P), dtype=bool)
    fin = {k: np.isfinite(M[k][np.ix_(P, P)]) for k in ("NoW metrical", "ULRSSM pairwise (pair_fr)")}
    sets = {k: (v | v.T) & off for k, v in fin.items()}           # saved pairs (at least one direction)
    out = {}
    for lab in list(NEW) + list(OLD):
        A = M[lab][np.ix_(P, P)]
        f = np.isfinite(A) & off
        if (A[f] <= 0).any() or np.isinf(A[off]).any():
            raise SystemExit(f"{lab}: distances <= 0 or infinite off the diagonal")
        und = (f | f.T) & off
        S = tri.sym(A)
        out[lab] = {"lettura": NEW.get(lab, "row already in the table (check)"), "min_d": float(A[f].min()),
                    "coppie_ordered_finite": int(f.sum()), "coppie_non_ordered_salvate": int(und.sum()) // 2,
                    "copertura_coppie": float(und.sum() / off.sum()),
                    "min_d_simmetrizzata": float(np.nanmin(S[off])),
                    **{f"min_d_su_coppie_{'NoW' if k.startswith('NoW') else 'ULRSSM'}": float(A[f & v].min())
                       for k, v in sets.items()}}
        print(f"[min_d] {lab}: {out[lab]['min_d']:.4f} (coverage {out[lab]['copertura_coppie']:.4f})", flush=True)
    g = pd.read_csv(axe.THIS / "g_axioms_ext.csv")
    rep = {}
    for lab, (m, ins) in OLD.items():
        o = g[(g["metodo"] == m) & (g["prova"] == "identita'") & (g["insieme"] == ins)]
        ref = float(o["min"].iloc[0])
        rep[lab] = {"qui": out[lab]["min_d"], "g_axioms_ext": ref, "riga": f"{m} | {ins}",
                    "cell_stampata": f"{ref:.2f}", "abs": abs(out[lab]["min_d"] - ref)}
    res = {"label": "POST HOC / descriptive", "dominio": "Ava-256, 1,000 no-crop meshes (200 subjects x 5 topologies)",
           "definition": "min d = minimum of d over the pairs of distinct meshes (same subject included) with a saved "
                          "distance, matrix not symmetrized (ordered pairs for the non-symmetric methods), as the "
                          "identity test of axioms_ext.py",
           "methods": out, "controlli": {"reproduction_g_axioms_ext": rep, "stamp": X["ctrl"]["stamp"],
                                        "c": {k: v for k, v in X["ctrl"].items() if k.endswith("|c") or k == "open_c"},
                                        "k_icp_cs": X["ctrl"]["k_icp_cs"]}}
    (THIS / "results.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    L = ["% Generated by experiments/runs/evidence/posthoc/capabilities/min_d/min_d.py (POST HOC, descriptive); do not edit by hand.",
         "% Column min d (mm) of supp:tab:axioms: minimum of d over the saved pairs of distinct meshes among the 1,000 "
         "no-crop meshes of Ava-256 (same subject included), as axioms_ext.py.",
         "% DGCNN-Open: minimum over the two seeds, as FORMA-DGCNN (Compact) in the table. Comment: values, pair coverage."]
    for cell, ms in CELLS.items():
        v = min(out[m]["min_d"] for m in ms)
        L.append(f"{cell} & {v:.2f} \\\\  % " + "; ".join(
            f"{m}: {out[m]['min_d']:.4f} mm, pairs {out[m]['coppie_non_ordered_salvate']:,} / 499,500" for m in ms))
    (THIS / "mind_cells.tex").write_text("\n".join(L) + "\n")
    print(f"[min_d] {json.dumps(rep)}", flush=True)
    # 1e-9: the canonical fits change by ~1e-11 across CPU types (job <job> on <host> against g_axioms_ext.csv)
    if max(r["abs"] for r in rep.values()) > 1e-9:
        raise SystemExit("[min_d] reproduction of g_axioms_ext.csv NOT passed (results.json)")


if __name__ == "__main__":
    main()
