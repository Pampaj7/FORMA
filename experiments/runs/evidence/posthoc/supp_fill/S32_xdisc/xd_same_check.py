#!/usr/bin/env python3
"""Cells "--" (same, Delta) of Pairwise NICP, REALY and Gromov-Wasserstein in supp:tab:xdisc: are there saved distances
between DIFFERENT identities with the SAME variant? (POST HOC, descriptive; read only, no Spearman recomputed).

    v3_work/unified_gt/run.sh experiments/runs/evidence/posthoc/supp_fill/S32_xdisc/xd_same_check.py    (view_data reads the GT, not used here)

Per view: matrices and rows of ``cd_eval.view_data`` (imported unchanged, the same as the table); counts the finite entries
on the same-variant rows (different subjects, same variant without crop) of every column of the table, and the finite entries
on the pairs of the same identity (diagonal of the blocks between two variants). Alternative sources checked: the post hoc
distances of ``experiments/runs/gapfill_inv`` (gf_inv.py) must all be of the same identity and different variants.
Output here: ``results.json``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

THIS = Path(__file__).resolve().parent
REPO = THIS.parents[5]
sys.path.insert(0, str(REPO / "experiments/cross_discretization"))
import cd_eval as cd  # noqa: E402  (read only)

TARGET = ("mm_nicp_p2tri", "cs_nicp_p2tri", "plugin:realy|mm", "plugin:gw/euclid_128_cgw2|fr", "plugin:gw/euclid_128_cgw2|sr")
CONTROL = ("plugin:stirling|mm", "plugin:ulrssm/faces_xyz|pair_fr", "mm_rigid_icp_chamfer")


def main() -> None:
    pdirs = cd.setup()
    res = {}
    for v in cd.VIEWS:
        X = cd.view_data(v, pdirs)
        nc = np.isin(X["ta"], cd.NOCROP) & np.isin(X["tb"], cd.NOCROP)
        same = nc & (X["ta"] == X["tb"]) & (X["sa"] != X["sb"])
        cross = nc & (X["ta"] != X["tb"]) & (X["sa"] != X["sb"])
        out = {"righe_same_variant": int(same.sum()), "righe_same_variant_mask": int((same & X["mask"]).sum())}
        for c in TARGET + CONTROL:
            x = X["cols"][c]
            M = X["D"][c]
            ident = sum(int(np.isfinite(np.diag(M[np.ix_(X["idx"].rows(a), X["idx"].rows(b))])).sum())
                        for i, a in enumerate(cd.NOCROP) for b in cd.NOCROP[i + 1:])
            out[c] = {"finite_same_variant": int(np.isfinite(x[same]).sum()), "finite_diff_variant": int(np.isfinite(x[cross]).sum()),
                      "finite_stessa_identita_10_coppie": ident}
        res[v] = out
        print(f"[xd-same] {v}: {json.dumps(out)}", flush=True)
    gi = {}
    for p in sorted((REPO / "experiments/runs/gapfill_inv").glob("*.npz")):
        with np.load(p) as z:
            gi[p.stem] = {"n": int(len(z["subject"])), "varianti_different": bool((z["topology_a"] != z["topology_b"]).all())}
    res["gapfill_inv"] = gi
    (THIS / "results.json").write_text(json.dumps(res, indent=1) + "\n")
    bad = [(v, c) for v in cd.VIEWS for c in TARGET if res[v][c]["finite_same_variant"]]
    print(f"[xd-same] columns with saved same-variant distances: {bad or 'none'}; gapfill_inv {json.dumps(gi)}", flush=True)


if __name__ == "__main__":
    main()
