#!/usr/bin/env python3
"""CROSS-DISCRETIZATION invariance AUC and rank-1 from the embeddings already cached by ivs.py --bench xdisc (DESCRIPTIVE).

    v3_work/unified_gt/run.sh experiments/backbone_ablation/xdisc_inv.py --out <csv> --epoch 8 --labels bb_S,bb_dgcnn,...

ivs.py xdisc reports Spearman and ranking stability; here the same identity across discretizations, like the
invariance blocks of ``ct_eval`` (``invariance_block``: query one variant, gallery another, identities on the diagonal;
mean over the 20 ordered blocks of the 5 crop-free variants, per-identity bootstrap replicates from ``ct_eval.counts``).
Embeddings: ``datasets/CROSS_TEMPLATE/embeddings_ckpt/ivs_<label>_e<epoch>/xdisc_<source>.npz``; calibration
as in ivs.py (c from the run's monitor, row ``c`` of the ivs rows csv).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments/invariance_vs_steps"))
import ivs  # noqa: E402  (puts cross_template and rank_stability on sys.path)

K, E = ivs.K, ivs.E


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--labels", required=True)
    p.add_argument("--epoch", type=int, required=True)
    p.add_argument("--rows", required=True, help="rows/ folder of ivs.py (for c and dp_per_unit)")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    out = []
    for lab in a.labels.split(","):
        r = pd.read_csv(Path(a.rows) / f"{lab}_e{a.epoch:03d}.csv").iloc[0]
        cal = {"c": float(r.c), "dp_per_unit": float(r.dp_per_unit)}
        for source in ivs.SOURCES:
            with np.load(K.DATA / "embeddings_ckpt" / f"ivs_{lab}_e{a.epoch:03d}" / f"xdisc_{source}.npz") as z:
                Zd = dict(zip(map(str, z["names"]), z["Z"]))
            ids = K.subjects(source)
            keys = [(s, t) for t in ivs.NOCROP for s in ids]           # blocks per variant, identities aligned
            Dm = ivs.distances(np.stack([Zd[f"{s}__{t}"] for s, t in keys]).astype(np.float64), cal)
            cnt = E.counts(len(ids), K.SOURCES[source][3])
            n = len(ids)
            for rd in ("dF", "dP"):
                res = [E.invariance_block(Dm[rd][i * n:(i + 1) * n, j * n:(j + 1) * n], cnt)
                       for i in range(len(ivs.NOCROP)) for j in range(len(ivs.NOCROP)) if i != j]
                for k in ("auc", "rank1"):
                    v = np.mean([x[k] for x in res], axis=0)
                    lo, hi = E.ci(v)
                    out.append({"label": lab, "epoch": a.epoch, "source": source, "reading": rd, "metric": k,
                                "value": v[0], "lo": lo, "hi": hi, "min_block": min(x[k][0] for x in res)})
            print(f"[xdisc-inv] {lab} {source} done", flush=True)
    D = pd.DataFrame(out)
    D.to_csv(a.out, index=False)
    print(D.to_string(index=False, float_format="%.4f"))


if __name__ == "__main__":
    main()
