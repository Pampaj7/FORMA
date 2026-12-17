#!/usr/bin/env python3
"""Part A: per-seed tables and arm contrasts - DiffusionNet rerun outside the matrix (the matrix cells
are made by ``bb_delta.py matrix``). Same procedure as bb_delta (``stats_of``: random effects, pooled s_p, 90% t CI;
``verdict`` with the 0.05 margin) on already computed paired replicates, no GT read here:
  * ranking stability (rs.py xdisc, ``ref_fixed``, per-identity Spearman): replicates of the weighted median with the
    bootstrap counts of rs (``rs.counts``, equal for all methods), as ``rs.boot_median``;
  * cross-template, whole patch, query ALL: replicates of AUC and rank-1 of ct_eval (``ct_cpu.py``).
s_p pooled within each family (stability; cross-template). DESCRIPTIVE outcomes (PLAN_v2.md sec. 1 and 4).
Also ``per_seed.csv``: per run, rho [95% CI] dev (matrix: nocrop, common step), stability (rs, ref_fixed, Spearman)
and cross-template (whole patch, query ALL, AUC and rank-1).

    v3_work/unified_gt/run.sh experiments/backbone_ablation/cpu/partA_stats.py      (after bb_compact.py matrix and rs, ct_cpu.py)
"""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(REPO / "experiments/rank_stability"))
import bb_delta as bd  # noqa: E402
import rs  # noqa: E402

EVD = REPO / "experiments/runs/evidence/backbone_ablation/compact"
STAB = {"form_cal": "d_F cal.", "shape": "d_P"}
CT = ("hifi3d", "facescape", "faceverse")


def wmedians(v: np.ndarray, cnt: np.ndarray) -> np.ndarray:
    """Weighted median per replicate (row 0 = estimate), identities with NaN excluded: the loop of rs.boot_median."""
    ok = np.isfinite(v)
    x = v[ok]
    o = np.argsort(x)
    out = []
    for c in cnt:
        cw = np.cumsum(c[ok][o])
        out.append(x[o][np.searchsorted(cw, 0.5 * cw[-1])] if cw[-1] > 0 else np.nan)
    out[0] = np.median(x)                                    # estimate as rs.boot_median (np.median, not the weighted one)
    return np.asarray(out, np.float64)


def stab_getter(views: tuple):
    z = np.load(EVD / "rank_stability" / "per_identity_xdisc.npz")
    cache = {}

    def get(arm, seed, cell):
        v, _, col = cell
        k = f"{v}|ref_fixed::{arm}_s{seed}|{col}"
        if k not in cache:
            x = z[k][:, 0]                                   # per-identity Spearman
            cache[k] = wmedians(x, rs.counts(len(x)))
        return cache[k]
    return get, [(v, "stab", c) for v in views for c in STAB]


def ct_getter():
    def get(arm, seed, cell):
        src, _, met = cell
        f = EVD / "ct" / f"{arm}_s{seed}" / src / "bootstrap_scores.json"
        return np.asarray(json.loads(f.read_text())["full"][met], np.float64)
    return get, [(s, "ct", m) for s in CT for m in ("auc", "rank1")]


def per_seed(runs: list) -> list:
    """Rows (run, family, dominio, lettura, valore, lo, hi) from the outputs already written."""
    out = []
    for r in csv.DictReader(open(EVD / "matrix" / "spearman.csv")):
        a, _, col = r["colonna"].partition("|")
        if a in runs and r["insieme_righe"] == "nocrop" and r["perturbazione"] == "-" and r["passo"] == "common":
            out.append({"run": a, "family": f"dev {r['gt']}", "dominio": r["dominio"], "lettura": col,
                        "valore": r["rho"], "lo": r["ic_lo"], "hi": r["ic_hi"], "n": r["n_righe"]})
    for r in csv.DictReader(open(EVD / "rank_stability" / "summary_xdisc.csv")):
        a, _, col = r["metodo"].partition("|")
        if a in runs and r["riferimento"] == "ref_fixed" and r["metrica"] == rs.METRICS[0]:
            out.append({"run": a, "family": "stabilita'", "dominio": r["dominio"], "lettura": col,
                        "valore": r["mediana"], "lo": r["lo"], "hi": r["hi"], "n": r["n_identita"]})
    for a in runs:
        for src in CT:
            for r in csv.DictReader(open(EVD / "ct" / a / src / "invariance.csv")):
                if r["variant"] == "full" and r["exclusions"] == "True" and r["query"] == "ALL" and \
                        r["method"] == f"bbc_{a}|dF":
                    for m in ("auc", "rank1"):
                        out.append({"run": a, "family": "cross-template full", "dominio": src, "lettura": m,
                                    "valore": r[m], "lo": r[f"{m}_lo"], "hi": r[f"{m}_hi"], "n": r["n_ids"]})
    return out


def contrast(get, cells, arm, ref, seeds) -> list:
    D = {(arm, c): np.stack([get(arm, s, c) - get(ref, s, c) for s in seeds]) for c in cells}
    S = bd.stats_of(D)
    rows = []
    for c in cells:
        r = S[(arm, c)]
        rows.append({"braccio": arm, "riferimento": ref, "dominio": c[0], "family": c[1], "colonna": c[2], **r,
                     "classe_delta": bd.verdict(r), "values_braccio": ";".join(f"{get(arm, s, c)[0]:.4f}" for s in seeds),
                     "values_rif": ";".join(f"{get(ref, s, c)[0]:.4f}" for s in seeds)})
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arm", default="factorizedpointnetpure")
    p.add_argument("--ref", default="factorizeddnrerun")
    p.add_argument("--seeds", default="1234,2345,3456")
    p.add_argument("--out", type=Path, default=EVD / "partA" / "descriptive_contrasts.csv")
    a = p.parse_args()
    seeds = [int(s) for s in a.seeds.split(",")]
    runs = [f"{x}_s{s}" for x in (a.arm, a.ref) for s in seeds]
    ps = per_seed(runs)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out.parent / "per_seed.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(ps[0]))
        w.writeheader()
        w.writerows(ps)
    rows = []
    for get, cells in (stab_getter(("hifi3d", "facescape")), ct_getter()):
        rows += contrast(get, cells, a.arm, a.ref, seeds)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"{r['dominio']:10s} {r['family']:5s} {r['colonna']:9s} {a.arm} [{r['values_braccio']}] - {a.ref} "
              f"[{r['values_rif']}]: {r['delta']:+.4f} CI90 [{r['ic90_lo']:+.4f}, {r['ic90_hi']:+.4f}] (s_p {r['s_p']:.4f}, "
              f"c {r['c']:.4f}, df {r['gl']}) {r['classe_delta']}")


if __name__ == "__main__":
    main()
