#!/usr/bin/env python3
"""Ablation k_eig 64 against 128 (robal, seed 1234) with the rows, GTs and replicates of fact_paired.py: graded
FR, SR and maxabs, per-subject bootstrap CI, paired deltas and rule of experiments/runs/evidence/trainer_v3/ablations/
k_ablation/PROTOCOL_amendment_1.md (k128 as baseline; k64 if it does not lose more than 0.03 in any cell).

    v3_work/unified_gt/run.sh v3_work/trainer/tools/k_ablation_summary.py [--workers 32]

Embeddings of the robal_k<K> arms (v3_work/stream/ablation_k/eval_k*.sbatch, steps hifi, devfs, fv of
ablations/c3f/eval_body.sh, epochs 036 and 072): ``hifi_runs/<data>/scale_v3robal_k<K>e<E>_topology``, ``devfs/...``
(neutral view), ``fv_expr/.../_flip_embed``; distance ||z_i - z_j||. Rows, GT and seed per domain from
``fact_paired.rows_for`` (HIFI3D and FaceScape dev ``nocrop_cross``, FaceVerse ``mesh_pair_nocrop``), common mask
with the columns of fact_paired (factorized arms and baselines) plus those of here and the maxabs GT, replicates as
``fact_paired.main`` (1,000, resampled subjects, seed of the domain). Delta k64 - k128.
Time per step from the ``train.log`` files (mean of epochs 2-72). fact_paired.py imported, never modified.
Outputs in experiments/runs/evidence/trainer_v3/ablations/k_ablation/: k_ablation_paired.csv, results.md.
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

THIS = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS))

import fact_paired as fp  # noqa: E402  (read-only: rows, GT, baselines, columns of the arms)

be = fp.be
OUT = fp.EV / "ablations/k_ablation"
RUNS = fp.EV / "ablations/c3f_runs"
KS, EPOCHS, PRIMARY = (64, 128), ("036", "072"), "072"
GTS = ("fr", "sr", "maxabs")
PAIRS = ((64, 128),)
# (eval folder, tag suffix) per domain: the same views and subjects as the ``form`` steps (data_<hash>)
EMB = {"hifi3d": ("hifi_runs", "_topology"), "facescape": ("devfs", "_topology"), "faceverse": ("fv_expr", "_flip_embed")}
LOSS = -0.03                                      # PROTOCOL_amendment_1.md: non-inferiority margin
_J: dict = {}


def embeddings(view: str, k: int, e: str):
    d, sfx = EMB[view]
    hits = sorted((fp.EVAL / d).glob(f"data_*/scale_v3robal_k{k}e{e}{sfx}/zs_zeroshot/embeddings.npz"))
    return hits[0] if hits else None


def k_columns(view: str, idx) -> dict:
    """{k<K>_e<E>: D (n, n) on the keys of idx} for the present k arms."""
    from scipy.spatial.distance import cdist
    out = {}
    for k in KS:
        for e in EPOCHS:
            p = embeddings(view, k, e)
            if p is None:
                continue
            with np.load(p, allow_pickle=True) as z:
                Z = np.asarray(z["Z"], np.float64)
                keys = list(zip([str(x) for x in z["subjects"]], [str(x) for x in z["topologies"]]))
            pos = {kk: r for r, kk in enumerate(keys)}
            miss = [kk for kk in idx.keys if kk not in pos]
            if miss:
                raise SystemExit(f"{p}: {len(miss)} meshes of the rows missing (first {miss[0]})")
            Z = Z[[pos[kk] for kk in idx.keys]]
            out[f"k{k}_e{e}"] = cdist(Z, Z)
    return out


def _rep(r: int) -> dict:
    """Spearman of each method with FR, SR and maxabs on a replicate (as fact_paired._rep, ``rho`` part)."""
    from scipy.stats import rankdata
    J = _J
    c = J["counts"][r]
    wt = c[J["sa"]].astype(np.int64) * c[J["sb"]]
    keep = wt > 0
    w = wt[keep]
    rg = {g: rankdata(np.repeat(J["cols"][f"gt_{g}"][keep], w)) for g in GTS}
    out = {}
    for m in J["methods"]:
        rm = rankdata(np.repeat(J["cols"][m][keep], w))
        for g in GTS:
            out[(g, m)] = fp._pearson(rm, rg[g])
    return out


def ci(x: np.ndarray) -> tuple[float, float]:
    b = x[1:][np.isfinite(x[1:])]
    return tuple(np.percentile(b, [2.5, 97.5])) if len(b) else (np.nan, np.nan)


def sec_per_step(k: int) -> float:
    """Mean of the s/step per epoch (2-72, the last line of each epoch: the resumes rewrite it) from train.log."""
    p = RUNS / f"robal_k{k}" / "train.log"
    if not p.exists():
        return float("nan")
    ep = {}
    for m in re.finditer(r"\[v3\] epoch (\d+): .*\(([\d.]+) s/passo\)", p.read_text()):
        ep[int(m.group(1))] = float(m.group(2))
    v = [s for e, s in ep.items() if 2 <= e <= 72]
    return float(np.mean(v)) if len(v) == 71 else float("nan")


def rule(df: pd.DataFrame, sps: dict) -> list[str]:
    """PROTOCOL_amendment_1.md on the primary checkpoint: k128 as baseline; k64 is adopted if in ALL the cells (HIFI3D,
    FaceScape dev, FaceVerse x FR, SR, maxabs) the delta k64 - k128 is >= -0.03 (point estimate)."""
    d = df[(df["kind"] == "delta") & (df["arm"] == "k64-k128") & (df["epoch"] == PRIMARY)]
    if d.empty:
        return ["- delta k64 - k128 not computed"]
    bad = d[d["delta"] < LOSS]
    worst = d.loc[d["delta"].idxmin()]
    ok = bad.empty and len(d) == 9
    lines = [f"- cells evaluated: {len(d)} of 9; worst: {worst['domain']} {worst['gt'].upper()} "
             f"{worst['delta']:+.3f} [{worst['ci_low']:+.3f}, {worst['ci_high']:+.3f}]",
             f"- cells below {LOSS}: " + (", ".join(f"{r.domain} {r.gt.upper()} {r.delta:+.3f}" for r in bad.itertuples())
                                          or "none"),
             f"- speed (reason for the adoption, not a criterion): {sps.get(64, np.nan):.3f} against "
             f"{sps.get(128, np.nan):.3f} s/step in train.log",
             f"\nk adopted = **{64 if ok else 128}**" + ("" if ok else " (k64 loses more than 0.03 in at least one cell)")]
    return lines


def main() -> None:
    global _J
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args()
    recs, notes = [], []
    for view in ("hifi3d", "facescape", "faceverse"):
        df, idx, seed = fp.rows_for(view)
        Kc = k_columns(view, idx)
        if not Kc:
            notes.append(f"{view}: no k arm")
            continue
        Mc = fp.model_columns(view, idx)               # only for the common mask of fact_paired
        df = be.add_columns(df, {**Mc, **Kc}, idx)
        base = [b for b in fp.BASELINES if b in df]
        cols = {m: df[m].to_numpy(np.float64) for m in list(Mc) + base + list(Kc)}
        cols.update({f"gt_{g}": df[f"gt_{g}"].to_numpy(np.float64) for g in GTS})
        subjects = np.array(sorted(set(df["subject_a"]) | set(df["subject_b"])))
        s2i = {s: i for i, s in enumerate(subjects)}
        sa, sb = df["subject_a"].map(s2i).to_numpy(), df["subject_b"].map(s2i).to_numpy()
        rng = np.random.default_rng(seed)
        counts = [np.ones(len(subjects), dtype=np.int64)] + \
            [np.bincount(rng.integers(0, len(subjects), len(subjects)), minlength=len(subjects)) for _ in range(a.n_boot)]
        fin = {k: np.isfinite(v) for k, v in cols.items()}
        mask_fp = (sa != sb) & np.all([fin[k] for k in list(Mc) + base + ["gt_fr", "gt_sr"]], axis=0)
        mask = mask_fp & np.all([fin[k] for k in list(Kc) + ["gt_maxabs"]], axis=0)
        n = int(mask.sum())
        if n != int(mask_fp.sum()):
            notes.append(f"{view}: {n} rows against {int(mask_fp.sum())} of the mask of fact_paired")
        _J = {"counts": counts, "sa": sa[mask], "sb": sb[mask], "cols": {k: cols[k][mask] for k in list(Kc) + [
              f"gt_{g}" for g in GTS]}, "methods": list(Kc)}
        with mp.get_context("fork").Pool(a.workers) as pool:
            reps = pool.map(_rep, range(len(counts)), chunksize=4)
        V = {key: np.array([r[key] for r in reps]) for key in reps[0]}
        row = {"domain": view, "group": fp.VIEWS[view][1], "n_rows": n, "seed": int(seed)}
        for (g, m), x in V.items():
            lo, hi = ci(x)
            arm, e = m.split("_e")
            recs.append({**row, "gt": g, "epoch": e, "kind": "value", "arm": arm, "point": x[0], "ci_low": lo,
                         "ci_high": hi, "delta": np.nan, "p_le0": np.nan})
        for e in EPOCHS:
            for k1, k0 in PAIRS:
                m1, m0 = f"k{k1}_e{e}", f"k{k0}_e{e}"
                if m1 not in Kc or m0 not in Kc:
                    continue
                for g in GTS:
                    d = V[(g, m1)] - V[(g, m0)]
                    lo, hi = ci(d)
                    b = d[1:][np.isfinite(d[1:])]
                    recs.append({**row, "gt": g, "epoch": e, "kind": "delta", "arm": f"k{k1}-k{k0}", "point": np.nan,
                                 "delta": d[0], "ci_low": lo, "ci_high": hi, "p_le0": float((b <= 0).mean())})
        print(f"[k-abl] {view}: {sorted(Kc)}, {n} rows, seed {seed}", flush=True)
    df = pd.DataFrame(recs)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "k_ablation_paired.csv", index=False)
    sps = {k: sec_per_step(k) for k in KS}
    md = ["# Ablation k_eig 64 against 128: results (rule of PROTOCOL_amendment_1.md)", "",
          "Generated by `v3_work/trainer/tools/k_ablation_summary.py`; numbers in `k_ablation_paired.csv`. A single seed "
          "(1234): the CIs cover the eval subjects, not the variability across seeds.", "",
          "## Graded Spearman (95% per-subject bootstrap CI)", "",
          "| domain | group | rows | GT | epoch | " + " | ".join(f"k{k}" for k in KS) + " |",
          "|---|---|---|---|---|" + "---|" * len(KS)]
    v = df[df["kind"] == "value"]
    for (dom, g, e), s in v.groupby(["domain", "gt", "epoch"], sort=False):
        cell = {r.arm: f"{r.point:.3f} [{r.ci_low:.3f}, {r.ci_high:.3f}]" for r in s.itertuples()}
        md.append(f"| {dom} | {s['group'].iloc[0]} | {s['n_rows'].iloc[0]} | {g.upper()} | e{e} | "
                  + " | ".join(cell.get(f"k{k}", "-") for k in KS) + " |")
    md += ["", "## Paired deltas (same replicates)", "", "| domain | GT | epoch | comparison | delta | 95% CI | P(delta<=0) |",
           "|---|---|---|---|---|---|---|"]
    for r in df[df["kind"] == "delta"].itertuples():
        md.append(f"| {r.domain} | {r.gt.upper()} | e{r.epoch} | {r.arm} | {r.delta:+.3f} | "
                  f"[{r.ci_low:+.3f}, {r.ci_high:+.3f}] | {r.p_le0:.3f} |")
    md += ["", "## Time per step (train.log, mean of epochs 2-72)", "",
           "| k | s/step |", "|---|---|"] + [f"| {k} | {sps[k]:.3f} |" for k in KS]
    md += ["", f"## Rule (checkpoint e{PRIMARY})", ""] + rule(df, sps)
    if notes:
        md += ["", "## Notes", ""] + [f"- {x}" for x in notes]
    (OUT / "results.md").write_text("\n".join(md) + "\n")
    print("\n".join(notes), flush=True)
    print(f"[k-abl] {len(df)} rows -> {OUT / 'k_ablation_paired.csv'}, {OUT / 'results.md'}", flush=True)


if __name__ == "__main__":
    main()
