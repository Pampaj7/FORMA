#!/usr/bin/env python3
"""Evaluation of the loss ablation (PLAN.md sec. 4-5), CPU only, on the runs already processed by dev_eval (embed + c + score).

    v3_work/unified_gt/run.sh experiments/runs/ablation_loss/abl_eval.py xd --root <R> --runs A0,A0_s2345,... --epoch 040 \
        [--out-root <O>] [--control] --workers 32                                              (READS THE GT)
    v3_work/unified_gt/run.sh experiments/runs/ablation_loss/abl_eval.py delta --root <R> --arms A2,A1,A3 --ref A0 \
        --seeds 1234,2345,3456 [--seeds-of A1=1234,3456 ...] --epoch 040 [--xd-root <O>] --out <prefix>
    python3 experiments/runs/ablation_loss/abl_eval.py selftest

Failed runs (PLAN.md sec. 6 and amendment of 30/10, ``train_failures`` and ``xd``): no epoch040_ema.pth, ``nonfinite``
> 0 or non-numeric loss in steps.jsonl, a start not on a T4 in node0/node.log, more than 2 lines in segments.log,
non-finite e040 embeddings or nocrop rows different from ``N_NOCROP``. They leave the comparisons with the cause written; ``delta``
pairs each arm with the reference only on the seeds valid for both.

``xd``: per run and domain (HIFI3D, FaceScape, FaceVerse with expressions, neutral FaceVerse), from the run's dev embeddings
(``dev_eval.embeddings``, tag from ``score_e<epoch>.csv``, c from ``calib_e<epoch>.json``, distances ``fact_paired.distances``):
  * rows, mask, seeds and 1000 per-subject replicas of ``experiments/cross_discretization/cd_eval.view_data`` (= those of the
    matrix and of dev_eval: check below), plus finiteness of the run's columns;
  * **MdAE** (mm) = weighted median |cal. d_F - FR| over the nocrop rows, FR in mm = gt_fr x ``mm_per_unit`` of the GT;
    statistic and weights (c_a c_b per replica) from ``experiments/mm_agreement/ma.py`` (``Pair``, ``boot``), imported;
  * **Delta xdisc** = Spearman on the ``different`` rows (nocrop) - ``stessa`` (same variant without crop), pooled reading
    (the cell of tab:xdisc) and cells (mean of the 20 ordered combinations - mean of the 5 variants), as ``cd_eval.cost_view``,
    for FR (cal. d_F) and SR (d_P), on the same replicas;
  * invariance **AUC** per pair of variants (``cd_eval.invariance``), minimum over the 10 pairs as in tab:xdisc; no
    replicas.
Outputs: ``<out-root>/<run>/xd_e<epoch>.npz`` (replicas) and ``.csv`` (point and 95% percentile CI). Checks (in
``xd_controls_e<epoch>.json``), BLOCKING with tolerance ``TOL``: n nocrop rows and nocrop Spearman (point and CI) of the run
against ``score_e<epoch>.csv``; with ``--control`` also the FORMA-Compact s1 column of the matrix against the published
outputs (MdAE: posthoc/mm_agreement; Delta: cross_discretization/cost.csv; AUC: invariance.csv). A failed run
writes ``xd_failed_e<epoch>.json`` (causes) instead of the outputs.

``delta``: for arm k, cell (family x domain x reading) and seed s, delta_s = m(k, s) - m(ref, s) on the same replicas.
  * **primary, random effects**: ``bb_delta.stats_of`` (s_p^2 pooled over the cells and the arms OF THE FAMILY, c^2 from the
    covariances between seeds, SE^2 = s_p^2 / n + c^2, gl = sum n_a - 1 degrees of freedom) with **95%** t CI (bb_delta uses 90% for
    equivalence): the between-seed variability enters the CI. Separate families because the units differ: Spearman
    (FR cal. d_F, SR d_P), MdAE (mm), Delta xdisc (pooled), Delta xdisc cells (secondary, PLAN.md:121). A cell
    with a non-finite estimate leaves the pool (``bb_delta.stats_of``, cause in the row);
  * **secondary, conditional on the models**: mean of delta_s over the seeds, 95% percentile CI over the per-subject replicas;
  * single seeds: delta_s with 95% percentile CI; minimum AUC: per seed and mean (no replicas, no CI).
Outputs ``<out>.csv``, ``<out>.md`` (commit, date, excluded runs and paired seeds), ``<out>.json`` (exclusions and causes) and
``<out>.tex`` (appendix rows grouped by family, labels and cells ``\\ci{point}{lo}{hi}`` with the RE CI;
Spearman, Delta and AUC to 3 decimals, MdAE to 2). All descriptive: no margin, no verdict. ``render`` rewrites
.md and .tex from the outputs already written (.csv, .json), without recomputation.

    v3_work/unified_gt/run.sh experiments/runs/ablation_loss/abl_eval.py render --out <prefix>
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
VIEWS = ("hifi3d", "facescape", "faceverse", "faceverse_neutral")
PRIMARY = VIEWS[:3]
GTS = ("fr", "sr")
COLS = ("form_cal", "shape")
DECLARED = {"fr": "form_cal", "sr": "shape"}
CONTROL_COL = "factorized_s1234"          # FORMA-Compact s1 in the matrix: its published outputs serve as the control
EV = REPO / "experiments/runs/evidence"
N_NOCROP = {"hifi3d": 98224, "facescape": 88724, "faceverse": 99000, "faceverse_neutral": 99000}   # expected nocrop rows
TOL = 1e-12                               # blocking checks (PLAN.md, amendment of 30/10)
GPU_OK = "Tesla T4"


def train_failures(rd: Path, epoch: str) -> list:
    """Causes of training failure of a run (PLAN.md sec. 6 and line 215); empty list = valid. ``nonfinite`` of
    steps.jsonl (train_v3.step_jsonl) = rank-0 steps with a non-finite total loss since the previous line."""
    out = []
    if not list(rd.glob(f"runs/v3_*/checkpoints/epoch{epoch}_ema.pth")):
        out.append(f"no epoch{epoch}_ema.pth")
    f = rd / "steps.jsonl"
    if f.exists():
        rows = []
        for ln in f.read_text().splitlines():
            try:
                rows.append(json.loads(ln))
            except ValueError:        # line truncated by an interruption: not a non-finite loss
                pass
        bad = [r["step"] for r in rows if "loss" in r and
               (r.get("nonfinite", 0) > 0 or not isinstance(r["loss"], (int, float)))]
        if bad:
            out.append(f"non-finite loss in steps.jsonl ({len(bad)} lines, first at step {bad[0]})")
    else:
        out.append("steps.jsonl missing")
    f = rd / "node0/node.log"
    node = f.read_text().splitlines() if f.exists() else []
    gpus = [ln.split(" GPU=", 1)[1].split(")")[0].split("(")[-1]          # "1 (1 Tesla T4)" -> "1 Tesla T4"
            for ln in node if " GPU=" in ln and "segmento=" in ln]
    if not gpus or any(GPU_OK not in g for g in gpus):
        out.append(f"segment GPUs in node0/node.log not all {GPU_OK}: {gpus or 'no line'}")
    f = rd / "segments.log"
    n = len(f.read_text().splitlines()) if f.exists() else 0
    # resumptions = job starts after the first + torchrun restarts within the same job (PLAN.md sec. 8, 30/10)
    tr = sum(1 for ln in node if re.search(r"torchrun attempt [1-9]", ln))
    if max(n - 1, 0) + tr > 1:
        out.append(f"{max(n - 1, 0) + tr} resumptions ({n} lines in segments.log, {tr} torchrun restarts): more than one")
    return out


def modules():
    for p in ("experiments/cross_discretization", "experiments/mm_agreement", "experiments/scaling_pilot", "experiments/backbone_ablation"):
        if str(REPO / p) not in sys.path:
            sys.path.insert(0, str(REPO / p))
    import cd_eval as cd
    import dev_eval as de
    import ma
    return cd, de, ma


def gap(x: float, y: float) -> float:
    """|x - y| for the checks: NaN against NaN = 0 (same undefined metric), NaN against a number = inf."""
    return 0.0 if np.isnan(x) and np.isnan(y) else float(abs(x - y)) if np.isfinite(x - y) else np.inf


def ci(x: np.ndarray) -> tuple[float, float]:
    b = x[1:][np.isfinite(x[1:])]
    return tuple(float(v) for v in np.percentile(b, [2.5, 97.5])) if len(b) else (np.nan, np.nan)


# ------------------------------------------------------------------------------------------------- xd

def measures(cd, ma, view: str, X: dict, rows: dict, full: dict, mpu: float, workers: int) -> dict:
    """rows {name: values on the rows of X}, full {name: n x n matrix over the keys}: replicas of Spearman different /
    stessa (pooled and cells), MdAE (form_cal columns only) and AUC per pair of variants."""
    fm = cd.fm
    names = list(rows)
    mask = X["mask"] & np.all([np.isfinite(rows[c]) for c in names], axis=0)
    G = fm.groups_fm(X["ta"], X["tb"], mask)
    cells_x = [("ordered_pair", f"{a}>{b}") for a in cd.NOCROP for b in cd.NOCROP if a != b]
    cells_s = [("same_topology", t) for t in cd.NOCROP]
    keys = [("nocrop", "-"), ("same_topology", "without_crop")] + cells_x + cells_s
    V = fm.replicas(rows, X["gt"], X["sa"], X["sb"], X["counts"], {k: G[k] for k in keys}, names, workers)
    nc = G[("nocrop", "-")]
    out = {"n_nocrop": int(len(nc)), "n_stessa": int(len(G[("same_topology", "without_crop")])), "cols": {}}
    for mi, c in enumerate(names):
        r = {"different": V[:, 0, :, mi], "stessa": V[:, 1, :, mi], "delta": V[:, 0, :, mi] - V[:, 1, :, mi],
             "delta_celle": V[:, 2:22, :, mi].mean(1) - V[:, 22:27, :, mi].mean(1)}         # (1 + B, gt)
        if c.endswith("form_cal"):
            P = ma.Pair(rows[c][nc], X["gt"]["fr"][nc] * mpu)
            r["mdae"] = ma.boot(P, X["sa"][nc], X["sb"][nc], X["counts"])[:, ma.STATS.index("mdae")]
        inv = cd.invariance(view, {c: full[c]}, X["idx"], [c])
        r["auc_pairs"] = [x["coppia"] for x in inv]
        r["auc"] = np.asarray([x["auc"] for x in inv])
        out["cols"][c] = r
    return out


def run_columns(cd, de, view: str, X: dict, dev: Path, epoch: str) -> tuple[dict, dict, dict]:
    """Columns of the run (form_cal, shape) on the rows and on the n x n matrices, as in dev_eval.score."""
    import pandas as pd
    fm = cd.fm
    tag = str(pd.read_csv(dev / f"score_e{epoch}.csv")["tag"].iloc[0])
    c = json.loads((dev / f"calib_e{epoch}.json").read_text())
    cal = (float(c["c_median"]), float(c["c_ls"]))
    with np.load(de.embeddings(view, tag, dev / "embed", dev / "fvn"), allow_pickle=True) as z:
        Z = np.asarray(z["Z"], np.float64)
        keys = fm.keys_of(z)
        ck = Path(str(z["checkpoint"]))
    idx = X["idx"]
    Z = Z[fm.ordered(keys, idx)]
    n = len(idx.keys)
    i, j = (x.ravel() for x in np.meshgrid(np.arange(n), np.arange(n), indexing="ij"))
    d = fm.fp.distances(Z, i, j, ck, cal)
    full = {k: d[k].reshape(n, n) for k in COLS}
    R = X["rows"]
    ia = np.asarray([idx.pos[k] for k in zip(R["subject_a"].astype(str), R["topology_a"].astype(str))])
    ib = np.asarray([idx.pos[k] for k in zip(R["subject_b"].astype(str), R["topology_b"].astype(str))])
    return {k: full[k][ia, ib] for k in COLS}, full, {"tag": tag, "c": cal[0], "checkpoint": str(ck),
                                                      "z_nonfinite": int((~np.isfinite(Z)).any(axis=1).sum())}


def control_published(view: str, M: dict) -> dict:
    """The Compact s1 column computed here against the published outputs: maximum deviation of point and CI."""
    import pandas as pd
    out = {}
    ag = pd.read_csv(EV / "posthoc/mm_agreement/agreement.csv")
    a = ag[(ag["dominio"] == view) & (ag["colonna"] == f"{CONTROL_COL}|form_cal") & (ag["righe"] == "nocrop") &
           (ag["stat"] == "mdae")]
    if len(a):
        a, x = a.iloc[0], M["cols"][f"{CONTROL_COL}|form_cal"]["mdae"]
        out["mdae_vs_mm_agreement"] = max(abs(x[0] - a["valore"]), abs(ci(x)[0] - a["lo"]), abs(ci(x)[1] - a["hi"]))
        out["mdae_n_righe"] = [M["n_nocrop"], int(a["n_righe"])]
    cost = pd.read_csv(EV / "cross_discretization/cost.csv")
    inv = pd.read_csv(EV / "cross_discretization/invariance.csv")
    for col in (f"{CONTROL_COL}|form_cal", f"{CONTROL_COL}|shape"):
        g = "fr" if col.endswith("form_cal") else "sr"
        r = M["cols"][col]
        for kind, key in (("pooled", "delta"), ("celle", "delta_celle")):
            s = cost[(cost["dominio"] == view) & (cost["colonna"] == col) & (cost["gt"] == g) & (cost["lettura"] == kind)]
            if len(s):
                s, x = s.iloc[0], r[key][:, GTS.index(g)]
                out[f"{col}|{kind}_vs_cost"] = max(abs(x[0] - s["delta"]), abs(ci(x)[0] - s["delta_lo"]),
                                                   abs(ci(x)[1] - s["delta_hi"]))
        s = inv[(inv["dominio"] == view) & (inv["colonna"] == col)].set_index("coppia")
        if len(s):
            out[f"{col}|auc_vs_invariance"] = float(np.nanmax(np.abs(r["auc"] - s.loc[r["auc_pairs"], "auc"].to_numpy())))
    return out


def xd(a) -> None:
    import pandas as pd
    cd, de, ma = modules()
    fm = cd.fm
    pdirs = cd.setup()
    runs = a.runs.split(",")
    failed = {}                                             # run -> causes (PLAN.md sec. 6): no outputs, and it is reported
    for r in runs:
        dev = a.root / r / "dev_eval"
        miss = [f.name for f in (dev / f"score_e{a.epoch}.csv", dev / f"calib_e{a.epoch}.json") if not f.exists()]
        f = train_failures(a.root / r, a.epoch) + ([f"dev_eval outputs missing: {', '.join(miss)}"] if miss else [])
        if f:
            failed[r] = f
            print(f"[xd] {r} failed: {'; '.join(f)}", flush=True)
    res = {r: {} for r in runs}
    ctrl = {"runs": {r: {} for r in runs}, "published": {}, "seconds": {}}
    for v in a.views.split(","):
        t0 = time.time()
        X = cd.view_data(v, pdirs)
        mpu = ma.mm_per_unit(fm.be.EVAL_GT / f"{fm.blmm.VIEWS[v]['gt']}_fr.npz")
        if a.control:
            cc = [f"{CONTROL_COL}|form_cal", f"{CONTROL_COL}|shape"]
            M = measures(cd, ma, v, X, {c: X["cols"][c] for c in cc}, {c: X["D"][c] for c in cc}, mpu, a.workers)
            P = ctrl["published"][v] = control_published(v, M)
            print(f"[xd] control {v}: {P}", flush=True)
            assert len(P) == 8 and P["mdae_n_righe"][0] == P["mdae_n_righe"][1] and \
                all(x <= TOL for k, x in P.items() if k != "mdae_n_righe"), f"published control {v}: {P}"
        for r in runs:
            if r in failed:
                continue
            dev = a.root / r / "dev_eval"
            rows, full, meta = run_columns(cd, de, v, X, dev, a.epoch)
            if meta["z_nonfinite"]:
                failed[r] = [f"{v}: e{a.epoch} embeddings non-finite in {meta['z_nonfinite']} meshes"]
                print(f"[xd] {r} failed: {failed[r][0]}", flush=True)
                continue
            M = measures(cd, ma, v, X, rows, full, mpu, a.workers)
            if M["n_nocrop"] != N_NOCROP[v]:
                failed[r] = [f"{v}: {M['n_nocrop']} nocrop rows instead of {N_NOCROP[v]} (non-finite distances)"]
                print(f"[xd] {r} failed: {failed[r][0]}", flush=True)
                continue
            sc = pd.read_csv(dev / f"score_e{a.epoch}.csv")
            sc = sc[(sc["dominio"] == v) & (sc["insieme"].fillna("nocrop") == "nocrop")]
            worst = 0.0
            for g in GTS:
                for col in COLS:
                    s = sc[(sc["gt"] == g) & (sc["colonna"] == col)].iloc[0]
                    x = M["cols"][col]["different"][:, GTS.index(g)]
                    worst = max(worst, gap(x[0], s["rho"]), gap(ci(x)[0], s["ic_lo"]), gap(ci(x)[1], s["ic_hi"]))
            ctrl["runs"][r][v] = {"n_nocrop": [M["n_nocrop"], int(sc["n_righe"].iloc[0])], "spearman_vs_score": worst,
                                  "n_stessa": M["n_stessa"], "mm_per_unit": mpu, **meta}
            assert M["n_nocrop"] == int(sc["n_righe"].iloc[0]) and worst <= TOL, f"{r} {v}: {ctrl['runs'][r][v]}"
            res[r][v] = M
            print(f"[xd] {r} {v}: nocrop {M['n_nocrop']} (score {int(sc['n_righe'].iloc[0])}), Spearman against score "
                  f"{worst:.1e}, MdAE {M['cols']['form_cal']['mdae'][0]:.3f} mm, Delta FR "
                  f"{M['cols']['form_cal']['delta'][0, 0]:+.4f}, AUC min {np.nanmin(M['cols']['form_cal']['auc']):.4f}",
                  flush=True)
        ctrl["seconds"][v] = round(time.time() - t0, 1)
    for r in runs:
        d = (a.out_root or a.root) / r / ("" if a.out_root else "dev_eval")
        d.mkdir(parents=True, exist_ok=True)
        if r in failed:                                     # no old outputs that might look valid
            for f in (f"xd_e{a.epoch}.npz", f"xd_e{a.epoch}.csv"):
                (d / f).unlink(missing_ok=True)
            (d / f"xd_failed_e{a.epoch}.json").write_text(json.dumps({"run": r, "cause": failed[r]}, indent=1) + "\n")
            print(f"-> {d / f'xd_failed_e{a.epoch}.json'}", flush=True)
            continue
        (d / f"xd_failed_e{a.epoch}.json").unlink(missing_ok=True)
        arr, rows = {"gts": np.asarray(GTS), "cols": np.asarray(COLS)}, []
        for v, M in res[r].items():
            for k in ("different", "stessa", "delta", "delta_celle"):
                arr[f"{k}_{v}"] = np.stack([M["cols"][c][k] for c in COLS], axis=-1)        # (1 + B, gt, col)
            arr[f"mdae_{v}"] = M["cols"]["form_cal"]["mdae"]
            arr[f"auc_{v}"] = np.stack([M["cols"][c]["auc"] for c in COLS], axis=-1)        # (10, col)
            arr["auc_pairs"] = np.asarray(M["cols"]["form_cal"]["auc_pairs"])
            for g in GTS:
                c = DECLARED[g]
                for k in ("different", "stessa", "delta", "delta_celle"):
                    x = M["cols"][c][k][:, GTS.index(g)]
                    rows.append({"run": r, "dominio": v, "metrica": k, "gt": g, "colonna": c, "valore": x[0],
                                 "ic_lo": ci(x)[0], "ic_hi": ci(x)[1]})
                x = M["cols"][c]["auc"]
                rows.append({"run": r, "dominio": v, "metrica": "auc_min", "gt": g, "colonna": c, "valore": np.nanmin(x),
                             "ic_lo": np.nan, "ic_hi": np.nan})
            x = M["cols"]["form_cal"]["mdae"]
            rows.append({"run": r, "dominio": v, "metrica": "mdae_mm", "gt": "fr", "colonna": "form_cal", "valore": x[0],
                         "ic_lo": ci(x)[0], "ic_hi": ci(x)[1]})
        np.savez(d / f"xd_e{a.epoch}.npz", **arr)
        pd.DataFrame(rows).to_csv(d / f"xd_e{a.epoch}.csv", index=False)
        (d / f"xd_controls_e{a.epoch}.json").write_text(json.dumps(
            {"run": ctrl["runs"][r], "published": ctrl["published"], "seconds": ctrl["seconds"]}, indent=1,
            default=float) + "\n")
        print(f"-> {d / f'xd_e{a.epoch}.npz'}", flush=True)


# ---------------------------------------------------------------------------------------------- delta

def stats95(D: dict) -> dict:
    """bb_delta.stats_of (random effects) with 95% t CI; plus the per-subject CI conditional on the models and the seeds. A
    cell with a non-finite estimate leaves the s_p^2 pool (``causa``, non-finite CIs)."""
    from scipy import stats
    import bb_delta as bd
    S = bd.stats_of(D)
    out = {}
    for k, d in D.items():
        s = S[k]
        h = float(stats.t.ppf(0.975, s["gl"])) * s["se"] if s["gl"] > 0 else np.inf
        m = d.mean(0)                                              # mean over the seeds, replica by replica
        out[k] = {"delta": s["delta"], "n_seeds": s["n_seeds"], "s_p": s["s_p"], "c": s["c"], "se": s["se"],
                  "gl": s["gl"], "ic95_re_lo": s["delta"] - h, "ic95_re_hi": s["delta"] + h,
                  "ic95_cond_lo": ci(m)[0], "ic95_cond_hi": ci(m)[1],
                  "per_seed": ";".join(f"{x[0]:+.4f} [{ci(x)[0]:+.4f}, {ci(x)[1]:+.4f}]" for x in d),
                  "causa": s.get("causa", "")}
    return out


def xd_dir(root: Path, xd_root: Path | None, run: str) -> Path:
    return xd_root / run if xd_root else root / run / "dev_eval"


def exclusions(root: Path, xd_root: Path | None, run: str, epoch: str) -> list:
    """Causes for which a run leaves ``delta``: failed training, run failed in ``xd``, missing outputs."""
    f = train_failures(root / run, epoch)
    x = xd_dir(root, xd_root, run)
    if not f and (x / f"xd_failed_e{epoch}.json").exists():
        f = json.loads((x / f"xd_failed_e{epoch}.json").read_text())["cause"]
    miss = [p.name for p in (root / run / "dev_eval" / f"score_e{epoch}.npz", x / f"xd_e{epoch}.npz") if not p.exists()]
    return f or ([f"outputs missing: {', '.join(miss)} (embed, score or xd did not succeed)"] if miss else [])


def getters(root: Path, xd_root: Path | None, epoch: str):
    import bb_delta as bd
    sp = bd.dev_getter(root, epoch)
    cache = {}

    def xz(arm, seed):
        f = xd_dir(root, xd_root, bd.run_name(arm, seed)) / f"xd_e{epoch}.npz"
        if f not in cache:
            cache[f] = dict(np.load(f))
        return cache[f]

    def get(arm, seed, cell):
        fam, v, g = cell
        if fam == "spearman":
            return sp(arm, seed, (v, g, DECLARED[g]))
        z = xz(arm, seed)
        if fam == "mdae":
            return z[f"mdae_{v}"].astype(np.float64)
        key = "delta_celle" if fam == "xdisc_delta_celle" else "delta"
        return z[f"{key}_{v}"][:, GTS.index(g), COLS.index(DECLARED[g])].astype(np.float64)

    def auc(arm, seed, v, g):
        return float(np.nanmin(xz(arm, seed)[f"auc_{v}"][:, COLS.index(DECLARED[g])]))
    return get, auc


FAMILIES = {"spearman": GTS, "mdae": ("fr",), "xdisc_delta": GTS, "xdisc_delta_celle": GTS}
SECONDARY_FAMILIES = ("xdisc_delta_celle",)        # PLAN.md:121: the cells of the Delta xdisc are secondary


def git_commit() -> str:
    """HEAD, with ``-dirty`` if the evaluation code is not committed (as in emb_dim/ed2.py)."""
    import subprocess
    r = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    d = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "--", "experiments/runs/ablation_loss/abl_eval.py",
                        "experiments/runs/ablation_loss/eval.sh", "experiments/backbone_ablation/bb_delta.py"],
                       capture_output=True, text=True).stdout.strip()
    return (r.stdout.strip() or "?") + ("-dirty" if d else "")


def delta(a) -> None:
    import pandas as pd
    modules()
    import bb_delta as bd
    arms = a.arms.split(",")
    seeds = {k: [int(s) for s in a.seeds.split(",")] for k in arms + [a.ref]}
    for x in a.seeds_of:
        k, v = x.split("=")
        seeds[k] = [int(s) for s in v.split(",") if s]
    excl = {}
    for k, ss in seeds.items():
        for s in ss:
            f = exclusions(a.root, a.xd_root, bd.run_name(k, s), a.epoch)
            if f:
                excl[bd.run_name(k, s)] = f
    valid = {k: [s for s in ss if bd.run_name(k, s) not in excl] for k, ss in seeds.items()}
    pairs = {k: [s for s in valid[k] if s in valid[a.ref]] for k in arms}      # seeds valid for both
    dead = {k: "no valid run" if not valid[k] else f"no valid seed in common with {a.ref}"
            for k in arms if not pairs[k]}
    live = [k for k in arms if pairs[k]]
    get, auc = getters(a.root, a.xd_root, a.epoch)
    views = a.views.split(",")
    rows = []
    for fam, gts in FAMILIES.items():
        cells = [(fam, v, g) for v in views for g in gts]
        D = {(k, c): np.stack([get(k, s, c) - get(a.ref, s, c) for s in pairs[k]]) for k in live for c in cells}
        for (k, (f, v, g)), r in (stats95(D) if D else {}).items():
            ref = np.mean([get(a.ref, s, (f, v, g))[0] for s in pairs[k]])
            rows.append({"family": f, "braccio": k, "riferimento": a.ref, "dominio": v, "gt": g, "lettura": DECLARED[g],
                         "primary": v in PRIMARY and f not in SECONDARY_FAMILIES,
                         "seeds": ",".join(map(str, pairs[k])), "valore_rif": ref, **r})
    for k in live:
        for v in views:
            for g in GTS:
                d = [auc(k, s, v, g) - auc(a.ref, s, v, g) for s in pairs[k]]
                rows.append({"family": "xdisc_auc_min", "braccio": k, "riferimento": a.ref, "dominio": v, "gt": g,
                             "lettura": DECLARED[g], "primary": v in PRIMARY, "seeds": ",".join(map(str, pairs[k])),
                             "valore_rif": np.mean([auc(a.ref, s, v, g) for s in pairs[k]]), "delta": float(np.mean(d)),
                             "n_seeds": len(d), "per_seed": ";".join(f"{x:+.4f}" for x in d), "causa": ""})
    df = pd.DataFrame(rows)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out.with_suffix(".csv"), index=False)
    info = {"commit": git_commit(), "data": time.strftime("%Y-%m-%d %H:%M"), "epoch": a.epoch, "riferimento": a.ref,
            "arms": arms, "seeds_richiesti": seeds, "run_esclusi": excl, "seeds_appaiati": pairs, "arms_falliti": dead,
            "celle_fuori_pool": [{c: r[c] for c in ("family", "braccio", "dominio", "gt", "causa")}
                                 for r in rows if r["causa"]]}
    out.with_suffix(".json").write_text(json.dumps(info, indent=1) + "\n")
    render(out)


def fmt(x: float, d: int = 4, signed: bool = True) -> str:
    """x to d decimals (+/- if signed); a zero after rounding is "+0.000" (signed) or "0.000", never "-0.000"."""
    s = f"{x:+.{d}f}" if signed else f"{x:.{d}f}"
    return ("+" if signed else "") + s.lstrip("+-") if float(s) == 0 else s


TEX_FAM = {"spearman": ("Spearman", 3), "mdae": ("MdAE (mm)", 2), "xdisc_delta": (r"$\Delta$ xdisc", 3),
           "xdisc_delta_celle": (r"$\Delta$ xdisc, cells", 3), "xdisc_auc_min": ("AUC min", 3)}     # label, decimals
TEX_ARM = {"A1": "without $L_R$", "A2": "without $L_S$", "A3": "without $L_{id}$",
           "A4": r"without $L_S^{mesh}$, $L_R^{mesh}$"}                                            # PLAN.md sec. 1
TEX_DOM = {"hifi3d": "HIFI3D", "facescape": "FaceScape", "faceverse": "FaceVerse", "faceverse_neutral": "FaceVerse neutral"}


def render(out: Path) -> None:
    """<out>.md and <out>.tex from the outputs of ``delta`` already written (<out>.csv, <out>.json): no recomputation."""
    import pandas as pd
    out = Path(out)
    df = pd.read_csv(out.with_suffix(".csv"), keep_default_na=False, na_values=[""])
    info = json.loads(out.with_suffix(".json").read_text())
    ref, arms, excl, pairs, dead = (info[k] for k in ("riferimento", "arms", "run_esclusi", "seeds_appaiati",
                                                      "arms_falliti"))
    import bb_delta as bd
    valid = {k: [s for s in info["seeds_richiesti"][k] if bd.run_name(k, s) not in excl] for k in arms}
    f = lambda x: "-" if not np.isfinite(x) else fmt(x)                                          # noqa: E731
    z = lambda s: re.sub(r"[+-](0\.0+)(?![0-9])", r"+\1", s)       # per seed: zero is +0.0000  # noqa: E731
    L = [f"# Loss ablation: delta against {ref} (e{info['epoch']}; generated by abl_eval.py delta)", "",
         f"Commit `{info['commit']}`, date {info['data']} (computation); .md and .tex from abl_eval.py render, commit "
         f"`{git_commit()}`. Arms {', '.join(arms)}. Descriptive: no margin, no verdict.", "",
         "**Primary column: CI95 RE** = random effects (bb_delta.stats_of, between-seed variability included). CI95 cond. "
         "= per subject conditional on the models (secondary). P/s: **P** = primary cell (HIFI3D, FaceScape, FaceVerse "
         "with expressions; Spearman, MdAE, pooled Delta, AUC), s = secondary (neutral FaceVerse; Delta cells, "
         "PLAN.md:121). Minimum AUC: no replicas, per seed only.", "",
         "## Excluded runs (PLAN.md sec. 6)", ""] + ([f"- {r}: {'; '.join(c)}" for r, c in excl.items()] or ["- none"])
    L += ["", f"## Seeds paired with {ref} (n per arm)", ""] + \
        [f"- {k}: {','.join(map(str, pairs[k])) or '-'} (n {len(pairs[k])})" +
         "".join(f", seed {s} dropped: {bd.run_name(ref, s)} not valid" for s in valid[k] if s not in pairs[k]) +
         (f", **failed**: {dead[k]}" if k in dead else "") for k in arms]
    L += ["", "## Cells outside the s_p^2 pool", ""] + \
        ([f"- {c['family']} {c['braccio']} {c['dominio']} {c['gt']}: {c['causa']}" for c in info["celle_fuori_pool"]]
         or ["- none"])
    L += ["", "| # | P/s | family | arm | domain | reading | ref. | delta | **CI95 RE (primary)** | CI95 cond. | n | "
          "per seed |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for i, (_, r) in enumerate(df.iterrows(), 1):
        lo, hi = r.get("ic95_re_lo", np.nan), r.get("ic95_re_hi", np.nan)
        clo, chi = r.get("ic95_cond_lo", np.nan), r.get("ic95_cond_hi", np.nan)
        L.append(f"| {i} | {'P' if r['primary'] else 's'} | {r['family']} | {r['braccio']} | {r['dominio']} | "
                 f"{r['gt']} {r['lettura']} | {fmt(r['valore_rif'], signed=False)} | {f(r['delta'])} | [{f(lo)}, {f(hi)}] | "
                 f"[{f(clo)}, {f(chi)}] | {int(r['n_seeds'])} | {z(str(r['per_seed']))} |")
    out.with_suffix(".md").write_text("\n".join(L) + "\n")
    out.with_suffix(".tex").write_text(tex_table(df))
    print("\n".join(L))


def tex_table(df) -> str:
    """Appendix table: rows per family (reference first, then arm x reading), columns primary (HIFI3D,
    FaceScape, FaceVerse with expressions) and secondary (neutral FaceVerse); the per-cell Delta in a subtable with
    the heading "secondary". Cells \\ci{point}{lo}{hi} with the RE CI; AUC without CI."""
    tx = lambda x, d, sg=True: "--" if not np.isfinite(x) else fmt(x, d, sg).replace("-", "$-$")  # noqa: E731
    C = {(r["family"], r["braccio"], r["gt"], r["dominio"]): r for _, r in df.iterrows()}
    arms = list(dict.fromkeys(df["braccio"]))
    head = [r" & & \multicolumn{3}{c}{primary} & secondary \\", r"\cmidrule(lr){3-5}\cmidrule(lr){6-6}"]
    sub = [r" & & \multicolumn{4}{c}{secondary: $\Delta$ xdisc per cell} \\", r"\cmidrule(lr){3-6}"]
    doms = " & & " + " & ".join(TEX_DOM[v] for v in VIEWS) + r" \\"
    T = [r"% Loss ablation, e040, 3 seeds per arm except where n is given. Columns: arm & reading &",
         r"% HIFI3D & FaceScape & FaceVerse with expressions (primary) & neutral FaceVerse (secondary). Rows per family:",
         r"% reference (full recipe, value without CI) first, then arm x reading with delta = arm - reference",
         r"% in \ci{point}{lo}{hi}, 95% random-effects CI (primary). AUC min: no replicas, point only.",
         r"% Spearman, Delta and AUC to 3 decimals, MdAE (mm) to 2. The per-cell Delta xdisc (secondary, PLAN.md:121) is in the",
         r"% final subtable with the heading secondary. -- = cell outside the pool (non-finite estimate).",
         r"\begin{tabular}{llcccc}", r"\toprule"] + head + [doms, r"\midrule"]
    for k, fam in enumerate(("spearman", "mdae", "xdisc_delta", "xdisc_auc_min", "xdisc_delta_celle")):
        name, d = TEX_FAM[fam]
        gts = [g for g in GTS if any((fam, a, g, v) in C for a in arms for v in VIEWS)]
        if fam == "xdisc_delta_celle":
            T += [r"\midrule"] + sub + [doms, r"\midrule"]
        elif k:
            T.append(r"\midrule")
        T.append(rf"\multicolumn{{6}}{{l}}{{{name}}} \\")
        for g in gts:            # reference: the same for all arms if paired on the same seeds, otherwise --
            refs = [{C[(fam, a, g, v)]["valore_rif"] for a in arms if (fam, a, g, v) in C} for v in VIEWS]
            T.append(f"full loss (reference) & {g.upper()} & " +
                     " & ".join(tx(x.pop(), d, False) if len(x) == 1 else "--" for x in refs) + r" \\")
        for a in arms:
            for g in gts:
                cells = []
                for v in VIEWS:
                    r = C.get((fam, a, g, v))
                    if r is None:
                        cells.append("--")
                        continue
                    lo, hi = r.get("ic95_re_lo", np.nan), r.get("ic95_re_hi", np.nan)
                    cells.append(tx(r["delta"], d) if fam == "xdisc_auc_min" or not np.isfinite([r["delta"], lo, hi]).all()
                                 else rf"\ci{{{tx(r['delta'], d)}}}{{{tx(lo, d)}}}{{{tx(hi, d)}}}")
                ns = {int(C[(fam, a, g, v)]["n_seeds"]) for v in VIEWS if (fam, a, g, v) in C}
                n = "" if ns == {3} else f" ($n={'/'.join(map(str, sorted(ns)))}$)"
                T.append(f"{TEX_ARM.get(a, a)}{n} & {g.upper()} & " + " & ".join(cells) + r" \\")
    return "\n".join(T + [r"\bottomrule", r"\end{tabular}"]) + "\n"


def selftest() -> None:
    """Alias (arm = reference) -> delta 0 and CI [0, 0]; 95% RE CI wider than the 90% one of bb_delta; disagreeing
    seeds -> RE CI wider than the conditional one; a non-finite cell (A2 collapsed, as in the internal review's
    test) leaves the pool: the CIs of A1 and A3 stay finite and equal to those without that cell."""
    modules()
    import bb_delta as bd
    rng = np.random.default_rng(0)
    B = 1000
    base = {(s, c): 0.6 + 0.02 * rng.standard_normal(B + 1) for s in range(3) for c in range(4)}
    off = {0: -0.05, 1: 0.0, 2: 0.05}
    D0 = {("alias", c): np.stack([base[(s, c)] - base[(s, c)] for s in range(3)]) for c in range(4)}
    S0 = stats95(D0)
    assert all(r["delta"] == 0 and r["ic95_re_lo"] == r["ic95_re_hi"] == 0 for r in S0.values())
    D = {("x", c): np.stack([base[(s, c)] + off[s] + 0.001 * rng.standard_normal(B + 1) - base[(s, c)]
                             for s in range(3)]) for c in range(4)}
    S, S90 = stats95(D), bd.stats_of(D)
    r, r90 = S[("x", 0)], S90[("x", 0)]
    assert r["ic95_re_hi"] - r["ic95_re_lo"] > r90["ic90_hi"] - r90["ic90_lo"] > 0
    assert r["ic95_re_hi"] - r["ic95_re_lo"] > 10 * (r["ic95_cond_hi"] - r["ic95_cond_lo"])
    E = {(k, c): np.stack([base[(s, c)] + o + 0.003 * rng.standard_normal(B + 1) - base[(s, c)] for s in range(3)])
         for k, o in (("A1", 0.02), ("A2", -0.1), ("A3", 0.0)) for c in range(4)}
    E[("A2", 0)][1] = np.nan                                       # one seed is enough
    SE, SR = stats95(E), stats95({k: d for k, d in E.items() if k != ("A2", 0)})
    assert SE[("A2", 0)]["causa"] and not np.isfinite(SE[("A2", 0)]["ic95_re_lo"]), SE[("A2", 0)]
    assert all(np.isfinite([SE[k]["ic95_re_lo"], SE[k]["ic95_re_hi"]]).all() and SE[k]["causa"] == "" and
               (SE[k]["ic95_re_lo"], SE[k]["ic95_re_hi"]) == (SR[k]["ic95_re_lo"], SR[k]["ic95_re_hi"])
               for k in SR), [(k, SE[k]["ic95_re_lo"]) for k in SR]
    print(f"selftest OK: alias 0 [0, 0]; seeds +-0.05: CI95 RE [{r['ic95_re_lo']:+.3f}, {r['ic95_re_hi']:+.3f}] "
          f"(CI90 bb_delta [{r90['ic90_lo']:+.3f}, {r90['ic90_hi']:+.3f}]), cond. [{r['ic95_cond_lo']:+.4f}, "
          f"{r['ic95_cond_hi']:+.4f}]; A2 cell 0 NaN: outside the pool ({SE[('A2', 0)]['causa']}), A1 CI95 RE "
          f"[{SE[('A1', 1)]['ic95_re_lo']:+.3f}, {SE[('A1', 1)]['ic95_re_hi']:+.3f}] finite")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sp = p.add_subparsers(dest="cmd", required=True)
    q = sp.add_parser("xd")
    q.add_argument("--root", type=Path, required=True, help="folder of the runs (e.g. experiments/runs/ablation_loss)")
    q.add_argument("--runs", required=True, help="run names, comma-separated")
    q.add_argument("--epoch", default="040")
    q.add_argument("--views", default=",".join(VIEWS))
    q.add_argument("--out-root", type=Path, default=None, help="outputs in <out-root>/<run>/ (default <root>/<run>/dev_eval)")
    q.add_argument("--control", action="store_true", help="also Compact s1 of the matrix against the published outputs")
    q.add_argument("--workers", type=int, default=16)
    q = sp.add_parser("delta")
    q.add_argument("--root", type=Path, required=True)
    q.add_argument("--xd-root", type=Path, default=None)
    q.add_argument("--arms", required=True)
    q.add_argument("--ref", default="A0")
    q.add_argument("--seeds", default="1234,2345,3456", help="default seeds of every arm")
    q.add_argument("--seeds-of", action="append", default=[], help="arm=s1,s2: seeds of one arm (empty: none)")
    q.add_argument("--epoch", default="040")
    q.add_argument("--views", default=",".join(VIEWS))
    q.add_argument("--out", required=True, help="prefix of the outputs (.csv, .md, .json, .tex)")
    q = sp.add_parser("render", help=".md and .tex from the outputs of delta (<out>.csv, <out>.json), without recomputation")
    q.add_argument("--out", type=Path, required=True)
    sp.add_parser("selftest")
    a = p.parse_args()
    if a.cmd == "render":
        modules()
    {"xd": xd, "delta": delta, "render": lambda a: render(a.out), "selftest": lambda _: selftest()}[a.cmd](a)


if __name__ == "__main__":
    main()
