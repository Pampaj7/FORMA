#!/usr/bin/env python3
"""Paired deltas of the arms of factorized_protocol.md against the baselines in mm, on the SAME rows and replicates, and
the size analysis of amendment 4.

    v3_work/unified_gt/run.sh v3_work/trainer/tools/fact_paired.py [--workers 32]

Rows, GT and seed per (domain, group): those of experiments/baselines_mm/blmm_eval.py (imported: E12 rows, baseline
columns, GT FR / SR / maxabs, seed of the published difference e108 - Chamfer eval), primary group of the
domain (HIFI3D and FaceScape dev ``nocrop_cross``, FaceVerse ``mesh_pair_nocrop``); FaMoS TEST: rows of
``blmm_eval.famos``, block scan gallery -> scan, replicates ``famos_eval.bootstrap_counts(15, n, 1234)``. Columns of the
arms from the embeddings of the ``form`` step (last EMA checkpoint, 21,096 steps; C3M e123 and e205), FaMoS from the latents
cached by eval_famos_v3.py: d_F and d_P for the factorized ones, calibrated d_F (``form_cal``: c of
factorized_calibration.csv, tools/fact_calib.py; ``form_cal_ls``: least-squares c), ||z|| for ctrlfr, z_F and u
for dual. Baselines: ICP + Chamfer in mm and cs, NICP on template in mm, per-pair NICP cs, estimated and oracle size
(|delta log S|), e108, and the compositions d_F = sqrt((S_i - S_j)^2 + S_i S_j d_P^2) with oracle S (centroid size of FR)
or estimated S (robust centroid size of the mesh): amendment 5, d_P = k_ICP x ICP cs / CS_ref (oracle and estimated) and
d_P = k_NICP x per-pair NICP cs / CS_ref (estimated), k from the synthetic held-out (factorized_calibration_bl.csv,
fact_calib.py calib-bl); the uncalibrated ones of amendment 4 remain as ``*_raw``. For each replicate, with FR and SR: Spearman
(``rho``); with FR also (a) partial Spearman given the oracle (``partial``: ranks of the method and of the GT regressed on
[1, r(o), r(o)^2], Pearson of the residuals) and (b) Spearman in the lower quintile of o (``q20``, fixed threshold on the rows).
Delta (arm - reference) against the baselines and, for the dual rule, between arms of the same seed. COMMON mask
per domain (rows with all distances finite). 95% percentile CI, P(delta <= 0); rows with baseline "-" = value
of the method. Output: experiments/runs/evidence/trainer_v3/factorized_paired.csv.

Exploratory, NOT preregistered (amendment 5, sec. 3): on HIFI3D d_F(c) for c of the grid ``C_GRID`` (factorized
s1234, s2345, C3M e205), values and deltas against ICP mm, NICP cs, estimated size + ICP cs cal. ->
factorized_explore.csv; "ideal" c and k on the test (median d_P GT / median d_P of the method on the rows of the mask,
HIFI3D and FaceScape dev; information, not a parameter) -> factorized_calibration_test.csv.
"""
from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
import pandas as pd

THIS = Path(__file__).resolve().parent
TRAINER = THIS.parent
REPO = TRAINER.parents[1]
sys.path.insert(0, str(REPO / "experiments/baselines_mm"))

import blmm_eval as be  # noqa: E402  (read-only)

blmm = be.blmm

# NO trainer modules: blmm_eval imports experiments/baselines/common.py, which has the same name as
# v3_work/trainer/common.py. Distances and paths as in factorized_v3.model_distances and fact_summary (copied).
EV = REPO / "experiments/runs/evidence/trainer_v3"
EVAL = EV / "ablations/c3f_eval"
CALIB = EV / "factorized_calibration.csv"              # tools/fact_calib.py
CALIB_BL = EV / "factorized_calibration_bl.csv"        # tools/fact_calib.py calib-bl (amendment 5)
ARMS, SEEDS = ("factorized", "factorized2", "ctrlfr", "dual"), (1234, 2345)
# (column prefix, tag variant, epoch): C3F at the last checkpoint, C3M at the two evaluated checkpoints
MODELS = [(f"{a}_s{s}", a + ("" if s == 1234 else f"s{s}"), "072") for a in ARMS for s in SEEDS] + \
         [(f"factorizedc3m_e{e}", "factorizedc3m", e) for e in ("123", "205")]
FORM_DIR = {"hifi": "form_hifi", "devfs": "form_devfs", "fv": "form_fv_expr"}
FAMOS_LAT = REPO / "datasets/FAMOS/eval/embeddings"
FAMOS_SRC: dict = {}   # tag -> (latents, results.json) outside the default folders (FORMA-DGCNN-Open, dg_ma.py)


def embeddings(dom: str, v: str, e: str):
    hits = sorted((EVAL / FORM_DIR[dom]).glob(f"data_*/scale_v3{v}fulle{e}*/zs_zeroshot/embeddings.npz"))
    return hits[0] if hits else None


def calibration() -> dict:
    """{prefix: (c, c_LS)} from factorized_calibration.csv (fact_calib.load, copied)."""
    if not CALIB.exists():
        return {}
    return {r["key"]: (float(r["c_median"]), float(r["c_ls"])) for r in csv.DictReader(open(CALIB))}


def calibration_bl() -> dict:
    """{icp_cs, nicp_cs: k} from factorized_calibration_bl.csv (empty if missing)."""
    if not CALIB_BL.exists():
        return {}
    return {r["key"]: float(r["k_median"]) for r in csv.DictReader(open(CALIB_BL))}


def distances(Z, i, j, ckpt: Path, cal=None, grid=()) -> dict:
    """factorized_v3.model_distances: factorized -> d_F, d_P (and calibrated d_F with ``cal`` = (c, c_LS); d_F(c) for the
    c of ``grid``, exploratory); dual -> z_F and u; otherwise z."""
    import torch
    args = torch.load(ckpt, map_location="cpu", weights_only=False)["args"]
    head = args.get("head", "embed")
    if head in ("factorized", "factorized2"):
        if args.get("dist_npz"):
            side = json.loads(Path(args["dist_npz"]).with_suffix(".json").read_text())
            dpu = float(side.get("dp_per_unit", side.get("dP_per_unit"))) / float(args.get("gt_scale", 1.0))
        else:       # stream without --dist_npz (open-only variant): --stream-gt-mm, as eval_factorized.dp_from_args
            dpu = float(args.get("stream_gt_mm") or 0.0)
            if not (args.get("stream") and args.get("stream_gt") == "sr" and dpu > 0):
                raise SystemExit("checkpoint without --dist_npz nor --stream-gt-mm: unit of d_P unknown")
        S = np.exp(Z[:, 0])
        dP = np.linalg.norm(Z[i, 1:] - Z[j, 1:], axis=1) * dpu
        out = {"form": np.sqrt((S[i] - S[j]) ** 2 + S[i] * S[j] * dP ** 2), "shape": dP}
        if cal is not None:
            for k, c in zip(("form_cal", "form_cal_ls"), cal):
                out[k] = np.sqrt((S[i] - S[j]) ** 2 + S[i] * S[j] * (c * dP) ** 2)
        for c in grid:
            out[f"form_at_c{c:.3f}"] = np.sqrt((S[i] - S[j]) ** 2 + S[i] * S[j] * (c * dP) ** 2)
        return out
    if head == "dual":
        L = Z.shape[1] // 2
        return {"zf": np.linalg.norm(Z[i, :L] - Z[j, :L], axis=1), "u": np.linalg.norm(Z[i, L:] - Z[j, L:], axis=1)}
    return {"z": np.linalg.norm(Z[i] - Z[j], axis=1)}


VIEWS = {"hifi3d": ("hifi", "nocrop_cross"), "faceverse": ("fv", "mesh_pair_nocrop"), "facescape": ("devfs", "nocrop_cross"),
         "famos": ("famos", "scan gallery -> scan")}
BASELINES = {"mm_rigid_icp_chamfer": "ICP + Chamfer in mm", "mm_nicp_template": "NICP on template in mm",
             "est_cs": "estimated size", "oracle_size": "oracle size", "cs_nicp_p2tri": "NICP per pair (cs)",
             "cs_rigid_icp_chamfer": "ICP + Chamfer (cs)", "comp_oracle": "oracle size + ICP cs cal.",
             "comp_est": "estimated size + ICP cs cal.", "comp_est_nicp": "estimated size + NICP cs cal.",
             "comp_oracle_raw": "oracle size + ICP cs (em. 4, uncalibrated)",
             "comp_est_raw": "estimated size + ICP cs (em. 4, uncalibrated)", "scale_e108": "e108"}
GTS = ("fr", "sr")
# exploratory (amendment 5, sec. 3): grid of c, models, references of the deltas
C_GRID = (0.2, 0.3, 0.405, 0.5, 0.75, 1.0)
EXPLORE = ("factorized_s1234", "factorized_s2345", "factorizedc3m_e205")
EXPLORE_BL = ("mm_rigid_icp_chamfer", "cs_nicp_p2tri", "comp_est")
# dual rule (amendment 4, sec. 5): (domain, gt, measure, dual column, reference column) per seed
DUAL_RULE = (("hifi3d", "fr", "rho", "zf", "ctrlfr_s{s}|z"), ("hifi3d", "sr", "rho", "u", "factorized_s{s}|shape"),
             ("hifi3d", "fr", "partial", "zf", "factorized_s{s}|form_cal"),
             ("facescape", "fr", "rho", "zf", "factorized_s{s}|form_cal"),
             ("facescape", "sr", "rho", "u", "factorized_s{s}|shape"))
_J: dict = {}


def form_of(S: np.ndarray, Sg: np.ndarray, dP: np.ndarray) -> np.ndarray:
    """d_F for a matrix (rows S, columns Sg) of d_P."""
    return np.sqrt((S[:, None] - Sg[None, :]) ** 2 + S[:, None] * Sg[None, :] * dP ** 2)


def compositions(D: dict, S_or, Sg_or, S_est, Sg_est, cs_ref: float) -> None:
    """Compositions in D: uncalibrated (amendment 4, ``*_raw``) and calibrated with held-out k (amendment 5;
    absent if factorized_calibration_bl.csv is missing). Rows S, columns Sg."""
    dP = D["cs_rigid_icp_chamfer"] / cs_ref
    D["comp_oracle_raw"], D["comp_est_raw"] = form_of(S_or, Sg_or, dP), form_of(S_est, Sg_est, dP)
    k = calibration_bl()
    if "icp_cs" in k:
        D["comp_oracle"], D["comp_est"] = form_of(S_or, Sg_or, k["icp_cs"] * dP), form_of(S_est, Sg_est, k["icp_cs"] * dP)
    if "nicp_cs" in k and "cs_nicp_p2tri" in D:
        D["comp_est_nicp"] = form_of(S_est, Sg_est, k["nicp_cs"] * D["cs_nicp_p2tri"] / cs_ref)


def oracle_S(gt_set: str) -> dict:
    """{GT id: S of FR (mm)}: the same file checked by blmm_eval.oracle_scalars."""
    with np.load(be.EVAL_GT / f"{gt_set}_centroid_size.npz") as z:
        return dict(zip([str(s) for s in z["names"]], z["S"].astype(np.float64)))


def rows_for(view: str):
    """Rows of the primary group with the columns of the baselines, of the compositions and of the GTs (as
    blmm_eval.frames_for, kept topologies)."""
    if view == "hifi3d":
        fr = be.e12m.hifi_frames()[0]
        base_df = fr["all_cross"][0]
    elif view == "faceverse":
        fr = be.e12m.fv_frames()
        base_df = fr["mesh_pair_nocrop"][0]
    else:
        fr = be.e12m.fs_frames()
        base_df = fr["all_cross"][0]
    group = VIEWS[view][1]
    idx = be.zes.Index(be.blmm.subjects(view))
    pub = [m for m in list(be.PUBLISHED) + list(be.REFS) if m in base_df]
    D, _ = be.view_distances(view, idx, set(pub))
    orc = oracle_S(blmm.VIEWS[view]["gt"])
    sc = blmm.scalars_of(view)
    S_or = np.asarray([orc[s] for s, _ in idx.keys])
    S_est = np.asarray([sc[blmm.rel(blmm.mesh_path(view, s, t))]["cs"] for s, t in idx.keys])
    compositions(D, S_or, S_or, S_est, S_est, blmm.params()["domains"][blmm.VIEWS[view]["domain"]]["cs_ref"])
    df = be.add_gts(be.add_columns(base_df, D, idx), be.GT_SET[view])
    df = df.rename(columns={k: f"{v[0]}_{v[1]}" for k, v in be.PUBLISHED.items() if k in df})
    df = df[df["topology_a"].ne("crop") & df["topology_b"].ne("crop")].reset_index(drop=True)
    if len(df) != len(fr[group][0]):
        raise SystemExit(f"{view}: {len(df)} rows instead of the {len(fr[group][0])} of E12")
    return df, idx, fr[group][2]


def model_columns(view: str, idx) -> dict:
    """{column: D (n, n) on the keys of idx} for each arm and seed (and C3M), last checkpoint."""
    dom = VIEWS[view][0]
    cal = calibration()
    out = {}
    for pre, v, e in MODELS:
        p = embeddings(dom, v, e)
        if p is None:
            continue
        with np.load(p, allow_pickle=True) as z:
            Z = np.asarray(z["Z"], np.float64)
            keys = list(zip([str(x) for x in z["subjects"]], [str(x) for x in z["topologies"]]))
            ckpt = Path(str(z["checkpoint"]))
        pos = {k: r for r, k in enumerate(keys)}
        Z = Z[[pos[k] for k in idx.keys]]
        n = len(Z)
        i, j = (a.ravel() for a in np.meshgrid(np.arange(n), np.arange(n), indexing="ij"))
        grid = C_GRID if view == "hifi3d" and pre in EXPLORE else ()
        for k, d in distances(Z, i, j, ckpt, cal.get(pre), grid).items():
            out[f"{pre}|{k}"] = d.reshape(n, n)
    return out


# ------------------------------------------------------------------------------------------ FaMoS TEST

def famos_frame(n_boot: int):
    """(columns {method: x}, gt {fr, sr}, sa, sb, counts, checks) of the block scan gallery -> scan of
    blmm_eval.famos (rows, gallery and replicates copied from there), with the columns of the arms from the cached latents."""
    import famos_common as fc
    import famos_eval as fe
    rows = blmm.famos_manifest()
    names = [r["name"] for r in rows]
    kind = np.asarray([r["kind"] for r in rows])
    role = np.asarray([r["role"] for r in rows])
    with np.load(fc.VIEW_DIR / "gt_matrix.npz") as z:
        gt_names = [str(x) for x in z["names"]]
    s2i = {s: k for k, s in enumerate(gt_names)}
    subj = np.asarray([s2i[r["view_id"]] for r in rows])
    gal = {}
    for k in ("scan", "reg"):
        g = np.flatnonzero((kind == k) & (role == "gallery"))
        gal[k] = g[np.argsort(subj[g])]
    gal_all = np.concatenate([gal["scan"], gal["reg"]])
    col = {k: {int(i): j for j, i in enumerate(gal_all) if kind[i] == k} for k in ("scan", "reg")}
    gc = np.asarray([col["scan"][int(i)] for i in gal["scan"]])
    D = {}
    for mode, metrics in (("mm", ("rigid_icp_chamfer",)), ("cs", ("rigid_icp_chamfer", "nicp_p2tri"))):
        parts = sorted((blmm.OUT_ROOT / "famos" / mode).glob("*_*of*.npz"))
        for step, mets in blmm.METRICS.items():
            ps = [p for p in parts if p.name.startswith(f"{step}_")]
            for m in mets:
                if m not in metrics:
                    continue
                M = np.full((len(rows), len(gal_all)), np.nan)
                for p in ps:
                    with np.load(p) as z:
                        if [str(x) for x in z["gallery"]] != [names[i] for i in gal_all]:
                            raise SystemExit(f"{p}: different gallery")
                        M[z["rows"]] = z[m]
                D[f"{mode}_{m}"] = M
    sc = blmm.scalars_of("famos")
    S_est = np.asarray([sc[blmm.rel(blmm.VIEWS["famos"]["dir"] / f"{n}.npz")]["cs"] for n in names])
    orc = oracle_S("famos_test")
    S_or = np.asarray([orc[gt_names[s]] for s in subj])
    D["est_cs"] = np.abs(np.log(S_est)[:, None] - np.log(S_est)[None, gal_all])
    D["oracle_size"] = np.abs(np.log(S_or)[:, None] - np.log(S_or)[None, gal_all])
    compositions(D, S_or, S_or[gal_all], S_est, S_est[gal_all], blmm.params()["domains"]["famos"]["cs_ref"])
    cal = calibration()
    checks = []
    for pre, v, e in MODELS:
        tag = f"v3{v}e{e}"
        lat, res = FAMOS_SRC.get(tag, (FAMOS_LAT / f"latent_{tag}full_test_view.npz", EVAL / "famos" / tag / "results.json"))
        if not (lat.exists() and res.exists()):
            continue
        with np.load(lat) as z:
            Z = np.stack([np.asarray(z[n], np.float64) for n in names])
        ii, jj = np.repeat(np.arange(len(Z)), len(gal_all)), np.tile(gal_all, len(Z))
        for k, d in distances(Z, ii, jj, Path(json.loads(res.read_text())["checkpoint"]), cal.get(pre)).items():
            D[f"{pre}|{k}"] = d.reshape(len(Z), len(gal_all))
        checks.append((pre, tag, res.parent))
    q_idx = np.flatnonzero((kind == "scan") & (role == "gallery"))
    qa = np.repeat(q_idx, len(gt_names))
    gb = np.tile(np.arange(len(gt_names)), len(q_idx))
    sa, sb = subj[qa], gb
    keep = (sa != sb) & (sa < sb)
    qa, gb, sa, sb = qa[keep], gb[keep], sa[keep], sb[keep]
    G = {}
    for g in GTS:
        Dg, pos = be.zsum.load_gt(be.EVAL_GT / f"famos_test_{g}.npz")
        G[g] = Dg[np.ix_([pos[s] for s in gt_names], [pos[s] for s in gt_names])][sa, sb]
    cols = {m: M[qa, gc[gb]] for m, M in D.items()}
    counts = [np.ones(len(gt_names), dtype=np.int64)] + list(fe.bootstrap_counts(len(gt_names), n_boot, 1234))
    # check: raw d_F / z against graded.csv of eval_famos_v3 (same rows, point estimate)
    from scipy.stats import spearmanr
    ctrl = []
    for pre, tag, rdir in checks:
        k = f"{pre}|{'form' if f'{pre}|form' in cols else ('zf' if f'{pre}|zf' in cols else 'z')}"
        ref = {r["method"]: r for r in csv.DictReader(open(rdir / "graded.csv"))
               if r["block"] == "scan gallery -> scan" and r["gt"] == "fr"}
        name = f"{tag}full" + {"form": "_form", "zf": "_zf", "z": ""}[k.split("|")[1]]
        if name in ref:
            ctrl.append((k, abs(spearmanr(cols[k], G["fr"]).correlation - float(ref[name]["spearman"]))))
    return cols, G, sa, sb, counts, ctrl


# ----------------------------------------------------------------------------------------- replicates

def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a - a.mean(), b - b.mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / den) if den > 0 else float("nan")


def _rep(k: int) -> dict:
    from scipy.stats import rankdata
    J = _J
    c = J["counts"][k]
    wt = c[J["sa"]].astype(np.int64) * c[J["sb"]]
    keep = wt > 0
    w = wt[keep]

    def rep(x):
        return np.repeat(x[keep], w)

    ro = rankdata(rep(J["cols"]["oracle_size"]))
    Q, _ = np.linalg.qr(np.c_[np.ones_like(ro), ro, ro * ro])

    def resid(r):
        e = r - Q @ (Q.T @ r)
        return e if np.linalg.norm(e) > 1e-9 * np.linalg.norm(r - r.mean()) else np.zeros_like(e) * np.nan

    low = rep(J["low"])
    rg = {g: rankdata(rep(J["cols"][f"gt_{g}"])) for g in GTS}
    eg = resid(rg["fr"])
    gq = rankdata(rep(J["cols"]["gt_fr"])[low])
    out = {}
    for m in J["methods"]:
        x = rep(J["cols"][m])
        r = rankdata(x)
        for g in GTS:
            out[(g, "rho", m)] = _pearson(r, rg[g])
        out[("fr", "partial", m)] = _pearson(resid(r), eg)
        out[("fr", "q20", m)] = _pearson(rankdata(x[low]), gq)
    return out


def summarize(V: dict, view: str, M: list, bl: list, n_rows: int, seed: int) -> list[dict]:
    """Rows of the csv: value of each method (baseline "-"), deltas arms - baselines, deltas of the dual rule."""
    recs = []

    def rec(g, kind, m, ref, label):
        a = V[(g, kind, m)]
        d = a - V[(g, kind, ref)] if ref else a
        b = d[1:][np.isfinite(d[1:])]
        if not len(b):
            return
        lo, hi = np.percentile(b, [2.5, 97.5])
        alo, ahi = np.percentile(a[1:][np.isfinite(a[1:])], [2.5, 97.5]) if np.isfinite(a[1:]).any() else (np.nan,) * 2
        arm, _, dist = m.partition("|")
        recs.append({"domain": view, "group": VIEWS[view][1], "gt": g, "kind": kind, "arm": arm if dist else "baseline",
                     "distance": dist or BASELINES[m], "baseline": label, "arm_point": a[0],
                     "arm_ci_low": alo, "arm_ci_high": ahi,
                     "baseline_point": V[(g, kind, ref)][0] if ref else np.nan, "delta": d[0], "ci_low": lo,
                     "ci_high": hi, "p_le0": float((b <= 0).mean()), "n_rows": n_rows, "seed": int(seed)})

    for (g, kind, m) in V:
        rec(g, kind, m, None, "-")
        if m in M:
            for b in bl:
                rec(g, kind, m, b, BASELINES[b])
    for s in SEEDS:
        for dom, g, kind, a, ref in DUAL_RULE:
            m, r = f"dual_s{s}|{a}", ref.format(s=s)
            if dom == view and (g, kind, m) in V and (g, kind, r) in V:
                rec(g, kind, m, r, f"braccio {r}")
    return recs


def dual_dpu(ckpt: Path) -> float:
    """dp_per_unit of u for dual (eval_factorized.dp_from_ckpt, copied): shape GT of --dist-npz-shape x
    --gt-scale-shape."""
    import torch
    args = torch.load(ckpt, map_location="cpu", weights_only=False)["args"]
    side = json.loads(Path(args["dist_npz_shape"]).with_suffix(".json").read_text())
    return float(side.get("dp_per_unit", side.get("dP_per_unit"))) / float(args.get("gt_scale_shape", 1.0))


def test_scale(view: str, cols: dict, mask: np.ndarray, M: list) -> list[dict]:
    """Amendment 5, sec. 3 (iii): "ideal" c and k on the test, median(d_P GT) / median(d_P of the method) on the rows
    of the mask (d_P GT = GT-SR x dP_per_unit of its json; d_P of dual = ||u|| x dual_dpu, as c in
    fact_calib.calib_one). Information, not a parameter."""
    dpu = float(json.loads((be.EVAL_GT / f"{be.GT_SET[view]}_sr.json").read_text())["dP_per_unit"])
    t = np.median(cols["gt_sr"][mask] * dpu)
    cs_ref = blmm.params()["domains"][blmm.VIEWS[view]["domain"]]["cs_ref"]
    emb = {pre: embeddings(VIEWS[view][0], v, e) for pre, v, e in MODELS}
    dp = {}
    for m in M:
        pre, _, d = m.partition("|")
        if d == "shape":
            dp[f"{pre} {d}"] = cols[m][mask]
        elif d == "u":
            with np.load(emb[pre], allow_pickle=True) as z:
                dp[f"{pre} {d}"] = cols[m][mask] * dual_dpu(Path(str(z["checkpoint"])))
    dp.update({b: cols[b][mask] / cs_ref for b in ("cs_rigid_icp_chamfer", "cs_nicp_p2tri") if b in cols})
    return [{"domain": view, "method": k, "median_dP_gt": float(t), "median_dP_method": float(np.median(v)),
             "scale_test": float(t / np.median(v)), "n_rows": int(mask.sum())} for k, v in dp.items()]


def main() -> None:
    global _J
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args()
    recs, controls, explore, ctest = [], [], [], []
    for view in VIEWS:
        if view == "famos":
            cols, G, sa, sb, counts, ctrl = famos_frame(a.n_boot)
            M = [m for m in cols if "|" in m]
            seed = 1234
            controls += [f"famos {k}: |rho - graded.csv| = {d:.1e}" for k, d in ctrl]
            cols.update({f"gt_{g}": G[g] for g in GTS})
        else:
            df, idx, seed = rows_for(view)
            Mc = model_columns(view, idx)
            df = be.add_columns(df, Mc, idx)
            M = [m for m in Mc if "|form_at_c" not in m]
            cols = {m: df[m].to_numpy(np.float64) for m in list(Mc) + [b for b in BASELINES if b in df]}
            cols.update({f"gt_{g}": df[f"gt_{g}"].to_numpy(np.float64) for g in GTS})
            subjects = np.array(sorted(set(df["subject_a"]) | set(df["subject_b"])))
            s2i = {s: i for i, s in enumerate(subjects)}
            sa, sb = df["subject_a"].map(s2i).to_numpy(), df["subject_b"].map(s2i).to_numpy()
            rng = np.random.default_rng(seed)
            counts = [np.ones(len(subjects), dtype=np.int64)] + \
                [np.bincount(rng.integers(0, len(subjects), len(subjects)), minlength=len(subjects)) for _ in range(a.n_boot)]
        if not M:
            print(f"[paired] {view}: no column of the arms", flush=True)
            continue
        bl = [b for b in BASELINES if b in cols]
        X = [m for m in cols if "|form_at_c" in m]          # exploratory: out of factorized_paired.csv
        mask = (sa != sb) & np.all([np.isfinite(v) for v in cols.values()], axis=0)
        o = cols["oracle_size"]
        _J = {"counts": counts, "sa": sa[mask], "sb": sb[mask], "cols": {k: v[mask] for k, v in cols.items()},
              "methods": M + X + bl, "low": o[mask] <= np.quantile(o[mask], 0.2)}
        with mp.get_context("fork").Pool(a.workers) as pool:
            reps = pool.map(_rep, range(len(counts)), chunksize=4)
        V = {key: np.array([r[key] for r in reps]) for key in reps[0]}
        recs += summarize({k: v for k, v in V.items() if k[2] not in X}, view, M, bl, int(mask.sum()), seed)
        if X:
            xb = [b for b in EXPLORE_BL if b in cols]
            explore += [r for r in summarize({k: v for k, v in V.items() if k[2] in X or k[2] in xb}, view, X, xb,
                                             int(mask.sum()), seed) if r["arm"] != "baseline"]
        if view in ("hifi3d", "facescape"):
            ctest += test_scale(view, cols, mask, M)
        print(f"[paired] {view}: {len(M)} columns of the arms, {len(bl)} baselines, {int(mask.sum())} rows", flush=True)
    out = EV / "factorized_paired.csv"
    pd.DataFrame(recs).to_csv(out, index=False)
    (EV / "factorized_paired_controls.json").write_text(json.dumps(controls, indent=1) + "\n")
    pd.DataFrame(explore).to_csv(EV / "factorized_explore.csv", index=False)
    pd.DataFrame(ctest).to_csv(EV / "factorized_calibration_test.csv", index=False)
    for r in ctest:
        print(f"[paired] test scale {r['domain']} {r['method']}: {r['scale_test']:.3f}", flush=True)
    print("\n".join(controls), flush=True)
    print(f"[paired] {len(recs)} rows -> {out}", flush=True)


if __name__ == "__main__":
    main()
