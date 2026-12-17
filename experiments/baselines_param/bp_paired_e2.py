#!/usr/bin/env python3
"""Amendment 2 (POST HOC): paired deltas of B on all_cross, of the composition shape B + size B and of B with the
sigma of the sensitivity analysis (PROTOCOL_amendment_2.md, sect. 1, 2, 4); cost tables (sect. 3).

    v3_work/unified_gt/run.sh experiments/baselines_param/bp_paired_e2.py --workers 32
    (bp.sbatch, step paired_e2; after bp_e2.py crop / heldout / pilot / time / sens and bp_cost.py; READS THE test GTs)

``fact_paired.py`` is imported read-only (through ``bp_paired``): replicates ``_rep``, summary ``summarize``,
columns of the arms ``model_columns``, oracle size ``oracle_S``.

all_cross (sect. 1): ``all_cross`` rows of E12 for HIFI3D and FaceScape (``hifi_frames`` / ``fs_frames``, seed of the
group), for FaceVerse (with expressions and neutral) the ``pair_metrics`` of the ``fv_frames`` stage without the crop
filter, seed ``stable_seed(1234, "expr_sec", "scale_e108@bfm", "all_cross", ...)``; GT with ``be.add_gts``. Columns
``<model>_vb_{coef,fr,sr}`` on the 600 meshes (``fit_e1.npz`` + ``fit_e2_crop.npz``), arms from the 600 keys, oracle
size. Also the subset of the rows with the crop on at least one side (descriptive).

Primary groups (sect. 2 and 4): ``bp_paired.frame`` with the columns of amendment 1 and, in addition (``bp_paired.EXTRA``),
``<model>_vb_comp`` (composition with k from ``calib_e2/k.json``) and ``<model>_vbs_{coef,fr,sr}`` (if
``fit_e2_sens.npz`` exists). Checks: rows of ``paired_e1.csv`` reproduced; 600 matrices of B = ``fit_e1.npz`` without crop;
keys and GT of all_cross without crop = ``fact_paired.rows_for``; formula with the GTs (oracle S, GT d_P) against FR;
rho of B on the original - original pairs. Outputs ``paired_e2.csv``, ``spearman_e2.csv``, ``controls_e2.json`` and the
sections of amendment 2 at the end of ``results.md`` (``results_e2``, called by ``bp_paired.write_results``).
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np
import pandas as pd

import bp_paired as bpp

fp, be, blmm, bp = bpp.fp, bpp.be, bpp.blmm, bpp.bp
REPO = bpp.REPO
OUT = bp.OUT_ROOT
VB = [f"{m}_vb_{d}" for m in bp.MODELS for d in ("coef", "fr", "sr")]
COMP = [f"{m}_vb_comp" for m in bp.MODELS]
SENS = [f"{m}_vbs_{d}" for m in bp.MODELS for d in ("coef", "fr", "sr")]
FV_STAGE = REPO / "experiments/runs/ws_faceverse_expr/data_736f96956a/scale_e108_flip_topology"   # methods.fv_frames
LABEL = dict(bpp.LABEL)
LABEL.update({f"{m}_vb_comp": f"{bpp._MN[m]} vB, composition S_B + k d_P" for m in bp.MODELS})
LABEL.update({f"{m}_vbs_{d}": f"{bpp._MN[m]} vB sigma sens., {bpp._DN[d]}" for m in bp.MODELS for d in bpp._DN})
FR_ARMS = ("factorized_s1234|form_cal", "factorized_s2345|form_cal", "ctrlfr_s1234|z", "ctrlfr_s2345|z")
SR_ARMS = ("factorized_s1234|shape", "factorized_s2345|shape", "ctrlfr_s1234|z", "ctrlfr_s2345|z")


def k_values() -> dict:
    return {m: float(v["k_median"]) for m, v in json.loads((OUT / "calib_e2" / "k.json").read_text()).items()}


def fit_context(view: str, name: str) -> dict:
    with np.load(bp.out_dir(view, name) / "fit.npz") as z:
        return bp.context(view, name, np.asarray(z["region_vertices"]))


# ------------------------------------------------------------------------------------- new columns

def extra_matrices(view: str, keys: list) -> dict:
    """``bp_paired.EXTRA``: composition (sect. 2) and B of the sensitivity analysis (sect. 4) on the keys of ``fit.npz``."""
    out, K = {}, k_values()
    for m in bp.MODELS:
        root = bp.out_dir(view, m)
        with np.load(root / "fit_e1.npz") as z:
            if list(zip([str(s) for s in z["subjects"]], [str(t) for t in z["topologies"]])) != keys:
                raise SystemExit(f"{view} {m}: fit_e1.npz in a different order")
            beta, Dsr = np.asarray(z["vb_beta"]), np.asarray(z["D_vb_sr"])
        ctx = fit_context(view, m)
        if m in K:
            out[f"{m}_vb_comp"] = bp.composition(bp.identity_sizes(beta, ctx), Dsr, ctx, K[m])
        if (root / "fit_e2_sens.npz").exists():
            with np.load(root / "fit_e2_sens.npz") as z:
                if list(zip([str(s) for s in z["subjects"]], [str(t) for t in z["topologies"]])) != keys:
                    raise SystemExit(f"{view} {m}: fit_e2_sens.npz in a different order")
                out.update({f"{m}_vbs_{d}": np.asarray(z[f"D_vbs_{d}"], np.float64) for d in ("coef", "fr", "sr")})
    return out


def vb600(view: str, idx) -> tuple[dict, dict]:
    """({column: D (600, 600)} of B on the keys of ``idx``, deviation from the D of fit_e1.npz on the pairs without crop)."""
    out, ctrl = {}, {}
    for m in bp.MODELS:
        root = bp.out_dir(view, m)
        ctx = fit_context(view, m)
        beta = np.full((len(idx.keys), ctx["k_id"]), np.nan)
        D1 = {}
        for name in ("fit_e1.npz", "fit_e2_crop.npz"):
            with np.load(root / name) as z:
                pos = np.asarray([idx.pos[(str(s), str(t))] for s, t in zip(z["subjects"], z["topologies"])])
                beta[pos] = np.asarray(z["vb_beta"])
                if name == "fit_e1.npz":
                    D1 = {d: (pos, np.asarray(z[f"D_vb_{d}"])) for d in ("coef", "fr", "sr")}
        D = bp.mesh_distances(beta, ctx)
        for d, M in D.items():
            out[f"{m}_vb_{d}"] = M
            pos, ref = D1[d]
            dd = np.abs(M[np.ix_(pos, pos)] - ref)
            ctrl[f"{m}_vb_{d}"] = float(np.nanmax(dd))
    return out, ctrl


# ------------------------------------------------------------------------------------------ all_cross

def all_cross_rows(view: str):
    """(df with GT and oracle size, idx, seed) of the all_cross group (sect. 1)."""
    src = "faceverse" if view == "faceverse_neutral" else view
    if src == "hifi3d":
        fr = be.e12m.hifi_frames()[0]
        df, seed = fr["all_cross"][0], int(fr["all_cross"][2])
    elif src == "facescape":
        fr = be.e12m.fs_frames()
        df, seed = fr["all_cross"][0], int(fr["all_cross"][2])
    else:
        pm = be.base.read_pair_metrics(FV_STAGE / be.zsum.STAGE)
        df = pm.assign(subject_a=pm["subject_a"].astype(str), subject_b=pm["subject_b"].astype(str))
        seed = int(be.base.stable_seed(1234, "expr_sec", "scale_e108@bfm", "all_cross", "latent_distance", "raw_chamfer"))
    df = df[be.zsum.PAIR_KEYS + ["gt_distance"]].assign(subject_a=lambda d: d["subject_a"].astype(str),
                                                         subject_b=lambda d: d["subject_b"].astype(str))
    idx = be.zes.Index(blmm.subjects(src))
    orc = fp.oracle_S(blmm.VIEWS[src]["gt"])
    D = {"oracle_size": be.log_abs([orc[s] for s, _ in idx.keys])}
    df = be.add_gts(be.add_columns(df, D, idx), be.GT_SET[src]).reset_index(drop=True)
    return df, idx, seed


def check_rows(view: str, df: pd.DataFrame) -> dict:
    """Check 2: crop removed, keys and GT = ``fact_paired.rows_for`` of the view."""
    ref, _, _ = fp.rows_for("faceverse" if view == "faceverse_neutral" else view)
    nc = df[df["topology_a"].ne("crop") & df["topology_b"].ne("crop")]
    key = ["subject_a", "topology_a", "subject_b", "topology_b"]
    a = nc[key + ["gt_fr", "gt_sr"]].astype({"subject_a": str, "subject_b": str}).sort_values(key).reset_index(drop=True)
    b = ref[key + ["gt_fr", "gt_sr"]].astype({"subject_a": str, "subject_b": str}).sort_values(key).reset_index(drop=True)
    same = len(a) == len(b) and bool((a[key].to_numpy() == b[key].to_numpy()).all())
    return {"rows_nocrop": int(len(a)), "rows_fact_paired": int(len(b)), "keys_equal": same,
            "max_abs_diff_gt": float(max(np.abs(a[g] - b[g]).max() for g in ("gt_fr", "gt_sr"))) if same else None}


def bootstrap(view: str, group: str, cols: dict, sa, sb, mask, M: list, seed: int, n_boot: int, workers: int,
              n_subj: int) -> list:
    rng = np.random.default_rng(seed)
    counts = [np.ones(n_subj, dtype=np.int64)] + \
        [np.bincount(rng.integers(0, n_subj, n_subj), minlength=n_subj) for _ in range(n_boot)]
    o = cols["oracle_size"]
    fp._J = {"counts": counts, "sa": sa[mask], "sb": sb[mask], "cols": {k: v[mask] for k, v in cols.items()},
             "methods": M + ["oracle_size"] + VB, "low": o[mask] <= np.quantile(o[mask], 0.2)}
    with mp.get_context("fork").Pool(workers) as pool:
        reps = pool.map(fp._rep, range(len(counts)), chunksize=4)
    V = {key: np.array([r[key] for r in reps]) for key in reps[0]}
    recs = fp.summarize(V, view, M, VB, int(mask.sum()), seed)
    for r in recs:
        r["group"] = group
    return recs


def run_all_cross(view: str, n_boot: int, workers: int) -> tuple[list, dict]:
    df, idx, seed = all_cross_rows(view)
    info = {"seed": seed, "rows": int(len(df)), "check_rows": check_rows(view, df)}
    Mc = fp.model_columns(view, idx)
    D, info["vb600_vs_fit_e1"] = vb600(view, idx)
    df = be.add_columns(df, {**Mc, **D}, idx)
    M = [m for m in Mc if "|form_at_c" not in m]
    cols = {m: df[m].to_numpy(np.float64) for m in M + ["oracle_size"] + VB}
    cols.update({f"gt_{g}": df[f"gt_{g}"].to_numpy(np.float64) for g in fp.GTS})
    subjects = np.array(sorted(set(df["subject_a"]) | set(df["subject_b"])))
    s2i = {s: i for i, s in enumerate(subjects)}
    sa, sb = df["subject_a"].map(s2i).to_numpy(), df["subject_b"].map(s2i).to_numpy()
    mask = (sa != sb) & np.all([np.isfinite(v) for v in cols.values()], axis=0)
    crop = (df["topology_a"].eq("crop") | df["topology_b"].eq("crop")).to_numpy()
    info.update(rows_mask=int(mask.sum()), rows_mask_crop=int((mask & crop).sum()),
                nan_rows_by_column={c: int((~np.isfinite(cols[c])).sum()) for c in VB})
    recs = bootstrap(view, "all_cross", cols, sa, sb, mask, M, seed, n_boot, workers, len(subjects))
    recs += bootstrap(view, "all_cross, rows with crop", cols, sa, sb, mask & crop, M, seed, n_boot, workers,
                      len(subjects))
    print(f"[bp-e2-paired] {view} all_cross: {int(mask.sum())} rows ({int((mask & crop).sum())} with crop), seed {seed}; "
          f"row check {info['check_rows']}; B 600 against fit_e1 {max(info['vb600_vs_fit_e1'].values()):.1e}",
          flush=True)
    return recs, info


# ------------------------------------------------------------------------------------------ checks

def gt_controls() -> dict:
    """Check 4 (formula with the GTs, subject pairs) and rho of B on the original - original pairs; for the reading
    of sect. 5: CV of the oracle size S over the subjects and Spearman between GT FR and SR on the subject pairs (on the
    rows of the primary groups it is the same value: every subject pair appears there the same number of times)."""
    from scipy.stats import spearmanr
    out = {}
    for view in bpp.VIEW_ORDER:
        src = "faceverse" if view == "faceverse_neutral" else view
        gset = blmm.VIEWS[src]["gt"]
        G = {g: be.zsum.load_gt(be.EVAL_GT / f"{gset}_{g}.npz") for g in fp.GTS}
        dpu = float(json.loads((be.EVAL_GT / f"{gset}_sr.json").read_text())["dP_per_unit"])
        orc = fp.oracle_S(gset)
        if view == "famos":
            with np.load(blmm.DATASETS / "FAMOS" / "test_view" / "gt_matrix.npz") as z:
                subj = [str(x) for x in z["names"]]
        else:
            subj = sorted(blmm.subjects(src))
        i, j = np.triu_indices(len(subj), 1)
        gt = {g: G[g][0][np.ix_([G[g][1][s] for s in subj], [G[g][1][s] for s in subj])][i, j] for g in fp.GTS}
        S = np.asarray([orc[s] for s in subj])
        comp = np.sqrt((S[i] - S[j]) ** 2 + S[i] * S[j] * (gt["sr"] * dpu) ** 2)
        rec = {"formula_gt_rho_fr": float(spearmanr(comp, gt["fr"]).correlation), "n_subject_pairs": int(len(i)),
               "S_cv": float(S.std() / S.mean()), "rho_fr_sr_gt": float(spearmanr(gt["fr"], gt["sr"]).correlation)}
        if view != "famos":
            for m in bp.MODELS:
                with np.load(bp.out_dir(view, m) / "fit_e1.npz") as z:
                    pos = {(str(s), str(t)): k for k, (s, t) in enumerate(zip(z["subjects"], z["topologies"]))}
                    o = np.asarray([pos[(s, "original")] for s in subj])
                    for d in ("coef", "fr", "sr"):
                        x = np.asarray(z[f"D_vb_{d}"])[np.ix_(o, o)][i, j]
                        for g in fp.GTS:
                            rec[f"orig_orig_{m}_vb_{d}_{g}"] = float(spearmanr(x, gt[g]).correlation)
        out[view] = rec
    return out


def crop_shift() -> dict:
    """Diagnostics added AFTER the all_cross numbers (not foreseen by the protocol): how much the crop shifts the
    embeddings of the arms relative to the 5 topologies without crop of the same subject. factorized: mean shift of
    log S (crop - mean of those without crop) against the standard deviation across subjects of mean log S; for all:
    mean distance crop -> without crop of the same subject, between without-crop meshes of the same subject, and median between
    different subjects (original), in the distance of the arm (d_P = ||u||, ctrlfr ||z||; units of the embedding)."""
    out = {}
    nocrop = [t for t in blmm.TOPOLOGIES if t != "crop"]
    for view in bp.CROP_VIEWS:
        out[view] = {}
        for pre, v, e in fp.MODELS:
            if pre not in ("factorized_s1234", "factorized_s2345", "ctrlfr_s1234", "ctrlfr_s2345"):
                continue
            path = fp.embeddings(fp.VIEWS[view][0], v, e)
            with np.load(path, allow_pickle=True) as z:
                Z = np.asarray(z["Z"], np.float64)
                pos = {(str(a), str(b)): k for k, (a, b) in enumerate(zip(z["subjects"], z["topologies"]))}
            subj = sorted({a for a, _ in pos})
            X = Z[:, 1:] if pre.startswith("factorized") else Z
            same_c = [np.linalg.norm(X[pos[(s, "crop")]] - X[pos[(s, t)]]) for s in subj for t in nocrop]
            same_n = [np.linalg.norm(X[pos[(s, a)]] - X[pos[(s, b)]]) for s in subj
                      for k, a in enumerate(nocrop) for b in nocrop[k + 1:]]
            O = X[[pos[(s, "original")] for s in subj]]
            diff = np.linalg.norm(O[:, None] - O[None], axis=-1)[np.triu_indices(len(subj), 1)]
            r = {"same_subject_crop_vs_nocrop": float(np.mean(same_c)), "same_subject_nocrop": float(np.mean(same_n)),
                 "different_subjects_original_median": float(np.median(diff))}
            if pre.startswith("factorized"):
                ls = np.asarray([[Z[pos[(s, t)], 0] for t in nocrop] for s in subj]).mean(1)
                lc = np.asarray([Z[pos[(s, "crop")], 0] for s in subj])
                r.update(dlogS_crop_mean=float((lc - ls).mean()), dlogS_crop_sd=float((lc - ls).std()),
                         logS_sd_between_subjects=float(ls.std()))
            out[view][pre] = r
    return out


def controls_e1_rows(P: pd.DataFrame) -> dict:
    """Check 3: the rows of ``paired_e1.csv`` (arms, original columns and those of amendment 1) reproduced."""
    ref = pd.read_csv(OUT / "paired_e1.csv")
    key = ["domain", "gt", "kind", "arm", "distance", "baseline"]
    j = P.merge(ref, on=key, suffixes=("", "_ref"))
    num = ["arm_point", "delta", "ci_low", "ci_high", "p_le0"]
    return {"reference": "paired_e1.csv", "n_reference": int(len(ref)), "n_matched": int(len(j)),
            "max_abs_diff": {c: float((j[c] - j[f"{c}_ref"]).abs().max()) for c in num},
            "rows_equal": bool((j["n_rows"] == j["n_rows_ref"]).all())}


# ------------------------------------------------------------------------------------------- markdown

def fmt(p, lo, hi, sign=False) -> str:
    return bpp.fmt(p, lo, hi, sign)


def table_rho(x: pd.DataFrame, rows: list) -> list:
    md = ["| method | FR | SR |", "| --- | --- | --- |"]
    for c, lab, arm, dist in rows:
        cells = []
        for g in fp.GTS:
            r = x[(x["arm"] == arm) & (x["distance"] == dist) & (x["gt"] == g)]
            cells.append(fmt(r.iloc[0].arm_point, r.iloc[0].arm_ci_low, r.iloc[0].arm_ci_high) if len(r) else "-")
        md.append(f"| {lab} | " + " | ".join(cells) + " |")
    return md


def table_delta(D: pd.DataFrame, cols: list, gts: tuple, neg: list, tag: str) -> list:
    md = []
    for g, arms in (("fr", FR_ARMS), ("sr", SR_ARMS)):
        if g not in gts:
            continue
        md += [f"GT {g.upper()}:", "", "| competitor | " + " | ".join(dict(bpp.REF_ARMS)[a] for a in arms) + " |",
               "| --- |" + " --- |" * len(arms)]
        for c in cols:
            cells = []
            for a in arms:
                arm, dist = a.split("|")
                r = D[(D["arm"] == arm) & (D["distance"] == dist) & (D["gt"] == g) & (D["baseline"] == LABEL[c])]
                if not len(r):
                    cells.append("-")
                    continue
                r = r.iloc[0]
                cells.append(fmt(r.delta, r.ci_low, r.ci_high, True) + f", P {r.p_le0:.3f}")
                if r.ci_high < 0:
                    neg.append(f"{tag} {g.upper()}: {dict(bpp.REF_ARMS)[a]} - {LABEL[c]} = "
                               f"{fmt(r.delta, r.ci_low, r.ci_high, True)}")
            md.append(f"| {LABEL[c]} | " + " | ".join(cells) + " |")
        md.append("")
    return md


def count_cells(D: pd.DataFrame, cols: list, gts: tuple) -> str:
    """In favour / against / unresolved among the declared deltas."""
    out = []
    for g, arms in (("fr", FR_ARMS), ("sr", SR_ARMS)):
        if g not in gts:
            continue
        x = D[(D["gt"] == g) & D["baseline"].isin([LABEL[c] for c in cols]) &
              (D["arm"] + "|" + D["distance"]).isin(arms)]
        out.append(f"{g.upper()} {int((x.ci_low > 0).sum())} / {int((x.ci_high < 0).sum())} / "
                   f"{int(((x.ci_low <= 0) & (x.ci_high >= 0)).sum())}")
    return ", ".join(out)


def cost_tables() -> list:
    """Sect. 3: times of B per view and model, costs of the arms, table per enrolment and pair."""
    md = ["### B: times per mesh (s; CPU, one single-threaded process per mesh)", "",
          "| view | model | sample | meshes | NICP median | A median | B median | with NICP median / p95 | "
          "without NICP median / p95 | fit_e1 `seconds` (all, with 3 surface errors) median / p95 |",
          "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    agg = {}
    for v in bpp.VIEW_ORDER:
        for m in bp.MODELS:
            for name, lab in (("time_e2.npz", "20 subjects x 5 topologies" if v != "famos" else "15 scans"),
                              ("fit_e2_crop.npz", "crop, 100"), ("time_e2_serial.npz", "single process")):
                p = bp.out_dir(v, m) / name
                if not p.exists():
                    continue
                with np.load(p) as z:
                    T = np.asarray(z["t_stage"])
                    se = np.asarray(z["seconds_e1"]) if "seconds_e1" in z.files else None
                w, wo = T.sum(1), T[:, 2:].sum(1)
                if name != "time_e2_serial.npz":
                    agg.setdefault(m, []).append(T)
                md.append(f"| {v} | {m} | {lab} | {len(T)} | {np.nanmedian(T[:, 1]):.2f} | {np.nanmedian(T[:, 2]):.2f} | "
                          f"{np.nanmedian(T[:, 3]):.2f} | {np.nanmedian(w):.2f} / {np.nanpercentile(w, 95):.2f} | "
                          f"{np.nanmedian(wo):.2f} / {np.nanpercentile(wo, 95):.2f} | " +
                          (f"{np.median(se):.2f} / {np.percentile(se, 95):.2f}" if se is not None else "-") + " |")
    cdir = OUT / "cost_e2"
    ops = json.loads((cdir / "ops.json").read_text()) if (cdir / "ops.json").exists() else None
    fw = {k: json.loads((cdir / f"forward_{k}.json").read_text()) for k in ("factorized_s1234", "ctrlfr_s1234")
          if (cdir / f"forward_{k}.json").exists()}
    pairs = json.loads((cdir / "pairs.json").read_text()) if (cdir / "pairs.json").exists() else None
    ops1 = [json.loads(q.read_text()) for q in sorted(cdir.glob("ops_*s_1w.json"))]
    if ops:
        md += ["", f"### Arms: preprocessing of the operators (CPU, k_eig {ops['k_eig']}, {ops['workers']} single-threaded "
                   f"processes, {ops['host']}, {ops['cpu']}, job {ops['job']})", "",
               "| topology | vertices (median) | s/mesh median | p95 |", "| --- | --- | --- | --- |"]
        for t, r in ops["by_topology"].items():
            md.append(f"| {t} | {r['n_vertices_median']:.0f} | {r['total']['median']:.2f} | {r['total']['p95']:.2f} |")
        tt = ops["total_s_per_mesh"]
        md += [f"| all (600) | - | {tt['median']:.2f} | {tt['p95']:.2f} |", "",
               "Per step (median s): " + ", ".join(f"{s} {r['median']:.3f}" for s, r in ops["by_stage"].items()) +
               f"; {ops['meshes_per_s_node']:.2f} meshes/s on the node ({ops['wall_s']:.0f} s for 600)."]
        for r in ops1:
            md += ["", f"Single process ({r['n_meshes']} meshes, {r['host']}, job {r['job']}): median s/mesh "
                       f"{r['total_s_per_mesh']['median']:.2f}, p95 {r['total_s_per_mesh']['p95']:.2f}; per topology " +
                   ", ".join(f"{t} {x['total']['median']:.2f}" for t, x in r["by_topology"].items()) + "."]
    for k, r in fw.items():
        b = r["batch1"]
        md += ["", f"### Arms: forward {k} ({r['device']}, {r['host']}, job {r['job']}; deviation from the embeddings of "
                   f"fact_paired {r['max_abs_diff_vs_reference']:.1e})", "",
               f"batch 1, median / p95 (ms): reading of the operator npz {b['load_ops_npz']['median'] * 1e3:.1f} / "
               f"{b['load_ops_npz']['p95'] * 1e3:.1f}, copy to the device {b['to_device']['median'] * 1e3:.1f} / "
               f"{b['to_device']['p95'] * 1e3:.1f}, forward {b['forward']['median'] * 1e3:.1f} / {b['forward']['p95'] * 1e3:.1f}, "
               f"total {b['total']['median'] * 1e3:.1f} / {b['total']['p95'] * 1e3:.1f}; forward per topology (median ms): " +
               ", ".join(f"{t} {x['median'] * 1e3:.1f}" for t, x in r["batch1_forward_by_topology"].items()) +
               f". Groups of {r['group']} already on the device (sequential forward of the training): "
               f"{r['group_forward_per_mesh']['median'] * 1e3:.1f} ms/mesh (median over the groups)."]
    if pairs:
        md += ["", f"### Comparison of a pair (numpy, one thread, {pairs['host']}, job {pairs['job']})", "",
               "| method | per pair (us) | amortized over all pairs (us) | per mesh, once (ms) |",
               "| --- | --- | --- | --- |"]
        for m, r in pairs["B"].items():
            md += [f"| {m} vB coefficients ({r['k_id']}) | {r['pair_coef_s'] * 1e6:.1f} | - | - |",
                   f"| {m} vB mesh FR / SR ({r['n_region_vertices']} vertices) | {r['pair_mesh_fr_or_sr_s'] * 1e6:.1f} | "
                   f"{r['mesh_distances_per_pair_s'] * 1e6:.2f} (coef + FR + SR) | {r['enroll_identity_mesh_s'] * 1e3:.2f} |",
                   f"| {m} vB composition | {r['pair_comp_s'] * 1e6:.1f} | - | {r['enroll_identity_mesh_s'] * 1e3:.2f} |"]
        for k, r in pairs["arms"].items():
            md.append(f"| {k} (dimension {r['dim']}) | {r['pair_s'] * 1e6:.1f} | {r['per_pair_amortized_s'] * 1e6:.3f} | - |")
    # summary table per enrolment
    if agg and ops and fw:
        md += ["", "### Cost per enrolment of a mesh (median, s)", "",
               "| method | steps | hardware | s/mesh |", "| --- | --- | --- | --- |"]
        for m, Ts in agg.items():
            T = np.concatenate(Ts)
            md.append(f"| B {m} | reading + NICP + A + B (all timed meshes, {len(T)}) | CPU, 1 thread | "
                      f"{np.nanmedian(T.sum(1)):.2f} (p95 {np.nanpercentile(T.sum(1), 95):.2f}) |")
        for k, r in fw.items():
            tot = ops["total_s_per_mesh"]["median"] + r["batch1"]["total"]["median"]
            md.append(f"| {k} | operators k128 (CPU, 1 thread) + reading + copy + forward ({r['device']}) | CPU + GPU | "
                      f"{tot:.2f} (operators {ops['total_s_per_mesh']['median']:.2f} + network "
                      f"{r['batch1']['total']['median']:.3f}) |")
    return md


def results_e2() -> list:
    """Sections of amendment 2 at the end of results.md."""
    sha = OUT / "PROTOCOL_amendment_2.sha256"
    sha = sha.read_text().split()[0] if sha.exists() else "?"
    c = json.loads((OUT / "controls_e2.json").read_text())
    P = pd.read_csv(OUT / "paired_e2.csv")
    md = ["# Amendment 2 (POST HOC): B on crop and all_cross, composition, costs, sensitivity to sigma", "",
          f"Protocol `PROTOCOL_amendment_2.md` (sha256 `{sha}`), written after the numbers of amendment 1. Numbers in "
          "`paired_e2.csv`, `spearman_e2.csv`, `controls_e2.json`, `calib_e2/`, `pilot_e2/`, `cost_e2/`.", ""]
    neg: list = []
    body: list = []
    # sect. 1
    R = P[(P["kind"] == "rho") & P["group"].str.startswith("all_cross")]
    for v in bpp.VIEW_ORDER:
        for grp in ("all_cross", "all_cross, rows with crop"):
            x = R[(R["domain"] == v) & (R["group"] == grp)]
            if x.empty:
                continue
            base = x[x["baseline"] == "-"]
            rows = [(cc, LABEL[cc], "baseline", LABEL[cc]) for cc in VB] + \
                [(cc, lab, cc.split("|")[0], cc.split("|")[1]) for cc, lab in bpp.REF_ARMS]
            body += [f"## {v}, {grp} ({int(x['n_rows'].iloc[0])} rows, seed {int(x['seed'].iloc[0])})", "",
                     "Spearman with the GT (rho, 95% CI):", ""] + table_rho(base, rows) + \
                ["", "Paired deltas, arm - B (95% CI, P(delta <= 0)); in favour / against / unresolved: " +
                 count_cells(x, VB, ("fr", "sr")), ""] + table_delta(x, VB, ("fr", "sr"), neg, f"{v} {grp}")
    # sect. 2 and 4
    Q = P[(P["kind"] == "rho") & ~P["group"].str.startswith("all_cross")]
    sens = [cc for cc in SENS if LABEL[cc] in set(Q["baseline"]) or LABEL[cc] in set(Q["distance"])]
    for v in bpp.VIEW_ORDER:
        x = Q[Q["domain"] == v]
        if x.empty:
            continue
        base = x[x["baseline"] == "-"]
        rows = [(cc, LABEL[cc], "baseline", LABEL[cc]) for cc in COMP + [f"{m}_vb_{d}" for m in bp.MODELS for d in ("fr", "sr")] + sens] + \
            [(cc, lab, cc.split("|")[0], cc.split("|")[1]) for cc, lab in bpp.REF_ARMS]
        body += [f"## {v}, composition shape B + size B" + (" and sensitivity to sigma" if sens else "") +
                 f" ({int(x['n_rows'].iloc[0])} rows)", "", "Spearman with the GT (rho, 95% CI):", ""] + table_rho(base, rows)
        body += ["", "Paired deltas, arm - composition (declared reading: FR); in favour / against / unresolved: " +
                 count_cells(x, COMP, ("fr",)), ""] + table_delta(x, COMP, ("fr",), neg, f"{v} composition")
        if sens:
            body += ["Paired deltas, arm - B of the sensitivity analysis (like amendment 1); in favour / against / "
                     "unresolved: " + count_cells(x, sens, ("fr", "sr")), ""] + table_delta(x, sens, ("fr", "sr"), neg, f"{v} sens.")
    md += ["**Cells with CI below 0 (competitor ahead of the arm) among the declared deltas of amendment 2:** " +
           (f"{len(neg)}: " + "; ".join(neg) if neg else "none") + ".", ""]
    md += ["## Values without test GT (sect. 9)", "", "```", json.dumps(c.get("frozen", {}), indent=1), "```", ""]
    md += ["## Fit of B on the crop", "",
           "| view | model | meshes | B failed | surface mm: median | p95 (median) | p95 max | corresp. kept |",
           "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for v in bp.CROP_VIEWS:
        for m in bp.MODELS:
            p = bp.out_dir(v, m) / "fit_e2_crop.npz"
            if p.exists():
                with np.load(p) as z:
                    S, k = z["surf_vb"], np.nanmedian(z["vb_kept"], axis=0)
                    md.append(f"| {v} | {m} | {len(S)} | {len(z['failed_vb'])} | {np.nanmedian(S[:, 0]):.2f} | "
                              f"{np.nanmedian(S[:, 1]):.2f} | {np.nanmax(S[:, 1]):.2f} | {k[0]:.2f} / {k[1]:.2f} |")
    if "crop_shift" in c:
        md += ["", "## Crop diagnostics on the arms (added after the numbers, not in the protocol)", "",
               "Shift of log S of the factorized arms (crop - mean of the 5 topologies without crop, same subject) and "
               "distances in the embedding of the arm (d_P = ||u|| for factorized, ||z|| for ctrlfr): crop -> without crop "
               "of the same subject, between without-crop meshes of the same subject, median between different subjects.", "",
               "| view | arm | d log S crop (mean, sd) | sd of log S across subjects | same subj. crop | same subj. "
               "without crop | different subjects |", "| --- | --- | --- | --- | --- | --- | --- |"]
        for v, arms in c["crop_shift"].items():
            for a, r in arms.items():
                ds = (f"{r['dlogS_crop_mean']:+.4f} ({r['dlogS_crop_sd']:.4f})" if "dlogS_crop_mean" in r else "-")
                sd = f"{r['logS_sd_between_subjects']:.4f}" if "logS_sd_between_subjects" in r else "-"
                md.append(f"| {v} | {a} | {ds} | {sd} | {r['same_subject_crop_vs_nocrop']:.3f} | "
                          f"{r['same_subject_nocrop']:.3f} | {r['different_subjects_original_median']:.3f} |")
    md += ["", "## Measured costs (sect. 3)", ""] + cost_tables()
    md += ["", "## Checks of amendment 2", "", "```", json.dumps({k: v for k, v in c.items() if k not in ("frozen", "crop_shift")},
                                                                       indent=1), "```", ""]
    return md + body


# ----------------------------------------------------------------------------------------------- main

def frozen() -> dict:
    out = {}
    if (OUT / "calib_e2" / "k.json").exists():
        out["k"] = json.loads((OUT / "calib_e2" / "k.json").read_text())
    if (OUT / "pilot_e2" / "selection.json").exists():
        out["pilot"] = {m: {k: v for k, v in r.items() if k in ("key", "score", "best", "tied", "differs", "control_orig",
                                                               "control_va")}
                        for m, r in json.loads((OUT / "pilot_e2" / "selection.json").read_text()).items()}
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--views", default=",".join(bpp.VIEW_ORDER))
    p.add_argument("--summary-only", action="store_true", help="only results.md from the csv files already written")
    a = p.parse_args()
    fp.VIEWS["faceverse_neutral"] = ("fvn", "mesh_pair_nocrop")
    fp.FORM_DIR["fvn"] = os.path.relpath(bpp.NEUTRAL_EMB, fp.EVAL)
    fp.BASELINES.update(LABEL)
    if not a.summary_only:
        views = a.views.split(",")
        sens = [cc for cc in SENS if any((bp.out_dir(v, cc.split("_vbs_")[0]) / "fit_e2_sens.npz").exists() for v in views)]
        bpp.COLS[:] = bpp.NEW + bpp.NEW_E1 + COMP + sens
        bpp.EXTRA[:] = [extra_matrices]
        recs, info = [], {"primary": {}, "all_cross": {}}
        for view in views:
            r, info["primary"][view] = bpp.run_view(view, a.n_boot, a.workers)
            recs += r
        for view in [v for v in views if v in bp.CROP_VIEWS]:
            r, info["all_cross"][view] = run_all_cross(view, a.n_boot, a.workers)
            recs += r
        P = pd.DataFrame(recs)
        P.to_csv(OUT / "paired_e2.csv", index=False)
        P[P["baseline"] == "-"].to_csv(OUT / "spearman_e2.csv", index=False)
        ctrl = {"frozen": frozen(), "paired_e1_rows": controls_e1_rows(P[~P["group"].str.startswith("all_cross")]),
                "gt": gt_controls(), "info": info, "sens_columns": sens}
        (OUT / "controls_e2.json").write_text(json.dumps(ctrl, indent=1, default=str) + "\n")
        print(json.dumps({k: ctrl[k] for k in ("paired_e1_rows", "gt")}, indent=1), flush=True)
    ctrl = json.loads((OUT / "controls_e2.json").read_text())
    ctrl["crop_shift"] = crop_shift()
    (OUT / "controls_e2.json").write_text(json.dumps(ctrl, indent=1, default=str) + "\n")
    bpp.write_results(pd.read_csv(OUT / "paired.csv"), *json.loads((OUT / "controls.json").read_text()).values())


if __name__ == "__main__":
    main()
