#!/usr/bin/env python3
"""Geometric baselines with the normalization consistent with the GT: Spearman with FR, SR, maxabs and recognition.

    v3_work/unified_gt/run.sh experiments/baselines_mm/blmm_eval.py --views hifi3d,faceverse,facescape,famos
    (blmm.sbatch, step eval; after blmm_scalars.py, blmm_pairs.py, blmm_template.py)

Rows, subjects, groups and bootstrap replicates are those of E12 (``v3_work/canonical_gt/methods.py``, imported:
``hifi_frames``, ``fv_frames``, ``fs_frames``; seed per (domain, group) = that of the published difference e108 -
Chamfer eval). The new columns are added to the rows, per (subject, topology) of each side:
  - ``<mode>_<metric>``: the matrices of blmm_pairs.py (``zs_expr_summarize.facebench_distances``) and the NICP on
    template of blmm_template.py (``ir_template.template_distances``), modes ``mm`` (FR), ``cs`` (SR), ``maxabs``
    (where the published row is not already there: FaceScape; the template also on HIFI3D, as a check);
  - trivial NON-oracle from the observed mesh (``blmm.mesh_scalars``): |log x_a - log x_b| with x = robust centroid
    size (``est_cs``), square root of the robust area (``est_sqrt_area``), height (``est_height``);
  - oracle from the GT: ``oracle_size`` (log S_i of ``datasets/CANONICAL_GT/eval/<set>_centroid_size.npz``, the S of FR)
    and ``oracle_height`` (extent in y of the region after the robust rigid alignment, recomputed here with ``cgt``).
GT: ``fr`` and ``sr`` (``datasets/CANONICAL_GT/eval/<set>_{fr,sr}.npz``), ``maxabs`` (that of the rows). The
subject_pair_mean is redone from the rows with new columns (same ``groupby`` as E12). Paired deltas on the same
replicates: every method against e108 and, for every baseline, the consistent mode against maxabs.

Recognition (rank-1, mAP, AUC) where the protocol already exists: HIFI3D and FaceVerse (``zs_expr_summarize``,
nocrop and crop blocks, seed ``expr_recognition``), FaceScape dev (neutral view and with expressions, seed
``devfs_recognition``), FaMoS TEST (``experiments/famos/famos_eval.py``: graded and recognition against the gallery of 15).

Checks: the published rows recomputed here with the maxabs GT and with F_rig_rob must match
``experiments/runs/evidence/e12/methods_spearman.csv`` (point and CI); FR must give the same numbers as F_rig_rob; the
recognition of the published rows with ``competitors_hifi3d/recognition.csv`` and ``ws_faceverse_expr``; the recomputed
``maxabs`` mode (check_*.json of blmm_pairs.py, HIFI3D template) with the published matrices.

Outputs in ``experiments/runs/evidence/baselines_mm/``: ``spearman.csv``, ``paired.csv``, ``recognition.csv``,
``controls.csv``, ``summary.md``.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import blmm

sys.path.insert(0, str(blmm.REPO_ROOT / "v3_work" / "canonical_gt"))
sys.path.insert(0, str(blmm.EXPERIMENTS_DIR / "famos"))
import cgt  # noqa: E402
import methods as e12m  # noqa: E402  (E12: rows, groups, seeds; does os.chdir to the root)

zes, zsum, base, comp = e12m.zes, e12m.zsum, e12m.base, e12m.comp
import ir_template as irt  # noqa: E402  (imported by comp_summarize)

EVAL_GT = blmm.DATASETS / "CANONICAL_GT" / "eval"
GTS = ("fr", "sr", "maxabs")
GT_LABEL = {"fr": "FR (form, mm)", "sr": "SR (shape)", "maxabs": "maxabs"}
METRICS = ("chamfer", "chamfer_pure", "rigid_icp_chamfer", "nicp_p2tri", "nicp_template")
METRIC_LABEL = {"chamfer": "Chamfer (4096 pt)",
                "chamfer_pure": "Non-centred Chamfer (DIAGNOSTIC: position in the frame of the generator)",
                "rigid_icp_chamfer": "ICP + Chamfer", "nicp_p2tri": "ICP + NICP P2Tri (per pair)",
                "nicp_template": "NICP on template"}
MODE_LABEL = {"maxabs": "maxabs per mesh (published)", "mm": "mm, without scale (consistent with FR)",
              "cs": "robust CS (consistent with SR)"}
# published rows (E12) -> (mode, metric)
PUBLISHED = {"fb_chamfer": ("maxabs", "chamfer"), "fb_rigid_icp_chamfer": ("maxabs", "rigid_icp_chamfer"),
             "fb_nicp_p2tri": ("maxabs", "nicp_p2tri"), "nicp_template": ("maxabs", "nicp_template")}
REFS = {"scale_e108": "e108 (BFM+ICT+GNM)", "chamfer_eval": "Chamfer eval"}
TRIVIAL = {"est_cs": "estimated size: robust centroid size", "est_sqrt_area": "estimated size: sqrt(robust area)",
           "est_height": "estimated height (y)", "oracle_size": "ORACLE: size only (S of FR)",
           "oracle_height": "ORACLE: height only (region, FR)"}
GT_SET = {"hifi3d": "hifi3d", "faceverse": "faceverse", "facescape": "facescape"}
RECOG_SEED = {"hifi3d": "expr_recognition", "faceverse": "expr_recognition", "facescape": "devfs_recognition",
              "facescape_expr": "devfs_recognition"}


# -------------------------------------------------------------------------------------- distances

def log_abs(x: np.ndarray) -> np.ndarray:
    lx = np.log(np.asarray(x, dtype=np.float64))
    return np.abs(lx[:, None] - lx[None, :])


def oracle_scalars(gt_set: str) -> dict:
    """{view id: (S, H)}: S from the FR file (checked against the recomputation), H after the robust rigid alignment."""
    cn = cgt.Canon()
    name = "famos" if gt_set == "famos_test" else gt_set
    nat = cgt.native_points(name, cn)
    a = cn.rigid_robust(cn.to_F(nat["domain"], nat["P"]))["a"]
    S, H = cn.centroid_size(a), cn.height(a)
    ids = list(nat["ids"])
    if name == "famos":
        import famos_common as fc
        ids = [fc.view_id(s) for s in ids]
    with np.load(EVAL_GT / f"{gt_set}_centroid_size.npz") as z:
        ref = dict(zip([str(s) for s in z["names"]], z["S"]))
    err = max(abs(ref[i] / s - 1.0) for i, s in zip(ids, S) if i in ref)
    if err > 1e-9:
        raise SystemExit(f"{gt_set}: recomputed centroid size different from that of FR ({err:.2e})")
    return {i: (float(ref[i]), float(h)) for i, h in zip(ids, H) if i in ref}


def view_distances(view: str, idx, have_published: set) -> tuple[dict, list]:
    """{column: D (600, 600)} of the new columns of a view with 6 topologies, and the missing columns."""
    D, missing = {}, []
    for mode in blmm.MODES:
        root = blmm.OUT_ROOT / view / mode
        for m in METRICS:
            col = f"{mode}_{m}"
            if (mode == "maxabs" and any(v == (mode, m) for k, v in PUBLISHED.items() if k in have_published)) \
                    or (m == "chamfer_pure" and mode != "mm"):
                continue
            try:
                if m == "nicp_template":
                    z = np.load(root / "template.npz")
                    R = z["R"][comp.ordered(z, idx)].astype(np.float64)
                    D[col] = irt.template_distances(R, R)
                else:
                    D[col] = zes.facebench_distances(root, m, idx)
            except (FileNotFoundError, OSError) as exc:
                missing.append(f"{view} {col} ({type(exc).__name__})")
    sc = blmm.scalars_of(view)
    for c in ("cs", "sqrt_area", "height"):
        D[f"est_{c}"] = log_abs([sc[blmm.rel(blmm.mesh_path(view, s, t))][c] for s, t in idx.keys])
    orc = oracle_scalars(blmm.VIEWS[view]["gt"])
    for k, c in ((0, "size"), (1, "height")):
        D[f"oracle_{c}"] = log_abs([orc[s][k] for s, _ in idx.keys])
    return D, missing


def add_columns(df: pd.DataFrame, D: dict, idx) -> pd.DataFrame:
    ia = np.asarray([idx.pos[k] for k in zip(df["subject_a"].astype(str), df["topology_a"].astype(str))])
    ib = np.asarray([idx.pos[k] for k in zip(df["subject_b"].astype(str), df["topology_b"].astype(str))])
    out = df.copy()
    for c, M in D.items():
        out[c] = M[ia, ib]
    return out


def add_gts(df: pd.DataFrame, gt_set: str) -> pd.DataFrame:
    out = df.copy()
    if "gt_maxabs" not in out:
        out["gt_maxabs"] = out["gt_distance"]
    for g in ("fr", "sr"):
        out[f"gt_{g}"] = zsum.with_gt(df, zsum.load_gt(EVAL_GT / f"{gt_set}_{g}.npz"))["gt_distance"].to_numpy()
    return out


# ---------------------------------------------------------------------------------------- rows

def frames_for(view: str) -> tuple[dict, dict, list]:
    """{group: (df, methods, seed)} with the new columns, {column: D} for the recognition, missing columns."""
    if view == "hifi3d":
        fr = e12m.hifi_frames()[0]
        base_df, groups = fr["all_cross"][0], ("nocrop_cross", "all_cross", "subject_pair_mean")
    elif view == "faceverse":
        fr = e12m.fv_frames()
        base_df, groups = fr["mesh_pair_nocrop"][0], ("mesh_pair_nocrop", "subject_pair_mean_nocrop")
    else:
        fr = e12m.fs_frames()
        base_df, groups = fr["all_cross"][0], ("nocrop_cross", "all_cross", "subject_pair_mean")
    idx = zes.Index(blmm.subjects(view))
    pub = [m for m in list(PUBLISHED) + list(REFS) if m in base_df]
    D, missing = view_distances(view, idx, set(pub))
    df = add_gts(add_columns(base_df, D, idx), GT_SET[view])
    df = df.rename(columns={k: f"{v[0]}_{v[1]}" for k, v in PUBLISHED.items() if k in df})
    cols = [c for c in list(REFS) if c in df] + sorted({f"{v[0]}_{v[1]}" for k, v in PUBLISHED.items() if k in pub}
                                                     | {c for c in D if not c.startswith(("est_", "oracle_"))}) \
        + [c for c in TRIVIAL if c in D]
    gcols = [f"gt_{g}" for g in GTS] + [f"gt_{g}" for g in ("F_rig_rob",) if f"gt_{g}" in df]
    out = {}
    for g in groups:
        seed = fr[g][2]
        if g.startswith("subject_pair_mean"):          # like E12 / E8: mean of the rows per subject pair
            d = df.groupby(["subject_a", "subject_b"], as_index=False)[gcols + cols].mean()
        elif g == "nocrop_cross":
            d = df[df["topology_a"].ne("crop") & df["topology_b"].ne("crop")]
        else:
            d = df
        if len(d) != len(fr[g][0]):
            raise SystemExit(f"{view} {g}: {len(d)} rows instead of the {len(fr[g][0])} of E12")
        out[g] = (d[["subject_a", "subject_b"] + gcols + cols].reset_index(drop=True), cols, seed)
    if "nocrop_cross" in out:
        # the subject_pair_mean of the arms (tools/eval_factorized.py, --pairs nocrop_cross): mean over only the pairs
        # without crop; seed 1234 like eval_factorized (E12 does not have this group)
        nc = out["nocrop_cross"][0]
        out["subject_pair_mean_nocrop"] = (nc.groupby(["subject_a", "subject_b"], as_index=False)[gcols + cols].mean(),
                                           cols, 1234)
    Drec = {c: M for c, M in D.items() if not c.startswith("oracle_")}
    return out, Drec, missing


# ------------------------------------------------------------------------------------ bootstrap
# Like methods._replicate / evaluate of E12 (copied), with the GTs and the comparisons of here.

_BM = None
_JOB: dict = {}


def _replicate(k: int) -> dict:
    global _BM
    if _BM is None:
        _BM = base.load_bootstrap_module()
    J = _JOB
    counts = J["counts"][k]
    wt = counts[J["sa"]].astype(np.int64) * counts[J["sb"]]
    out, cache = {}, {}

    def sp(g, m, mask):
        mask = J["masks"]["_canon"][mask]
        key = (g, m, mask)
        if key not in cache:
            keep = J["masks"][mask] & (wt > 0)
            cache[key] = _BM.finite_spearman(np.repeat(J["cols"][f"gt_{g}"][keep], wt[keep]),
                                             np.repeat(J["cols"][m][keep], wt[keep]))
        return cache[key]

    for g in J["gts"]:
        for m in J["methods"]:
            out[("row", g, m)] = sp(g, m, m)
    for g, a, b in J["pairs"]:
        out[("pair", g, a, b)] = sp(g, a, f"{a}&{b}") - sp(g, b, f"{a}&{b}")
    return out


def evaluate(dom: str, group: str, df: pd.DataFrame, methods: list, seed: int, n_boot: int, workers: int,
             gts: tuple = GTS):
    global _JOB
    subjects = np.array(sorted(set(df["subject_a"]) | set(df["subject_b"])))
    s2i = {s: i for i, s in enumerate(subjects)}
    sa = df["subject_a"].map(s2i).to_numpy(np.int32)
    sb = df["subject_b"].map(s2i).to_numpy(np.int32)
    cols = {c: df[c].to_numpy(np.float64) for c in [f"gt_{g}" for g in gts] + methods}
    gt_ok = np.all([np.isfinite(cols[f"gt_{g}"]) for g in gts], axis=0) & (sa != sb)
    masks = {m: gt_ok & np.isfinite(cols[m]) for m in methods}
    pairs = []
    for g in GTS:
        if "scale_e108" in methods:
            pairs += [(g, a, "scale_e108") for a in methods if a != "scale_e108"]
        for a in methods:
            mode, _, metric = a.partition("_")
            if mode in ("mm", "cs") and f"maxabs_{metric}" in methods:
                pairs.append((g, a, f"maxabs_{metric}"))
    for g, a, b in pairs:
        masks[f"{a}&{b}"] = masks[a] & masks[b]
    canon, uniq = {}, []
    for name, mk in masks.items():
        hit = next((u for u in uniq if np.array_equal(masks[u], mk)), None)
        if hit is None:
            uniq.append(name)
            hit = name
        canon[name] = hit
    masks = {**masks, "_canon": canon}
    rng = np.random.default_rng(seed)
    counts = [np.ones(len(subjects), dtype=np.int64)]
    for _ in range(n_boot):
        counts.append(np.bincount(rng.integers(0, len(subjects), size=len(subjects)), minlength=len(subjects)))
    _JOB = {"counts": counts, "sa": sa, "sb": sb, "cols": cols, "masks": masks, "methods": methods, "pairs": pairs,
            "gts": gts}
    with mp.get_context("fork").Pool(workers) as pool:
        reps = pool.map(_replicate, range(n_boot + 1), chunksize=8)
    rows, prs = [], []
    for key in reps[0]:
        v = np.array([r[key] for r in reps])
        b = v[1:][np.isfinite(v[1:])]
        lo, hi = np.percentile(b, [2.5, 97.5])
        rec = {"domain": dom, "group": group, "point": float(v[0]), "ci_low": float(lo), "ci_high": float(hi),
               "p_le0": float((b <= 0).mean()), "n_boot": int(len(b)), "n_subjects": len(subjects)}
        if key[0] == "row":
            rows.append({**rec, "gt": key[1], "method": key[2], "n_rows": int(masks[key[2]].sum()),
                         "n_nan": int((~masks[key[2]] & gt_ok).sum())})
        else:
            prs.append({**rec, "gt": key[1], "a": key[2], "b": key[3]})
    return pd.DataFrame(rows), pd.DataFrame(prs)


# --------------------------------------------------------------------------------- recognition

def recognition(view: str, D: dict, n_boot: int, workers: int) -> pd.DataFrame:
    idx = zes.Index(blmm.subjects(view))
    counts = zes.bootstrap_counts(len(idx.subjects), n_boot, base.stable_seed(1234, RECOG_SEED[view]))
    blocks = {"nocrop": ([(a, b) for a in zes.NOCROP for b in zes.NOCROP if a != b],
                         [(a, b) for i, a in enumerate(zes.NOCROP) for b in zes.NOCROP[i + 1:]]),
              "crop": ([(a, b) for a in zes.TOPOLOGIES for b in zes.TOPOLOGIES if a != b and "crop" in (a, b)],
                       [("crop", b) for b in zes.NOCROP])}
    tasks = [((blk, name), M, idx, pr, pv, counts) for blk, (pr, pv) in blocks.items() for name, M in D.items()]
    rows = []
    with mp.get_context("fork").Pool(min(workers, 16)) as pool:
        for (blk, name), vals, n_nan in pool.imap_unordered(zes._recog_task, tasks):
            r = {"domain": view, "block": blk, "method": name, "n_nan_distances": n_nan}
            for m in ("rank1", "map", "auc"):
                r[m], (r[f"{m}_ci_low"], r[f"{m}_ci_high"]) = float(vals[m][0]), zes.ci(vals[m])
            rows.append(r)
    return pd.DataFrame(rows)


def published_distances(view: str) -> dict:
    """The published matrices of the same baselines (maxabs mode), for the recognition check."""
    idx = zes.Index(blmm.subjects(view))
    out = {f"maxabs_{m}": zes.facebench_distances(blmm.VIEWS[view]["fb_root"], m, idx)
           for m in ("chamfer", "rigid_icp_chamfer", "nicp_p2tri")}
    if blmm.VIEWS[view]["template_ref"] is not None:
        z = np.load(blmm.VIEWS[view]["template_ref"])
        R = z["R"][comp.ordered(z, idx)].astype(np.float64)
        out["maxabs_nicp_template"] = irt.template_distances(R, R)
    return out


# ------------------------------------------------------------------------------------------- FaMoS

def famos(n_boot: int) -> tuple[pd.DataFrame, pd.DataFrame, list]:
    """Graded (GT FR, SR, maxabs of E12) and recognition of ``famos_eval.py`` with the distances of here."""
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
    gcols = {k: np.asarray([col[k][int(i)] for i in gal[k]]) for k in ("scan", "reg")}
    D, missing = {}, []
    for mode in blmm.MODES:
        parts = sorted((blmm.OUT_ROOT / "famos" / mode).glob("*_*of*.npz"))
        for step, mets in blmm.METRICS.items():
            ps = [p for p in parts if p.name.startswith(f"{step}_")]
            for m in mets:
                if m == "chamfer_pure" and mode != "mm":
                    continue
                M = np.full((len(rows), len(gal_all)), np.nan)
                got = np.zeros(len(rows), bool)
                for p in ps:
                    with np.load(p) as z:
                        if [str(x) for x in z["gallery"]] != [names[i] for i in gal_all]:
                            raise SystemExit(f"{p}: different gallery")
                        M[z["rows"]] = z[m]
                        got[z["rows"]] = True
                if got.all():
                    D[f"{mode}_{m}"] = M
                else:
                    missing.append(f"famos {mode}_{m} ({int(got.sum())}/{len(rows)} rows)")
    sc = blmm.scalars_of("famos")
    for c in ("cs", "sqrt_area", "height"):
        x = np.log([sc[blmm.rel(blmm.VIEWS["famos"]["dir"] / f"{n}.npz")][c] for n in names])
        D[f"est_{c}"] = np.abs(x[:, None] - x[None, gal_all])
    orc = oracle_scalars("famos_test")
    for k, c in ((0, "size"), (1, "height")):
        x = np.log([orc[gt_names[s]][k] for s in subj])
        D[f"oracle_{c}"] = np.abs(x[:, None] - x[None, gal_all])
    G = {}
    for g in ("fr", "sr"):
        Dg, pos = zsum.load_gt(EVAL_GT / f"famos_test_{g}.npz")
        G[g] = Dg[np.ix_([pos[s] for s in gt_names], [pos[s] for s in gt_names])]
    with np.load(cgt.OUT_DIR / "famos_maxabs.npz") as z:
        pos = {fc.view_id(str(s)): k for k, s in enumerate(z["names"])}
        ii = [pos[s] for s in gt_names]
        G["maxabs"] = np.asarray(z["D_orig"], np.float64)[np.ix_(ii, ii)]
    counts = fe.bootstrap_counts(len(gt_names), n_boot, 1234)
    gr = []
    for qk, qr, gk in fe.GRADED_BLOCKS:
        q_idx = np.flatnonzero((kind == qk) & (role == qr))
        qa = np.repeat(q_idx, len(gt_names))
        gb = np.tile(np.arange(len(gt_names)), len(q_idx))
        sa, sb = subj[qa], gb
        keep = sa != sb
        if qr == "gallery" and qk == gk:
            keep &= sa < sb
        qa, gb, sa, sb = qa[keep], gb[keep], sa[keep], sb[keep]
        for g in GTS:
            for m, M in D.items():
                x = M[qa, gcols[gk][gb]]
                ok = np.isfinite(x)          # per-pair NICP is not defined with a reg patch as source
                if not ok.any():
                    continue
                v = fe.spearman_reps(x[ok], G[g][sa, sb][ok], sa[ok], sb[ok], counts)
                lo, hi = fe.ci(v)
                gr.append({"domain": "famos", "group": f"{qk} {qr} -> {gk}", "gt": g, "method": m, "point": v[0],
                           "ci_low": lo, "ci_high": hi, "n_subjects": len(gt_names), "n_rows": int(ok.sum()),
                           "n_nan": int((~ok).sum())})
    rec = []
    for qk, qr, gk in fe.RECOG_BLOCKS:
        q_idx = np.flatnonzero((kind == qk) & (role == qr))
        for m, M in D.items():
            if m.startswith("oracle_") or not np.isfinite(M[np.ix_(q_idx, gcols[gk])]).any():
                continue
            v = fe.recognition(M[:, gcols[gk]], q_idx, subj[q_idx], np.arange(len(gt_names)), counts)
            r = {"domain": "famos", "block": f"{qk} {qr} -> {gk}", "method": m,
                 "n_nan_distances": int((~np.isfinite(M[np.ix_(q_idx, gcols[gk])])).sum())}
            for k in ("rank1", "auc"):
                r[k], (r[f"{k}_ci_low"], r[f"{k}_ci_high"]) = float(v[k][0]), fe.ci(v[k])
            rec.append(r)
    return pd.DataFrame(gr), pd.DataFrame(rec), missing


# ------------------------------------------------------------------------------------------ checks

def controls(R: pd.DataFrame, rec: pd.DataFrame) -> pd.DataFrame:
    rows = []
    e12 = pd.read_csv(blmm.EXPERIMENTS_DIR / "runs" / "evidence" / "e12" / "methods_spearman.csv")
    name = {**{k: f"{v[0]}_{v[1]}" for k, v in PUBLISHED.items()}, **{k: k for k in REFS}}
    for r in e12[e12["gt"].isin(["maxabs", "F_rig_rob"]) & e12["method"].isin(name)].itertuples():
        for gt in ((r.gt, "fr") if r.gt == "F_rig_rob" else (r.gt,)):
            n = R[(R["domain"] == r.domain) & (R["group"] == r.group) & (R["gt"] == gt) & (R["method"] == name[r.method])]
            if len(n):
                for c in ("point", "ci_low", "ci_high"):
                    src = "e12/methods_spearman.csv" + (", F_rig_rob against FR (float32)" if gt == "fr" else "")
                    rows.append({"what": f"{r.domain} {r.group} {r.method} GT {r.gt}->{gt} ({c})", "published": getattr(r, c),
                                 "recomputed": float(n[c].iloc[0]), "source": src})
    for dom, path in (("hifi3d", blmm.EXPERIMENTS_DIR / "runs" / "competitors_hifi3d" / "recognition.csv"),
                      ("faceverse", blmm.EXPERIMENTS_DIR / "runs" / "ws_faceverse_expr" / "recognition.csv")):
        if not path.exists() or rec.empty:
            continue
        ref = pd.read_csv(path)
        for r in ref.itertuples():
            if r.method not in ("chamfer", "rigid_icp_chamfer", "nicp_p2tri", "nicp_template"):
                continue
            m = f"maxabs_{r.method}"
            n = rec[(rec["domain"] == dom) & (rec["block"] == r.block) & (rec["method"] == m)]
            if len(n):
                for c in ("rank1", "auc"):
                    rows.append({"what": f"{dom} {r.block} {r.method} ({c})", "published": getattr(r, c),
                                 "recomputed": float(n[c].iloc[0]), "source": f"{path.parent.name}/{path.name}"})
    for p in sorted(blmm.OUT_ROOT.glob("*/maxabs/check_*.json")):
        for rep in json.loads(p.read_text()):
            for m, v in rep.items():
                if isinstance(v, dict) and v.get("max_abs_diff") is not None:
                    rows.append({"what": f"{p.parent.parent.name} {rep['pair']} {m}: {v['n_equal']}/{v['n_both_finite']} "
                                         f"equal, new NaN {v['nan_new']} old {v['nan_old']}",
                                 "published": 0.0, "recomputed": v["max_abs_diff"],
                                 "source": f"{p.parent.parent.name} {p.name}: maxabs mode recomputed against the matrices"})
    tpl = blmm.OUT_ROOT / "hifi3d" / "maxabs" / "template.npz"
    if tpl.exists():
        with np.load(tpl) as a, np.load(blmm.VIEWS["hifi3d"]["template_ref"]) as b:
            for k in ("T", "R"):
                rows.append({"what": f"hifi3d template maxabs {k}", "published": 0.0,
                             "recomputed": float(np.nanmax(np.abs(a[k].astype(np.float64) - b[k].astype(np.float64)))),
                             "source": "competitors_hifi3d/template_hifi3d.npz"})
    out = pd.DataFrame(rows)
    out["abs_diff"] = (out["published"] - out["recomputed"]).abs()
    return out


# ------------------------------------------------------------------------------------------ markdown

def label(m: str) -> tuple[str, str]:
    if m in REFS:
        return REFS[m], "-"
    if m in TRIVIAL:
        return TRIVIAL[m], "-"
    mode, _, metric = m.partition("_")
    return METRIC_LABEL[metric], MODE_LABEL[mode]


def fmt(r) -> str:
    return f"{r.point:.3f} [{r.ci_low:.3f}, {r.ci_high:.3f}]"


def order(methods: list) -> list:
    key = {c: k for k, c in enumerate(list(REFS) + [f"{mo}_{me}" for me in METRICS for mo in blmm.MODES] + list(TRIVIAL))}
    return sorted(methods, key=lambda m: key.get(m, 999))


def table(R: pd.DataFrame, dom: str, group: str) -> list[str]:
    x = R[(R["domain"] == dom) & (R["group"] == group)]
    out = ["| method | normalization | " + " | ".join(GT_LABEL[g] for g in GTS) + " | rows (NaN) |",
           "| --- | --- | " + " | ".join("---" for _ in GTS) + " | --- |"]
    for m in order(list(dict.fromkeys(x["method"]))):
        cells = []
        for g in GTS:
            r = x[(x["method"] == m) & (x["gt"] == g)]
            cells.append(fmt(r.iloc[0]) if len(r) else "-")
        r0 = x[x["method"] == m].iloc[0]
        lab, mode = label(m)
        out.append(f"| {lab} | {mode} | " + " | ".join(cells) + f" | {int(r0.n_rows)} ({int(r0.n_nan)}) |")
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--views", default="hifi3d,faceverse,facescape,famos")
    p.add_argument("--n-bootstrap", type=int, default=1000)
    p.add_argument("--summary-only", action="store_true", help="only summary.md from the csv files already written")
    a = p.parse_args()
    workers = min(int(os.environ.get("SLURM_CPUS_PER_TASK", "8")), 32)
    out = blmm.OUT_ROOT
    if a.summary_only:
        write_summary(*(pd.read_csv(out / f) for f in ("spearman.csv", "paired.csv", "recognition.csv", "controls.csv")),
                      json.loads((out / "missing.json").read_text()))
        return
    R, P, REC, missing = [], [], [], []
    for view in a.views.split(","):
        if view == "famos":
            gr, rc, miss = famos(a.n_bootstrap)
            R.append(gr)
            REC.append(rc)
            missing += miss
            print(f"[blmm-eval] famos: {gr['method'].nunique()} methods", flush=True)
            continue
        frames, Drec, miss = frames_for(view)
        missing += miss
        for group, (df, methods, seed) in frames.items():
            gts = GTS + (("F_rig_rob",) if "gt_F_rig_rob" in df else ())
            r, pr = evaluate(view, group, df, methods, seed, a.n_bootstrap, workers, gts)
            R.append(r)
            P.append(pr)
            print(f"[blmm-eval] {view} {group}: {len(df)} rows, {len(methods)} methods", flush=True)
        if blmm.VIEWS[view]["fb_root"] is not None:
            Drec.update(published_distances(view))       # the published maxabs rows (also for the check)
        REC.append(recognition(view, Drec, a.n_bootstrap, workers))
        if view == "facescape":
            Dx, _ = view_distances("facescape_expr", zes.Index(blmm.subjects("facescape_expr")), set())
            REC.append(recognition("facescape_expr", {c: M for c, M in Dx.items() if not c.startswith("oracle_")},
                                   a.n_bootstrap, workers))
    R = pd.concat(R, ignore_index=True)
    P = pd.concat(P, ignore_index=True) if P else pd.DataFrame()
    REC = pd.concat(REC, ignore_index=True) if REC else pd.DataFrame()
    R.to_csv(out / "spearman.csv", index=False)
    P.to_csv(out / "paired.csv", index=False)
    REC.to_csv(out / "recognition.csv", index=False)
    C = controls(R, REC)
    C.to_csv(out / "controls.csv", index=False)
    print(C.groupby("source")["abs_diff"].agg(["count", "max"]).to_string(), flush=True)
    (out / "missing.json").write_text(json.dumps(missing, indent=1) + "\n")
    write_summary(R, P, REC, C, missing)


def write_summary(R, P, REC, C, missing) -> None:
    prm = blmm.params()
    md = ["# Geometric baselines with nuisance removal consistent with the GT", ""]
    concl = blmm.OUT_ROOT / "conclusions.md"
    if concl.exists():                                   # written by hand on the numbers below
        md += [concl.read_text().strip(), ""]
    md += ["## Definitions", "",
          "Code in `experiments/baselines_mm/` (definitions in `blmm.py`), numbers here. The published baselines normalize "
          "every mesh by maxabs and the ICP pre-aligns with the bbox, which scales: they are blind to size, while FR preserves it. "
          "Here the same faceBench pipeline in three normalizations:",
          "- **maxabs** (published): existing rows, or recomputed where they were missing (FaceScape, FaMoS, the template);",
          "- **mm** (consistent with FR): mm in the canonical frame of E12, ONE transformation per domain, no per-mesh "
          "scale; rigid ICP without scale (pre-alignment by translation only); NICP template brought back with the rigid alignment;",
          "- **cs** (consistent with SR): like mm, but every mesh at robust centroid size CS_ref (areas of the low-pass "
          "geometry, `area_v3` smooth mode).",
          "",
          "Working unit per domain (the same constant for all meshes, because NICP is not scale-"
          "invariant): " + ", ".join(f"{d} L = {v['L']:.1f} mm, CS_ref = {v['cs_ref']:.1f} mm" for d, v in prm["domains"].items()) + ".",
          "",
          "Rows, subjects, groups and bootstrap replicates (1000, over subjects) are those of E12; 95% CI. Columns = GT: "
          "FR and SR of `datasets/CANONICAL_GT/eval`, maxabs for continuity. Trivial NON-oracle: |log x_a - log x_b| "
          "from the observed mesh. Oracle: from the GT (S of FR; height of the region after the robust rigid alignment).",
          "",
          "To set beside the factorized and ctrl-FR arms (`v3_work/trainer/tools/eval_factorized.py`, `form_spearman.csv`): "
          "their `mesh_pair` are the rows of `nocrop_cross` (FaceVerse: `mesh_pair_nocrop`), their "
          "`subject_pair_mean` is `subject_pair_mean_nocrop` (same seed 1234); the gt columns `fr`, `sr`, `maxabs` "
          "are the same matrices. All numbers also in `spearman.csv` (columns domain, group, method, gt, point, "
          "ci_low, ci_high, n_subjects, n_rows), the paired deltas in `paired.csv`.", ""]
    if missing:
        md += ["**Missing at the time of writing** (rows absent from the tables): " + "; ".join(missing), ""]
    md += ["## Reproduction checks", ""]
    if not C.empty:
        g = C.groupby("source")["abs_diff"].agg(["count", "max"])
        md += ["| source | comparisons | max abs diff |", "| --- | --- | --- |"]
        md += [f"| {s} | {int(r['count'])} | {r['max']:.2e} |" for s, r in g.iterrows()]
        md.append("")
    for dom in R["domain"].unique():
        for group in R[R["domain"] == dom]["group"].unique():
            md += [f"## {dom}, {group}", ""] + table(R, dom, group) + [""]
            if not P.empty:
                x = P[(P["domain"] == dom) & (P["group"] == group) & (P["b"].str.startswith("maxabs_"))]
                if len(x):
                    md += ["Paired deltas, consistent mode - maxabs (same replicates):", "",
                           "| baseline | " + " | ".join(GT_LABEL[g] for g in GTS) + " |",
                           "| --- | " + " | ".join("---" for _ in GTS) + " |"]
                    for a_ in order(list(dict.fromkeys(x["a"]))):
                        cells = []
                        for g in GTS:
                            r = x[(x["a"] == a_) & (x["gt"] == g)]
                            cells.append(f"{r.iloc[0].point:+.3f} [{r.iloc[0].ci_low:+.3f}, {r.iloc[0].ci_high:+.3f}]" if len(r) else "-")
                        md.append(f"| {label(a_)[0]}, {a_.split('_')[0]} | " + " | ".join(cells) + " |")
                    md.append("")
    if not REC.empty:
        md += ["## Recognition", ""]
        for dom in REC["domain"].unique():
            x = REC[REC["domain"] == dom]
            for blk in x["block"].unique():
                y = x[x["block"] == blk]
                md += [f"### {dom}, {blk}", "", "| method | normalization | rank-1 | AUC |", "| --- | --- | --- | --- |"]
                for m in order(list(dict.fromkeys(y["method"]))):
                    r = y[y["method"] == m].iloc[0]
                    lab, mode = label(m)
                    md.append(f"| {lab} | {mode} | {r.rank1:.3f} [{r.rank1_ci_low:.3f}, {r.rank1_ci_high:.3f}] | "
                              f"{r.auc:.3f} [{r.auc_ci_low:.3f}, {r.auc_ci_high:.3f}] |")
                md.append("")
    (blmm.OUT_ROOT / "summary.md").write_text("\n".join(md) + "\n")


if __name__ == "__main__":
    main()
