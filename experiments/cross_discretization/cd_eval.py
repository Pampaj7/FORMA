#!/usr/bin/env python3
"""Cost of the discretization: Spearman with FR and SR on the pairs with the SAME variant against the pairs with DIFFERENT
variants, paired delta, and direct invariance test (same identity in two variants against different identities).

    v3_work/unified_gt/run.sh experiments/cross_discretization/cd_eval.py --workers 8      (cd.sbatch, step eval; READS THE GTs)

Rows, columns, common mask, seeds and replicates are those of ``experiments/full_matrix/fm_eval.py`` (imported, unchanged:
``rows_view``, ``view_columns``, ``plugin_columns``, ``groups_fm``, ``replicas``, ``ci``), with the massive models
registered as in ``experiments/massive_eval/me_matrix.py`` (``register``). Methods: the rows of the main table of the
paper (``TABLE``: FR column, SR column). Original NoW, metrical NoW and Stirling: the same-topology and
same-identity pairs are missing from the plug-ins and come from ``cd_now.py`` (``experiments/runs/cross_discretization/now``), mean of the two
directions like ``pr_run.merge``. Domains: HIFI3D, FaceScape (dev), FaceVerse with expressions, FaceVerse neutral.

Sets (within the mask of fm_eval): ``different`` = pairs of different subjects with different variants without crop (the
20 ordered combinations: the ``nocrop`` set of the table of the paper); ``stessa`` = different subjects with the same
variant without crop (``same_topology without_crop``). Two readings: ``pooled`` (Spearman on the merged rows, like the
table) and ``celle`` (mean of the 20 Spearmans per ordered combination against mean of the 5 per variant, like sect.
6 of ``baselines_param/results.md``). Delta = different - stessa on the SAME replicates over subjects (95% percentile CI):
negative = the discretization costs.

Invariance (no GT): for every unordered pair of variants (a, b) without crop, d_same(s) = d((s, a), (s, b)) on the
100 subjects, d_diff = d((s, a), (t, b)) for s != t (9,900). Median ratio = median(d_same) / median(d_diff); AUC =
P(d_same < d_diff) (ties 1/2). FR column of every row and d_P for ours. Ava-256 (Full and Open, descriptive only):
Spearman from ``massive_eval/ava256/desc/spearman.csv`` (already computed, no paired replicates) and invariance from the
embeddings of ``experiments/runs/massive_eval/ava256/embed`` (no GT); nothing under ``ava256_conf``.

Outputs in ``experiments/runs/evidence/cross_discretization/``: ``cost.csv``, ``invariance.csv``, ``controls.json``,
``results.md`` (generated tables; the text from "## Lettura" onwards is preserved).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

THIS = Path(__file__).resolve().parent
EXPERIMENTS = THIS.parent
REPO = EXPERIMENTS.parent
sys.path.insert(0, str(EXPERIMENTS / "massive_eval"))
sys.path.insert(0, str(EXPERIMENTS / "full_matrix"))

import fm_eval as fm  # noqa: E402  (read-only)
import me_matrix as mem  # noqa: E402  (read-only)

fp, bpp, bpe2 = fm.fp, fm.bpp, fm.bpe2
EV = REPO / "experiments/runs/evidence"
OUT = EV / "cross_discretization"
NOW_DIR = EXPERIMENTS / "runs" / "cross_discretization" / "now"
VIEWS = fm.VIEW6
NOCROP = fm.NOCROP
DOMAIN = {"hifi3d": "HIFI3D", "facescape": "FaceScape", "faceverse": "FaceVerse", "faceverse_neutral": "FV neutral"}
NOW_COLS = {"now_original": "plugin:now_original|mm", "now_metrical": "plugin:now_metrical|mm",
            "stirling": "plugin:stirling|mm"}
PLUGINS = ("clip/smooth", "dinov2/depth", "dreamsim/smooth", "gw/euclid_128_cgw2", "lpips/depth", "now_metrical",
           "now_original", "realy", "stirling", "ulrssm/faces_xyz")
# row of the main table of the paper (tab:main) -> (FR column, SR column); None = reading not declared for
# that GT. Ours: d_F with FR, d_P with SR (separate rows).
TABLE = [
    ("Rigid ICP + Chamfer, mm", "mm_rigid_icp_chamfer", "mm_rigid_icp_chamfer"),
    ("Rigid ICP + Chamfer, size-normalized", "cs_rigid_icp_chamfer", "cs_rigid_icp_chamfer"),
    ("Pairwise NICP, mm", "mm_nicp_p2tri", "mm_nicp_p2tri"),
    ("Pairwise NICP, size-normalized", "cs_nicp_p2tri", "cs_nicp_p2tri"),
    ("NoW original (per-pair scale)", NOW_COLS["now_original"], NOW_COLS["now_original"]),
    ("NoW metrical (rigid)", NOW_COLS["now_metrical"], NOW_COLS["now_metrical"]),
    ("REALY", "plugin:realy|mm", "plugin:realy|mm"),
    ("Stirling/ESRC", NOW_COLS["stirling"], NOW_COLS["stirling"]),
    ("ULRSSM, pairwise map", "plugin:ulrssm/faces_xyz|pair_fr", "plugin:ulrssm/faces_xyz|pair_sr"),
    ("Gromov-Wasserstein", "plugin:gw/euclid_128_cgw2|fr", "plugin:gw/euclid_128_cgw2|sr"),
    ("NICP to a template, mm", "mm_nicp_template", "mm_nicp_template"),
    ("ULRSSM, map to a template", "plugin:ulrssm/faces_xyz|tpl_fr", "plugin:ulrssm/faces_xyz|tpl_sr"),
    ("Varifold, mm", "varifold", "varifold"),
    ("GNM fit, identity mesh", "gnm_vb_fr", "gnm_vb_sr"),
    ("GNM fit, size + shape", "gnm_vb_comp", None),
    ("FLAME 2023 fit, identity mesh", "flame2023_vb_fr", "flame2023_vb_sr"),
    ("FLAME 2023 fit, size + shape", "flame2023_vb_comp", None),
    ("ArcFace on normal renders", "arcface_normals", "arcface_normals"),
    ("LPIPS on depth renders", "plugin:lpips/depth|fr", "plugin:lpips/depth|sr"),
    ("DINOv2 on depth renders", "plugin:dinov2/depth|fr", "plugin:dinov2/depth|sr"),
    ("CLIP on shaded renders", "plugin:clip/smooth|fr", "plugin:clip/smooth|sr"),
    ("DreamSim on shaded renders", "plugin:dreamsim/smooth|fr", "plugin:dreamsim/smooth|sr"),
    ("Estimated centroid size", "est_cs", "est_cs"),
    ("Oracle centroid size", "oracle_size", "oracle_size"),
    ("Compact, d_F pre-registered (c=1), seed 1", "factorized_s1234|form", None),
    ("Compact, d_F calibrated, seed 1", "factorized_s1234|form_cal", None),
    ("Compact, d_F calibrated, seed 2", "factorized_s2345|form_cal", None),
    ("Full, d_F calibrated", "massive_main|form_cal", None),
    ("Open, d_F calibrated", "massive_open|form_cal", None),
    ("Compact, d_P, seed 1", None, "factorized_s1234|shape"),
    ("Compact, d_P, seed 2", None, "factorized_s2345|shape"),
    ("Full, d_P", None, "massive_main|shape"),
    ("Open, d_P", None, "massive_open|shape"),
]
COLS = list(dict.fromkeys(c for _, a, b in TABLE for c in (a, b) if c))
# sources of the reproduction checks (nocrop pooled, common step)
SRC_FM = EV / "full_matrix" / "spearman.csv"
SRC_ME = {"hifi3d": EV / "massive_eval/matrix/spearman.csv", "facescape": EV / "massive_eval/matrix/spearman.csv",
          "faceverse": EV / "massive_eval/matrix_fv_noflip/spearman.csv",
          "faceverse_neutral": EV / "massive_eval/matrix_fv_noflip/spearman.csv"}
AVA_DESC = EV / "massive_eval/ava256/desc/spearman.csv"
AVA_EMB = EXPERIMENTS / "runs/massive_eval/ava256/embed/eval_view"
AVA_MODELS = {"massive_main": ("Full", "main"), "massive_open": ("Open", "open")}


# ------------------------------------------------------------------------------------------ columns

def now_fill(view: str, idx, D: dict) -> dict:
    """The pairs of ``cd_now.py`` in the NoW / Stirling columns where the plug-in is NaN; mean of the two directions."""
    p = NOW_DIR / f"{view}.npz"
    if not p.exists():
        return {"missing": str(p)}
    out = {}
    with np.load(p) as z:
        o = fm.ordered(fm.keys_of(z), idx)
        for m, col in NOW_COLS.items():
            E = np.asarray(z[f"E_{m}"])[np.ix_(o, o)]
            S = (E + E.T) / 2                              # NaN if a direction is missing
            M = D[col]
            new = np.isnan(M) & np.isfinite(S)
            both = np.isfinite(M) & np.isfinite(S)
            if both.any():
                raise SystemExit(f"{view} {m}: pairs already in the plug-in also in cd_now")
            M[new] = S[new]
            out[m] = {"filled": int(new.sum()), "one_way_missing": int((np.isfinite(E) ^ np.isfinite(E.T)).sum())}
    return out


def setup() -> list:
    """Like ``fm_eval.main`` (FaceVerse neutral) + ``me_matrix.register`` (massive models); plug-ins of the table."""
    mem.register()
    fp.VIEWS["faceverse_neutral"] = ("fvn", "mesh_pair_nocrop")
    fp.FORM_DIR["fvn"] = os.path.relpath(bpp.NEUTRAL_EMB, fp.EVAL)
    fp.BASELINES.update(bpe2.LABEL)
    pdirs, _ = fm.plugin_dirs([fm.PLUGIN_ROOT])
    return [(n, d) for n, d in pdirs if n in PLUGINS]


def view_data(view: str, pdirs: list) -> dict:
    """Rows, columns of the table on the rows, GT, mask and replicates exactly as ``fm_eval.run_view``."""
    rows, idx, _ = fm.rows_view(view)
    D, _ = fm.view_columns(view, idx)
    Pd, _, pmiss = fm.plugin_columns(view, idx.keys, pdirs)
    if pmiss:
        raise SystemExit(f"{view}: plug-ins without files {pmiss}")
    core = [c for c in fm.METHODS if c in D]
    D.update(Pd)
    fill = now_fill(view, idx, D)
    ia = np.asarray([idx.pos[k] for k in zip(rows["subject_a"].astype(str), rows["topology_a"].astype(str))])
    ib = np.asarray([idx.pos[k] for k in zip(rows["subject_b"].astype(str), rows["topology_b"].astype(str))])
    gt = {g: rows[f"gt_{g}"].to_numpy(np.float64) for g in fm.GTS}
    subjects = np.array(sorted(set(rows["subject_a"]) | set(rows["subject_b"])))
    s2i = {s: i for i, s in enumerate(subjects)}
    sa, sb = rows["subject_a"].map(s2i).to_numpy(), rows["subject_b"].map(s2i).to_numpy()
    ta, tb = rows["topology_a"].to_numpy(str), rows["topology_b"].to_numpy(str)
    # mask of fm_eval.run_view (inner columns: all on the rows with different topologies, those defined on the same one)
    allc = {c: D[c][ia, ib] for c in core}
    core = [c for c in core if np.isfinite(allc[c][sa != sb]).any()]
    gok = np.isfinite(gt["fr"]) & np.isfinite(gt["sr"]) & (sa != sb)
    same = ta == tb
    fin = {c: np.isfinite(allc[c]) for c in core}
    core_same = [c for c in core if fin[c][same & gok].any()]
    mask = (gok & ~same & np.all(list(fin.values()), axis=0)) | \
        (gok & same & np.all([fin[c] for c in core_same] or [same], axis=0))
    seed = fm_seed(view)
    rng = np.random.default_rng(seed)
    counts = [np.ones(len(subjects), dtype=np.int64)] + \
        [np.bincount(rng.integers(0, len(subjects), len(subjects)), minlength=len(subjects)) for _ in range(1000)]
    cols = {c: D[c][ia, ib] for c in COLS}
    return {"rows": rows, "idx": idx, "D": {c: D[c] for c in COLS}, "cols": cols, "gt": gt, "sa": sa, "sb": sb,
            "ta": ta, "tb": tb, "mask": mask, "counts": counts, "seed": seed, "fill": fill,
            "n_mask_cross": int((mask & ~same).sum()), "n_mask_same": int((mask & same).sum())}


def fm_seed(view: str) -> int:
    """Seed of the replicates of the matrix (``fm_eval``: that of the T1 of the domain), read from full_matrix/spearman.csv."""
    s = pd.read_csv(SRC_FM, usecols=["dominio", "seme"])
    return int(s.loc[s["dominio"] == view, "seme"].iloc[0])


# ------------------------------------------------------------------------------------------ Spearman

def cost_view(view: str, X: dict, workers: int) -> tuple[list, dict]:
    G = fm.groups_fm(X["ta"], X["tb"], X["mask"])
    cells_x = [("ordered_pair", f"{a}>{b}") for a in NOCROP for b in NOCROP if a != b]
    cells_s = [("same_topology", t) for t in NOCROP]
    keys = [("nocrop", "-"), ("same_topology", "without_crop")] + cells_x + cells_s
    groups = {k: G[k] for k in keys}
    V = fm.replicas(X["cols"], X["gt"], X["sa"], X["sb"], X["counts"], groups, COLS, workers)  # (1+B, G, gt, M)
    out = []
    for ti, g in enumerate(fm.GTS):
        for mi, c in enumerate(COLS):
            A = V[:, :, ti, mi]
            xs = {"pooled": (A[:, 0], A[:, 1]),
                  "celle": (A[:, 2:22].mean(1), A[:, 22:27].mean(1))}
            for kind, (dx, sm) in xs.items():
                d = dx - sm
                r = {"dominio": view, "gt": g, "colonna": c, "lettura": kind, "seme": X["seed"],
                     "different": dx[0], "different_lo": fm.ci(dx)[0], "different_hi": fm.ci(dx)[1],
                     "stessa": sm[0], "stessa_lo": fm.ci(sm)[0], "stessa_hi": fm.ci(sm)[1],
                     "delta": d[0], "delta_lo": fm.ci(d)[0], "delta_hi": fm.ci(d)[1],
                     "n_different": int(len(groups[keys[0]])) if kind == "pooled" else int(sum(len(groups[k]) for k in cells_x)),
                     "n_stessa": int(len(groups[keys[1]])) if kind == "pooled" else int(sum(len(groups[k]) for k in cells_s))}
                if kind == "celle":
                    cx = A[0, 2:22]
                    r["different_min_cell"] = f"{cx.min():.3f} ({cells_x[int(np.argmin(cx))][1]})" if np.isfinite(cx).all() else ""
                    cs = A[0, 22:27]
                    r["stessa_min_cell"] = f"{cs.min():.3f} ({cells_s[int(np.argmin(cs))][1]})" if np.isfinite(cs).all() else ""
                out.append(r)
    return out, {"n_rows_different": int(len(groups[keys[0]])), "n_rows_stessa": int(len(groups[keys[1]]))}


def repro(view: str, C: pd.DataFrame) -> dict:
    """Pooled different (= nocrop of the matrix) and means of the cells against the sources: maximum deviation of point and CI."""
    fmx = pd.read_csv(SRC_FM)
    fmx = fmx[(fmx["dominio"] == view) & (fmx["passo"] == "common")]
    me = pd.read_csv(SRC_ME[view])
    me = me[(me["dominio"] == view) & (me["passo"] == "common")]
    diffs, worst, n, miss = [], ("", 0.0), 0, []
    for _, r in C.iterrows():
        src = me if r["colonna"].startswith("massive_") else fmx
        for kind, ins, a, lo, hi in (("pooled", "nocrop", "different", "different_lo", "different_hi"),
                                     ("celle", "mean_20_ordered_without_crop", "different", "different_lo", "different_hi"),
                                     ("celle", "mean_5_same_topology", "stessa", "stessa_lo", "stessa_hi")):
            if r["lettura"] != kind or not np.isfinite(r[a]):
                continue
            s = src[(src["colonna"] == r["colonna"]) & (src["gt"] == r["gt"]) & (src["insieme_righe"] == ins)]
            if not len(s):
                miss.append(f"{r['colonna']} {r['gt']} {ins}")
                continue
            s = s.iloc[0]
            d = max(abs(r[a] - s["rho"]), abs(r[lo] - s["ic_lo"]), abs(r[hi] - s["ic_hi"]))
            n += 1
            if d > worst[1]:
                worst = (f"{r['colonna']} {r['gt']} {ins}", float(d))
    return {"n_compared": n, "max_abs_diff_point_ci": worst[1], "worst": worst[0], "not_in_source": miss}


# ------------------------------------------------------------------------------------------ invariance

def auc_ratio(same: np.ndarray, diff: np.ndarray) -> tuple[float, float, int, int]:
    """AUC = P(d_same < d_diff) (ties 1/2, Mann-Whitney on the ranks), ratio of the medians; NaN removed."""
    from scipy.stats import rankdata
    same, diff = same[np.isfinite(same)], diff[np.isfinite(diff)]
    if len(same) < 2 or len(diff) < 2:
        return np.nan, np.nan, len(same), len(diff)
    r = rankdata(np.concatenate([same, diff]))[:len(same)]
    u = r.sum() - len(same) * (len(same) + 1) / 2         # pairs (same, diff) with same > diff (+ ties / 2)
    auc = 1.0 - u / (len(same) * len(diff))
    md = np.median(diff)
    return float(auc), float(np.median(same) / md) if md > 0 else np.nan, len(same), len(diff)


def invariance(view: str, D: dict, idx, cols: list) -> list:
    out = []
    for c in cols:
        M = D[c]
        for i, a in enumerate(NOCROP):
            for b in NOCROP[i + 1:]:
                B = M[np.ix_(idx.rows(a), idx.rows(b))]
                off = ~np.eye(len(B), dtype=bool)
                auc, ratio, ns, nd = auc_ratio(np.diag(B).copy(), B[off])
                out.append({"dominio": view, "colonna": c, "coppia": f"{a}~{b}", "auc": auc, "rapporto_median": ratio,
                            "n_same": ns, "n_diff": nd})
    return out


def ava_invariance() -> list:
    """Full and Open on Ava-256 from the already computed embeddings (cal. d_F and d_P like ``fact_paired.distances``)."""
    out = []
    for col, (lab, key) in AVA_MODELS.items():
        p = AVA_EMB / col / "embeddings.npz"
        if not p.exists():
            continue
        cal = json.loads((EV / "massive_eval" / "calib" / f"{key}.json").read_text())
        with np.load(p, allow_pickle=True) as z:
            Z = np.asarray(z["Z"], np.float64)
            subj, topo = np.asarray(z["subjects"]).astype(str), np.asarray(z["topologies"]).astype(str)
            ckpt = REPO / str(z["checkpoint"]) if "checkpoint" in z.files else REPO / cal["checkpoint"]
        n = len(Z)
        i, j = (x.ravel() for x in np.meshgrid(np.arange(n), np.arange(n), indexing="ij"))
        dist = fp.distances(Z, i, j, ckpt, (cal["c_median"], cal["c_ls"]))
        S = sorted(set(subj))
        pos = {(s, t): k for k, (s, t) in enumerate(zip(subj, topo))}
        for read in ("form_cal", "shape"):
            Mx = dist[read].reshape(n, n)
            for a_i, a in enumerate(NOCROP):
                for b in NOCROP[a_i + 1:]:
                    keep = [s for s in S if (s, a) in pos and (s, b) in pos]
                    B = Mx[np.ix_([pos[(s, a)] for s in keep], [pos[(s, b)] for s in keep])]
                    off = ~np.eye(len(B), dtype=bool)
                    auc, ratio, ns, nd = auc_ratio(np.diag(B).copy(), B[off])
                    out.append({"dominio": "ava256", "colonna": f"{col}|{read}", "coppia": f"{a}~{b}", "auc": auc,
                                "rapporto_median": ratio, "n_same": ns, "n_diff": nd})
    return out


def ava_cost() -> list:
    """Full and Open on Ava-256 from the already saved Spearmans (step confirmatory (+inf) of the descriptive chain): nocrop
    against the mean of the 5 same topologies without crop; no paired replicates saved (no CI of the delta)."""
    if not AVA_DESC.exists():
        return []
    s = pd.read_csv(AVA_DESC)
    s = s[s["passo"].str.startswith("confirmatory")]
    out = []
    for col in AVA_MODELS:
        for g, read in (("fr", "form_cal"), ("sr", "shape")):
            x = s[(s["colonna"] == f"{col}|{read}") & (s["gt"] == g)]
            nc = x[x["insieme_righe"] == "nocrop"]
            st = x[(x["insieme_righe"] == "same_topology") & x["perturbazione"].isin(NOCROP)]
            if len(nc) != 1 or len(st) != 5:
                continue
            out.append({"colonna": f"{col}|{read}", "gt": g, "different": float(nc["rho"].iloc[0]),
                        "different_lo": float(nc["ic_lo"].iloc[0]), "different_hi": float(nc["ic_hi"].iloc[0]),
                        "stessa_media5": float(st["rho"].mean()), "stessa_min": float(st["rho"].min()),
                        "stessa_max": float(st["rho"].max()),
                        "delta_point": float(nc["rho"].iloc[0] - st["rho"].mean())})
    return out


# ------------------------------------------------------------------------------------------- markdown

def f3(x, lo=None, hi=None, sign=False) -> str:
    if x is None or not np.isfinite(x):
        return "n/d"
    s = f"{x:+.3f}" if sign else f"{x:.3f}"
    return s if lo is None else f"{s} [{lo:+.3f}, {hi:+.3f}]" if sign else f"{s} [{lo:.3f}, {hi:.3f}]"


def write_md(C: pd.DataFrame, I: pd.DataFrame, A: list, ctrl: dict) -> None:
    L = ["# Cost of the discretization: same variant against different variants, and invariance test", "",
         "Generated by `experiments/cross_discretization/cd_eval.py` (definitions in the docstring); numbers in `cost.csv`, "
         "`invariance.csv`, `controls.json`. Descriptive and **post hoc** (written after the numbers of the matrix and of the "
         "paper; no confirmatory rule). Rows, common mask, seeds and 1000 replicates over subjects of "
         "`experiments/full_matrix/fm_eval.py`; Full and Open like `experiments/massive_eval/me_matrix.py` (FaceVerse and FV neutral without "
         "flip, like `matrix_fv_noflip`). The crop is excluded everywhere.", "",
         "- **different** (different) = different subjects, different variants without crop (the 20 ordered combinations; *pooled* = the "
         "cell of the main table of the paper). **stessa** (same) = different subjects, same variant (original - original, "
         "...; 5 x 4,950 pairs). **Delta** = different - stessa on the same replicates (95% percentile CI, paired over "
         "subjects): negative = the discretization costs.",
         "- *celle* (cells) = mean of the 20 Spearmans per combination against mean of the 5 per variant (the reading of sect. 6 "
         "of `baselines_param/results.md`): it removes the effect of the level offsets between combinations, which the *pooled* "
         "reading instead counts.",
         "- n/a: per-pair distance never computed between different subjects with the same variant (per-pair NICP, REALY, "
         "Gromov-Wasserstein; cost at the end). Original NoW, metrical NoW and Stirling: missing pairs computed here "
         "(`cd_now.py`, cpu partition).", ""]
    rep = ctrl["reproduction"]
    L += ["Reproduction check (pooled different = `nocrop` of the matrix, and means of the cells = `media_20` / "
          "`media_5` where they exist; point and CI): " + "; ".join(
              f"{DOMAIN[v]} {r['n_compared']} comparisons, maximum deviation {r['max_abs_diff_point_ci']:.1e}"
              for v, r in rep.items()) + ".", ""]
    for g, title in (("fr", "FR"), ("sr", "SR")):
        for kind in ("pooled", "celle"):
            L += [f"## Spearman con {title}, lettura {kind}: same variant, different variants, delta", "",
                  "| metodo | " + " | ".join(f"{DOMAIN[v]} same | different | delta" for v in VIEWS) + " |",
                  "| --- |" + " --- | --- | --- |" * len(VIEWS)]
            for lab, cf, cs in TABLE:
                c = cf if g == "fr" else cs
                if c is None:
                    continue
                cells = []
                for v in VIEWS:
                    r = C[(C["dominio"] == v) & (C["gt"] == g) & (C["colonna"] == c) & (C["lettura"] == kind)]
                    if not len(r):
                        cells += ["-"] * 3
                        continue
                    r = r.iloc[0]
                    cells += [f3(r["stessa"]), f3(r["different"]),
                              f"**{f3(r['delta'], r['delta_lo'], r['delta_hi'], True)}**"
                              if np.isfinite(r["delta"]) and (r["delta_hi"] < 0 or r["delta_lo"] > 0)
                              else f3(r["delta"], r["delta_lo"], r["delta_hi"], True)]
                L.append(f"| {lab} | " + " | ".join(cells) + " |")
            L += ["", "In bold the deltas with CI excluding 0.", ""]
    L += ["## Invariance test: same identity in two variants against different identities", "",
          "For every unordered pair of variants without crop (10), AUC = P(d(same identity) < d(different "
          "identities)) and median ratio = median d(same) / median d(different). Summary over the 10 pairs: minimum AUC "
          "(pair), maximum median ratio (pair) and median. No GT. NoW and Stirling: same-identity pairs "
          "of `cd_now.py`.", "",
          "| metodo | " + " | ".join(f"{DOMAIN[v]} AUC min | ratio max | median ratio" for v in VIEWS) + " |",
          "| --- |" + " --- | --- | --- |" * len(VIEWS)]
    for lab, cf, cs in TABLE:
        c = cf or cs
        cells = []
        for v in VIEWS:
            x = I[(I["dominio"] == v) & (I["colonna"] == c)]
            if not len(x) or not np.isfinite(x["auc"]).any():
                cells += ["n/d"] * 3
                continue
            a, r = x.loc[x["auc"].idxmin()], x.loc[x["rapporto_median"].idxmax()]
            cells += [f"{a['auc']:.3f} ({a['coppia']})", f"{r['rapporto_median']:.3f} ({r['coppia']})",
                      f"{x['rapporto_median'].median():.3f}"]
        L.append(f"| {lab} | " + " | ".join(cells) + " |")
    L += [""]
    ava_i = I[I["dominio"] == "ava256"]
    L += ["## Ava-256 (descriptive only, Full and Open)", "",
          "Spearmans already saved from `massive_eval/ava256/desc/spearman.csv` (step `confirmatory (+inf)` of the descriptive "
          "chain; 200 subjects): **different** = `nocrop` with CI, **stessa** = mean of the 5 `same_topology` "
          "without crop (min-max). Mixed contrast (pooled against mean of the cells: the ordered combinations are not "
          "saved) and point estimate only (replicates not saved: no paired CI without rerunning the chain). Invariance "
          "from the already computed embeddings (`experiments/runs/massive_eval/ava256/embed`).", "",
          "| column | GT | different | same (mean 5) | min-max same | point delta |", "| --- | --- | --- | --- | --- | --- |"]
    for r in A:
        L.append(f"| {r['colonna']} | {r['gt'].upper()} | {f3(r['different'], r['different_lo'], r['different_hi'])} | "
                 f"{r['stessa_media5']:.3f} | {r['stessa_min']:.3f}-{r['stessa_max']:.3f} | {r['delta_point']:+.3f} |")
    if len(ava_i):
        L += ["", "| column | AUC min (pair) | ratio max (pair) | median ratio |", "| --- | --- | --- | --- |"]
        for c, x in ava_i.groupby("colonna", sort=False):
            a, r = x.loc[x["auc"].idxmin()], x.loc[x["rapporto_median"].idxmax()]
            L.append(f"| {c} | {a['auc']:.3f} ({a['coppia']}) | {r['rapporto_median']:.3f} ({r['coppia']}) | "
                     f"{x['rapporto_median'].median():.3f} |")
    L += ["", "## Pairs computed here and cost of the missing ones", "",
          "- Original NoW, metrical NoW, Stirling (`cd_now.py`, cpu partition; unordered pairs added = same "
          "variant + same identity, missing directions): " + "; ".join(
              f"{DOMAIN[v]} {f['now_original']['filled'] // 2} ({f['now_original']['one_way_missing']})"
              if "now_original" in f else f"{DOMAIN[v]} not computed" for v, f in ctrl["now_fill"].items()) + ".",
          "- Not computed (n/a above). Per-pair NICP (mm, cs): same identity already in `matrices_same` of blmm, "
          "same variant ~200 CPU core-hours for 4 views and 2 modes (`full_matrix/non_applicabili.csv`). REALY: 6.2 s "
          "per ordered pair (mean, `competitors_new/realy/hifi3d.json`): same variant 49,500 ordered pairs per "
          "view, ~340 CPU core-hours for 4 views; same identity 2,000 per view, ~14 core-hours. Gromov-Wasserstein: "
          "< 1 CPU core-hour per view at n = 128 (`competitors_new/README.md`), same identity included. Per-pair ULRSSM: "
          "same variant already computed, same identity not (1,000 pairs per view, 0.01 s per pair after the "
          "features of the network: minutes, but the step is in the GPU job of `experiments/competitors/ulrssm`).", ""]
    old = (OUT / "results.md").read_text() if (OUT / "results.md").exists() else ""
    tail = old[old.index("\n## Lettura"):] if "\n## Lettura" in old else ""
    (OUT / "results.md").write_text("\n".join(L) + tail + ("" if tail.endswith("\n") or not tail else "\n"))


# ------------------------------------------------------------------------------------------------ main

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--views", default=",".join(VIEWS))
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--summary-only", action="store_true")
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.summary_only:
        write_md(pd.read_csv(OUT / "cost.csv"), pd.read_csv(OUT / "invariance.csv"), ava_cost(),
                 json.loads((OUT / "controls.json").read_text()))
        return
    assert abs(auc_ratio(np.array([0., 1.]), np.array([2., 3., 1.]))[0] - (3 + 2.5) / 6) < 1e-12
    pdirs = setup()
    C, I, ctrl = [], [], {"reproduction": {}, "now_fill": {}, "mask": {}, "seconds": {}}
    for v in a.views.split(","):
        t0 = time.time()
        X = view_data(v, pdirs)
        c, info = cost_view(v, X, a.workers)
        C += c
        I += invariance(v, X["D"], X["idx"], [cf or cs for _, cf, cs in TABLE if (cf or cs) != "oracle_size"] +
                        [cs for _, cf, cs in TABLE if cf and cs and cs != cf])
        ctrl["reproduction"][v] = repro(v, pd.DataFrame(c))
        ctrl["now_fill"][v] = X["fill"]
        ctrl["mask"][v] = {"cross": X["n_mask_cross"], "same": X["n_mask_same"], "seed": X["seed"], **info}
        ctrl["seconds"][v] = time.time() - t0
        print(f"[cd-eval] {v}: {time.time() - t0:.0f}s, reproduction {ctrl['reproduction'][v]}", flush=True)
    I += ava_invariance()
    C, I = pd.DataFrame(C), pd.DataFrame(I)
    C.to_csv(OUT / "cost.csv", index=False)
    I.to_csv(OUT / "invariance.csv", index=False)
    (OUT / "controls.json").write_text(json.dumps(ctrl, indent=1, default=str) + "\n")
    write_md(C, I, ava_cost(), ctrl)


if __name__ == "__main__":
    main()
