#!/usr/bin/env python3
"""Spearman and paired deltas (arm - parametric competitor / varifold) on the rows and replicates of fact_paired.

    v3_work/unified_gt/run.sh experiments/baselines_param/bp_paired.py --workers 32
    (bp.sbatch, step paired; after bp_fit.py and bp_varifold.py; protocol PROTOCOL.md)

``v3_work/trainer/tools/fact_paired.py`` is IMPORTED and NOT modified (job <job> uses it): rows, GT, seed and
columns of the arms per domain are those of ``fact_paired.rows_for`` / ``model_columns`` / ``famos_frame``
(HIFI3D and FaceScape dev ``nocrop_cross``, FaceVerse with expressions ``mesh_pair_nocrop``, FaMoS TEST block scan
gallery -> scan), the replicates those of its ``main`` (over subjects, ``default_rng(seed)``, 1000; FaMoS
``famos_eval.bootstrap_counts(15, n, 1234)``), Spearman and deltas with ``fact_paired._rep`` and ``fact_paired.summarize``
(rho, partial given the oracle, lower quintile). FaceVerse neutral: the same rows and GT as FaceVerse (same subjects
and topologies, ``faceverse_neutral/PROTOCOL.md``), arms from the embeddings of the neutral view
(``experiments/runs/evidence/faceverse_neutral/embed``), neutral meshes for the new columns; of the fact_paired baselines only
the oracle size is kept (it serves the partial and is by identity).

New columns: ``<model>_{coef,fr,sr}`` from the ``fit.npz`` of bp_fit.py and ``varifold`` from the Grams of
bp_varifold.py. COMMON mask per domain like fact_paired (rows with all distances finite, new columns
included): if no fit fails it coincides with its own, and the values of the arms must give back factorized_paired.csv
(check). Delta = arm - new column for every column of the arms. Outputs in ``experiments/runs/evidence/
baselines_param/``: ``paired.csv`` (all the rows of summarize), ``spearman.csv`` (only the values of the methods),
``controls.json``, ``results.md``.

``--e1`` (amendment 1, POST HOC, ``PROTOCOL_amendment_1.md``): in addition the 12 columns ``<model>_{va,vb}_{coef,fr,
sr}`` from the ``fit_e1.npz`` of bp_fit_e1.py, same common mask, same replicates; outputs ``paired_e1.csv``,
``spearman_e1.csv``, ``controls_e1.json`` (also the comparison with ``paired.csv``, which stays the preregistered one) and
the sections of the amendment at the end of ``results.md``.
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

THIS = Path(__file__).resolve().parent
REPO = THIS.parents[1]
sys.path.insert(0, str(REPO / "v3_work/trainer/tools"))
sys.path.insert(0, str(THIS))

import fact_paired as fp  # noqa: E402  (read-only)
import bp  # noqa: E402

be, blmm = fp.be, fp.blmm
NEW = [f"{m}_{d}" for m in bp.MODELS for d in ("coef", "fr", "sr")] + ["varifold"]
LABEL = {"gnm_coef": "GNM (seen), coefficients", "gnm_fr": "GNM (seen), identity mesh FR",
         "gnm_sr": "GNM (seen), identity mesh SR", "flame2023_coef": "FLAME 2023 Open, coefficients",
         "flame2023_fr": "FLAME 2023 Open, identity mesh FR", "flame2023_sr": "FLAME 2023 Open, identity mesh SR",
         "varifold": "varifold in mm (unit mass)"}
# amendment 1: vA = without expression on the neutral views (FaceVerse with expressions: free, declared prior),
# vB = model in the loop
NEW_E1 = [f"{m}_{v}_{d}" for m in bp.MODELS for v in bp.VARIANTS for d in ("coef", "fr", "sr")]
_MN = {"gnm": "GNM (seen)", "flame2023": "FLAME 2023 Open"}
_DN = {"coef": "coefficients", "fr": "identity mesh FR", "sr": "identity mesh SR"}
LABEL.update({f"{m}_{v}_{d}": f"{_MN[m]} {'vA' if v == 'va' else 'vB'}, {_DN[d]}" for m in bp.MODELS
              for v in bp.VARIANTS for d in _DN})
COLS = list(NEW)        # new columns of the current analysis (NEW, or NEW + NEW_E1 with --e1)
EXTRA: list = []        # amendment 2: functions (view, keys) -> {column: D} added by bp_paired_e2.py
NEUTRAL_EMB = REPO / "experiments/runs/evidence/faceverse_neutral/embed"
VIEW_ORDER = ("hifi3d", "facescape", "faceverse", "faceverse_neutral", "famos")
# references of the tables: (column, label)
REF_ARMS = (("factorized_s1234|form_cal", "factorized s1234, d_F cal."), ("factorized_s2345|form_cal", "factorized s2345, d_F cal."),
            ("factorized_s1234|shape", "factorized s1234, d_P"), ("factorized_s2345|shape", "factorized s2345, d_P"),
            ("ctrlfr_s1234|z", "ctrlfr s1234"), ("ctrlfr_s2345|z", "ctrlfr s2345"))
REF_BL = ("mm_nicp_template", "mm_rigid_icp_chamfer", "cs_nicp_p2tri", "oracle_size")


# ------------------------------------------------------------------------------------------- columns

def fit_files(view: str) -> dict:
    return {m: bp.out_dir(view, m) / "fit.npz" for m in bp.MODELS}


def varifold_gram(view: str) -> tuple[np.ndarray, list]:
    """(G (S, n, n) from the shards, keys (subject, topology)); error if a cell is missing."""
    parts = sorted(bp.out_dir(view).glob("varifold_*of*.npz"))
    if not parts:
        raise FileNotFoundError(f"{view}: varifold missing")
    G, keys = None, None
    for p in parts:
        with np.load(p) as z:
            k = list(zip([str(s) for s in z["subjects"]], [str(t) for t in z["topologies"]]))
            if keys is not None and k != keys:
                raise SystemExit(f"{p}: meshes different from the other shards")
            keys = k
            G = z["G"] if G is None else np.where(np.isfinite(G), G, z["G"])
    if not np.isfinite(G).all():
        raise FileNotFoundError(f"{view}: varifold incomplete ({int((~np.isfinite(G)).sum())} cells)")
    return G, keys


def varifold_distances(G: np.ndarray) -> np.ndarray:
    """d_ij = sqrt(sum_s (G_ii + G_jj - 2 G_ij)) (``geometric_kernel.distances``)."""
    d = np.diagonal(G, axis1=1, axis2=2)
    return np.sqrt(np.clip(d[:, :, None] + d[:, None, :] - 2.0 * G, 0.0, None).sum(0))


def new_matrices(view: str) -> tuple[dict, list]:
    """({column: D (n, n)}, common keys (subject, topology)) of the new columns of a view (with those
    of amendment 1 if they are in ``COLS``)."""
    out, keys = {}, None
    e1 = any(c in COLS for c in NEW_E1)
    for m, p in fit_files(view).items():
        for q, pre in [(p, ("",))] + ([(p.with_name("fit_e1.npz"), tuple(f"{v}_" for v in bp.VARIANTS))] if e1 else []):
            with np.load(q) as z:
                k = list(zip([str(s) for s in z["subjects"]], [str(t) for t in z["topologies"]]))
                for v in pre:
                    for d in ("coef", "fr", "sr"):
                        out[f"{m}_{v}{d}"] = np.asarray(z[f"D_{v}{d}"], np.float64)
            if keys is not None and k != keys:
                raise SystemExit(f"{view}: fit meshes in a different order ({q})")
            keys = k
    G, k = varifold_gram(view)
    if k != keys:
        raise SystemExit(f"{view}: varifold meshes different from those of the fits")
    out["varifold"] = varifold_distances(G)
    for f in EXTRA:
        out.update(f(view, keys))
    return out, keys


def on_index(D: dict, keys: list, idx) -> dict:
    """Matrices on the keys of ``idx`` (600, crop included): NaN where the mesh is missing (the crop)."""
    pos = np.asarray([idx.pos[k] for k in keys])
    out = {}
    for c, M in D.items():
        X = np.full((len(idx.keys), len(idx.keys)), np.nan)
        X[np.ix_(pos, pos)] = M
        out[c] = X
    return out


# ------------------------------------------------------------------------------------------- rows

def frame(view: str, n_boot: int):
    """(cols, M, bl, sa, sb, counts, seed, ctrl) of a domain, with the new columns."""
    if view == "famos":
        cols, G, sa, sb, counts, ctrl = fp.famos_frame(n_boot)
        D, keys = new_matrices("famos")
        with np.load(blmm.DATASETS / "FAMOS" / "test_view" / "gt_matrix.npz") as z:
            gt_names = [str(x) for x in z["names"]]
        order = np.asarray([[s for s, _ in keys].index(n) for n in gt_names])
        for c, Mx in D.items():
            cols[c] = Mx[np.ix_(order, order)][sa, sb]
        cols.update({f"gt_{g}": G[g] for g in fp.GTS})
        M = [m for m in cols if "|" in m]
        bl = [b for b in fp.BASELINES if b in cols and b not in COLS]
        return cols, M, bl, sa, sb, counts, 1234, ctrl
    src = "faceverse" if view == "faceverse_neutral" else view
    df, idx, seed = fp.rows_for(src)
    Mc = fp.model_columns(view, idx)
    D, keys = new_matrices(view)
    df = be.add_columns(df, {**Mc, **on_index(D, keys, idx)}, idx)
    bl = ["oracle_size"] if view == "faceverse_neutral" else [b for b in fp.BASELINES if b in df and b not in COLS]
    cols = {m: df[m].to_numpy(np.float64) for m in list(Mc) + bl + COLS}
    cols.update({f"gt_{g}": df[f"gt_{g}"].to_numpy(np.float64) for g in fp.GTS})
    subjects = np.array(sorted(set(df["subject_a"]) | set(df["subject_b"])))
    s2i = {s: i for i, s in enumerate(subjects)}
    sa, sb = df["subject_a"].map(s2i).to_numpy(), df["subject_b"].map(s2i).to_numpy()
    rng = np.random.default_rng(seed)
    counts = [np.ones(len(subjects), dtype=np.int64)] + \
        [np.bincount(rng.integers(0, len(subjects), len(subjects)), minlength=len(subjects)) for _ in range(n_boot)]
    return cols, [m for m in Mc if "|form_at_c" not in m], bl, sa, sb, counts, seed, []


def run_view(view: str, n_boot: int, workers: int) -> tuple[list, dict]:
    cols, M, bl, sa, sb, counts, seed, ctrl = frame(view, n_boot)
    finite = {c: np.isfinite(v) for c, v in cols.items()}
    mask = (sa != sb) & np.all(list(finite.values()), axis=0)
    o = cols["oracle_size"]
    fp._J = {"counts": counts, "sa": sa[mask], "sb": sb[mask], "cols": {k: v[mask] for k, v in cols.items()},
             "methods": M + bl + COLS, "low": o[mask] <= np.quantile(o[mask], 0.2)}
    with mp.get_context("fork").Pool(workers) as pool:
        reps = pool.map(fp._rep, range(len(counts)), chunksize=4)
    V = {key: np.array([r[key] for r in reps]) for key in reps[0]}
    recs = fp.summarize(V, view, M, COLS, int(mask.sum()), seed)
    info = {"rows_total": int(len(sa)), "rows_mask": int(mask.sum()),
            "nan_rows_by_new_column": {c: int((~finite[c] & (sa != sb)).sum()) for c in COLS},
            "n_arm_columns": len(M), "baselines": bl, "famos_controls": [f"{k}: {d:.1e}" for k, d in ctrl]}
    print(f"[bp-paired] {view}: {len(M)} arm columns, {len(bl)} baselines, {int(mask.sum())}/{len(sa)} rows",
          flush=True)
    return recs, info


# ------------------------------------------------------------------------------------------ checks

def controls(P: pd.DataFrame) -> dict:
    """Values of the arms against experiments/runs/evidence/trainer_v3/factorized_paired.csv (same keys)."""
    ref_path = fp.EV / "factorized_paired.csv"
    ref = pd.read_csv(ref_path)
    key = ["domain", "gt", "kind", "arm", "distance"]
    a = P[(P["baseline"] == "-") & (P["arm"] != "baseline")][key + ["arm_point", "n_rows"]]
    b = ref[(ref["baseline"] == "-") & (ref["arm"] != "baseline")][key + ["arm_point", "n_rows"]]
    j = a.merge(b, on=key, suffixes=("", "_ref"))
    out = {"reference": str(ref_path.relative_to(REPO)), "reference_mtime": os.path.getmtime(ref_path),
           "n_compared": int(len(j)), "max_abs_diff_arm_point": float((j["arm_point"] - j["arm_point_ref"]).abs().max())
           if len(j) else None, "rows_equal": bool((j["n_rows"] == j["n_rows_ref"]).all()) if len(j) else None,
           "by_domain": {}}
    for d, g in j.groupby("domain"):
        out["by_domain"][d] = {"n": int(len(g)), "max_abs_diff": float((g["arm_point"] - g["arm_point_ref"]).abs().max()),
                               "n_rows": sorted({int(x) for x in g["n_rows"]}), "n_rows_ref": sorted({int(x) for x in g["n_rows_ref"]})}
    return out


def controls_e1(P: pd.DataFrame) -> dict:
    """Amendment 1, check 3: the rows of ``paired.csv`` (arms and original columns, values and deltas) must
    be reproduced in ``paired_e1.csv`` (same rows, same replicates)."""
    ref = pd.read_csv(bp.OUT_ROOT / "paired.csv")
    key = ["domain", "gt", "kind", "arm", "distance", "baseline"]
    j = P.merge(ref, on=key, suffixes=("", "_ref"))
    num = ["arm_point", "delta", "ci_low", "ci_high", "p_le0"]
    diff = {c: float((j[c] - j[f"{c}_ref"]).abs().max()) for c in num}
    return {"reference": "experiments/runs/evidence/baselines_param/paired.csv", "n_reference": int(len(ref)),
            "n_matched": int(len(j)), "max_abs_diff": diff, "rows_equal": bool((j["n_rows"] == j["n_rows_ref"]).all())}


# ------------------------------------------------------------------------------------------ markdown

def fmt(p, lo, hi, sign=False) -> str:
    f = "{:+.3f}" if sign else "{:.3f}"
    return f"{f.format(p)} [{f.format(lo)}, {f.format(hi)}]"


def fit_table() -> list[str]:
    md = ["| view | model | meshes | failed (numerically) | fit RMS mm, median (max) | NICP resid. mm, median | s/mesh, median | "
          "region vertices |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for v in VIEW_ORDER:
        for m, p in fit_files(v).items():
            if not p.exists():
                continue
            with np.load(p) as z:
                n, nf = len(z["subjects"]), len(z["failed"])
                md.append(f"| {v} | {m} | {n} | {nf} ({nf / n:.1%}) | {np.nanmedian(z['rms_mm']):.2f} "
                          f"({np.nanmax(z['rms_mm']):.2f}) | {np.nanmedian(z['nicp_resid_mm']):.2f} | "
                          f"{np.median(z['seconds']):.1f} | {len(z['region_vertices'])} |")
    return md


def fit_table_e1() -> list[str]:
    """Fit of the variants and surface error (sect. 3 of the amendment) per (view, model, fit)."""
    md = ["| view | model | fit | meshes | failed (numerically) | surface mm: median | p95 (median over meshes) | "
          "p95 max | input -> M kept | B: corresp. kept M -> inp. / inp. -> M | s/mesh (NICP + A + B + surface) |",
          "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for v in VIEW_ORDER:
        for m, p in fit_files(v).items():
            q = p.with_name("fit_e1.npz")
            if not q.exists():
                continue
            with np.load(q) as z:
                n, S = len(z["subjects"]), z["surf"]
                for k, (lab, nf) in enumerate((("original", "-"), ("vA", len(z["failed_va"])), ("vB", len(z["failed_vb"])))):
                    kept = np.nanmedian(z["vb_kept"], axis=0) if lab == "vB" else None
                    md.append(f"| {v} | {m} | {lab} | {n} | {nf if lab != 'original' else 'see above'} | "
                              f"{np.nanmedian(S[:, k, 0]):.2f} | {np.nanmedian(S[:, k, 1]):.2f} | {np.nanmax(S[:, k, 1]):.2f} | "
                              f"{np.nanmedian(S[:, k, 4]):.2f} | "
                              + (f"{kept[0]:.2f} / {kept[1]:.2f}" if kept is not None else "-") + " | "
                              + (f"{np.median(z['seconds']):.1f}" if lab == "vB" else "-") + " |")
    return md


def pilot_table() -> list[str]:
    """Scores of the pilot (S, sect. 2 of the amendment) and the choice, per model."""
    root = bp.OUT_ROOT / "pilot_e1"
    J = {m: json.loads((root / f"{m}.json").read_text()) for m in bp.MODELS if (root / f"{m}.json").exists()}
    if not J:
        return []
    keys = list(next(iter(J.values()))["score"])
    md = ["| fit | " + " | ".join(f"S {m}" for m in J) + " |", "| --- |" + " --- |" * len(J)]
    for k in keys:
        lab = k if k in ("orig", "va") else "vB sigma {} tau {} iter {}".format(*k.split("|")[1:])
        md.append(f"| {lab} | " + " | ".join(f"{J[m]['score'][k]:.4f}" + (" **chosen**" if J[m]["choice"]["key"] == k else "")
                                           for m in J) + " |")
    md += [""] + [f"- {m}: choice {J[m]['choice']}, fits failed in the pilot {sum(len(x) for x in J[m]['failed'].values())}, "
                  f"{J[m]['wall_s'] / 60:.0f} min" for m in J]
    return md


def results_e1(P: pd.DataFrame, info: dict, ctrl: dict) -> list[str]:
    """Sections of amendment 1 at the end of results.md."""
    sha = (bp.OUT_ROOT / "PROTOCOL_amendment_1.sha256")
    sha = sha.read_text().split()[0] if sha.exists() else "?"
    md = ["# Amendment 1 (POST HOC): variants A and B, surface error", "",
          f"Protocol `PROTOCOL_amendment_1.md` (sha256 `{sha}`), written after the numbers above. Columns `vA` = "
          "without expression on the neutral views (on `faceverse` free expression with the declared prior), `vB` = "
          "model in the loop. Same rows and replicates; numbers in `spearman_e1.csv` and `paired_e1.csv`.", "",
          "## Pilot (not evaluated subjects, without GT)", ""] + pilot_table() + \
         ["", "## Fit of the variants and surface error", ""] + fit_table_e1() + \
         ["", "## Checks of the amendment", "", "```", json.dumps(ctrl, indent=1),
          json.dumps({v: {k: x[k] for k in ("rows_total", "rows_mask", "nan_rows_by_new_column")} for v, x in info.items()},
                     indent=1), "```", ""]
    R = P[(P["kind"] == "rho") & (P["baseline"] == "-")]
    neg = []
    for v in VIEW_ORDER:
        x = R[R["domain"] == v]
        if x.empty:
            continue
        md += [f"## {v}, amendment 1 ({int(x['n_rows'].iloc[0])} rows)", "", "Spearman with the GT (rho, 95% CI):", "",
               "| method | FR | SR |", "| --- | --- | --- |"]
        rows = [(c, LABEL[c], "baseline", LABEL[c]) for c in NEW[:-1] + NEW_E1] + \
            [(c, lab, c.split("|")[0], c.split("|")[1]) for c, lab in REF_ARMS]
        for c, lab, arm, dist in rows:
            cells = []
            for g in fp.GTS:
                r = x[(x["arm"] == arm) & (x["distance"] == dist) & (x["gt"] == g)]
                cells.append(fmt(r.iloc[0].arm_point, r.iloc[0].arm_ci_low, r.iloc[0].arm_ci_high) if len(r) else "-")
            md.append(f"| {lab} | " + " | ".join(cells) + " |")
        md += ["", "Paired deltas, arm - competitor of the variants (95% CI, P(delta <= 0)):", ""]
        D = P[(P["domain"] == v) & (P["kind"] == "rho") & P["baseline"].isin([LABEL[c] for c in NEW_E1])]
        for g, arms in (("fr", ("factorized_s1234|form_cal", "factorized_s2345|form_cal", "ctrlfr_s1234|z", "ctrlfr_s2345|z")),
                        ("sr", ("factorized_s1234|shape", "factorized_s2345|shape", "ctrlfr_s1234|z", "ctrlfr_s2345|z"))):
            hdr = [dict(REF_ARMS)[a] for a in arms]
            md += [f"GT {g.upper()}:", "", "| competitor | " + " | ".join(hdr) + " |", "| --- |" + " --- |" * len(arms)]
            for c in NEW_E1:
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
                        neg.append(f"{v} {g.upper()}: {dict(REF_ARMS)[a]} - {LABEL[c]} = {fmt(r.delta, r.ci_low, r.ci_high, True)}")
                md.append(f"| {LABEL[c]} | " + " | ".join(cells) + " |")
            md.append("")
    md[md.index("## Pilot (not evaluated subjects, without GT)"):md.index("## Pilot (not evaluated subjects, without GT)")] = \
        ["**Cells with CI below 0 (competitor ahead of the arm) among the declared deltas:** " +
         (f"{len(neg)}: " + "; ".join(neg) if neg else "none") + ".", ""]
    return md


def write_results(P: pd.DataFrame, info: dict, ctrl: dict) -> None:
    out = bp.OUT_ROOT
    sha = (out / "PROTOCOL.sha256").read_text().split()[0] if (out / "PROTOCOL.sha256").exists() else "?"
    md = ["# Parametric competitors (GNM, FLAME 2023 Open) and varifold: results", "",
          f"Protocol `PROTOCOL.md` (sha256 `{sha}`), code `experiments/baselines_param/`. Rows, GT and replicates of "
          "`v3_work/trainer/tools/fact_paired.py` (imported, not modified). 95% percentile CI, 1000 replicates over "
          "subjects. All numbers in `spearman.csv` (values) and `paired.csv` (values and deltas, also partial and "
          "lower quintile).", ""]
    concl = out / "conclusions.md"
    if concl.exists():                                   # written by hand on the numbers below
        md += [concl.read_text().strip(), ""]
    md += ["## Fit", ""] + fit_table() + [""]
    md += ["## Checks", "", "```", json.dumps(ctrl, indent=1), json.dumps(info, indent=1), "```", ""]
    R = P[(P["kind"] == "rho") & (P["baseline"] == "-")]
    for v in VIEW_ORDER:
        x = R[R["domain"] == v]
        if x.empty:
            continue
        md += [f"## {v} ({x['group'].iloc[0]}, {int(x['n_rows'].iloc[0])} righe)", "",
               "Spearman with the GT (rho, 95% CI):", "", "| method | FR | SR |", "| --- | --- | --- |"]
        rows = [(c, LABEL[c], "baseline", LABEL[c]) for c in NEW] + \
            [(c, lab, c.split("|")[0], c.split("|")[1]) for c, lab in REF_ARMS] + \
            [(c, fp.BASELINES[c], "baseline", fp.BASELINES[c]) for c in REF_BL]
        for c, lab, arm, dist in rows:
            cells = []
            for g in fp.GTS:
                r = x[(x["arm"] == arm) & (x["distance"] == dist) & (x["gt"] == g)]
                cells.append(fmt(r.iloc[0].arm_point, r.iloc[0].arm_ci_low, r.iloc[0].arm_ci_high) if len(r) else "-")
            if any(cl != "-" for cl in cells):
                md.append(f"| {lab} | " + " | ".join(cells) + " |")
        md += ["", "Paired deltas, arm - competitor (rho, same rows and replicates; 95% CI, P(delta <= 0)):", ""]
        D = P[(P["domain"] == v) & (P["kind"] == "rho") & P["baseline"].isin([LABEL[c] for c in NEW])]
        for g, arms in (("fr", ("factorized_s1234|form_cal", "factorized_s2345|form_cal", "ctrlfr_s1234|z", "ctrlfr_s2345|z")),
                        ("sr", ("factorized_s1234|shape", "factorized_s2345|shape", "ctrlfr_s1234|z", "ctrlfr_s2345|z"))):
            hdr = [dict(REF_ARMS)[a] for a in arms]
            md += [f"GT {g.upper()}:", "", "| competitor | " + " | ".join(hdr) + " |", "| --- |" + " --- |" * len(arms)]
            for c in NEW:
                cells = []
                for a in arms:
                    arm, dist = a.split("|")
                    r = D[(D["arm"] == arm) & (D["distance"] == dist) & (D["gt"] == g) & (D["baseline"] == LABEL[c])]
                    cells.append(fmt(r.iloc[0].delta, r.iloc[0].ci_low, r.iloc[0].ci_high, True) +
                                 f", P {r.iloc[0].p_le0:.3f}" if len(r) else "-")
                md.append(f"| {LABEL[c]} | " + " | ".join(cells) + " |")
            md.append("")
    if (out / "paired_e1.csv").exists() and (out / "controls_e1.json").exists():
        c1 = json.loads((out / "controls_e1.json").read_text())
        md += results_e1(pd.read_csv(out / "paired_e1.csv"), c1["info"], c1["paired_csv"])
    if (out / "paired_e2.csv").exists() and (out / "controls_e2.json").exists():
        import bp_paired_e2                              # amendment 2 (sections at the end)
        md += bp_paired_e2.results_e2()
    if (out / "controls_e3.json").exists():
        import bp_paired_e3                              # amendment 3 (sections at the end)
        md += bp_paired_e3.results_e3()
    (out / "results.md").write_text("\n".join(md) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--views", default=",".join(VIEW_ORDER))
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--summary-only", action="store_true", help="only results.md from the csv files already written")
    p.add_argument("--e1", action="store_true", help="amendment 1: columns of variants A and B, outputs *_e1")
    a = p.parse_args()
    out = bp.OUT_ROOT
    # neutral view: the embeddings of the arms live outside c3f_eval (in memory, fact_paired is not touched)
    fp.VIEWS["faceverse_neutral"] = ("fvn", "mesh_pair_nocrop")
    fp.FORM_DIR["fvn"] = os.path.relpath(NEUTRAL_EMB, fp.EVAL)
    fp.BASELINES.update(LABEL)
    if a.summary_only:
        write_results(pd.read_csv(out / "paired.csv"), *json.loads((out / "controls.json").read_text()).values())
        return
    if a.e1:
        COLS[:] = NEW + NEW_E1
    recs, info = [], {}
    for view in a.views.split(","):
        r, info[view] = run_view(view, a.n_boot, a.workers)
        recs += r
    P = pd.DataFrame(recs)
    if a.e1:
        P.to_csv(out / "paired_e1.csv", index=False)
        P[P["baseline"] == "-"].to_csv(out / "spearman_e1.csv", index=False)
        c1 = {"info": info, "paired_csv": controls_e1(P), "factorized_paired": controls(P)}
        (out / "controls_e1.json").write_text(json.dumps(c1, indent=1) + "\n")
        print(json.dumps(c1["paired_csv"], indent=1), flush=True)
        write_results(pd.read_csv(out / "paired.csv"), *json.loads((out / "controls.json").read_text()).values())
        return
    P.to_csv(out / "paired.csv", index=False)
    P[P["baseline"] == "-"].to_csv(out / "spearman.csv", index=False)
    ctrl = controls(P)
    (out / "controls.json").write_text(json.dumps({"info": info, "factorized_paired": ctrl}, indent=1) + "\n")
    print(json.dumps(ctrl, indent=1), flush=True)
    write_results(P, info, ctrl)


if __name__ == "__main__":
    main()
