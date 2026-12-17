#!/usr/bin/env python3
"""Rows of the composite fits (GNM Head, FLAME 2023) of the appendix tables with the CANONICAL reading, and transparency
table of the two readings (POST HOC, DESCRIPTIVE).

    sbatch experiments/mm_agreement/ma_appendix.sbatch     (stages run, xtemplate, fewshot, tex in sequence; READS THE GT, also Ava)
    v3_work/unified_gt/run.sh experiments/mm_agreement/ma_appendix.py <run|xtemplate|fewshot|tex> --workers N   (one stage)

Canonical reading of the vB fits = the one of tab:main (``ma_tabmain``): composition sqrt((S_i - S_j)^2 + S_i S_j (k_can d_P)^2)
for FR ("size + shape"), FR between the identity meshes ("identity mesh", = "FR on fit" of supp:tab:mm) and canonical d_P
for SR, on the 1,478 points of the FR region (``ma_fits.canonical``, k_can from ``fits/k.json``). Here
only the reading of the fits changes; rows, masks, replicates and statistics are those of the existing generators:
  * full FR/SR matrices (supp:tab:full_fr, full_sr) and transparency table: ``ma_tabmain.run_view`` on all the
    domains, with FORMA-Compact s1 added to ours (paired differences FORMA - fit in the two readings); MdAE in mm on
    Ava-256 and its paired differences from ``fits/agreement.csv`` and ``fits/deltas.csv`` (``ma_fits.py``, already computed);
  * discretization cost and invariance (tab:xdisc, supp:tab:xdisc, xdisc_inv): ``cd_eval.view_data``,
    ``cost_view`` and ``invariance`` with the canonical matrices (subject, variant) on the keys of the view;
  * ranking stability (supp:tab:rankstab, table_xdisc_v2): ``rs.method_values`` and ``rs.summarize`` (ref_fixed);
  * few-shot adaptation (supp:tab:fewshot, family "3DMM fit"): ``fs_eval.py eval`` with the fr, sr, comp readings of the fits
    replaced by the canonical ones (coefficients unchanged);
  * cross-template (table_xdisc_v2, template columns; GNM only, FLAME 2023 is not fitted on those meshes):
    ``ct_ext.evaluate`` with the canonical composition from the vb_beta already saved in ``pairs_ext``.
Checks: the model-region columns recomputed here against cost.csv, invariance.csv, summary_xdisc.csv and
canonical_comp/, xtemplate_ext/summary.csv, few_shot/deltas.csv (families without fits) and, for the canonical
FR of the identity meshes, the MdAE in mm of fits/agreement.csv; the model-region LaTeX rows generated here = those of
``paper/main_paper.tex`` (reading).

Outputs: ``experiments/runs/evidence/posthoc/mm_agreement/fits/canonical_appendix/`` (``spearman.csv``, ``deltas.csv``,
``cost.csv``, ``invariance.csv``, ``rankstab.csv``, ``xtemplate.csv``, ``few_shot/``, ``controls.json``, ``results.md``) and, with
``tex``, in ``paper/drafts/latex_20261027/``: ``appendix_fit_rows.tex``, ``table_xdisc_v2.tex``, ``supp_tab_fit_readings.tex``.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

THIS = Path(__file__).resolve().parent
REPO = THIS.parents[1]
OUT = REPO / "experiments/runs/evidence/posthoc/mm_agreement/fits/canonical_appendix"
FITS_DIR = OUT.parent
FS_WORK = REPO / "experiments/runs/few_shot_canonical"                   # replicates and heads of the canonical few-shot (outside git)
EV = REPO / "experiments/runs/evidence"
TEX = REPO / "paper/drafts/latex_20261027"
FITS = {"gnm": "GNM fit", "flame2023": "FLAME 2023 fit"}
DEV = ("hifi3d", "facescape", "faceverse", "faceverse_neutral")
COMPACT = {"factorized_s1234": "Compact s1"}


# ------------------------------------------------------------------------------------------------------ run

def spearman_all(ns: dict, Kc: dict, workers: int, ctrl: dict) -> None:
    """ma_tabmain.run_view on all domains with FORMA-Compact s1 among ours; check against canonical_comp/."""
    import bp_paired_e2 as bpe2
    import cgt
    import ma
    import ma_fits as mf
    import ma_tabmain as mt
    mt.OURS = {**COMPACT, **mt.OURS}                    # run_view and columns read OURS and GT_OF of the module
    mt.GT_OF.update({f"{p}|{r}": g for p in COMPACT for g, r in mt.READ.items()})
    mt.GT_OF.update({f"{m}|{r}|fr": "fr" for m in FITS for r in ("canonica", "modello")})
    base_columns, cn = mt.columns, cgt.Canon()
    fr_can = {}                                         # (view, model) -> canonical FR on the rows, for the check in mm

    def columns(v: str, X: dict, Kc: dict) -> tuple[dict, dict]:
        """The columns of ma_tabmain plus the FR of the identity meshes ("identity mesh" rows): canonical (= "FR on fit"
        of supp:tab:mm, ``ma_fits.canonical``) and of the model region (``<m>_vb_fr``, check)."""
        cols, ctrl_ = base_columns(v, X, Kc)
        bpv = X.get("bp_view", v)
        for m in FITS:
            can = mf.canonical(cn, mf.full_model(m), mf.betas(bpv, m, X["keys"]), bpe2.fit_context(bpv, m)["used"], Kc[m])
            cols[f"{m}|canonica|fr"] = fr_can[(v, m)] = can["fr"][X["ia"], X["ib"]]
            cols[f"{m}|modello|fr"] = X["cols"][f"{m}_vb_fr"]
        return cols, ctrl_

    mt.columns = columns
    agr = pd.read_csv(FITS_DIR / "agreement.csv").query("stat == 'mdae'").set_index(["dominio", "colonna"])
    S, D, mm = [], [], []
    for v in ma.VIEWS:
        X = ma.load(v, ns)
        s, d, ctrl[f"spearman|{v}"] = mt.run_view(v, X, ns, Kc, workers)
        S, D = S + s, D + d
        # canonical FR of the identity meshes = the one of supp:tab:mm: MdAE (mm) recomputed against fits/agreement.csv
        rows = X["rows"]
        for m in FITS:
            V = ma.boot(ma.Pair(fr_can[(v, m)][rows], X["gt"][rows]), X["sa"][rows], X["sb"][rows], X["counts"])
            r = agr.loc[(v, f"{m}|canonica|fr")]
            lo, hi = ma.ci(V[:, ma.STATS.index("mdae")])
            mm.append(max(abs(V[0, ma.STATS.index("mdae")] - r["valore"]), abs(lo - r["lo"]), abs(hi - r["hi"])))
        print(f"[ma-app] spearman {v}: {ctrl[f'spearman|{v}']['secondi']:.0f}s", flush=True)
        del X
    ctrl["fr_canonica_vs_supp_mm_mdae"] = {"righe_compared": len(mm), "max_abs": float(max(mm))}
    S, D = pd.DataFrame(S), pd.DataFrame(D)
    S.to_csv(OUT / "spearman.csv", index=False)
    D.to_csv(OUT / "deltas.csv", index=False)
    old = {n: pd.read_csv(mt.OUT / f"{n}.csv") for n in ("spearman", "deltas")}
    ks = {"spearman": (["dominio", "colonna", "gt"], ["rho", "ic_lo", "ic_hi"]),
          "deltas": (["dominio", "nostro", "fit", "regione", "gt"], ["delta", "ic_lo", "ic_hi"])}
    for n, new in (("spearman", S), ("deltas", D)):
        k, v = ks[n]
        m = new.merge(old[n], on=k, suffixes=("", "_old"))
        ctrl[f"vs_canonical_comp_{n}"] = {"righe_compared": int(len(m)), "righe_vecchie": int(len(old[n])),
                                          "max_abs": float(max((m[c] - m[c + "_old"]).abs().max() for c in v))}


def canonical_matrices(v: str, keys: list, Kc: dict) -> tuple[dict, dict]:
    """Canonical (n, n) matrices on the keys of the view: ``<m>_can_comp`` and ``<m>_can_fr`` (FR), ``<m>_can_dp`` (SR)."""
    import bp_paired_e2 as bpe2
    import cgt
    import ma_fits as mf
    cn = cgt.Canon()
    out, ctrl = {}, {}
    for m in FITS:
        can = mf.canonical(cn, mf.full_model(m), mf.betas(v, m, keys), bpe2.fit_context(v, m)["used"], Kc[m])
        out[f"{m}_can_comp"], out[f"{m}_can_fr"], out[f"{m}_can_dp"] = can["comp"], can["fr"], can["dp"]
        ctrl[m] = can["ctrl"]
    return out, ctrl


def xdisc_all(ns: dict, Kc: dict, workers: int, ctrl: dict) -> None:
    """Cost, invariance and ranking stability with the canonical columns (and those of the model as a check)."""
    sys.path.insert(0, str(REPO / "experiments/rank_stability"))
    import rs
    cd = ns["cd"]
    new = [f"{m}_can_{r}" for m in FITS for r in ("comp", "fr", "dp")]
    old = [f"{m}_vb_{r}" for m in FITS for r in ("comp", "fr", "sr")]
    topos = list(cd.NOCROP)
    pairs = [(a, b) for a in topos for b in topos if a != b]
    C, I, R = [], [], []
    for v in DEV:
        t0 = time.time()
        X = cd.view_data(v, ns["pdirs"])
        idx, rows = X["idx"], X["rows"]
        ia = np.asarray([idx.pos[k] for k in zip(rows["subject_a"].astype(str), rows["topology_a"].astype(str))])
        ib = np.asarray([idx.pos[k] for k in zip(rows["subject_b"].astype(str), rows["topology_b"].astype(str))])
        M, cc = canonical_matrices(v, list(idx.keys), Kc)
        X["D"].update(M)
        X["cols"].update({c: x[ia, ib] for c, x in M.items()})
        keep = list(cd.COLS)
        cd.COLS[:] = new + old                          # cost_view reads COLS of the module: only the fits
        try:
            c, info = cd.cost_view(v, X, workers)
        finally:
            cd.COLS[:] = keep
        C += c
        I += cd.invariance(v, X["D"], idx, new + old)
        ids = list(idx.subjects)
        cnt = rs.counts(len(ids))
        Vr = {c: rs.method_values(X["D"][c], idx.pos, ids, topos, pairs, "ref_fixed", "original")
              for c in ("gnm_can_comp", "flame2023_can_comp", "gnm_vb_comp", "flame2023_vb_comp")}
        R += rs.summarize("xdisc", v, "tutte", "ref_fixed", Vr, [], [], cnt)[0]
        nc = X["mask"] & (X["ta"] != "crop") & (X["tb"] != "crop")    # the rows of the groups used (crop: beta NaN)
        ctrl[f"xdisc|{v}"] = {**cc, **info, "non_finite_canonica_su_mask_without_crop": {
            c: int((~np.isfinite(X["cols"][c]) & nc).sum()) for c in new}, "righe_mask_without_crop": int(nc.sum()),
            "secondi": time.time() - t0}
        print(f"[ma-app] xdisc {v}: {time.time() - t0:.0f}s", flush=True)
        del X
    C, I, R = pd.DataFrame(C), pd.DataFrame(I), pd.DataFrame(R)
    C.to_csv(OUT / "cost.csv", index=False)
    I.to_csv(OUT / "invariance.csv", index=False)
    R.to_csv(OUT / "rankstab.csv", index=False)
    # checks: model columns = sources of the current tables; canonical pooled different = spearman.csv from here
    src = {"cost": (pd.read_csv(EV / "cross_discretization/cost.csv"), ["dominio", "gt", "colonna", "lettura"],
                    ["stessa", "stessa_lo", "stessa_hi", "different", "different_lo", "different_hi", "delta", "delta_lo", "delta_hi"]),
           "invariance": (pd.read_csv(EV / "cross_discretization/invariance.csv"), ["dominio", "colonna", "coppia"],
                          ["auc", "rapporto_median"]),
           "rankstab": (pd.read_csv(EV / "rank_stability/summary_xdisc.csv").query(
               "sottoinsieme == 'tutte' and riferimento == 'ref_fixed'"), ["dominio", "metodo", "metrica"],
               ["mediana", "lo", "hi"])}
    for n, new_df in (("cost", C), ("invariance", I), ("rankstab", R)):
        s, k, v = src[n]
        m = new_df.merge(s, on=k, suffixes=("", "_src"))
        ctrl[f"modello_vs_fonte_{n}"] = {"righe_compared": int(len(m)),
                                         "max_abs": float(max((m[c] - m[c + "_src"]).abs().max() for c in v))}
    sp = pd.read_csv(OUT / "spearman.csv")
    x = C[C["lettura"] == "pooled"].assign(col=lambda d: d["colonna"].str.replace("_can_", "|canonica|"))
    m = x.merge(sp, left_on=["dominio", "gt", "col"], right_on=["dominio", "gt", "colonna"])
    m = m[((m["gt"] == "fr") & m["col"].str.endswith(("comp", "fr"))) | ((m["gt"] == "sr") & m["col"].str.endswith("dp"))]
    ctrl["canonica_pooled_vs_spearman"] = {"righe_compared": int(len(m)), "max_abs": float(max(
        (m["different"] - m["rho"]).abs().max(), (m["different_lo"] - m["ic_lo"]).abs().max(),
        (m["different_hi"] - m["ic_hi"]).abs().max()))}


def xtemplate_all(Kc: dict, workers: int, ctrl: dict) -> None:
    """Cross-template (variant common): ``ct_ext.evaluate`` with the canonical composition of the GNM fit next to the
    readings of the extended benchmark (vb_beta already saved in ``pairs_ext``; FLAME 2023 is not fitted on these meshes);
    check: all rows of ``xtemplate_ext/summary.csv`` recomputed here."""
    import bp_paired_e2 as bpe2
    import cgt
    import ma_fits as mf
    sys.path.insert(0, str(REPO / "experiments/cross_template"))
    import ct_common as K
    import ct_ext as X
    X.mm_frame()                                        # as ct_ext.main
    cn, fmod, read = cgt.Canon(), mf.full_model("gnm"), X.ext_readings

    def with_canonical(source: str, names: list) -> tuple[dict, dict]:
        D, c = read(source, names)
        z = X.load_ext(source, "gnm", names)
        can = mf.canonical(cn, fmod, z["vb_beta"][z["ii"]], bpe2.fit_context(X.view_of(source), "gnm")["used"],
                           Kc["gnm"])
        D["gnm_can_comp"], c["gnm_canonica"] = can["comp"], can["ctrl"]
        return D, c

    X.ext_readings = with_canonical                     # evaluate reads ext_readings of the module
    rows = []
    for s in K.SOURCES:
        t0 = time.time()
        r, c = X.evaluate(s, workers)
        rows += r
        ctrl[f"xtemplate|{s}"] = {**c, "secondi": time.time() - t0}
        print(f"[ma-app] xtemplate {s}: {time.time() - t0:.0f}s", flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "xtemplate.csv", index=False)
    m = R.merge(pd.read_csv(EV / "xtemplate_ext/summary.csv"), on=["metodo", "dominio", "metrica"], suffixes=("", "_src"))
    ctrl["xtemplate_vs_summary"] = {"righe_compared": int(len(m)),
                                    "max_abs": float(max((m[c] - m[c + "_src"]).abs().max() for c in ("valore", "lo", "hi")))}


def fewshot_all(Kc: dict, workers: int, ctrl: dict) -> None:
    """supp:tab:fewshot: ``fs_eval.py eval`` unchanged with the readings of the vB fits of the ``fit_vb`` family (``<m>_vb_fr``,
    ``_vb_sr``, ``_vb_comp`` of ``fm.fit_columns``) replaced by the canonical ones (FR of the identity meshes, d_P, composition
    with k_can); ``_vb_coef`` unchanged. Working outputs in ``FS_WORK`` (replicates outside git), CSVs and checks in
    ``OUT/few_shot``; check: the rows of the families without fits = those of ``few_shot/deltas.csv``."""
    import shutil
    sys.path.insert(0, str(REPO / "experiments/few_shot"))
    import fs_common as fc
    import fs_eval as fe
    import fm_eval as fm                                # the same module that fs_eval.frame imports
    base = fm.fit_columns

    def fit_columns(domain: str, idx) -> tuple[dict, dict]:
        F, c = base(domain, idx)
        M, cc = canonical_matrices(domain, list(idx.keys), Kc)
        for m in FITS:
            F[f"{m}_vb_fr"], F[f"{m}_vb_sr"], F[f"{m}_vb_comp"] = M[f"{m}_can_fr"], M[f"{m}_can_dp"], M[f"{m}_can_comp"]
        return F, {**c, "canonica": cc}

    fm.fit_columns = fit_columns
    old = pd.read_csv(fc.EVID / "deltas.csv")
    sys.argv = ["fs_eval.py", "eval", "--workers", str(workers), "--out", str(FS_WORK)]
    fe.main()
    (OUT / "few_shot").mkdir(exist_ok=True)
    for f in ("spearman.csv", "deltas.csv", "choices.csv", "crossover.csv", "controls.json"):
        shutil.copy(FS_WORK / f, OUT / "few_shot" / f)
    new = pd.read_csv(OUT / "few_shot/deltas.csv")
    k = ["dominio", "k", "gt", "braccio", "contro"]
    m = new.merge(old, on=k, suffixes=("", "_src"))
    m = m[~m["contro"].isin(["fit_vb", "tutte", "best"])]
    ctrl["fewshot_families_senza_fit_vs_fonte"] = {
        "righe_compared": int(len(m)), "max_abs": float(max((m[c] - m[c + "_src"]).abs().max() for c in ("delta", "ic_lo", "ic_hi")))}
    # K1 of fs_eval (nocrop rows of the matrix, replicates of the matrix) on the replaced fit columns: = the canonical
    # cells of spearman.csv from here (point and CI with diag.ci, as the K1 of fs_eval)
    S = pd.read_csv(OUT / "spearman.csv").set_index(["dominio", "colonna", "gt"])
    diffs = []
    with np.load(FS_WORK / "reps.npz") as z:
        for d in fc.DOMAINS:
            for m_ in FITS:
                for r, can, g in (("fr", "fr", "fr"), ("sr", "dp", "sr"), ("comp", "comp", "fr")):
                    p, lo, hi, _ = fe.diag.ci(z[f"{('K1', d)}|{m_}_vb_{r}|{g}"])
                    q = S.loc[(d, f"{m_}|canonica|{can}", g)]
                    diffs.append(max(abs(p - q["rho"]), abs(lo - q["ic_lo"]), abs(hi - q["ic_hi"])))
    ctrl["fewshot_K1_fit_vs_canonica"] = {"righe_compared": len(diffs), "max_abs": float(max(diffs))}
    k1 = json.loads((FS_WORK / "controls.json").read_text())["K1"]
    fit = [k for k in k1["cells"] if any(f"_vb_{r}|" in k for r in ("fr", "sr", "comp"))]
    ctrl["fewshot_K1_interno"] = {
        "pass": k1["pass"], "max_abs_diff": k1["max_abs_diff"],
        "max_abs_diff_without_replaced_fits": max(v["diff"] for k, v in k1["cells"].items() if k not in fit),
        "note": "the internal K1 of fs_eval compares the columns with full_matrix/spearman.csv, where the fits are read on the "
                "model region: on the replaced columns (fr, sr, comp of the fits) it diverges by construction and "
                "pass = false; the other cells coincide and the replaced ones = canonical spearman.csv "
                "(fewshot_K1_fit_vs_canonica)"}


# ------------------------------------------------------------------------------------------------------ tex

def u3(x: float) -> str:
    return f"{x:.3f}".replace("-", "$-$")


def s3(x: float) -> str:
    return f"{x:+.3f}".replace("-", "$-$")


def ci(r, k="rho", lo="ic_lo", hi="ic_hi", f=u3) -> str:
    return f"\\ci{{{f(r[k])}}}{{{f(r[lo])}}}{{{f(r[hi])}}}"


def csv_lines(path: Path, keys: list) -> pd.DataFrame:
    """CSV with the line of the file (``_line``, header = 1) and the index ``keys``, for the provenance comments."""
    d = pd.read_csv(path)
    return d.assign(_line=np.arange(2, len(d) + 2)).set_index(keys)


def spans(lines) -> str:
    """[2, 3, 4, 9] -> '2-4,9' (as cd_tex.spans)."""
    out = []
    for n in sorted(set(int(x) for x in lines)):
        if out and n == out[-1][1] + 1:
            out[-1][1] = n
        else:
            out.append([n, n])
    return ",".join(f"{a}-{b}" if b > a else f"{a}" for a, b in out)


FS_DOM = {"hifi3d": "HIFI3D", "facescape": "FaceScape", "faceverse": "FaceVerse", "faceverse_neutral": "FV neutral"}
FS_ARM = {"factorized_s1234": "s1", "factorized_s2345": "s2"}


class Rows:
    """The fit rows of every table, in the given reading (``canonica`` | ``modello``), formatted as the generators do.
    Each row carries in a comment the rows of the ``canonical_appendix/`` CSVs it comes from."""

    def __init__(self):
        self.S = csv_lines(OUT / "spearman.csv", ["dominio", "colonna", "gt"])
        self.C = csv_lines(OUT / "cost.csv", ["dominio", "gt", "colonna", "lettura"])
        self.I = pd.read_csv(OUT / "invariance.csv").assign(_line=lambda d: np.arange(2, len(d) + 2))
        self.R = csv_lines(OUT / "rankstab.csv", ["dominio", "metodo", "metrica"])
        self.F = {reg: csv_lines(p / "deltas.csv", ["dominio", "k", "gt", "braccio", "contro"])
                  for reg, p in (("canonica", OUT / "few_shot"), ("modello", EV / "few_shot"))}
        self.src: dict = {}

    def use(self, f: str, line) -> None:
        self.src.setdefault(f, []).append(line)

    def row(self, text: str, reg: str) -> str:
        """LaTeX row; in the canonical reading, comment with the CSV rows used."""
        src, self.src = self.src, {}
        if reg != "canonica":
            return text
        return text + "  % " + "; ".join(f"canonical_appendix/{f}:{spans(n)}" for f, n in src.items())

    @staticmethod
    def col(m: str, reg: str, kind: str, xdisc: bool = False) -> str:
        """kind: comp (size + shape), fr (identity mesh, FR), sr (identity mesh, pre-shape: d_P in the canonical reading)."""
        r = "dp" if kind == "sr" and reg == "canonica" else kind
        return f"{m}_{'can' if reg == 'canonica' else 'vb'}_{r}" if xdisc else f"{m}|{reg}|{r}"

    @staticmethod
    def label(m: str, kind: str, pre: bool = False) -> str:
        return f"{FITS[m]}$^\\dagger$, " + {"comp": "size + shape", "fr": "identity mesh",
                                           "sr": "identity mesh" + (" (pre-shape)" if pre else "")}[kind]

    def full(self, m: str, reg: str, kind: str) -> str:
        g = "sr" if kind == "sr" else "fr"
        cells = []
        for v in ("hifi3d", "facescape", "faceverse", "faceverse_neutral", "famos", "ava256"):
            r = self.S.loc[(v, self.col(m, reg, kind), g)]
            self.use("spearman.csv", r["_line"])
            cells.append(ci(r))
        return self.row(self.label(m, kind, True) + " & " + " & ".join(cells) + " \\\\", reg)

    def xdisc(self, m: str, reg: str, kind: str) -> str:
        g = "sr" if kind == "sr" else "fr"
        cells = []
        for v in DEV:
            r = self.C.loc[(v, g, self.col(m, reg, kind, True), "pooled")]
            self.use("cost.csv", r["_line"])
            cells += [u3(r["stessa"]), u3(r["different"]), ci(r, "delta", "delta_lo", "delta_hi", s3)]
        return self.row(self.label(m, kind) + " & " + " & ".join(cells) + " \\\\", reg)

    def inv(self, v: str, c: str) -> tuple[float, float]:
        x = self.I[(self.I["dominio"] == v) & (self.I["colonna"] == c)].dropna(subset=["auc"])
        for n in x["_line"]:
            self.use("invariance.csv", n)
        return float(x["auc"].min()), statistics.median(x["rapporto_median"])

    def xdisc_inv(self, m: str, reg: str, kind: str) -> str:
        c = self.col(m, reg, kind, True)
        return self.row(self.label(m, kind) + " & " + " & ".join(
            f"{u3(a)} & {u3(b)}" for a, b in (self.inv(v, c) for v in DEV)) + " \\\\", reg)

    def tab_xdisc(self, reg: str) -> str:
        c = self.col("gnm", reg, "comp", True)
        cells = []
        for v in ("hifi3d", "facescape"):
            r = self.C.loc[(v, "fr", c, "pooled")]
            self.use("cost.csv", r["_line"])
            cells.append(f"{ci(r, 'delta', 'delta_lo', 'delta_hi', s3)} & {u3(self.inv(v, c)[0])}")
        return self.row("GNM fit, size + shape & " + " & ".join(cells) + " \\\\", reg)

    def rankstab(self, reg: str, metric: str) -> str:
        c = self.col("gnm", reg, "comp", True)
        cells = []
        for v in DEV:
            r = self.R.loc[(v, c, metric)]
            self.use("rankstab.csv", r["_line"])
            cells.append(ci(r, "mediana", "lo", "hi"))
        return self.row(self.label("gnm", "comp") + " & " + " & ".join(cells) + " \\\\", reg)

    def fewshot(self, reg: str, v: str, g: str, arm: str) -> str:
        cells = []
        for k in (5, 10, 20, 50):
            r = self.F[reg].loc[(v, k, g, arm, "fit_vb")]
            self.use("few_shot/deltas.csv", r["_line"])
            cells.append(ci(r, "delta", "ic_lo", "ic_hi", s3))
        return self.row(f"{FS_DOM[v]} & {g.upper()} & 3DMM fit$^\\dagger$, {FS_ARM[arm]} & " + " & ".join(cells) + " \\\\",
                        reg)

    def blocks(self, reg: str) -> list:
        """(table, [rows]) in the paper's order."""
        both = lambda f, kinds: [f(m, reg, k) for m in FITS for k in kinds]  # noqa: E731
        return [("tab:main (rows identical to supp:tab:full_fr, size + shape: replace together)",
                 [self.full(m, reg, "comp") for m in FITS]),
                ("tab:xdisc", [self.tab_xdisc(reg)]),
                ("supp:tab:full_fr", both(self.full, ("fr", "comp"))),
                ("supp:tab:full_sr", [self.full(m, reg, "sr") for m in FITS]),
                ("supp:tab:xdisc, (a) FR", both(self.xdisc, ("fr", "comp"))),
                ("supp:tab:xdisc, (b) SR", [self.xdisc(m, reg, "sr") for m in FITS]),
                ("supp:tab:xdisc_inv", both(self.xdisc_inv, ("fr", "comp"))),
                ("supp:tab:rankstab, Spearman", [self.rankstab(reg, "spearman")]),
                ("supp:tab:rankstab, overlap@10", [self.rankstab(reg, "overlap10")]),
                ("supp:tab:fewshot (family 3DMM fit: canonical fr, sr, comp readings)",
                 [self.fewshot(reg, v, g, arm) for v in FS_DOM for g in ("fr", "sr") for arm in FS_ARM])]


def appendix_rows(T: Rows) -> list:
    """appendix_fit_rows.tex; check: the model-region rows are those of main_paper.tex (without comment),
    with all their occurrences (the fit rows of tab:main reappear identical in supp:tab:full_fr)."""
    paper = [ln.split("  %")[0].rstrip() for ln in (REPO / "paper/main_paper.tex").read_text().splitlines()]
    pos: dict = {}
    for k, ln in enumerate(paper):
        pos.setdefault(ln, []).append(k + 1)
    L = ["% Generated by experiments/mm_agreement/ma_appendix.py tex; do not edit by hand.",
         "% Rows of the GNM/FLAME 2023 fits in the CANONICAL reading (1,478 FR points; composition with recalibrated k: GNM "
         "1.569, FLAME 1.513), to replace the indicated rows of paper/main_paper.tex. A row that appears in more than one "
         "place of the paper (e.g. tab:main and supp:tab:full_fr) lists all its lines: they must be replaced together.",
         "% Sources: experiments/runs/evidence/posthoc/mm_agreement/fits/canonical_appendix/ (CSV rows in a comment at the end of the line). "
         "Check: the same rows in the model-region reading coincide character by character with "
         "the current ones of the paper.", ""]
    md = []
    for (tab, new), (_, old) in zip(T.blocks("canonica"), T.blocks("modello")):
        miss = [o for o in old if o not in pos]
        assert not miss, f"{tab}: model-region row not found in main_paper.tex: {miss}"
        where = ["/".join(str(n) for n in pos[o]) for o in old]
        L.append(f"% {tab} (main_paper.tex lines " + ", ".join(where) + ")")
        L += new + [""]
        md += [f"### {tab}", ""] + [f"- lines {w}, before: `{o}`\n- after: `{n.split('  %')[0]}`"
                                    for w, o, n in zip(where, old, new)] + [""]
    (TEX / "appendix_fit_rows.tex").write_text("\n".join(L))
    return md


def xdisc_v2(T: Rows) -> None:
    """table_xdisc_v2 with the GNM fit row in the canonical reading: Delta and rho_rank of discretization and of
    template (check: the current cells = the model-region columns recomputed here)."""
    sys.path.insert(0, str(REPO / "paper/drafts"))
    import make_table_xdisc_v2 as x2
    X = pd.read_csv(OUT / "xtemplate.csv").set_index(["metodo", "dominio", "metrica"])

    def gnm(c: str) -> list:
        return [T.C.loc[(v, "fr", c, "pooled"), "delta"] for v in x2.DISC] + \
               [T.R.loc[(v, c, "spearman"), "mediana"] for v in x2.DISC] + \
               [X.loc[(c, v, k), "valore"] for k in ("delta", "rho_rank") for v in x2.TPL]

    table = []
    for _, items in x2.GROUPS:
        for name, m, grey in items:
            vals = x2.cells(m)
            if m["cost"] == "gnm_vb_comp":
                assert np.allclose(vals, gnm("gnm_vb_comp"), atol=1e-12), (vals, gnm("gnm_vb_comp"))
                vals = gnm("gnm_can_comp")
            table.append((vals, grey))
    (TEX / "table_xdisc_v2.tex").write_text(
        "% Generated by experiments/mm_agreement/ma_appendix.py tex with make_table_xdisc_v2.render: GNM fit row in the canonical "
        "reading (canonical_appendix/cost.csv, rankstab.csv, xtemplate.csv); caption unchanged.\n" + x2.render(table))


def transparency() -> None:
    """supp_tab_fit_readings.tex: composite fits in the two readings, Spearman FR/SR and MdAE on Ava-256, and
    paired differences FORMA (Compact s1, Full, Open) - fit; 95% subject-level bootstrap CI."""
    S = pd.read_csv(OUT / "spearman.csv").set_index(["dominio", "colonna", "gt"])
    D = pd.read_csv(OUT / "deltas.csv").set_index(["dominio", "nostro", "fit", "regione", "gt"])
    A = pd.read_csv(FITS_DIR / "agreement.csv").query("dominio == 'ava256' and stat == 'mdae'").set_index("colonna")
    M = pd.read_csv(FITS_DIR / "deltas.csv").query("dominio == 'ava256' and stat == 'dmdae'").set_index(
        ["nostro", "colonna_fit"])
    kk = json.loads((FITS_DIR / "k.json").read_text())
    doms = ("hifi3d", "facescape", "faceverse", "famos", "ava256")
    reads = {"modello": ("model region", "k_modello"), "canonica": ("canonical", "k_canonica")}
    fit_name = {"gnm": "GNM Head fit", "flame2023": "FLAME 2023 fit"}
    L = ["% Generated by experiments/mm_agreement/ma_appendix.py tex; do not edit by hand. Sources: "
         "posthoc/mm_agreement/fits/canonical_appendix/{spearman,deltas}.csv (Spearman), fits/agreement.csv and "
         "fits/deltas.csv (MdAE in mm on Ava-256, dmdae = MdAE(FORMA) - MdAE(fit)).",
         "% Spearman: positive delta = FORMA ahead; MdAE: negative delta = FORMA closer to FR. FORMA-Full: "
         "in-domain on the development domains and FaMoS ($^{\\mathrm{in}}$). Ava-256 descriptive only.",
         "\\begin{table*}[t]", "  \\centering", "  \\scriptsize", "  % CAPTION: authors", "  \\label{supp:tab:fit_readings}",
         "  \\setlength{\\tabcolsep}{2pt}", "  \\begin{adjustbox}{max width=\\textwidth}",
         "\\begin{tabular}{@{}ll" + "c" * 11 + "@{}}", "\\toprule",
         " & & \\multicolumn{5}{c}{FR} & \\multicolumn{5}{c}{SR} & MdAE (mm) \\\\",
         "\\cmidrule(lr){3-7}\\cmidrule(lr){8-12}\\cmidrule(lr){13-13}",
         " & Reading & " + " & ".join(["HIFI3D", "FaceScape", "FaceVerse", "FaMoS", "Ava-256"] * 2) + " & Ava-256 \\\\",
         "\\midrule"]
    for m in FITS:
        for reg, (lab, kkey) in reads.items():
            cells = [ci(S.loc[(v, Rows.col(m, reg, {"fr": "comp", "sr": "sr"}[g]), g)]) for g in ("fr", "sr") for v in doms]
            cells.append(ci(A.loc[f"{m}|{reg}|comp"], "valore", "lo", "hi", lambda x: f"{x:.2f}"))
            L.append(f"{FITS[m]}$^\\dagger$ & {lab}, $k{{=}}{kk[m][kkey]:.3f}$ & " + " & ".join(cells) + " \\\\")
    L.append("\\midrule")
    for p, lab in (("FORMA-Compact s1", "FORMA-Compact"), ("FORMA-Full", "FORMA-Full"), ("FORMA-Open", "FORMA-Open")):
        for m in FITS:
            for reg, (rl, _) in reads.items():
                ind = "$^{\\mathrm{in}}$" if p == "FORMA-Full" else ""
                cells = [ci(D.loc[(v, p, fit_name[m], reg, g)], "delta", "ic_lo", "ic_hi", s3) +
                         (ind if v != "ava256" else "") for g in ("fr", "sr") for v in doms]
                cells.append(ci(M.loc[(p, f"{m}|{reg}|comp")], "delta", "lo", "hi", lambda x: f"{x:+.2f}".replace("-", "$-$")))
                L.append(f"{lab} $-$ {FITS[m]} & {rl} & " + " & ".join(cells) + " \\\\")
        L.append("\\addlinespace[2pt]" if p != "FORMA-Open" else "\\bottomrule")
    L += ["\\end{tabular}", "  \\end{adjustbox}", "\\end{table*}", ""]
    (TEX / "supp_tab_fit_readings.tex").write_text("\n".join(L))


def write_md(md: list) -> None:
    ctrl = json.loads((OUT / "controls.json").read_text())
    L = ["# Rows of the composite fits of the appendix with the canonical reading", "",
         "**POST HOC, DESCRIPTIVE.** Stages (date, HEAD at launch, uncommitted code files): " + "; ".join(
             f"{k[6:]} {v['data']} {v['commit']} {v.get('uncommitted_code') or 'none'}"
             for k, v in ctrl.items() if k.startswith("stamp_")) + ". Generated by "
         "`experiments/mm_agreement/ma_appendix.py` (definitions in the docstring). Canonical k from `../k.json`: " + ", ".join(
             f"{FITS[m]} {ctrl['k_canonica'][m]:.4f}" for m in FITS) + ".", "",
         "Checks: " + "; ".join(f"{k} {v['righe_compared']} rows, maximum gap {v['max_abs']:.1e}"
                                   for k, v in ctrl.items() if isinstance(v, dict) and "max_abs" in v) +
         ". Model-region rows generated here = current rows of paper/main_paper.tex (all).", ""]
    k1 = ctrl.get("fewshot_K1_interno")
    if k1:
        L += [f"Internal K1 of the few-shot (pass = {k1['pass']}, maximum gap {k1['max_abs_diff']:.3f}; without the replaced "
              f"fits {k1['max_abs_diff_without_replaced_fits']:.1e}): {k1['note']}.", ""]
    L += ["## Old rows (model region) and new rows (canonical)", ""] + md
    (OUT / "results.md").write_text("\n".join(L) + "\n")


def stamp() -> dict:
    """``ma.stamp`` (date, HEAD) plus the files of the code used that were uncommitted at launch: empty list = HEAD is the code
    that ran."""
    import subprocess
    import ma
    st = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "--", "experiments/mm_agreement", "experiments/full_matrix",
                         "experiments/cross_discretization", "experiments/rank_stability", "experiments/cross_template", "experiments/few_shot",
                         "experiments/baselines_param", "experiments/diagnostics", "v3_work/canonical_gt", "v3_work/unified_gt",
                         "paper/drafts/make_table_xdisc_v2.py"], capture_output=True, text=True)
    return {**ma.stamp(), "uncommitted_code": [x.strip() for x in st.stdout.splitlines() if x.strip()]}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("stage", choices=("run", "xtemplate", "fewshot", "tex"))
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.stage == "tex":
        T = Rows()
        md = appendix_rows(T)
        xdisc_v2(T)
        transparency()
        write_md(md)
        print(f"[ma-app] wrote {TEX}/appendix_fit_rows.tex, table_xdisc_v2.tex, supp_tab_fit_readings.tex; "
              f"{OUT}/results.md")
        return
    import ma_fits as mf
    kk = json.loads((FITS_DIR / "k.json").read_text())
    Kc = {m: kk[m]["k_canonica"] for m in FITS}
    # the checks of the stages are merged into controls.json (each stage rewrites only its own keys and its stamp)
    ctrl = json.loads((OUT / "controls.json").read_text()) if (OUT / "controls.json").exists() else {}
    ctrl.update({f"stamp_{a.stage}": stamp(), "k_canonica": Kc})
    if a.stage == "run":
        ns = mf.ma.setup()
        spearman_all(ns, Kc, a.workers, ctrl)
        xdisc_all(ns, Kc, a.workers, ctrl)
    elif a.stage == "xtemplate":
        xtemplate_all(Kc, a.workers, ctrl)
    else:
        fewshot_all(Kc, a.workers, ctrl)
    ctrl.pop("stamp", None)                             # single stamp of the previous version
    (OUT / "controls.json").write_text(json.dumps(ctrl, indent=1, default=str) + "\n")
    print(f"[ma-app] {a.stage}, checks: { {k: v for k, v in ctrl.items() if isinstance(v, dict) and 'max_abs' in v} }",
          flush=True)


if __name__ == "__main__":
    main()
