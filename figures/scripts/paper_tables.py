#!/usr/bin/env python3
"""Tables of the paper (main text and appendix), regenerated ONLY from the final evidence files.

    python3 figures/scripts/paper_tables.py          # frontend: standard library only

Replaces make_tables.py for the version rewritten on 14 October: the old tables read spearman_e2 /
baselines_mm, with different row sets; here every cell comes from a single file per domain:

- development domains and FaMoS TEST: ``full_matrix/spearman.csv`` (step ``common``, common mask, commit <commit>);
- Ava-256: ``ava256_conf/desc/spearman.csv`` (confirmatory reading +inf, the same as the rules) and
  ``ava256_conf/conf/rules.csv`` (rules R1-R7);
- the rest: ``external_famos_id/``, ``robustness_hyperparameters/``, ``few_shot/``, ``cost_comparison/``,
  ``protocols/noise_landmark/``, ``late_interaction/``.

Each table row carries a comment ``% source: file:line`` for each cell (line 1 = header of the CSV).
Outputs in ``figures/tables/paper_*.tex``.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import EV, TABLES, find, num, read_csv, rel, write  # noqa: E402

FM = EV / "full_matrix" / "spearman.csv"
AVA_S = EV / "ava256_conf" / "desc" / "spearman.csv"
AVA_R = EV / "ava256_conf" / "conf" / "rules.csv"
FID = EV / "external_famos_id" / "metrics.csv"
RB_S = EV / "robustness_hyperparameters" / "spearman.csv"
RB_F = EV / "robustness_hyperparameters" / "famos.csv"
FS_D = EV / "posthoc" / "mm_agreement" / "fits" / "canonical_appendix" / "few_shot" / "deltas.csv"   # fit rows: canonical reading
FS_S = EV / "few_shot" / "spearman.csv"
CC = EV / "cost_comparison" / "scale.csv"
LMK = EV / "protocols" / "noise_landmark" / "spearman.csv"
LI = EV / "late_interaction" / "deltas.csv"
# rows of the composed fits: canonical reading (common region, canonical k; ma_appendix.py); Single FR control (sf.py)
CAN = EV / "posthoc" / "mm_agreement" / "fits" / "canonical_appendix" / "spearman.csv"
SF = EV / "posthoc" / "single_fr" / "spearman.csv"
STD = EV / "posthoc" / "fit_standard" / "spearman.csv"
STD_COL = {f"{m}_orig_{r}": f"{m}|{c}" for m in ("gnm", "flame2023")
           for r, c in (("fr", "canonica|fr"), ("sr", "canonica|dp"), ("coef", "modello|coef"))}
CANON = {f"{m}_vb_{r}": f"{m}|canonica|{c}" for m in ("gnm", "flame2023")
         for r, c in (("fr", "fr"), ("comp", "comp"), ("sr", "dp"))}

DEV = [("hifi3d", "HIFI3D"), ("facescape", "FaceScape"), ("faceverse", "FaceVerse"),
       ("faceverse_neutral", "FV neutral"), ("famos", "FaMoS")]
COLS = DEV + [("ava256", "Ava-256")]
NA = "--"


def tci(p: float, lo: float, hi: float, signed: bool = False) -> str:
    """Compact cell: point and CI in small type (macro \\ci of the preamble)."""
    return f"\\ci{{{num(p, signed)}}}{{{num(lo, signed)}}}{{{num(hi, signed)}}}"


class Matrix:
    """Spearman per (domain, gt, column) without crop: unified matrix for the development domains and FaMoS, desc of
    Ava-256 for Ava. Returns (cell, source)."""

    def __init__(self, group: str = "nocrop"):
        self.fm = read_csv(FM)
        self.ava = read_csv(AVA_S)
        self.group = group
        self.pert = "crop" if group == "crop" else "-"  # in the CSVs the crop group has perturbation = crop
        self.can = read_csv(CAN) if group == "nocrop" else []
        self.sf = read_csv(SF) if group == "nocrop" else []
        self.std = read_csv(STD) if group == "nocrop" else []

    def cell(self, dom: str, gt: str, col: str | None) -> tuple[str, str]:
        if col is None:
            return NA, "-"
        if self.can and col in CANON:
            hit = find(self.can, dominio=dom, gt=gt, colonna=CANON[col])
            path = CAN
        elif self.std and col in STD_COL:
            hit = find(self.std, dominio=dom, gt=gt, colonna=STD_COL[col])
            path = STD
        elif self.sf and col.startswith("ctrlfr_"):
            hit = find(self.sf, dominio=dom, gt=gt, insieme_righe=self.group, colonna=col)
            path = SF
        elif dom == "ava256":
            hit = find(self.ava, dominio="ava256", gt=gt, insieme_righe=self.group, perturbazione=self.pert,
                       passo="confirmatory (+inf)", colonna=col)
            path = AVA_S
        else:
            hit = find(self.fm, dominio=dom, gt=gt, insieme_righe=self.group, perturbazione=self.pert, passo="common",
                       colonna=col)
            path = FM
        if hit is None:
            return NA, "-"
        i, r = hit
        c = tci(float(r["rho"]), float(r["ic_lo"]), float(r["ic_hi"]))
        if dom == "ava256" and r.get("non_risolto"):
            c += "$^\\ddagger$"
        return c, f"{rel(path)}:{i}"


# Rows of the main table (FR): (label, development column, Ava column). None = not computed / not
# applicable. Labels in English, as in the paper.
MAIN_FR = [
    ("Pairwise alignment", None),
    ("Rigid ICP + Chamfer, mm", "mm_rigid_icp_chamfer"),
    ("Rigid ICP + Chamfer, size-normalized", "cs_rigid_icp_chamfer"),
    ("Pairwise NICP, mm", "mm_nicp_p2tri"),
    ("Pairwise NICP, size-normalized", "cs_nicp_p2tri"),
    ("NoW original (per-pair scale)$^\\S$", ("plugin:now_original|mm", "now_original")),
    ("NoW metrical (rigid)$^\\S$", ("plugin:now_metrical|mm", "now_metrical")),
    ("REALY$^\\S$", ("plugin:realy|mm", None)),
    ("Stirling/ESRC$^\\S$", ("plugin:stirling|mm", "stirling")),
    ("ULRSSM, pairwise map", "plugin:ulrssm/faces_xyz|pair_fr"),
    ("Gromov--Wasserstein", "plugin:gw/euclid_128_cgw2|fr"),
    ("Per mesh", None),
    ("NICP to a template, mm", "mm_nicp_template"),
    ("ULRSSM, map to a template$^\\star$", ("plugin:ulrssm/faces_xyz|tpl_fr", None)),
    ("Varifold, mm", "varifold"),
    ("GNM fit$^\\dagger$, identity mesh", "gnm_vb_fr"),
    ("GNM fit$^\\dagger$, size + shape", "gnm_vb_comp"),
    ("FLAME 2023 fit$^\\dagger$, identity mesh", "flame2023_vb_fr"),
    ("FLAME 2023 fit$^\\dagger$, size + shape", "flame2023_vb_comp"),
    ("Rendered or learned features", None),
    ("ArcFace on normal renders", "arcface_normals"),
    ("LPIPS on depth renders", "plugin:lpips/depth|fr"),
    ("DINOv2 on depth renders", "plugin:dinov2/depth|fr"),
    ("CLIP on shaded renders", "plugin:clip/smooth|fr"),
    ("DreamSim on shaded renders", "plugin:dreamsim/smooth|fr"),
    ("Size alone (controls)", None),
    ("Estimated centroid size", "est_cs"),
    ("Oracle centroid size", ("oracle_size", None)),
    ("Ours (no pairwise registration)", None),
    ("$d_F$, pre-registered ($c{=}1$), seed 1", "factorized_s1234|form"),
    ("$d_F$, calibrated$^\\dagger$, seed 1", "factorized_s1234|form_cal"),
    ("$d_F$, calibrated$^\\dagger$, seed 2", "factorized_s2345|form_cal"),
]

# Supplementary, full matrix: FR (all the readings declared for FR) and SR.
SUPP_FR_EXTRA = [
    ("3DMM fits, other variants", None),
    ("GNM fit, original fit, identity mesh", "gnm_orig_fr"),
    ("GNM fit, original fit, coefficients", "gnm_orig_coef"),
    ("GNM fit$^\\dagger$ (vB), coefficients", ("gnm_vb_coef", None)),
    ("FLAME 2023 fit, original fit, identity mesh", "flame2023_orig_fr"),
    ("FLAME 2023 fit, original fit, coefficients", "flame2023_orig_coef"),
    ("FLAME 2023 fit$^\\dagger$ (vB), coefficients", ("flame2023_vb_coef", None)),
    ("Spectral and generic 3D descriptors", None),
    ("ShapeDNA ($k{=}50$)", "shapedna_k50"),
    ("HKS (global)", "hks"),
    ("WKS (global)", "wks"),
    ("OpenShape (PointBERT)", ("openshape", None)),
    ("Uni3D", ("uni3d", None)),
    ("Ours, other readings and runs", None),
    ("$d_F$, pre-registered ($c{=}1$), seed 2", "factorized_s2345|form"),
    ("Single FR embedding (control), seed 1", "ctrlfr_s1234|z"),
    ("Single FR embedding (control), seed 2", "ctrlfr_s2345|z"),
    ("10$\\times$ identities, $d_F$ calibrated$^\\dagger$", "factorizedc3m_e123|form_cal"),
]

SUPP_SR = [
    ("Pairwise alignment", None),
    ("Rigid ICP + Chamfer, mm", "mm_rigid_icp_chamfer"),
    ("Rigid ICP + Chamfer, size-normalized", "cs_rigid_icp_chamfer"),
    ("Pairwise NICP, mm", "mm_nicp_p2tri"),
    ("Pairwise NICP, size-normalized", "cs_nicp_p2tri"),
    ("NoW original (per-pair scale)$^\\S$", ("plugin:now_original|mm", "now_original")),
    ("NoW metrical (rigid)$^\\S$", ("plugin:now_metrical|mm", "now_metrical")),
    ("REALY$^\\S$", ("plugin:realy|mm", None)),
    ("Stirling/ESRC$^\\S$", ("plugin:stirling|mm", "stirling")),
    ("ULRSSM, pairwise map, size-normalized$^\\star$", ("plugin:ulrssm/faces_xyz|pair_sr", None)),
    ("Gromov--Wasserstein, size-normalized", "plugin:gw/euclid_128_cgw2|sr"),
    ("Per mesh", None),
    ("NICP to a template, size-normalized", "cs_nicp_template"),
    ("ULRSSM, map to a template (pre-shape)", "plugin:ulrssm/faces_xyz|tpl_sr"),
    ("Varifold, mm", "varifold"),
    ("GNM fit, original fit, identity mesh (pre-shape)", "gnm_orig_sr"),
    ("GNM fit, original fit, coefficients", "gnm_orig_coef"),
    ("FLAME 2023 fit, original fit, identity mesh (pre-shape)", "flame2023_orig_sr"),
    ("FLAME 2023 fit, original fit, coefficients", "flame2023_orig_coef"),
    ("GNM fit$^\\dagger$, identity mesh (pre-shape)", "gnm_vb_sr"),
    ("GNM fit$^\\dagger$, coefficients", ("gnm_vb_coef", None)),
    ("FLAME 2023 fit$^\\dagger$, identity mesh (pre-shape)", "flame2023_vb_sr"),
    ("FLAME 2023 fit$^\\dagger$, coefficients", ("flame2023_vb_coef", None)),
    ("Rendered or learned features", None),
    ("ArcFace on normal renders", "arcface_normals"),
    ("LPIPS on depth renders, size-normalized", "plugin:lpips/depth|sr"),
    ("DINOv2 on depth renders, size-normalized", "plugin:dinov2/depth|sr"),
    ("CLIP on shaded renders, size-normalized", "plugin:clip/smooth|sr"),
    ("DreamSim on shaded renders, size-normalized", "plugin:dreamsim/smooth|sr"),
    ("ShapeDNA ($k{=}50$)", "shapedna_k50"),
    ("Ours", None),
    ("$d_P$, seed 1", "factorized_s1234|shape"),
    ("$d_P$, seed 2", "factorized_s2345|shape"),
    ("10$\\times$ identities, $d_P$", "factorizedc3m_e123|shape"),
]


def matrix_table(rows, gt: str, name: str, group: str = "nocrop", cols=COLS) -> None:
    m = Matrix(group)
    out = [f"% generated by figures/scripts/paper_tables.py ({name}); GT {gt.upper()}, set {group}",
           "\\begin{tabular}{l" + "c" * len(cols) + "}", "\\toprule",
           "Distance & " + " & ".join(lab for _, lab in cols) + " \\\\", "\\midrule"]
    first = True
    for lab, spec in rows:
        if spec is None:  # group header
            if not first:
                out.append("\\midrule")
            out.append(f"\\multicolumn{{{len(cols) + 1}}}{{l}}{{\\textit{{{lab}}}}} \\\\")
            first = False
            continue
        dev_col, ava_col = spec if isinstance(spec, tuple) else (spec, spec)
        cells, src = [], []
        for d, _ in cols:
            c, s = m.cell(d, gt, ava_col if d == "ava256" else dev_col)
            cells.append(c)
            src.append(s)
        out.append(f"{lab} & " + " & ".join(cells) + " \\\\")
        out.append("% source: " + "; ".join(f"{d} {s}" for (d, _), s in zip(cols, src)))
    out += ["\\bottomrule", "\\end{tabular}"]
    write(TABLES / f"{name}.tex", "\n".join(out) + "\n")


def ava_rules() -> None:
    """Rules R1-R7 (rules.csv), one row per rule: delta of the two seeds or the single delta, outcome."""
    rows = read_csv(AVA_R)
    what = {
        "R1": ("$d_F$ cal. $-$ rigid ICP, mm", "FR"),
        "R2a": ("$d_F$ cal. $-$ NICP to a template, mm", "FR"),
        "R2b": ("$d_F$ cal. $-$ pairwise NICP, mm", "FR"),
        "R3a": ("rigid ICP: mm $-$ size-normalized", "FR"),
        "R3b": ("size-norm.: rigid ICP $-$ pairwise NICP", "FR"),
        "R5a": ("$d_P$ $-$ rigid ICP, size-normalized", "SR"),
        "R5b": ("$d_P$ $-$ pairwise NICP, size-normalized", "SR"),
        "R6": ("few-shot head $-$ $d_P$ ($k{=}56$)", "SR"),
        "R7": ("NoW: metrical $-$ original", "FR"),
    }
    outcome = {"confirmed": "\\textbf{confirmed}", "not confirmed": "not confirmed",
               "unresolved": "unresolved$^\\ddagger$"}
    out = ["% generated by figures/scripts/paper_tables.py (paper_ava_rules); source: " + rel(AVA_R),
           "\\begin{tabular}{llccl}", "\\toprule",
           "Rule & Contrast ($a-b$) & seed 1 & seed 2 & Outcome \\\\", "\\midrule"]
    for rule, (lab, gt) in what.items():
        hits = [(i, r) for i, r in rows if r["regola"] == rule]
        cells, src = [], []
        for seed in ("s1234", "s2345"):
            h = [(i, r) for i, r in hits if r["seme"] in (seed, "-")]
            i, r = h[0]
            cells.append(tci(float(r["delta"]), float(r["ic_lo"]), float(r["ic_hi"]), signed=True))
            src.append(f"{rel(AVA_R)}:{i}")
            if r["seme"] == "-":  # rule without seed: a single cell over two columns
                cells = [f"\\multicolumn{{2}}{{c}}{{{cells[0]}}}"]
                break
        oc = outcome[hits[0][1]["esito"]]
        out.append(f"{rule} ({gt}) & {lab} & " + " & ".join(cells) + f" & {oc} \\\\")
        out.append("% source: " + "; ".join(sorted(set(src))) + "; outcome: column esito")
    out += ["\\bottomrule", "\\end{tabular}"]
    write(TABLES / "paper_ava_rules.tex", "\n".join(out) + "\n")


def famos_id() -> None:
    """Recognition on FaMoS: rank-1, mAP, EER per method, reading in mm and at normalized size."""
    rows = read_csv(FID)
    spec = [("Rigid ICP + Chamfer", "icp|mm", "icp|cs"),
            ("NoW metrical / original$^\\S$", "now_metrical|mm", "now_original|mm"),
            ("ULRSSM, pairwise", "ulrssm|pair_fr", "ulrssm|pair_sr"),
            ("Gromov--Wasserstein", "gw|fr", "gw|sr"),
            ("Ours, $d_F$ ($c{=}1$) / $d_P$ (seed 1)", "factorized_s1234|form", "factorized_s1234|shape"),
            ("Ours, $d_F$ ($c{=}1$) / $d_P$ (seed 2)", "factorized_s2345|form", "factorized_s2345|shape")]
    cols = {r["colonna"] for _, r in rows}
    out = ["% generated by figures/scripts/paper_tables.py (paper_famos_id); source: " + rel(FID),
           "\\begin{tabular}{lcccccc}", "\\toprule",
           " & \\multicolumn{2}{c}{rank-1 $\\uparrow$} & \\multicolumn{2}{c}{mAP $\\uparrow$} & "
           "\\multicolumn{2}{c}{EER $\\downarrow$} \\\\",
           "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}",
           "Method & size kept & removed & size kept & removed & size kept & removed \\\\", "\\midrule"]
    for lab, a, b in spec:
        for c in (a, b):
            if c not in cols:
                raise SystemExit(f"{rel(FID)}: column {c} missing; columns: {sorted(cols)}")
        cells, src = [], []
        for met in ("rank1", "mAP", "EER"):
            for c in (a, b):
                i, r = find(rows, colonna=c, metrica=met)
                cells.append(tci(float(r["valore"]), float(r["ic_lo"]), float(r["ic_hi"])))
                src.append(str(i))
        out.append(f"{lab} & " + " & ".join(cells) + " \\\\")
        out.append(f"% source: {rel(FID)}:" + ",".join(src))
    out += ["\\bottomrule", "\\end{tabular}"]
    write(TABLES / "paper_famos_id.tex", "\n".join(out) + "\n")


def robustness() -> None:
    """Each configuration of each method: rho with FR on HIFI3D and FaceScape (subsample), rank-1 and mAP on FaMoS."""
    sp, fa = read_csv(RB_S), read_csv(RB_F)
    order = []
    for _, r in sp:
        k = (r["metodo"], r["label"], r["config"], r["colonna"])
        if k not in order:
            order.append(k)
    out = ["% generated by figures/scripts/paper_tables.py (supp_robust); sources: " + rel(RB_S) + ", "
           + rel(RB_F),
           "\\begin{tabular}{llcccc}", "\\toprule",
           "Method & configuration & HIFI3D $\\rho_{FR}$ & FaceScape $\\rho_{FR}$ & FaMoS rank-1 & FaMoS mAP \\\\",
           "\\midrule"]
    last = None
    for met, lab, cfg, col in order:
        if last is not None and met != last:
            out.append("\\midrule")
        last = met
        cells, src = [], []
        for d in ("hifi3d", "facescape"):
            h = find(sp, dominio=d, gt="fr", colonna=col)
            if h is None:
                cells.append(NA)
                continue
            i, r = h
            cells.append(tci(float(r["rho"]), float(r["ic_lo"]), float(r["ic_hi"])))
            src.append(f"{rel(RB_S)}:{i}")
        for m in ("rank1", "mAP"):
            h = find(fa, metrica=m, colonna=col)
            if h is None:
                cells.append(NA)
                continue
            i, r = h
            cells.append(tci(float(r["valore"]), float(r["ic_lo"]), float(r["ic_hi"])))
            src.append(f"{rel(RB_F)}:{i}")
        lab_tex = {"ICP + Chamfer in mm": "Rigid ICP, mm", "NICP per pair in mm": "Pairwise NICP, mm",
                   "NoW metrical (detector)": "NoW metrical (detector)"}.get(lab, lab)
        if lab.startswith("nostro"):
            lab_tex = "Ours, " + ("$d_F$ calibrated" if "cal." in lab and "non" not in lab else "$d_F$ pre-reg.")
        cfg_tex = cfg.replace("_", "\\_")
        out.append(f"{lab_tex} & {cfg_tex} & " + " & ".join(cells) + " \\\\")
        out.append("% source: " + "; ".join(src))
    out += ["\\bottomrule", "\\end{tabular}"]
    write(TABLES / "supp_robust.tex", "\n".join(out) + "\n")


def fewshot() -> None:
    """Delta of the adapted head against the three adapted families and against our non-adapted model, per domain, GT and
    k (seed 1 and 2)."""
    rows = read_csv(FS_D)
    doms = [("hifi3d", "HIFI3D"), ("facescape", "FaceScape"), ("faceverse", "FaceVerse"),
            ("faceverse_neutral", "FV neutral")]
    contro = [("icp", "ICP"), ("now_det", "NoW (det.)"), ("fit_vb", "3DMM fit$^\\dagger$"),
              ("nostro_base", "ours, not adapted")]
    ks = ["5", "10", "20", "50"]
    out = ["% generated by figures/scripts/paper_tables.py (supp_fewshot); source: " + rel(FS_D),
           "\\begin{tabular}{lllcccc}", "\\toprule",
           "Domain & GT & adapted head $-$ & $k=5$ & $k=10$ & $k=20$ & $k=50$ \\\\", "\\midrule"]
    for d, dl in doms:
        for gt in ("fr", "sr"):
            for c, cl in contro:
                for seed, sl in (("factorized_s1234", "s1"), ("factorized_s2345", "s2")):
                    cells, src = [], []
                    for k in ks:
                        h = find(rows, dominio=d, k=k, gt=gt, braccio=seed, contro=c)
                        if h is None:
                            cells.append(NA)
                            continue
                        i, r = h
                        cells.append(tci(float(r["delta"]), float(r["ic_lo"]), float(r["ic_hi"]), signed=True))
                        src.append(str(i))
                    out.append(f"{dl} & {gt.upper()} & {cl}, {sl} & " + " & ".join(cells) + " \\\\")
                    out.append(f"% source: {rel(FS_D)}:" + ",".join(src))
            out.append("\\addlinespace")
    out += ["\\bottomrule", "\\end{tabular}"]
    write(TABLES / "supp_fewshot.tex", "\n".join(out) + "\n")


def cost() -> None:
    """Scalability (linear extrapolation from the measured timings): CPU core-hours, GPU hours, wall time, ratio."""
    rows = read_csv(CC)
    lab = {"nostro": "Ours (operators on CPU)", "icp": "Rigid ICP + Chamfer", "nicp": "Pairwise NICP",
           "now_det": "NoW metrical (detector)", "ulrssm": "ULRSSM"}

    def wall(s: float) -> str:
        if s < 60:
            return f"{s:.1f}\\,s"
        if s < 3600:
            return f"{s / 60:.1f}\\,min"
        if s < 86400 * 2:
            return f"{s / 3600:.1f}\\,h"
        return f"{s / 86400:.1f}\\,d"

    out = ["% generated by figures/scripts/paper_tables.py (supp_cost); source: " + rel(CC),
           "\\begin{tabular}{rlrrrr}", "\\toprule",
           "$N$ & Method & CPU (core-h) & GPU (h) & wall clock & $\\times$ ours \\\\", "\\midrule"]
    last = None
    for i, r in rows:
        if last is not None and r["N"] != last:
            out.append("\\midrule")
        last = r["N"]
        n_tex = f"{int(r['N']):,}".replace(",", "{,}")
        ratio = float(r["ratio_vs_nostro"])
        ratio_tex = f"{ratio:,.0f}".replace(",", "{,}") if ratio >= 10 else f"{ratio:.2f}"
        cpu_h = float(r["cpu_core_s"]) / 3600
        cpu_tex = f"{cpu_h:,.0f}".replace(",", "{,}") if cpu_h >= 100 else f"{cpu_h:.3g}"
        out.append(f"{n_tex} & {lab[r['method']]} & {cpu_tex} & "
                   f"{float(r['gpu_s']) / 3600:.3g} & {wall(float(r['wall_s_16core_1gpu']))} & {ratio_tex} \\\\")
        out.append(f"% source: {rel(CC)}:{i}")
    out += ["\\bottomrule", "\\end{tabular}"]
    write(TABLES / "supp_cost.tex", "\n".join(out) + "\n")


def landmarks() -> None:
    """Protocols with exact, noisy and detected landmarks: rho with FR, without crop, HIFI3D and FaceScape."""
    rows = read_csv(LMK)
    conds = [("exact", "exact"), ("s1", "$\\sigma{=}1$"), ("s2", "$\\sigma{=}2$"), ("s3", "$\\sigma{=}3$"),
             ("s5", "$\\sigma{=}5$\\,mm"), ("det", "detector")]
    keymap = {c: c for c, _ in conds}  # CSV conditions: exact, s1, s2, s3, s5, det
    mets = [("now_original", "NoW original"), ("now_metrical", "NoW metrical"), ("realy", "REALY"),
            ("stirling", "Stirling/ESRC")]
    out = ["% generated by figures/scripts/paper_tables.py (supp_landmarks); source: " + rel(LMK),
           "\\begin{tabular}{ll" + "c" * len(conds) + "}", "\\toprule",
           "Domain & Protocol & " + " & ".join(cl for _, cl in conds) + " \\\\", "\\midrule"]
    for d, dl in (("hifi3d", "HIFI3D"), ("facescape", "FaceScape")):
        for m, ml in mets:
            cells, src = [], []
            for c, _ in conds:
                i, r = find(rows, dominio=d, insieme_righe="nocrop", gt="fr", metodo=m, cond=keymap[c])
                cells.append(f"{float(r['rho']):.3f}")
                src.append(str(i))
            out.append(f"{dl} & {ml} & " + " & ".join(cells) + " \\\\")
            out.append(f"% source: {rel(LMK)}:" + ",".join(src))
    out += ["\\bottomrule", "\\end{tabular}"]
    write(TABLES / "supp_landmarks.tex", "\n".join(out) + "\n")


def late() -> None:
    """Late interaction (declared sinkhorn variant) against the vector and against the best protocol."""
    rows = read_csv(LI)
    out = ["% generated by figures/scripts/paper_tables.py (supp_late); source: " + rel(LI),
           "\\begin{tabular}{llcc}", "\\toprule",
           "Domain & GT & late interaction $-$ our vector & late interaction $-$ protocol (NoW metrical for FR, REALY for SR) \\\\", "\\midrule"]
    vec = {"fr": "factorized_s{}|form_cal", "sr": "factorized_s{}|shape"}
    prot = {"fr": "plugin:now_metrical|mm", "sr": "plugin:realy|mm"}  # RULES.md sec. 6, "against the protocol"
    for d, dl in (("hifi3d", "HIFI3D"), ("facescape", "FaceScape")):
        for gt in ("fr", "sr"):
            cells, src = [], []
            for target in ("vec", "icp"):
                parts = []
                for s in ("1234", "2345"):
                    colb = vec[gt].format(s) if target == "vec" else prot[gt]
                    h = [(i, r) for i, r in rows if r["dominio"] == d and r["gt"] == gt
                         and r["insieme_righe"] == "nocrop" and r["perturbazione"] == "-"
                         and r["variant"] == "sinkhorn" and r["seme_modello"] == f"s{s}" and r["lettura"] == gt
                         and r["colonna_b"] == colb and r["tipo"] in ("vs_nostro_vector", "vs_concorrente")]
                    if len(h) != 1:
                        raise SystemExit(f"{rel(LI)}: {len(h)} rows for {d} {gt} s{s} {colb}")
                    i, r = h[0]
                    parts.append(tci(float(r["delta"]), float(r["ic_lo"]), float(r["ic_hi"]), signed=True))
                    src.append(str(i))
                cells.append("; ".join(parts))
            out.append(f"{dl} & {gt.upper()} & " + " & ".join(cells) + " \\\\")
            out.append(f"% source: {rel(LI)}:" + ",".join(src))
    out += ["\\bottomrule", "\\end{tabular}"]
    write(TABLES / "supp_late.tex", "\n".join(out) + "\n")


def crop() -> None:
    """Crop (descriptive): rho with FR on the rows involving a crop, main methods, development and Ava."""
    rows = [("Rigid ICP + Chamfer, mm", "mm_rigid_icp_chamfer"),
            ("NoW metrical (rigid)$^\\S$", ("plugin:now_metrical|mm", "now_metrical")),
            ("NICP to a template, mm", "mm_nicp_template"),
            ("ULRSSM, pairwise map", "plugin:ulrssm/faces_xyz|pair_fr"),
            ("GNM fit$^\\dagger$, size + shape", "gnm_vb_comp"),
            ("FLAME 2023 fit$^\\dagger$, size + shape", "flame2023_vb_comp"),
            ("Estimated centroid size", "est_cs"),
            ("Ours, $d_F$ pre-registered, seed 1", "factorized_s1234|form"),
            ("Ours, $d_F$ calibrated$^\\dagger$, seed 1", "factorized_s1234|form_cal"),
            ("Ours, $d_F$ calibrated$^\\dagger$, seed 2", "factorized_s2345|form_cal")]
    cols = [c for c in COLS if c[0] != "famos"]
    matrix_table(rows, "fr", "supp_crop", group="crop", cols=cols)


E1 = EV / "e1" / "summary.md"


def e1() -> None:
    """E1 ablation (training scale, previous encoder without size, 21,096 steps): paired differences of
    Spearman from the rows of the "21096 steps" table of e1/summary.md, chosen columns; source row by row."""
    lines = E1.read_text().splitlines()
    start = next(i for i, l in enumerate(lines) if l.startswith("### 21096 steps"))
    head = [c.strip() for c in lines[start + 2].strip("|").split("|")]
    cols = [("HIFI3D nocrop", "HIFI3D"), ("HIFI3D nocrop, unif. GT", "HIFI3D (unif.)"),
            ("FaceScape dev nocrop", "FaceScape"), ("FLAME nocrop", "FLAME 2020")]
    rows = [("C3F - C2F", "3 generators $-$ 2 (same no. of non-BFM identities)"),
            ("C3F - C2F-GNM", "3 generators $-$ BFM + GNM"),
            ("C3F s2 - C2F s2", "3 generators $-$ 2, second seed"),
            ("C3M - C2M", "3 generators $-$ 2, many identities"),
            ("C2M - C2F", "$\\approx$2.5$\\times$ identities, 2 generators"),
            ("C3M - C3F", "$\\approx$2.5$\\times$ identities, 3 generators"),
            ("G1 - C3F", "GNM only (10k identities) $-$ 3 generators")]
    out = ["% generated by figures/scripts/paper_tables.py (supp_e1); source: " + rel(E1),
           "\\begin{tabular}{l" + "c" * len(cols) + "}", "\\toprule",
           "Contrast (21{,}096 steps) & " + " & ".join(c for _, c in cols) + " \\\\", "\\midrule"]
    for key, lab in rows:
        k = next(i for i in range(start, len(lines)) if lines[i].startswith(f"| {key} |"))
        cells = [c.strip() for c in lines[k].strip("|").split("|")]
        vals = []
        for cname, _ in cols:
            v = cells[head.index(cname)].split(" (")[0]                 # "+0.282 [+0.243, +0.320]"
            p, ci = v.split(" [")
            lo, hi = ci.rstrip("]").split(", ")
            vals.append(tci(float(p), float(lo), float(hi), signed=True))
        out.append(f"{lab} & " + " & ".join(vals) + " \\\\")
        out.append(f"% source: {rel(E1)}:{k + 1}")
    out += ["\\bottomrule", "\\end{tabular}"]
    write(TABLES / "supp_e1.tex", "\n".join(out) + "\n")


def main() -> None:
    matrix_table(MAIN_FR, "fr", "paper_main")
    matrix_table(MAIN_FR + SUPP_FR_EXTRA, "fr", "supp_fr")
    matrix_table(SUPP_SR, "sr", "supp_sr")
    ava_rules()
    famos_id()
    robustness()
    fewshot()
    cost()
    landmarks()
    late()
    crop()
    e1()


if __name__ == "__main__":
    main()
