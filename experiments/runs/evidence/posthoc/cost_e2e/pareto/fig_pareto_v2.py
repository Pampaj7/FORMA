#!/usr/bin/env python3
"""Style DRAFTS of the single-column cost-accuracy Pareto figure (page 2), four variants to compare: they do NOT
enter main_paper.tex by themselves.

    experiments/run.sh figures/scripts/fig_pareto_v2.py [B]   # CPU node (srun/sbatch -p <partition>), matplotlib only
    experiments/run.sh figures/scripts/fig_pareto_v2.py B_short   # only the low B (2.47 in), B and sources untouched
    experiments/run.sh <this copy> v3   # fig_pareto_v3 (2.84 in, FORMA in blue) + B_short redone; assert equal coordinates
    experiments/run.sh <this copy> values   # only fig_pareto_v3.values.csv (drawn values), no figure rewritten

Since 30/10 it generates ONLY variant B (chosen by the authors) with the measured times; A, C, D are superseded and rejected.
The copy in ``experiments/runs/evidence/posthoc/cost_e2e/pareto/`` runs with the same command: it looks for style.py and common.py
in ``figures/scripts/`` going up from its own folder (``SCRIPTS``).

Outputs: ``figures/output/fig_pareto_v2_{A,B,C,D}.pdf`` / ``.png`` (200 dpi) and ``.caption.txt``; a single
``fig_pareto_v2.sources.txt`` (file:line of every point: the data are the same in all the variants). Fixed width
3.25 in (saved without cropping), height <= 3.6 in. With FIG_PNG_DPI=600 also ``<output>_600dpi.png`` (without
text metadata); without it, the outputs are the usual ones.

- A: FR on top, SR below, continuous log time axis; zoomed inset (linear axis in minutes) on FORMA and the GNM fit,
  which at 34 and 37 min coincide on a log scale.
- B: FR on top, SR below, broken time axis: per mesh (linear, minutes) | pairwise (log, days-months).
- C: as B, but FR large and SR in a low panel (heights 2:1).
- D: one panel, broken axis as B; per method FR (filled) and SR (hollow) joined by a vertical segment, without CIs
  (they are in A-C); the three FORMA models, which have the same time, are shifted by +-1 min (declared).

Data: wall-clock time for all pairs of N = 10,000 meshes (16 cores + 1 GPU), EXTRAPOLATED from the component times of
``cost_comparison_ext/scala_ext.csv`` (all methods on the same node type, Xeon 8168 + V100), except the methods of
``MEAS`` (30/10, POST HOC): FORMA-DN, FORMA-DGCNN and the vB fits GNM / FLAME 2023, MEASURED end to end on the 10,000
synthetic meshes (``cost_comparison_ext/e2e_synth/e2e_measured.csv``, ``posthoc/cost_e2e/synth/*.json``). Spearman with
FR / SR on Ava-256, confirmatory reading (+inf), no-crop rows: ``ava256_conf/desc/spearman.csv``; FORMA-Full and -Open from
``massive_eval/ava256/desc/spearman.csv``, FORMA-DGCNN-Open (seed 1234) from ``dgcnn_open/ava/s1234/spearman.csv``
(descriptive). Nothing recomputed. Outputs of variant B redone: ``figures/output/drafts/pareto/``.

Treatment of the methods (FR | SR); color per family (Okabe-Ito), FORMA in the accent red:
- FORMA (Compact = factorized seed 1, Full = massive_main, Open = massive_open): calibrated d_F | d_P, time
  ``nostro_gpu`` (operators on GPU bk32, max |dZ| 1.8e-6 against CPU), equal for the three models (same architecture,
  as in fig1_A.py) and for FR and SR. All markers filled (decision of the authors, 30/10); the FORMA models (Compact
  included) without symbol (convention of Tab. 3, decision of the authors of 31/10): † only 3DMM fits, § only
  landmark methods.
  In FR, Full and Open have the same rho and overlap: a single label. DGCNN-Open (post hoc): time of
  FORMA-DGCNN Compact, measured (same architecture).
- 3DMM fits (dagger), GNM and FLAME 2023, CANONICAL reading (1,478 points, as Tab. 2): canonical composed FR | canonical
  SR d_P (``posthoc/mm_agreement/fits/canonical_comp/spearman.csv``), one fit per mesh.
- Pairwise registration: rigid ICP (``icp_anchor``) mm | size-normalized; NoW (``now_metrical``) metrical | original;
  pairwise NICP (``nicp_pair``) mm | size-normalized, unresolved on Ava (double dagger, as in Tab. main).
- Rendered features: LPIPS (depth), DINOv2, CLIP, DreamSim: FR mm | SR at CS_ref (size-normalized). DINOv2 /
  CLIP / DreamSim a single label (cluster at the bottom).
- Other geometric distances: varifold (mm in both), Gromov-Wasserstein (FR mm | SR size-normalized), pairwise
  ULRSSM (FR pair_fr | SR pair_sr, computed in the frozen run but not declared). In SR an asterisk (*) as in Tab. 3
  on ULRSSM, GW, LPIPS and fits (since 31/10, instead of the star on ULRSSM).
The SR readings that need a second run (normalized size or per-pair scale) are drawn with the time of
ONE run, not timed separately (assumption: same cost). Pareto front: per reading, over all points
(post hoc FORMA included), as steps; dominated region in light grey. Arrow ICP -> FORMA with the ratio
icp_anchor / nostro_gpu.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import ConnectionPatch  # noqa: E402

THIS = Path(__file__).resolve().parent
# figs/scripts (style, common) looked up going up: works also from the copy in experiments/runs/evidence/posthoc/cost_e2e/pareto/
SCRIPTS = next(p / "figures/scripts" for p in THIS.parents if (p / "figures/scripts/common.py").is_file())
sys.path.insert(0, str(SCRIPTS))
import style  # noqa: E402
from common import EV, FIGS, find, read_csv, rel  # noqa: E402

OUT = FIGS / "drafts" / "pareto" / "fig_pareto_v2"
CC = EV / "cost_comparison_ext" / "scala_ext.csv"
AVA_S = EV / "ava256_conf" / "desc" / "spearman.csv"
MASSIVE_S = EV / "massive_eval" / "ava256" / "desc" / "spearman.csv"
DG_S = EV / "dgcnn_open" / "ava" / "s1234" / "spearman.csv"          # other layout: 'lettura' instead of 'passo'
CANON = EV / "posthoc" / "mm_agreement" / "fits" / "canonical_comp" / "spearman.csv"     # fits, canonical reading
E2E = EV / "cost_comparison_ext" / "e2e_synth" / "e2e_measured.csv"
FIT_E2E = EV / "posthoc" / "cost_e2e" / "synth"
# costs MEASURED end to end (N = 10,000) that replace the projection: key -> method of E2E or json of FIT_E2E
MEAS = {"nostro_gpu": "forma_dn_gpu_bk32", "forma_dgcnn": "forma_dgcnn",
        "gnm_fit": FIT_E2E / "synth_gnm_vb.json", "flame_fit": FIT_E2E / "synth_flame2023_vb.json"}
MIN, H, D = 60.0, 3600.0, 86400.0
N = "10000"
FS = 6.5
W = style.COL_W
SPLIT = 3 * H                                    # broken axis: below per mesh (minutes, linear), above pairwise (log)
XL_MESH, XL_PAIR = (-2, 52), (0.85 * D, 1.4e7)                 # -2: stars at 1.25 min detached from the y axis
DAG, DDAG = "$^\\dagger$", "$^\\ddagger$"
LM = "$^\\S$"            # landmark methods (Tab. 3, main_paper.tex:289): here only NoW
AST = "$^*$"              # SR from the size-normalized or pre-shape reading of the method (Tab. 3, draft of 30/10)
# families: color (Okabe-Ito; FORMA = red of the paper palette) and legend entry
FAM = {"forma": (style.PAL["ours"], "FORMA"), "fit": ("#0072B2", "3DMM fit" + DAG),
       "render": ("#E69F00", "rendered features"), "pair": ("#009E73", "pairwise registration"),
       "geo": ("#CC79A7", "other geometric")}
BAND = {"mesh": "#fdf3ee", "pair": "#eef4f9"}
SHADE = dict(color="0.55", alpha=0.16, lw=0)      # dominated region: transparent grey, the band stays visible
FRONT = dict(color=FAM["forma"][0], lw=0.7, alpha=0.7)
# (cost key, FR label, SR label, FR column, SR column, family, marker, FORMA variant or "")
METHODS = [
    ("nostro_gpu", "Compact", "Compact", "factorized_s1234|form_cal", "factorized_s1234|shape", "forma", "*", "c"),
    ("nostro_gpu", "Full, Open", "Full", "massive_main|form_cal", "massive_main|shape", "forma", "*", "f"),
    ("nostro_gpu", None, "Open", "massive_open|form_cal", "massive_open|shape", "forma", "*", "o"),
    ("forma_dgcnn", "DGCNN-Open", "DGCNN-Open", "dgcnnopen_s1234|form_cal", "dgcnnopen_s1234|shape", "forma",
     "*", "g"),
    ("gnm_fit", "GNM fit" + DAG, "GNM fit$^{\\dagger *}$", "gnm|canonica|comp", "gnm|canonica|dp", "fit", "P", ""),
    ("flame_fit", "FLAME fit" + DAG, "FLAME fit$^{\\dagger *}$", "flame2023|canonica|comp", "flame2023|canonica|dp", "fit",
     "p", ""),
    ("lpips", "LPIPS", "LPIPS" + AST, "plugin:lpips/depth|fr", "plugin:lpips/depth|sr", "render", "h", ""),
    ("dinov2", None, None, "plugin:dinov2/depth|fr", "plugin:dinov2/depth|sr", "render", "v", ""),
    ("clip", None, None, "plugin:clip/smooth|fr", "plugin:clip/smooth|sr", "render", "<", ""),
    ("dreamsim", None, None, "plugin:dreamsim/smooth|fr", "plugin:dreamsim/smooth|sr", "render", ">", ""),
    ("icp_anchor", "Rigid ICP", "Rigid ICP,\nsize-norm.", "mm_rigid_icp_chamfer", "cs_rigid_icp_chamfer", "pair", "o",
     ""),
    ("now_metrical", "NoW metrical" + LM, "NoW original" + LM, "now_metrical", "now_original", "pair", "s", ""),
    ("nicp_pair", "NICP" + DDAG, "NICP, size-norm." + DDAG, "mm_nicp_p2tri", "cs_nicp_p2tri", "pair", "^", ""),
    ("gw", "GW", "GW" + AST, "plugin:gw/euclid_128_cgw2|fr", "plugin:gw/euclid_128_cgw2|sr", "geo", "X", ""),
    ("varifold", "Varifold", "Varifold", "varifold", "varifold", "geo", "D", ""),
    ("ulrssm", "ULRSSM", "ULRSSM" + AST, "plugin:ulrssm/faces_xyz|pair_fr", "plugin:ulrssm/faces_xyz|pair_sr",
     "geo", "d", ""),
]
PERC = ("dinov2", "clip", "dreamsim")            # a single label, right of the cluster
VNAME = {"c": "FORMA-Compact", "f": "FORMA-Full", "o": "FORMA-Open", "g": "FORMA-DGCNN-Open"}
SECOND = ("icp_anchor", "now_metrical", "nicp_pair", "gw", "lpips", "dinov2", "clip", "dreamsim")

# Labels, placed by hand looking at the PNGs: (reading, key or FORMA variant) -> (offset in points, ha, va,
# name-time separator, leader line). Without a leader line, "top" anchors at the lower end of the CI, "bottom" at the
# upper one, "center" at the point; with a leader line the offset starts from the point. The time is written only in FR.
LAB_B = {("fr", "c"): ((-14, -18), "right", "center", "\n", True), ("fr", "f"): ((-6, 0), "right", "center", "", False),
         ("fr", "gnm_fit"): ((0, -22), "center", "top", "\n", True),
         ("fr", "flame_fit"): ((12, 3), "right", "bottom", "\n", False),
         ("fr", "lpips"): ((0, -22), "center", "top", "\n", True),
         ("fr", "icp_anchor"): ((5, 0), "left", "center", "\n", False),
         ("fr", "now_metrical"): ((0, 14), "center", "bottom", ", ", False),  # above the line of the front
         ("fr", "nicp_pair"): ((0, -3), "center", "top", "\n", False),
         ("fr", "gw"): ((-2, -3), "left", "top", ", ", False),
         ("fr", "varifold"): ((0, -3), "center", "top", "\n", False),
         ("fr", "ulrssm"): ((0, -3), "center", "top", "\n", False),
         ("sr", "c"): ((-16, -16), "right", "center", "", True), ("sr", "f"): ((-14, 13), "right", "center", "", True),
         ("sr", "o"): ((-16, -6), "right", "center", "", True),
         ("sr", "gnm_fit"): ((3, 3), "center", "bottom", "", False),
         ("sr", "flame_fit"): ((12, 3), "right", "bottom", "", False),
         ("sr", "lpips"): ((5, 0), "left", "center", "", False),
         ("sr", "icp_anchor"): ((5, 0), "left", "center", "", False),
         ("sr", "now_metrical"): ((0, -3), "center", "top", "", False),
         ("sr", "nicp_pair"): ((-5, -5), "right", "center", "", False),
         ("sr", "gw"): ((5, 0), "left", "center", "", False), ("sr", "varifold"): ((-5, 0), "right", "center", "", False),
         ("sr", "ulrssm"): ((5, 0), "left", "center", "", False)}
LAB_C = dict(LAB_B)
LAB_C.update({("fr", "c"): ((-14, -22), "right", "center", "\n", True),
              ("fr", "gnm_fit"): ((0, -26), "center", "top", "\n", True),
              ("fr", "lpips"): ((0, -26), "center", "top", "\n", True),
              ("sr", "c"): ((-16, -11), "right", "center", "", True), ("sr", "f"): ((-14, 8), "right", "center", "", True),
              ("sr", "o"): ((-16, -3), "right", "center", "", True),
              ("sr", "icp_anchor"): ((0, 3), "center", "bottom", "", False),
              ("sr", "now_metrical"): ((-5, 0), "right", "center", "", False),
              ("sr", "nicp_pair"): ((-5, 0), "right", "center", "", False)})
# A: continuous log axis; FORMA and GNM labelled in the inset (reading "zfr" / "zsr")
LAB_A = {("fr", "flame_fit"): ((8, 3), "right", "bottom", "\n", False),
         ("fr", "lpips"): ((-2, -20), "center", "top", "\n", True),
         ("fr", "icp_anchor"): ((5, 0), "left", "center", "\n", False),
         ("fr", "now_metrical"): ((0, 14), "center", "bottom", ", ", False),
         ("fr", "nicp_pair"): ((0, -3), "center", "top", "\n", False),
         ("fr", "gw"): ((-5, 0), "right", "center", ", ", False),
         ("fr", "varifold"): ((0, -3), "center", "top", "\n", False),
         ("fr", "ulrssm"): ((0, -3), "center", "top", "\n", False),
         ("sr", "flame_fit"): ((12, 3), "right", "bottom", "", False),
         ("sr", "lpips"): ((5, 0), "left", "center", "", False),
         ("sr", "icp_anchor"): ((5, 0), "left", "center", "", False),
         ("sr", "now_metrical"): ((0, -3), "center", "top", "", False),
         ("sr", "nicp_pair"): ((-5, -5), "right", "center", "", False),
         ("sr", "gw"): ((-5, 0), "right", "center", "", False), ("sr", "varifold"): ((0, -3), "center", "top", "", False),
         ("sr", "ulrssm"): ((5, 0), "left", "center", "", False),
         ("zfr", "c"): ((-14, -14), "right", "center", "\n", True), ("zfr", "f"): ((0, 2), "center", "bottom", "", False),
         ("zfr", "gnm_fit"): ((0, -3), "center", "top", "\n", False),
         ("zsr", "c"): ((-12, -9), "right", "center", "", True), ("zsr", "f"): ((-12, 7), "right", "center", "", True),
         ("zsr", "o"): ((-12, -1), "right", "center", "", True),
         ("zsr", "gnm_fit"): ((-4, -3), "left", "top", "", False)}
# D: one label per method, offset from the FR point: (offset, ha, va, leader line)
LAB_D = {"c": ((-10, -9), "right", "center", False), "f": ((14, 3), "center", "bottom", False),
         "gnm_fit": ((0, -8), "center", "top", False), "flame_fit": ((0, 3), "center", "bottom", False),
         "lpips": ((5, 0), "left", "center", False),
         "icp_anchor": ((5, 0), "left", "center", False), "now_metrical": ((5, 2), "left", "center", False),
         "nicp_pair": ((0, 4), "center", "bottom", False), "gw": ((5, 0), "left", "center", False),
         "varifold": ((-5, 0), "right", "center", False), "ulrssm": ((5, 0), "left", "center", False)}


def human(t: float) -> str:
    """Time in human units, rounded (labels next to the points)."""
    return f"{t / MIN:.1f} min" if t < 10 * MIN else f"{t / MIN:.0f} min" if t < H else f"{t / H:.0f} h" if t < 2 * D else f"{t / D:.0f} d" if t >= 10 * D \
        else f"{t / D:.1f} d"


def frontier(pts: list) -> list:
    """Non-dominated points (lower time, higher rho), sorted by time; pts = (time, rho, ...)."""
    best, out = -1.0, []
    for p in sorted(pts, key=lambda p: (p[0], -p[1])):
        if p[1] > best:
            out.append(p)
            best = p[1]
    return out


assert [p[:2] for p in frontier([(1, .5), (2, .7), (3, .6), (1, .4), (4, .8)])] == [(1, .5), (2, .7), (4, .8)]


def load() -> tuple[list, list, dict]:
    """Points (one per method, with FR and SR), rows of the sources, times."""
    cost = {r["method"]: (float(r["wall_s_16core_1gpu"]), f"{rel(CC)}:{i}") for i, r in read_csv(CC) if r["N"] == N}
    for k in cost:
        if k not in {m[0] for m in METHODS} and k != "nostro":   # nostro = CPU operators, here nostro_gpu is used
            print(f"WARNING: method '{k}' in the times but not in METHODS: skipped")
    e2e = read_csv(E2E)
    for k, m in MEAS.items():                                    # end-to-end measurement instead of the projection
        if isinstance(m, Path):
            lines = m.read_text().splitlines()
            j = next(i for i, s in enumerate(lines, 1) if s.startswith(' "a_muro_s"'))   # top-level key
            d = json.loads(m.read_text())
            assert d["n_mesh"] == int(N) and not d["fallite"], m
            cost[k] = (float(d["a_muro_s"]), f"{rel(m)}:{j} MEASURED")
        else:
            j, r = find(e2e, metodo=m, N=N)
            cost[k] = (float(r["a_muro_s"]), f"{rel(E2E)}:{j} MEASURED")
    rows = {AVA_S: read_csv(AVA_S), MASSIVE_S: read_csv(MASSIVE_S), DG_S: read_csv(DG_S), CANON: read_csv(CANON)}
    pts, src = [], []
    for key, lab_fr, lab_sr, col_fr, col_sr, fam, mk, ours in METHODS:
        t, tsrc = cost[key]
        p = dict(key=key, fam=fam, mk=mk, ours=ours, t=t, name=VNAME.get(ours) or lab_fr or key, meas=key in MEAS,
                 tsrc=tsrc)
        for gt, col, lab in (("fr", col_fr, lab_fr), ("sr", col_sr, lab_sr)):
            ava = (MASSIVE_S if col.startswith("massive_") else DG_S if col.startswith("dgcnnopen_")
                   else CANON if "|canonica|" in col else AVA_S)
            if ava == DG_S:
                j, r = find(rows[ava], dominio="ava256", gt=gt, insieme_righe="nocrop", lettura="confirmatory (+inf)",
                            colonna=col)
            elif ava == CANON:                                   # other layout: no insieme_righe / passo
                j, r = find(rows[ava], dominio="ava256", gt=gt, colonna=col)
            else:
                j, r = find(rows[ava], dominio="ava256", gt=gt, insieme_righe="nocrop", perturbazione="-",
                            passo="confirmatory (+inf)", colonna=col)
            p[gt] = (float(r["rho"]), float(r["ic_lo"]), float(r["ic_hi"]))
            p["lab_" + gt], p["src_" + gt] = lab, f"{rel(ava)}:{j} ({col})"
            y, lo, hi = p[gt]
            src.append(f"{gt.upper()} {(lab or p['name']).replace(chr(10), ' ')} [{key}]: time {t:.1f} s = "
                       f"{human(t)} {tsrc}; rho {y:.3f} [{lo:.3f}, {hi:.3f}] {rel(ava)}:{j} ({col})"
                       + (" (unresolved)" if r.get("non_risolto") else "")
                       + (" (second run: time of one run, not timed separately)"
                          if gt == "sr" and key in SECOND else ""))
        pts.append(p)
    for gt in ("fr", "sr"):
        fr = frontier([(p["t"], p[gt][0], p["name"]) for p in pts])
        src.append(f"{gt.upper()} front (true time, rho): "
                   + ", ".join(f"{n.replace(chr(10), ' ')} ({t:.0f} s, {y:.3f})" for t, y, n in fr))
    ti, tf = cost["icp_anchor"], cost["nostro_gpu"]
    src.append(f"ratio icp_anchor / nostro_gpu at N = 10,000: {ti[0] / tf[0]:.2f} ({ti[1]} / {tf[1]})")
    src.append("times MEASURED end to end: " + ", ".join(p["name"] for p in pts if p["meas"])
               + "; PROJECTED (scala_ext): " + ", ".join(p["name"] for p in pts if not p["meas"]))
    return pts, src, cost


def dot(ax, x, p, gt, ms=None, ci=True, hollow=None):
    y, lo, hi = p[gt]
    c = FAM[p["fam"]][0]
    ours = p["ours"]
    hollow = False if hollow is None else hollow          # all filled (decision of the authors, 30/10)
    ax.errorbar(x, y, yerr=[[y - lo], [hi - y]] if ci else None, fmt=p["mk"], ms=ms or (7 if ours else 4.2), lw=0.7,
                capsize=0, ecolor=c, color=c, mfc="white" if hollow else c, mec=c if (ours or hollow) else "0.15",
                mew=0.8 if (ours or hollow) else 0.35, zorder=5 if ours == "c" else 4)


def put(ax, x, p, gt, text, spec):
    """Label of a point: ``spec`` = (offset in points, ha, va, leader line), anchored as in LAB_B."""
    off, ha, va, lead = spec
    y, lo, hi = p[gt]
    anchor = y if lead else lo if va == "top" else hi if va == "bottom" else y
    return ax.annotate(text, (x, anchor), xytext=off, textcoords="offset points", ha=ha, va=va, fontsize=FS,
                color=FAM["forma"][0] if p["ours"] else "0.15", linespacing=0.95, annotation_clip=False,
                arrowprops=dict(arrowstyle="-", lw=0.4, color="0.45", shrinkA=1, shrinkB=3) if lead else None)


def labels(ax_of, pts, gt, lab, perc_label=True):
    """Labels of all the points of a reading; ``ax_of(p)`` -> (axis, x). Perceptual cluster: a single one.
    Returns [(axis, annotation)] for the collision check."""
    out = []
    for p in pts:
        text = p["lab_" + gt]
        spec = lab.get((gt, p["ours"] or p["key"]))
        if p["key"] in PERC or text is None or spec is None:
            continue
        off, ha, va, sep, lead = spec
        if gt == "fr" and p["ours"] in ("", "c", "g"):
            text = f"{text}{sep}{human(p['t'])}"
        ax, x = ax_of(p)
        out.append((ax, put(ax, x, p, gt, text, (off, ha, va, lead))))
    if perc_label:
        perc = [p for p in pts if p["key"] in PERC]
        ax, xp = max((ax_of(p) for p in perc), key=lambda a: a[1])
        ts = sorted(p["t"] for p in perc)
        txt = "DINOv2, CLIP,\nDreamSim" + (f", {human(ts[0])[:-4]}–{human(ts[-1])}" if gt == "fr" else "")
        out.append((ax, ax.annotate(txt, (xp, sum(p[gt][0] for p in perc) / len(perc)), xytext=(6, 0),
                                    textcoords="offset points", ha="left", va="center", fontsize=FS, color="0.15",
                                    linespacing=0.95)))
    return out


def ylim(pts, gt, top):
    return min(p[gt][1] for p in pts) - 0.04, max(p[gt][2] for p in pts) + top


def split_row(fig, sub, ylab, ratios=(1, 1.15), xl_pair=XL_PAIR):
    """Two side-by-side axes (per mesh | pairwise) in the cell ``sub`` of the grid, shared y, background bands."""
    gs = sub.subgridspec(1, 2, width_ratios=list(ratios), wspace=0.06)
    am = fig.add_subplot(gs[0])
    ap = fig.add_subplot(gs[1], sharey=am)
    am.set_facecolor(BAND["mesh"]); ap.set_facecolor(BAND["pair"])
    am.set_xlim(*XL_MESH); ap.set_xscale("log"); ap.set_xlim(*xl_pair)
    ap.tick_params(axis="y", left=False, labelleft=False); ap.spines["left"].set_visible(False)
    am.set_ylabel(ylab, labelpad=2)
    for ax in (am, ap):
        ax.tick_params(labelsize=FS)
    return am, ap


def split_xticks(am, ap, show=True):
    am.set_xticks([0, 10, 20, 30, 40, 50]); ap.set_xticks([D, 7 * D, 30 * D]); ap.minorticks_off()
    if show:
        am.set_xticklabels(["0", "10", "20", "30", "40 min", ""])
        ap.set_xticklabels(["1 day", "1 week", "1 month"])
    else:
        am.set_xticklabels([]); ap.set_xticklabels([])


def on_split(am, ap):
    return lambda p: (am, p["t"] / MIN) if p["t"] < SPLIT else (ap, p["t"])


def split_front(am, ap, pts, gt, y0):
    """Front as steps in the per-mesh column, horizontal in the pairwise one (where everything is dominated)."""
    fr = frontier([(p["t"], p[gt][0]) for p in pts])
    assert all(t < SPLIT for t, _ in fr)
    xs = [XL_MESH[0]] + [t / MIN for t, _ in fr] + [XL_MESH[1]]
    ys = [y0] + [y for _, y in fr] + [fr[-1][1]]
    am.fill_between(xs, ys, y0, step="post", **SHADE)
    am.step(xs[1:], ys[1:], where="post", **FRONT)
    am.plot([xs[1]] * 2, [y0, ys[1]], **FRONT)
    ap.axhspan(y0, fr[-1][1], **SHADE)
    ap.axhline(fr[-1][1], **FRONT)
    # segments of the front (axis, point, point) for the collision check
    return ([(am, (xs[1], y0), (xs[1], ys[1]))] + [(am, (xs[i], ys[i]), (xs[i + 1], ys[i])) for i in range(1, len(xs) - 1)]
            + [(am, (xs[i + 1], ys[i]), (xs[i + 1], ys[i + 1])) for i in range(1, len(xs) - 2)]
            + [(ap, (ap.get_xlim()[0], fr[-1][1]), (ap.get_xlim()[1], fr[-1][1]))])


def split_arrow(fig, am, ap, cost, ya, xpad=0.8):
    tf, ti = cost["nostro_gpu"][0], cost["icp_anchor"][0]
    fig.add_artist(ConnectionPatch(xyA=(ti, ya), coordsA=ap.transData, xyB=(tf / MIN + xpad, ya), coordsB=am.transData,
                                   arrowstyle="->", lw=0.7, color="0.2", zorder=6))
    ap.annotate(f"{ti / tf:.0f}$\\times$ faster", (D * 0.95, ya), xytext=(0, -3),
                textcoords="offset points", ha="left", va="top", fontsize=FS, color="0.15", annotation_clip=False)


def legend(fig, y, ncol=3, **kw):
    hand = [Line2D([], [], ls="", marker="*" if k == "forma" else "o", ms=6 if k == "forma" else 4, color=c,
                   mec=c if k == "forma" else "0.15", mew=0.35, label=lab) for k, (c, lab) in FAM.items()]
    fig.legend(handles=hand, loc="upper center", bbox_to_anchor=(0.55, y), ncol=ncol, fontsize=FS, frameon=False,
               **dict(dict(handletextpad=0.2, columnspacing=0.9, borderaxespad=0, handlelength=1.0), **kw))


def save(fig, v: str, caption: str | None, out: str | None = None, dpi: int = 200, meta: dict | None = None) -> None:
    out = out or f"{OUT}_{v}"
    fig.savefig(f"{out}.pdf", metadata=(meta or {}).get("pdf"))
    fig.savefig(f"{out}.png", dpi=dpi, metadata=(meta or {}).get("png"))
    if os.environ.get("FIG_PNG_DPI"):         # high-resolution PNG next to it (``_600dpi``), without text metadata
        d = int(os.environ["FIG_PNG_DPI"])
        fig.savefig(f"{out}_{d}dpi.png", dpi=d, metadata={"Software": None})
    plt.close(fig)
    if caption is not None:
        Path(f"{out}.caption.txt").write_text(caption + "\n")
    print(f"wrote {Path(out).name}.pdf")


CAP0 = ("Accuracy versus cost on Ava-256 (200 unseen subjects): Spearman correlation with the form (FR) and shape (SR) "
        "references against the projected wall-clock time to compare all pairs of 10,000 meshes (16 CPU cores, one "
        "GPU), extrapolated from component timings measured on a single node type rather than from end-to-end runs. "
        "FORMA uses GPU operators (max. code difference from the CPU operators 1.8e-6); FORMA-Compact is "
        "confirmatory, FORMA-Full and FORMA-Open are descriptive and share its cost. ")
CAP1 = ("The red line is the Pareto front over all plotted points, including the post hoc models; grey marks the "
        "dominated region. $^\\dagger$Fitted morphable models. $^\\ddagger$Unresolved on Ava-256 (non-finite rows "
        "above the frozen threshold). $^\\star$Computed in the frozen run, not a declared reading.")
SPLIT_CAP = ("The time axis is split: methods that encode or fit each mesh once (left, linear minutes) and methods "
             "that compute every pair (right, logarithmic). ")


def variant_b(pts, cost, tall_fr=False) -> None:
    """B (and C with ``tall_fr``): FR and SR stacked, broken axis."""
    v, lab = ("C", LAB_C) if tall_fr else ("B", LAB_B)
    fig = plt.figure(figsize=(W, 3.6 if tall_fr else 3.5))
    gs = fig.add_gridspec(2, 1, height_ratios=[2, 1] if tall_fr else [1, 1], hspace=0.1,
                          left=0.135, right=0.975, top=0.87, bottom=0.09)
    rows = []
    for k, gt in enumerate(("fr", "sr")):
        am, ap = split_row(fig, gs[k], {"fr": "Spearman, form (FR)", "sr": "Spearman, shape (SR)"}[gt])
        y0, y1 = ylim(pts, gt, 0.12 if gt == "fr" else 0.15 if tall_fr else 0.08)
        am.set_ylim(y0, y1)
        for p in pts:
            ax, x = on_split(am, ap)(p)
            dot(ax, x, p, gt, ms=(6 if p["ours"] else 3.6) if (tall_fr and gt == "sr") else None)
        labels(on_split(am, ap), pts, gt, lab)
        split_front(am, ap, pts, gt, y0)
        split_xticks(am, ap, show=gt == "sr")
        rows.append((am, ap))
    rows[0][0].set_title("encode or fit once per mesh", fontsize=FS, style="italic", pad=2)
    rows[0][1].set_title("pairwise computation", fontsize=FS, style="italic", pad=2)
    am, ap = rows[0]
    split_arrow(fig, am, ap, cost, am.get_ylim()[1] - 0.06)
    fig.text(0.56, 0.005, "time to compare all pairs of 10,000 meshes (projected)", ha="center", va="bottom", fontsize=7)
    legend(fig, 0.995)
    save(fig, v, CAP0 + SPLIT_CAP + ("Top: FR (large); bottom: SR. " if tall_fr else "Top: FR; bottom: SR. ")
         + "Bars: 95% subject-bootstrap intervals. " + CAP1)


# B (chosen by the authors): per-mesh column at 60 %, smaller markers, Full = Open in FR, arrow only in the
# pairwise panel; positions verified by ``collisions``.
XL_PAIR_B = (0.85 * D, 2.0e7)
NAMES_B = {("fr", "f"): "Full = Open", ("fr", "now_metrical"): "NoW" + LM + "\nmetrical",
           ("sr", "icp_anchor"): "Rigid ICP, size-norm.",
           ("sr", "nicp_pair"): "NICP,\nsize-norm." + DDAG}
LAB_B2 = {("fr", "c"): ((8, -14), "center", "top", "\n", True), ("fr", "f"): ((0, 3), "center", "bottom", "", False),
          ("fr", "g"): ((3, 3), "left", "bottom", "\n", False),
          ("fr", "gnm_fit"): ((-4, -26), "center", "top", "\n", True),
          ("fr", "flame_fit"): ((2, -4), "left", "top", "\n", False),
          ("fr", "lpips"): ((4, -12), "center", "top", "\n", True),
          ("fr", "icp_anchor"): ((-12, 18), "left", "bottom", ", ", True),   # above the front
          ("fr", "now_metrical"): ((5, 0), "left", "center", "\n", False),
          ("fr", "nicp_pair"): ((0, -3), "center", "top", "\n", False),
          ("fr", "gw"): ((-3, -20), "left", "center", "\n", True),          # bottom row, parallel leader lines
          ("fr", "varifold"): ((-3, -29), "left", "center", "\n", True),
          ("fr", "ulrssm"): ((6, -35), "left", "center", "\n", True),
          ("sr", "c"): ((0, -20), "center", "center", "", True), ("sr", "o"): ((2, -10), "left", "center", "", True),
          ("sr", "f"): ((3, 3), "left", "bottom", "", False), ("sr", "g"): ((24, -30), "left", "center", "", True),
          ("sr", "gnm_fit"): ((-1, 3), "center", "bottom", "", False),
          ("sr", "flame_fit"): ((0, 3), "center", "bottom", "", False),
          ("sr", "lpips"): ((8, -12), "left", "center", "", True),
          ("sr", "icp_anchor"): ((-12, 18), "left", "bottom", "", True),     # above the front
          ("sr", "now_metrical"): ((0, 3), "center", "bottom", "", False),         # above the front
          ("sr", "nicp_pair"): ((-5, -4), "right", "center", "", False),
          ("sr", "gw"): ((5, -6), "left", "center", "", False),
          ("sr", "varifold"): ((0, -3), "center", "top", "", False),
          ("sr", "ulrssm"): ((5, 0), "left", "center", "", False)}
# B_short (11/11, request of the authors): the same B, lower (2.47 against 3.5 in), same data, symbols and texts.
# Low panels: in pairwise FR, ICP and NoW on two lines above the front, NICP above the point, the ratio arrow at the
# bottom; in per-mesh FR, LPIPS, fits and Compact in a row. The legend stays on two rows: on one it does not fit in 3.25 in
LAB_S = {("fr", "c"): ((9.0, -6.2), "center", "top", "\n", True),
         ("fr", "f"): ((0, 2), "center", "bottom", "", False),
         ("fr", "g"): ((3, 2), "left", "bottom", ", ", False),
         ("fr", "gnm_fit"): ((-2.6, -7.3), "center", "top", "\n", True),
         ("fr", "flame_fit"): ((12.05, -7.3), "center", "top", "\n", True),
         ("fr", "lpips"): ((1.1, -1), "center", "top", "\n", False),
         ("fr", "icp_anchor"): ((-13, 9.5), "left", "bottom", "\n", True),
         ("fr", "now_metrical"): ((2, 6.5), "center", "bottom", "\n", False),
         ("fr", "nicp_pair"): ((0, 1), "center", "bottom", "\n", False),
         ("fr", "gw"): ((1.4, -1), "center", "top", "\n", False),
         ("fr", "varifold"): ((3.95, -1), "center", "top", "\n", False),
         ("fr", "ulrssm"): ((10.9, -5.6), "center", "top", "\n", True),
         ("sr", "c"): ((4.3, -11.4), "center", "top", "", True),
         ("sr", "o"): ((3.6, -2.7), "left", "center", "", False),
         ("sr", "f"): ((3, 2), "left", "bottom", "", False), ("sr", "g"): ((35, -14.5), "left", "center", "", True),
         ("sr", "gnm_fit"): ((-1, 2), "center", "bottom", "", False),
         ("sr", "flame_fit"): ((0, 2), "center", "bottom", "", False),
         ("sr", "lpips"): ((2.6, 0), "left", "center", "", False),
         ("sr", "icp_anchor"): ((-13, 4.5), "left", "bottom", "", True),
         ("sr", "now_metrical"): ((8.8, 2), "center", "bottom", "", False),
         ("sr", "nicp_pair"): ((-3.2, -0.3), "right", "center", "", False),
         ("sr", "gw"): ((3, 0), "left", "center", "", False),
         ("sr", "varifold"): ((-1, 1), "center", "bottom", "", False),
         ("sr", "ulrssm"): ((3, -1.3), "left", "center", "", False)}
NAMES_S = {k: NAMES_B[k] for k in (("fr", "f"), ("sr", "nicp_pair"))}      # SR ICP: label of METHODS, on two lines
# height (in), grid (margins, FR:SR ratio), y margins per reading (extra on top, below), height of the arrow
# (ya: below the upper edge; yb: above the lower one), labels, legend
LAYOUT = {"B": dict(h=3.5, left=0.135, right=0.975, top=0.87, bottom=0.09, hspace=0.1, hr=(1, 1),
                    ytop=dict(fr=0.18, sr=0.14), ylow=dict(fr=0.04, sr=0.0), ya=0.05, lab=LAB_B2, names=NAMES_B,
                    leg=dict(ncol=3)),
          "B_short": dict(h=2.47, left=0.125, right=0.985, top=0.8257, bottom=0.121, hspace=0.04, hr=(1.1, 1),
                          ytop=dict(fr=0.21, sr=0.18), ylow=dict(fr=0.065, sr=0.02), yb=0.068, lab=LAB_S, names=NAMES_S,
                          leg=dict(ncol=3, labelspacing=0.3))}
# v3 (16/11, request of the authors): B_short 15 % taller (2.84 in; top and bottom margins in inches as
# B_short), same data, axes and intervals; graphics only: FORMA in blue and new palette (blue only for FORMA: pairwise
# band grey), y-axis labels at 8 pt, arrow "slower than FORMA", labels at the bottom left further apart
# (taller panels in points: ICP and NoW shifted more to stay above the front; SR DGCNN-Open lower,
# away from LPIPS* and with the leader line below the FLAME bar)
LAB_V3 = dict(LAB_S)
LAB_V3.update({("fr", "icp_anchor"): ((-13, 14.5), "left", "bottom", "\n", True),
               ("fr", "now_metrical"): ((2, 9.5), "center", "bottom", "\n", False),
               ("sr", "icp_anchor"): ((-13, 6), "left", "bottom", "", True),
               ("sr", "g"): ((37, -16), "left", "center", "", True)})
LAYOUT["v3"] = dict(LAYOUT["B_short"], h=2.84, top=1 - (1 - 0.8257) * 2.47 / 2.84, bottom=0.121 * 2.47 / 2.84,
                    lab=LAB_V3, fam=dict(forma="#367DBD", fit="#D9631E", render="#7F7F7F"), band=dict(pair="#f2f2f2"),
                    yticks=(0.25, 0.5, 0.75), ylab_fs=8, strict=True, yb=0.1,    # arrow higher: text on two lines
                    arrow="{r:.0f}$\\times$ slower\nthan FORMA", out="fig_pareto_v3", dpi=600,
                    meta=dict(pdf={"Creator": None, "Producer": None, "CreationDate": None}, png={"Software": None}))


def collisions(fig, texts, marks, segs, strict=False) -> list[str]:
    """Check after drawing, in screen coordinates: every text (box of the text only) does not touch other texts,
    markers, CI bars, segments (front, arrow) and leader lines of others, and stays inside its axis; the leader lines
    do not cross. ``texts`` = [(axis, annotation)], ``marks`` = [(axis, x, y, lo, hi, ms, name)],
    ``segs`` = [(axis, point, point)] in data coordinates."""
    from matplotlib.text import Text
    from matplotlib.transforms import Bbox
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    pt = fig.dpi / 72
    T = [(ax, a, Text.get_window_extent(a, r)) for ax, a in texts]
    nm = lambda a: a.get_text().replace("\n", " ")                             # noqa: E731

    def hit(b1, b2, pad):
        return b1.x0 - pad < b2.x1 and b2.x0 - pad < b1.x1 and b1.y0 - pad < b2.y1 and b2.y0 - pad < b1.y1

    def inside(b, q, pad):
        return b.x0 - pad <= q[0] <= b.x1 + pad and b.y0 - pad <= q[1] <= b.y1 + pad

    def samples(p0, p1, n=300):
        return [(p0[0] + (p1[0] - p0[0]) * k / n, p0[1] + (p1[1] - p0[1]) * k / n) for k in range(n + 1)]

    out = []
    for i in range(len(T)):
        for j in range(i + 1, len(T)):
            if hit(T[i][2], T[j][2], 0.8 * pt):
                out.append(f"text '{nm(T[i][1])}' / text '{nm(T[j][1])}'")
    for ax, x, y, lo, hi, ms, name in marks:
        X, Y = ax.transData.transform((x, y))
        lo_d, hi_d = ax.transData.transform((x, lo))[1], ax.transData.transform((x, hi))[1]
        mb = Bbox([[X - ms / 2 * pt, Y - ms / 2 * pt], [X + ms / 2 * pt, Y + ms / 2 * pt]])
        bb = Bbox([[X - 0.6 * pt, lo_d], [X + 0.6 * pt, hi_d]])
        for _, a, b in T:
            if hit(b, mb, 0.8 * pt) or hit(b, bb, 0.8 * pt):
                out.append(f"text '{nm(a)}' / marker or CI of {name}")
    for ax, p0, p1 in segs:
        ss = samples(ax.transData.transform(p0), ax.transData.transform(p1))
        for _, a, b in T:
            if any(inside(b, q, 1.5 * pt) for q in ss):
                out.append(f"text '{nm(a)}' / line {p0}-{p1}")
    for ax, a, b in T:
        ab = ax.get_window_extent(r)
        if b.x0 < ab.x0 + pt or b.x1 > ab.x1 - pt or b.y0 < ab.y0 + pt or b.y1 > ab.y1 - pt:
            out.append(f"text '{nm(a)}' outside its axis (or on the edge)")
    # leader lines: from the point to the centre of the text, minus the part inside the text itself
    lead = []
    for ax, a, b in T:
        if a.arrow_patch is not None:
            q = [s for s in samples(ax.transData.transform(a.xy), ((b.x0 + b.x1) / 2, (b.y0 + b.y1) / 2))
                 if not inside(b, s, 0)]
            lead.append((a, q))
    for a, q in lead:
        for _, a2, b2 in T:
            if a2 is not a and any(inside(b2, s, 0.5 * pt) for s in q):
                out.append(f"leader line of '{nm(a)}' / text '{nm(a2)}'")
    for i in range(len(lead)):
        for j in range(i + 1, len(lead)):
            if any(abs(s[0] - u[0]) < 0.6 * pt and abs(s[1] - u[1]) < 0.6 * pt for s in lead[i][1] for u in lead[j][1]):
                out.append(f"leader lines of '{nm(lead[i][0])}' and '{nm(lead[j][0])}' cross")
    if strict:          # v3: leader lines away from the markers and CIs of others; y-axis labels inside the figure
        for (ax0, a, _), (_, q) in zip([t for t in T if t[1].arrow_patch is not None], lead):
            P = ax0.transData.transform(a.xy)
            q = [s for s in q if (s[0] - P[0]) ** 2 + (s[1] - P[1]) ** 2 > (3 * pt) ** 2]   # shrinkB = 3 pt from the point
            for ax, x, y, lo, hi, ms, name in marks:
                if ax is ax0 and x == a.xy[0]:
                    continue                            # its own point and those with the same time (stacked FORMA)
                X, Y = ax.transData.transform((x, y))
                lo_d, hi_d = ax.transData.transform((x, lo))[1], ax.transData.transform((x, hi))[1]
                if any(inside(Bbox([[X - ms / 2 * pt, Y - ms / 2 * pt], [X + ms / 2 * pt, Y + ms / 2 * pt]]), s, 0.5 * pt)
                       or inside(Bbox([[X - 0.6 * pt, lo_d], [X + 0.6 * pt, hi_d]]), s, 0.5 * pt) for s in q):
                    out.append(f"leader line of '{nm(a)}' / marker or CI of {name}")
        fb = fig.bbox
        for ax in fig.axes:
            b = ax.yaxis.label.get_window_extent(r)
            if ax.yaxis.label.get_text() and (b.x0 < fb.x0 or b.y0 < fb.y0 or b.y1 > fb.y1):
                out.append(f"y-axis label '{ax.yaxis.label.get_text()}' outside the figure")
    return out


def plotted(fig) -> list:
    """What matplotlib actually received: per axis, limits and visible ticks in x / y and, for every errorbar, point
    (x, y) and CI segments."""
    from matplotlib.container import ErrorbarContainer
    vis = lambda t, lim: [v for v in t if min(lim) <= v <= max(lim)]                # noqa: E731
    return [(i, ax.get_xlim(), ax.get_ylim(), vis(ax.get_xticks(), ax.get_xlim()), vis(ax.get_yticks(), ax.get_ylim()),
             [(c.lines[0].get_xydata().tolist(), [s.tolist() for s in c.lines[2][0].get_segments()])
              for c in ax.containers if isinstance(c, ErrorbarContainer)])
            for i, ax in enumerate(fig.axes)]


def variant_b2(pts, cost, v="B") -> list:
    """B (and B_short, lower; v3, B_short taller and recolored): FR and SR stacked, broken axis 60/40; automatic
    collision check. Returns the drawn coordinates (``plotted``)."""
    L = LAYOUT[v]
    # shortcut: the v3 palette changes the global FAM / FRONT / BAND, so v3 must be drawn last in the process
    for k, c in L.get("fam", {}).items():
        FAM[k] = (c, FAM[k][1])
    FRONT["color"] = FAM["forma"][0]
    BAND.update(L.get("band", {}))
    fig = plt.figure(figsize=(W, L["h"]))
    gs = fig.add_gridspec(2, 1, height_ratios=L["hr"], hspace=L["hspace"], left=L["left"], right=L["right"],
                          top=L["top"], bottom=L["bottom"])
    texts, marks, segs, rows = [], [], [], []
    for k, gt in enumerate(("fr", "sr")):
        am, ap = split_row(fig, gs[k], {"fr": "Spearman, form (FR)", "sr": "Spearman, shape (SR)"}[gt],
                           ratios=(1.5, 1), xl_pair=XL_PAIR_B)
        if "ylab_fs" in L:
            am.yaxis.label.set_fontsize(L["ylab_fs"])
        if "yticks" in L:                                          # taller: the automatic locator would change the ticks
            am.set_yticks(L["yticks"])
        y0, y1 = ylim(pts, gt, L["ytop"][gt])
        y0 -= L["ylow"][gt]                                        # FR: room for the row of labels at the bottom
        am.set_ylim(y0, y1)
        # FR: Full and Open coincide (0.7348 and 0.7354): a single hollow star, that of Full
        shown = [dict(p, **{"lab_" + gt: L["names"].get((gt, p["ours"] or p["key"]), p["lab_" + gt])}) for p in pts
                 if not (gt == "fr" and p["ours"] == "o")]
        for p in shown:
            ax, x = on_split(am, ap)(p)
            ms = (5 if p["ours"] else 3.6) if ax is am else 4.2
            dot(ax, x, p, gt, ms=ms)
            marks.append((ax, x, *p[gt], ms, p["name"]))
        texts += labels(on_split(am, ap), shown, gt, L["lab"])
        segs += split_front(am, ap, pts, gt, y0)
        split_xticks(am, ap, show=gt == "sr")
        ap.set_xticks([D, 30 * D]); ap.set_xticklabels(["1 day", "1 month"] if gt == "sr" else [])   # narrow column
        rows.append((am, ap))
    rows[0][0].set_title("encode or fit once per mesh", fontsize=FS, style="italic", pad=2)
    rows[0][1].set_title("pairwise computation", fontsize=FS, style="italic", pad=2)
    # arrow only in the pairwise panel: from ICP towards the edge (towards FORMA), text right of the tail
    ap = rows[0][1]
    tf, ti = cost["nostro_gpu"][0], cost["icp_anchor"][0]
    ya = ap.get_ylim()[1] - L["ya"] if "ya" in L else ap.get_ylim()[0] + L["yb"]
    ap.annotate("", xy=(XL_PAIR_B[0], ya), xytext=(ti, ya),
                arrowprops=dict(arrowstyle="->", lw=0.7, color="0.2", shrinkA=0, shrinkB=0))
    texts.append((ap, ap.annotate(L.get("arrow", "{r:.0f}$\\times$ vs FORMA-DN").format(r=ti / tf), (ti, ya), xytext=(3, 0),
                                  textcoords="offset points", ha="left", va="center", fontsize=FS, color="0.15",
                                  linespacing=0.95)))
    segs.append((ap, (XL_PAIR_B[0], ya), (ti, ya)))
    # measured (FORMA, fits) and projected together: the list is in the sources, not in the axis label
    fig.text(0.56, 0.005, "time to compare all pairs of 10,000 meshes", ha="center", va="bottom", fontsize=7)
    legend(fig, 0.995, **L["leg"])
    out = str(OUT.parent / L["out"]) if "out" in L else None
    bad = collisions(fig, texts, marks, segs, strict=L.get("strict", False))
    if bad:
        fig.savefig(f"{out or f'{OUT}_{v}'}.png", dpi=200)       # to look at what is wrong
        raise SystemExit(f"collisions in {v}:\n  " + "\n  ".join(bad))
    print(f"{v}: collision check passed ({len(texts)} texts, {len(marks)} markers, {len(segs)} segments)")
    xy = plotted(fig)
    # caption: written by the authors from the facts of cost_e2e/pareto/CAPTION_FACTS.md
    save(fig, v, None, out=out, dpi=L.get("dpi", 200), meta=L.get("meta"))
    return xy


def write_v3_values(pts) -> None:
    """``fig_pareto_v3.values.csv`` (``fig_supp/supp_common.VALUE_COLS``, copy in ``fig_supp/values/``): rho with CI
    per reading (in FR Open is not drawn: it coincides with Full, as in ``variant_b2``) and the time of every method."""
    sys.path.insert(0, str(EV / "posthoc" / "fig_supp"))
    from supp_common import write_values
    rows = []
    for gt in ("fr", "sr"):
        rows += [(p["name"], f"{gt.upper()}, {p['fam']}", *p[gt], f"Spearman with {gt.upper()}, Ava-256",
                  p["src_" + gt]) for p in pts if not (gt == "fr" and p["ours"] == "o")]
    rows += [(p["name"], "time", p["t"], None, None, "s (wall clock, all pairs of 10,000 meshes)", p["tsrc"])
             for p in pts]
    write_values(OUT.parent / LAYOUT["v3"]["out"], rows)


def variant_a(pts, cost) -> None:
    """A: FR and SR stacked, continuous log axis, zoomed inset (linear minutes) on FORMA and the GNM fit."""
    fig, axes = plt.subplots(2, 1, figsize=(W, 3.6), sharex=True,
                             gridspec_kw=dict(hspace=0.1, left=0.135, right=0.975, top=0.885, bottom=0.095))
    xl = (90, 1.4e7)
    zx = (24, 42)                                                   # inset: minutes
    zoom_keys = ("nostro_gpu", "gnm_fit")
    for ax, gt in zip(axes, ("fr", "sr")):
        y0, y1 = ylim(pts, gt, 0.06)
        ax.set_xscale("log"); ax.set_xlim(*xl); ax.set_ylim(y0, y1)
        for p in pts:
            dot(ax, p["t"], p, gt)
        labels(lambda p: (ax, p["t"]), pts, gt, LAB_A)
        fr = frontier([(p["t"], p[gt][0]) for p in pts])
        xs = [t for t, _ in fr] + [xl[1]]
        ys = [y for _, y in fr] + [fr[-1][1]]
        ax.fill_between(xs, ys, y0, step="post", **SHADE)
        ax.step(xs, ys, where="post", **FRONT)
        ax.plot([xs[0]] * 2, [y0, ys[0]], **FRONT)
        ax.axvspan(xl[0], SPLIT, color=BAND["mesh"], lw=0, zorder=0)
        ax.axvspan(SPLIT, xl[1], color=BAND["pair"], lw=0, zorder=0)
        ax.set_ylabel({"fr": "Spearman, form (FR)", "sr": "Spearman, shape (SR)"}[gt], labelpad=2)
        ax.tick_params(labelsize=FS)
        # inset: zoomed axis (linear minutes) in the empty space between the two groups
        zp = [p for p in pts if p["key"] in zoom_keys]
        zy = (min(p[gt][1] for p in zp) - (0.13 if gt == "fr" else 0.07), max(p[gt][2] for p in zp) + 0.05)
        ins = ax.inset_axes([0.29, 0.48, 0.27, 0.5] if gt == "fr" else [0.29, 0.36, 0.27, 0.6])    # between the groups
        ins.set_facecolor(BAND["mesh"])
        ins.set_xlim(*zx); ins.set_ylim(*zy)
        for p in zp:
            dot(ins, p["t"] / MIN, p, gt)
        ins.step([t / MIN for t, _ in fr] + [zx[1]], [y for _, y in fr] + [fr[-1][1]], where="post", **FRONT)
        ins.fill_between([t / MIN for t, _ in fr] + [zx[1]], [y for _, y in fr] + [fr[-1][1]], zy[0], step="post",
                         **SHADE)
        for p in zp:
            spec = LAB_A.get(("z" + gt, p["ours"] or p["key"]))
            text = p["lab_" + gt]
            if spec is None or text is None:
                continue
            off, ha, va, sep, lead = spec
            if gt == "fr" and p["ours"] in ("", "c"):
                text = f"{text}{sep}{human(p['t'])}"
            put(ins, p["t"] / MIN, p, gt, text, (off, ha, va, lead))
        ins.set_xticks([25, 30, 35, 40]); ins.set_xticklabels([])        # true times in the labels
        ins.tick_params(labelsize=5.5, length=1.5, pad=1); ins.set_yticks([])
        for s in ins.spines.values():
            s.set_linewidth(0.5); s.set_color("0.3"); s.set_visible(True)
        ax.indicate_inset([zx[0] * MIN, zy[0], (zx[1] - zx[0]) * MIN, zy[1] - zy[0]], ins, edgecolor="0.3", lw=0.4,
                          alpha=0.6)
    ax = axes[1]
    ax.set_xticks([600, H, D, 30 * D]); ax.set_xticklabels(["10 min", "1 h", "1 day", "1 month"]); ax.minorticks_off()
    ax.set_xlabel("time to compare all pairs of 10,000 meshes (projected)", labelpad=2, fontsize=7)
    tf, ti = cost["nostro_gpu"][0], cost["icp_anchor"][0]
    ya = 0.30
    axes[0].annotate("", xy=(tf * 1.1, ya), xytext=(ti / 1.1, ya),
                     arrowprops=dict(arrowstyle="->", lw=0.7, color="0.2", shrinkA=0, shrinkB=0))
    axes[0].text(ti / 1.3, ya - 0.01, f"{ti / tf:.0f}$\\times$ faster", ha="right", va="top",
                 fontsize=FS, color="0.15")
    legend(fig, 0.995)
    save(fig, "A", CAP0 + "Logarithmic time axis; light bands: methods that encode or fit each mesh once (left) and "
         "methods that compute every pair (right). Insets magnify FORMA and the GNM fit (34 and 37 min) on a linear "
         "axis. Bars: 95% subject-bootstrap intervals. " + CAP1)


def variant_d(pts, cost) -> None:
    """D: one panel; per method FR (filled) and SR (hollow) joined by a segment, broken axis; without CIs."""
    fig = plt.figure(figsize=(W, 2.9))
    gs = fig.add_gridspec(1, 1, left=0.135, right=0.975, top=0.80, bottom=0.12)
    am, ap = split_row(fig, gs[0], "Spearman correlation")
    am.set_ylim(min(min(p["fr"][0], p["sr"][0]) for p in pts) - 0.04, 0.86)
    dx = {"f": -8.0, "o": -4.0}                                  # FORMA: same time, Full and Open shifted to the left
    ax_of = on_split(am, ap)
    for p in pts:
        ax, x = ax_of(p)
        x += dx.get(p["ours"], 0.0)
        ax.plot([x, x], [p["fr"][0], p["sr"][0]], color=FAM[p["fam"]][0], lw=0.9, alpha=0.8, zorder=3)
        dot(ax, x, p, "fr", ci=False, hollow=False)
        dot(ax, x, p, "sr", ci=False, hollow=True)
        spec = LAB_D.get(p["ours"] or p["key"])
        if spec is not None:                                     # anchor: FR, or the lower / higher of the two
            text = "Full, Open" if p["ours"] == "f" else "Compact" if p["ours"] else p["lab_fr"]
            if p["ours"] in ("", "c"):
                text += f"\n{human(p['t'])}"
            ys = (p["fr"][0], p["sr"][0])
            put(ax, x, dict(p, fr=(p["fr"][0], min(ys), max(ys))), "fr", text, spec)
    perc = [p for p in pts if p["key"] in PERC]
    ts = sorted(p["t"] for p in perc)
    am.annotate(f"DINOv2, CLIP,\nDreamSim, {human(ts[0])[:-4]}–{human(ts[-1])}",
                (max(p["t"] for p in perc) / MIN, sum(p["fr"][0] for p in perc) / len(perc)), xytext=(6, 0),
                textcoords="offset points", ha="left", va="center", fontsize=FS, color="0.15", linespacing=0.95)
    split_xticks(am, ap)
    am.set_title("encode or fit once per mesh", fontsize=FS, style="italic", pad=2)
    ap.set_title("pairwise computation", fontsize=FS, style="italic", pad=2)
    split_arrow(fig, am, ap, cost, 0.835, xpad=0.8)
    fig.text(0.56, 0.005, "time to compare all pairs of 10,000 meshes (projected)", ha="center", va="bottom", fontsize=7)
    legend(fig, 0.995)
    key = [Line2D([], [], ls="", marker="o", ms=4, color="0.4", mec="0.15", mew=0.35, label="FR (form)"),
           Line2D([], [], ls="", marker="o", ms=4, color="0.4", mfc="white", mew=0.8, label="SR (shape)")]
    fig.legend(handles=key, loc="upper center", bbox_to_anchor=(0.55, 0.905), ncol=2, fontsize=FS, frameon=False,
               handletextpad=0.2, columnspacing=1.2, borderaxespad=0, handlelength=1.0)
    save(fig, "D", CAP0 + SPLIT_CAP + "Each method shows its FR correlation (filled) and SR correlation (hollow) "
         "joined by a segment; the three FORMA models share one cost (34 min); Full and Open are drawn 8 and 4 min "
         "to the left for legibility. "
         "Point estimates only; 95% intervals are in the tables. $^\\dagger$Fitted morphable models. "
         "$^\\ddagger$Unresolved on Ava-256. $^\\star$SR reading computed in the frozen run, not declared.")


def main() -> None:
    style.apply()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    pts, src, cost = load()
    if sys.argv[1:] == ["values"]:            # only the CSV of the values of v3: no figure rewritten
        write_v3_values(pts)
        return
    # A, C, D SUPERSEDED (30/10): captions CAP0, axis "(projected)" and inset of A are those of the projected times of 27/10
    old = [v for v in sys.argv[1:] if v not in LAYOUT]
    if old:
        raise SystemExit(f"variants {old} superseded (times and captions of 27/10): only B is up to date")
    if "v3" in sys.argv[1:]:                  # v3 and, for the comparison, B_short (redone identical); B and sources intact
        ref = variant_b2(pts, cost, "B_short")
        new = variant_b2(pts, cost, "v3")
        n = sum(len(r[-1]) for r in ref)
        assert new == ref and n == 2 * len(pts) - 1, "v3: coordinates, CIs or axis limits different from B_short"
        print(f"v3 = B_short: {n} errorbars (x, y, CI segments) and limits of {len(ref)} axes identical (diff = 0)")
        write_v3_values(pts)
        return
    if "B_short" in sys.argv[1:]:                                 # only the low version: B and the sources stay as they are
        variant_b2(pts, cost, "B_short")
        return
    variant_b2(pts, cost)
    Path(f"{OUT}.sources.txt").write_text("status: DRAFT (variant B; times of MEAS measured, the others projected)\n"
                                          + "\n".join(src) + "\n")
    print("\n".join(s for s in src if "front" in s or "ratio" in s))


if __name__ == "__main__":
    main()
