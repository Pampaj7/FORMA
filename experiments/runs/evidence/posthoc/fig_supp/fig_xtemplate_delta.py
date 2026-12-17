#!/usr/bin/env python3
"""Fig. supp:fig:xtemplate_delta (descriptive): Delta = cross-template - same-template Spearman with FR and paired 95 % CI,
common region, unseen connectivities (Tab. supp:tab:xtemplate, Delta columns), one panel per source.

    srun -p <partition> --cpus-per-task=2 --mem=4G --time=10 experiments/run.sh experiments/runs/evidence/posthoc/fig_supp/fig_xtemplate_delta.py

Sources (no recomputation):
- ``cross_template/deltas.csv``: variant common, exclusions True, gt fr, set ``cross_unseen:<m>`` against
  ``same_transfer_unseen:<m>``; m = the model itself for Compact s1 / Full / Open, compact_s1234 for rigid ICP and NICP to
  template (pairs of Compact s1, the asterisk of the table).
- ``posthoc/xdisc_dgcnn/results.json``: FORMA-DGCNN-Open, mean of the 2 seeds, ``xtemplate_fr|<source>`` (pairs of
  Compact s1).
GNM fit and NoW metrical omitted: in cross_template no Delta with CI (GNM fit missing, NoW without a same-template set).
Assert: every drawn Delta and CI == cell of the .tex at 3 decimals (with sign). Outputs:
``figures/output/fig_xtemplate_delta.{pdf,png,sources.txt,values.csv}``, one column (3.25 in).
"""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from supp_common import BLUE, EV, TEX, check, rel, save, style, tex_rows, triple
from common import find, json_line, read_csv

DELTAS = EV / "cross_template" / "deltas.csv"
DG = EV / "posthoc" / "xdisc_dgcnn" / "results.json"
LABEL = "supp:tab:xtemplate"
SOURCES = [("hifi3d", "HIFI3D"), ("facescape", "FaceScape"), ("faceverse", "FaceVerse")]   # labels of the table
LIGHT, GREY = "#9CC3E5", "0.35"
CRIT = -0.05
# (label, method in deltas.csv or None = DGCNN-Open from the json, unseen set, row of the .tex, colour, marker, hollow)
METHODS = [
    ("FORMA-Compact s1", "compact_s1234|dF", "compact_s1234", "\\ours{FORMA-Compact}, s1", BLUE, "o", False),
    ("FORMA-Full (in-domain)", "full|dF", "full", "\\ours{FORMA-Full}$^{\\mathrm{in}}$", BLUE, "o", True),
    ("FORMA-Open", "open|dF", "open", "\\ours{FORMA-Open}", LIGHT, "o", False),
    ("FORMA-DGCNN-Open (2 seeds)$^\\ast$", None, "compact_s1234", "\\ours{FORMA-DGCNN-Open} (2 seeds)$^\\ast$", BLUE,
     "D", False),
    ("Rigid ICP, mm$^\\ast$", "icp", "compact_s1234", "Rigid ICP, mm$^\\ast$", GREY, "s", False),
    ("NICP to a template, mm$^\\ast$", "nicp_template", "compact_s1234", "NICP to a template, mm$^\\ast$", GREY, "^",
     False),
]
W, H = style.COL_W, 2.35


def load() -> tuple[dict, dict, list]:
    rows, tex = read_csv(DELTAS), tex_rows(LABEL)
    dg = json.loads(DG.read_text())["cells"]["FORMA-DGCNN-Open"]["mean"]
    src = ["status: descriptive; Delta = cross - same (unseen connectivities), Spearman with FR, calibrated d_F, "
           "common region, paired 95% CI",
           f"assert against {rel(TEX)}, Tab. {LABEL}, Delta columns (3 decimals, with sign)",
           "GNM fit: missing from cross_template (no row in deltas.csv / spearman.csv): omitted",
           "NoW metrical: in cross_template only Spearman (spearman.csv, method now), no Delta with CI in "
           "deltas.csv (no same-template set in the table): omitted"]
    val, whr = {}, {}
    for lab, meth, unseen, texlab, *_ in METHODS:
        line, cells = tex[texlab]
        for j, (s, slab) in enumerate(SOURCES):
            if meth is None:
                k = f"xtemplate_fr|{s}"
                v = (dg[k]["delta"], dg[k]["lo"], dg[k]["hi"])
                after = ('"cells": {', '"FORMA-DGCNN-Open": {', '"mean": {', f'"{k}": {{')
                where = ", ".join(f"{rel(DG)}:{json_line(DG, x, after)[0]}" for x in ("delta", "lo", "hi"))
                note = "mean of the seeds 1234, 2345"
            else:
                kw = dict(source=s, variant="common", method=meth, gt="fr", set=f"cross_unseen:{unseen}",
                          vs=f"same_transfer_unseen:{unseen}")
                i, r = find(rows, exclusions="True", **kw)
                v = (float(r["delta"]), float(r["lo"]), float(r["hi"]))
                where = f"{rel(DELTAS)}:{i}"
                alt = find(rows, exclusions="False", **kw)        # check: the table is the one with the exclusions
                same_alt = alt is not None and tuple(f"{float(alt[1][x]):+.3f}" for x in ("delta", "lo", "hi")) \
                    == triple(cells[3 * j + 2])
                note = "exclusions=True" + ("; equal also without exclusions" if same_alt else
                                            "; without exclusions different from the table")
            check(f"{lab} {slab}", v, cells[3 * j + 2], signed=True)
            val[(lab, s)], whr[(lab, s)] = v, where
            src.append(f"{slab} {lab}: {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]; {where} ({note}); tex:{line} ok")
    return val, whr, src


def main() -> None:
    style.apply()
    val, whr, src = load()
    fig, axes = plt.subplots(1, 3, figsize=(W, H), sharey=True,
                             gridspec_kw=dict(wspace=0.08, left=0.2, right=0.985, top=0.765, bottom=0.1))
    n = len(METHODS)
    for ax, (s, slab) in zip(axes, SOURCES):
        ax.axhline(0, color="0.45", lw=0.6, zorder=1)
        ax.axhline(CRIT, color="0.45", lw=0.6, ls=(0, (3, 2)), zorder=1)
        for x, (lab, _, _, _, c, mk, hollow) in enumerate(METHODS):
            d, lo, hi = val[(lab, s)]
            ax.plot([x, x], [lo, hi], color=c, lw=0.8, solid_capstyle="butt", zorder=3)
            ax.plot([x], [d], ls="", marker=mk, ms=3.6 if mk != "D" else 3.2, mec=c, mew=0.8,
                    mfc="white" if hollow else c, zorder=4)
        ax.set_xlim(-0.7, n - 0.3)
        ax.set_xticks([])
        ax.set_xlabel(slab, labelpad=3)
        ax.spines["bottom"].set_visible(False)
    axes[0].set_ylim(-0.18, 0.03)
    axes[0].set_yticks([-0.15, -0.10, -0.05, 0])
    axes[0].set_yticklabels(["$-$0.15", "$-$0.10", "$-$0.05", "0"])
    axes[0].set_ylabel("$\\Delta$ Spearman with FR\n(cross $-$ same template)", labelpad=2)
    for ax in axes[1:]:
        ax.tick_params(axis="y", left=False)
        ax.spines["left"].set_visible(False)
    axes[0].text(-0.5, CRIT - 0.004, "criterion", ha="left", va="top", color="0.35")
    hand = [Line2D([], [], ls="", marker=mk, ms=3.6 if mk != "D" else 3.2, mec=c, mew=0.8,
                   mfc="white" if hollow else c, label=lab) for lab, _, _, _, c, mk, hollow in METHODS]
    fig.legend(handles=hand, loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=2, frameon=False,
               handletextpad=0.3, columnspacing=0.8, labelspacing=0.35, borderaxespad=0, handlelength=1.0)
    # the criterion and the points inside the axis: no CI cut by the limits
    lo_all = min(v[1] for v in val.values())
    hi_all = max(v[2] for v in val.values())
    assert axes[0].get_ylim()[0] < lo_all and hi_all < axes[0].get_ylim()[1], (lo_all, hi_all)
    src.append(f"layout: one column, {W:.3f} x {H:.3f} in; three panels (sources) with shared y; line at 0, "
               f"dashed at {CRIT} ('criterion'); FORMA {BLUE} (Open {LIGHT}, Full hollow), ICP / NICP {GREY}")
    unit = "Delta Spearman with FR (cross - same template)"
    vals = [(lab, slab, *val[(lab, s)], unit, whr[(lab, s)]) for s, slab in SOURCES for lab, *_ in METHODS]
    vals += [(name, "reference (line)", x, None, None, unit, "constant") for name, x in (("zero", 0.0),
                                                                                        ("criterion", CRIT))]
    save(fig, "fig_xtemplate_delta", src, vals)


if __name__ == "__main__":
    main()
