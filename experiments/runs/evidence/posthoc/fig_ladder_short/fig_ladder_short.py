#!/usr/bin/env python3
"""Fig. 3 ('What additional alignment removes'), lower version: same figure as version B of
``figures/scripts/paper_figs.py:ladder()`` (same data, colors, markers, legend texts, 'confirmatory' band), laid out
in less height. It does NOT replace ``fig_ladder.pdf``: it is written next to it as ``_short``.

    FIG_PREVIEW=paper/figs experiments/run.sh experiments/runs/evidence/posthoc/fig_ladder_short/fig_ladder_short.py   # CPU node

Layout changes with respect to B (11 November, request of the authors: lower, as the cost Pareto figure): figure from
1.85 to 1.2 in (cropped PDF from 143 to ~89 pt, width ~230 pt as B); legend in one column inside the axis, above
FaceScape / FaceVerse where the data are close to zero, instead of two rows above the panel; y axis from -0.09 (the two
lines of 'alignment helps' stay inside). Text sizes unchanged.
style.py / common.py / make_figures.py are looked up in ``figures/scripts/`` going up from this folder.

Outputs: ``figures/output/fig_ladder_short.pdf``, ``.sources.txt`` (file:line of every point), ``.values.csv`` (drawn
values, copy in ``posthoc/fig_supp/values/``) and, with FIG_PREVIEW, the PNG at 200 dpi; with FIG_PNG_DPI=600 also
``fig_ladder_short_600dpi.png`` (same crop as the PDF, without metadata). With the argument ``values`` only the CSV.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

THIS = Path(__file__).resolve()
SCRIPTS = next(p / "figures/scripts" for p in THIS.parents if (p / "figures/scripts/common.py").is_file())
sys.path.insert(0, str(SCRIPTS))
from common import EV, FIGS, find, read_csv, rel  # noqa: E402
from make_figures import COL_W, save  # noqa: E402  (same style and saving as paper_figs.py)

AVA_R = EV / "ava256_conf" / "conf" / "rules.csv"
FM_D = EV / "full_matrix" / "deltas.csv"
UNIT = "Delta Spearman with FR (less aligned - more aligned)"


def ladder_short() -> None:
    fm, rules = read_csv(FM_D), read_csv(AVA_R)
    doms = [("hifi3d", "HIFI3D"), ("facescape", "FaceScape"), ("faceverse", "FaceVerse"),
            ("faceverse_neutral", "FaceVerse\nneutral"), ("ava256", "Ava-256")]
    # as paper_figs.ladder(): (prefix of the comparison, sign for 'less aligned - more aligned', rule on Ava,
    #  label, color, marker)
    steps = [("1. removing size", 1, "R3a", "1: size removed per mesh", "#1f77b4", "o"),
             ("1b. removing size per pair", -1, "R7", "1b: scale fitted per pair (NoW)", "#ff7f0e", "s"),
             ("2. deformazione non rigida per pair", 1, "R3b", "2: pairwise non-rigid deformation", "#2ca02c",
              "^")]
    # width: the cropped PDF stays as wide as fig_ladder.pdf (230 pt), so at \linewidth the printed text sizes
    # are the same; in B the legend extended beyond the axis, here the axis widens in its place
    fig, ax = plt.subplots(figsize=(COL_W * 1.1, 1.2))
    src, vals = [], []
    for k, (pref, sign, rule, lab, color, mk) in enumerate(steps):
        for x, (d, _) in enumerate(doms):
            xx = x + (k - 1) * 0.22
            if d == "ava256":
                i, r = find(rules, regola=rule)
                y, lo, hi = float(r["delta"]), float(r["ic_lo"]), float(r["ic_hi"])
                open_mk = r["esito"] == "unresolved"
                src.append(f"{lab} | ava256: {rel(AVA_R)}:{i} ({r['esito']})")
                vals.append((lab, f"ava256 ({r['esito']})", y, lo, hi, UNIT, f"{rel(AVA_R)}:{i}"))
            else:
                hits = [(i, r) for i, r in fm if r["dominio"] == d and r["gt"] == "fr" and r["insieme_righe"] == "nocrop"
                        and r["perturbazione"] == "-" and r["passo"] == "common" and r["tipo"] == "scala_allineamento"
                        and r["confronto"].startswith(pref)]
                if len(hits) != 1:
                    raise SystemExit(f"{rel(FM_D)}: {len(hits)} rows for {d} / {pref}")
                i, r = hits[0]
                y, lo, hi = sign * float(r["delta"]), sign * float(r["ic_lo"]), sign * float(r["ic_hi"])
                lo, hi = min(lo, hi), max(lo, hi)
                open_mk = False
                src.append(f"{lab} | {d}: {rel(FM_D)}:{i} (sign {sign:+d})")
                vals.append((lab, d, y, lo, hi, UNIT, f"{rel(FM_D)}:{i} (sign {sign:+d})"))
            ax.errorbar(xx, y, yerr=[[y - lo], [hi - y]], fmt=mk, ms=3.2, lw=0.7, capsize=0, color=color,
                        mfc="white" if open_mk else color, label=lab if x == 0 else None)
    ax.axhline(0, color="k", lw=0.5)
    ax.axvspan(3.55, 4.45, color="0.92", zorder=0)
    ax.set_xticks(range(len(doms)))
    ax.set_xticklabels([lab for _, lab in doms])
    ax.grid(True, axis="y", lw=0.3, alpha=0.4)
    ax.set_ylabel("$\\Delta\\rho$ with FR")
    ax.set_xlim(right=5.15)
    ax.set_ylim(bottom=-0.09)  # room for the two lines of 'alignment helps' in the lower panel (was ~ -0.07)
    # arrows as B: above zero the more aligned step loses correlation with FR
    tr = ax.get_yaxis_transform()
    lo_y, hi_y = ax.get_ylim()
    gap = 0.03 * (hi_y - lo_y)
    for y0, y1, txt, va in ((gap, gap + 0.22 * (hi_y - lo_y), "alignment\nhurts", "bottom"),
                            (-gap, lo_y + gap, "alignment\nhelps", "top")):
        ax.annotate("", xy=(0.985, y1), xytext=(0.985, y0), xycoords=tr,
                    arrowprops=dict(arrowstyle="-|>", lw=0.6, color="0.3", mutation_scale=5))
        ax.text(0.965, y0, txt, transform=tr, ha="right", va=va, fontsize=5, color="0.3", linespacing=1.0)
    handles, labels = ax.get_legend_handles_labels()
    handles.append(Line2D([], [], ls="none", marker="^", ms=3.2, color="#2ca02c", mfc="white"))
    labels.append("open marker: unresolved (failures > 5%)")
    # one column in the empty space above FaceScape / FaceVerse (data close to zero): x in data units, right of the
    # bars of HIFI3D and left of the confirmatory band (checked below)
    leg = ax.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.17, 1.0),
                    bbox_transform=ax.get_xaxis_transform(), frameon=False, fontsize=5.3, handletextpad=0.3,
                    handlelength=1.2, borderaxespad=0.0, borderpad=0.0, labelspacing=0.15)
    fig.canvas.draw()
    lb = leg.get_window_extent().transformed(ax.transData.inverted())
    assert lb.x1 < 3.55, f"legend inside the confirmatory band: x1 = {lb.x1:.2f}"
    print(f"legend: x {lb.x0:.2f}-{lb.x1:.2f}, y {lb.y0:.3f}-{lb.y1:.3f}")
    ax.text(4.0, 0.99, "confirmatory", ha="center", va="top", fontsize=5, transform=ax.get_xaxis_transform())
    sys.path.insert(0, str(EV / "posthoc" / "fig_supp"))
    from supp_common import write_values
    vals.append(("zero", "reference (line)", 0.0, None, None, UNIT, "constant"))
    write_values(FIGS / "fig_ladder_short", vals)
    if sys.argv[1:] == ["values"]:   # only the CSV: PDF, PNG and sources stay as they are
        plt.close(fig)
        return
    if os.environ.get("FIG_PNG_DPI"):  # high-resolution PNG next to it: crop of the PDF, without text metadata
        d = int(os.environ["FIG_PNG_DPI"])
        fig.savefig(FIGS / f"fig_ladder_short_{d}dpi.png", dpi=d, bbox_inches="tight", pad_inches=0.01,
                    metadata={"Software": None})
    save(fig, "fig_ladder_short", "DATA", src)


if __name__ == "__main__":
    ladder_short()
