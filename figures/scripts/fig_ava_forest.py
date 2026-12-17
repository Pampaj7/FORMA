#!/usr/bin/env python3
"""PREVIEW of the forest plot that replaces the confirmatory Tab. 1 (Ava-256); in the paper as Fig. "Pre-specified tests on Ava-256".

    experiments/run.sh figures/scripts/fig_ava_forest.py           # CPU node (sbatch -p <partition>), matplotlib only

Outputs: ``figures/output/fig_ava_forest.pdf`` / ``.png`` (200 dpi) and ``fig_ava_forest.sources.txt``.

One row per rule, grouped; delta a - b with 95% CI and the outcome read ONLY from ``ava256_conf/conf/rules.csv``
(frozen, confirmatory reading +inf; no recomputation). Two seeds (circle s1234, square s2345) for the rules with
the encoder; a single marker (diamond) for R3a, R3b, R7, which have none. Outcome in the marker: filled = confirmed,
hollow = not confirmed, light grey = unresolved (pairwise NICP, non-finite rows 9.06% > 5%: column ``note``).
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402

THIS = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS))
from common import EV, FIGS, find, read_csv, rel  # noqa: E402

OUT = FIGS / "fig_ava_forest"
RULES = EV / "ava256_conf" / "conf" / "rules.csv"
# (label of the group, [(rule, label of the row)]), from top to bottom
GROUPS = [("Removing size", [("R3a", "mm vs. size-normalized ICP"), ("R7", "metrical vs. original NoW")]),
          ("Deformation", [("R3b", "rigid ICP vs. pairwise NICP")]),
          ("Encoder (FR)", [("R1", "vs. rigid ICP"), ("R2a", "vs. NICP to template"), ("R2b", "vs. pairwise NICP")]),
          ("Encoder, shape only (SR)", [("R5a", "vs. size-normalized ICP"), ("R5b", "vs. pairwise NICP"),
                                        ("R6", "few-shot head vs. $d_P$")])]
SEEDS = {"s1234": ("o", -0.17), "s2345": ("s", 0.17), "-": ("D", 0.0)}    # marker, vertical offset (rows)
DARK, GREY = "#222222", "#b3b3b3"
# outcome -> (fill, edge and bar)
FACE = {"confirmed": (DARK, DARK), "not confirmed": ("white", DARK), "unresolved": (GREY, GREY)}


def main() -> None:
    plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
                         "mathtext.fontset": "stix", "font.size": 7, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
                         "axes.linewidth": 0.6, "xtick.major.width": 0.6, "xtick.major.size": 2.5})
    rows = read_csv(RULES)
    fig = plt.figure(figsize=(3.3, 2.6))
    ax = fig.add_axes([0.53, 0.25, 0.45, 0.74])
    lab = blended_transform_factory(fig.transFigure, ax.transData)            # x in the figure, y in the data
    src, y = [], 0.0
    for group, rules in GROUPS:
        ax.text(0.01, y, group, transform=lab, ha="left", va="center", style="italic", color="0.15")
        y += 1
        for rule, text in rules:
            ax.text(0.035, y, rule, transform=lab, ha="left", va="center", fontsize=6, color="0.5")
            ax.text(0.10, y, text, transform=lab, ha="left", va="center")
            hits = [(i, r) for i, r in rows if r["regola"] == rule]
            for seed in ("s1234", "s2345", "-"):
                hit = find(hits, seme=seed)
                if hit is None:
                    continue
                i, r = hit
                d, lo, hi = float(r["delta"]), float(r["ic_lo"]), float(r["ic_hi"])
                mk, dy = SEEDS[seed]
                fc, ec = FACE[r["esito"]]
                ax.errorbar(d, y + dy, xerr=[[d - lo], [hi - d]], fmt=mk, ms=3.6 if mk != "D" else 3.3, mfc=fc,
                            mec=ec, mew=0.7, color=ec, lw=0.8, capsize=0, zorder=3)
                src.append(f"{rule} {seed}: {d:+.3f} [{lo:+.3f}, {hi:+.3f}] {r['esito']}"
                           + (f" ({r['non_risolto']})" if r["non_risolto"] else "") + f" {rel(RULES)}:{i}")
            y += 1
    ax.axvline(0, color="0.35", lw=0.6, ls=(0, (3, 2)), zorder=1)
    ax.set_ylim(y - 0.4, -0.6)
    ax.set_yticks([])
    ax.set_xlim(-0.11, 0.29)
    ax.set_xticks([-0.1, 0.0, 0.1, 0.2])
    ax.set_xticklabels(["$-$0.1", "0", "0.1", "0.2"])
    ax.set_xlabel("$\\Delta$ Spearman ($a-b$), positive supports the rule", x=1.0, ha="right")

    def h(mk, fc, ec, label, mew=0.7):
        return Line2D([], [], ls="none", marker=mk, ms=3.6, mfc=fc, mec=ec, mew=mew, label=label)
    # order by columns (ncol = 3): outcomes on top, shapes below (thin grey edge: shape only)
    hd = [h("o", DARK, DARK, "confirmed"), h("o", "none", "0.4", "seed 1", 0.5),
          h("o", "white", DARK, "not confirmed"), h("s", "none", "0.4", "seed 2", 0.5),
          h("o", GREY, GREY, "unresolved"), h("D", "none", "0.4", "no encoder", 0.5)]
    fig.legend(handles=hd, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=3, frameon=False, fontsize=7,
               handletextpad=0.3, columnspacing=1.2, handlelength=1.0, borderaxespad=0.1)
    fig.savefig(str(OUT) + ".pdf", bbox_inches="tight", pad_inches=0.01)
    fig.savefig(str(OUT) + ".png", bbox_inches="tight", pad_inches=0.02, dpi=200)
    (Path(str(OUT) + ".sources.txt")).write_text("status: PREVIEW\n" + "\n".join(src) + "\n")
    print("\n".join(src))


if __name__ == "__main__":
    main()
