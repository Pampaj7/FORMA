#!/usr/bin/env python3
"""Figure of the size share: per domain, how much size weighs in the FR GT (x axis) against how much a method that
keeps size gains, with FR, over the same method that removes it (y axis). Matplotlib: container.

    experiments/run.sh figures/scripts/fig_size_share.py          # on a compute node (size_share.sbatch)

Sources: ``experiments/runs/evidence/size_share/gt_size.csv`` (size share, per-subject CI) and ``methods.csv`` (deltas
ICP mm - ICP cs and NoW metrical - NoW original, with CI; file:line of origin in the column ``fonte``), both from
``experiments/size_share/size_share.py``. FaMoS TEST (15 subjects) with hollow markers: descriptive. Output
``figures/output/fig_size_share.pdf`` with ``fig_size_share.sources.txt`` next to it.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import EV, find, read_csv, rel  # noqa: E402
from make_figures import COL_W, save  # noqa: E402  (style and saving of the other figures)

SS = EV / "size_share"
GT, MET = SS / "gt_size.csv", SS / "methods.csv"
DOMS = [("hifi3d", "HIFI3D"), ("facescape", "FaceScape"), ("faceverse", "FaceVerse"),
        ("faceverse_neutral", "FaceVerse neutral"), ("famos", "FaMoS")]
PAIRS = [("d_icp", "rigid ICP: mm $-$ size-normalized", "#1f77b4", "o", -1),
         ("d_now", "NoW: metrical $-$ original (scaled)", "#d95f02", "s", 1)]
# FaceVerse and the neutral one have the same GT (same x): small horizontal offset to read them
NUDGE = {"faceverse": -0.5, "faceverse_neutral": 0.5}
# labels (text, offset in points): FaceVerse and the neutral one in a single label, same x
LABEL = {"hifi3d": ("HIFI3D", (4, 4)), "facescape": ("FaceScape", (4, 7)),
         "faceverse": ("FaceVerse\n(expr. / neutral)", (-4, -16)), "famos": ("FaMoS", (4, -8))}


def main() -> None:
    gt, met = read_csv(GT), read_csv(MET)
    fig, ax = plt.subplots(figsize=(COL_W, 1.9))
    src = []
    for key, label, color, marker, side in PAIRS:
        for d, _ in DOMS:
            i, g = find(gt, dominio=d, grandezza="quota_taglia")
            j, m = find(met, dominio=d, chiave=key)
            x = 100 * float(g["punto"]) + NUDGE.get(d, 0.0) + 0.05 * side
            xl, xh = 100 * float(g["ic_lo"]), 100 * float(g["ic_hi"])
            y, yl, yh = float(m["punto"]), float(m["ic_lo"]), float(m["ic_hi"])
            x0 = x - NUDGE.get(d, 0.0) - 0.05 * side
            ax.errorbar(x, y, xerr=[[x0 - xl], [xh - x0]], yerr=[[y - yl], [yh - y]], fmt=marker, ms=3, lw=0.6,
                        color=color, mfc="white" if d == "famos" else color, capsize=0,
                        label=label if d == "hifi3d" else None)
            src.append(f"{label} | {d}: size share {rel(GT)}:{i}; delta {rel(MET)}:{j} (origin {m['fonte']})")
            if key == "d_icp" and d in LABEL:
                ax.annotate(LABEL[d][0], (x0, y), xytext=LABEL[d][1], textcoords="offset points", fontsize=5.5,
                            va="center", linespacing=0.9)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel("size share of FR$^2$ (%)")
    ax.set_ylabel("$\\Delta\\rho$ with FR\n(keeps size $-$ removes it)")
    ax.set_xlim(left=0)
    ax.legend(frameon=False, loc="upper left", fontsize=5.5, handletextpad=0.3)
    ax.text(0.99, 0.02, "open markers: FaMoS (15 subjects, descriptive)", transform=ax.transAxes, ha="right",
            va="bottom", fontsize=5)
    save(fig, "fig_size_share", "DATA", src)


if __name__ == "__main__":
    main()
