#!/usr/bin/env python3
"""FaMoS figure by expression intensity, paper version (more visual, less text). Matplotlib: container.

    FORMA_GNM_NPZ=<path>/gnm_head.npz experiments/run.sh figures/scripts/fig_famos_expr.py

Numbers ONLY from ``experiments/runs/evidence/famos_domain/`` (``strata.csv``: verification AUC per expression tercile,
pairs of the same person of the stratum against all the pairs of different people, 95% CI per subject; share of the
gap in the high tercile from the results of famos_domain, 0.87-0.91). One line per method with CI band: ours s1234
(uncalibrated d_F, the colour of ours in the other figures), rigid ICP in mm, NoW metrical; ICP and ULRSSM size-normalized
in light grey as context.

Thumbnails: three SYNTHETIC faces of GNM Head (Apache-2.0), the same identity (the mean) with a random expression
of the basis ``lower_face_region`` (fixed seed) scaled to an RMS displacement from the neutral of 0.5 / 2 / 5 mm, i.e.
inside the three tertiles of ``expr_mm`` (cuts 0.862 and 3.315 mm, famos_domain). Illustration only: NEVER
renders of FaMoS (real people, license). Output ``figures/output/fig_famos_expr.pdf`` + ``.sources.txt``.
"""

from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

THIS = Path(__file__).resolve().parent
REPO = THIS.parents[1]
sys.path.insert(0, str(THIS))
sys.path.insert(0, str(REPO / "experiments" / "zs3dmm"))
import gnm_model  # noqa: E402
from make_teaser import draw_mesh  # noqa: E402
from common import rel  # noqa: E402

FD = REPO / "experiments" / "runs" / "evidence" / "famos_domain"
OUT = REPO / "figures" / "output" / "fig_famos_expr.pdf"
plt.rcParams.update({"font.size": 6, "pdf.fonttype": 42, "font.family": "DejaVu Sans",
                     "axes.spines.top": False, "axes.spines.right": False})
# (column, label, colour, marker, context)
METHODS = [("icp|cs", "rigid ICP, size-norm.", "0.72", "s", True),
           ("ulrssm|pair_sr", "ULRSSM, size-norm.", "0.72", "v", True),
           ("icp|mm", "rigid ICP, mm", "#1f77b4", "o", False),
           ("now_metrical|mm", "NoW metrical", "#ff7f0e", "s", False),
           ("factorized_s1234|form", "ours ($d_F$)", "#d62728", "*", False)]
STRATA = ("L", "M", "H")
TARGET_MM = (0.5, 2.0, 5.0)


def expression_faces() -> list[tuple[np.ndarray, np.ndarray]]:
    model = gnm_model.load_gnm(os.environ.get("FORMA_GNM_NPZ", str(Path.home() / "data/gnm_head/gnm_head.npz")))
    ex = gnm_model.load_gnm_expressions(os.environ.get("FORMA_GNM_NPZ", str(Path.home() / "data/gnm_head/gnm_head.npz")))
    k = model["shapedirs"].shape[2]
    V0 = gnm_model.shape_mesh(np.zeros(k), model)
    e = np.zeros(ex["exprdirs"].shape[2])
    idx = ex["groups"]["lower_face_region"]
    e[idx] = np.random.default_rng(2027).normal(size=len(idx))
    D = ex["exprdirs"] @ e
    P0, F = gnm_model.face_patch(V0, model)
    Pd, _ = gnm_model.face_patch(V0 + D, model)
    rms = 1000.0 * float(np.sqrt(((Pd - P0) ** 2).sum(1).mean()))  # mm
    out = []
    for t in TARGET_MM:
        P, _ = gnm_model.face_patch(V0 + D * (t / rms), model)
        out.append((1000.0 * P, F))
    return out


def main() -> None:
    with open(FD / "strata.csv", newline="") as fh:
        rows = list(enumerate(csv.DictReader(fh), 2))
    fig, ax = plt.subplots(figsize=(3.25, 1.75))
    fig.subplots_adjust(left=0.13, right=0.99, bottom=0.30, top=0.80)
    src = []
    x = np.arange(3)
    for col, lab, color, mk, ctx in METHODS:
        pts = [next((i, r) for i, r in rows if r["colonna"] == col and r["insieme"] == f"expr:{s}"
                    and r["metrica"] == "AUC") for s in STRATA]
        y = np.array([float(r["valore"]) for _, r in pts])
        lo = np.array([float(r["ic_lo"]) for _, r in pts])
        hi = np.array([float(r["ic_hi"]) for _, r in pts])
        ax.fill_between(x, lo, hi, color=color, alpha=0.10 if ctx else 0.16, lw=0, zorder=1)
        ax.plot(x, y, marker=mk, ms=5 if mk == "*" else 3, lw=1.6 if col.startswith("factorized") else 1.0,
                color=color, ls=":" if ctx else "-", label=lab, zorder=3 if not ctx else 2)
        src.append(f"{lab}: {rel(FD / 'strata.csv')}:" + ",".join(str(i) for i, _ in pts))
    # only annotation: the high tercile, where the gap is
    ax.axvspan(1.55, 2.45, color="#f6d5d1", alpha=0.6, lw=0, zorder=0)
    ax.text(2.27, 0.60, "≈90% of\nthe gap", ha="center", va="bottom", fontsize=5.8, color="#c0392b", linespacing=0.9)
    src.append("share of the gap in the high tercile 0.87-0.91: famos_domain results")
    ax.set_xlim(-0.35, 2.45); ax.set_ylim(0.58, 1.03)
    ax.set_xticks(x, ["low", "mid", "high"])
    ax.set_xlabel("expression intensity (tercile)", labelpad=1)
    ax.set_ylabel("verification AUC")
    ax.grid(axis="y", lw=0.3, alpha=0.5)
    ax.tick_params(labelsize=5.5, length=2, pad=1)
    h, l = ax.get_legend_handles_labels()
    order = [4, 2, 3, 0, 1]
    ax.legend([h[i] for i in order], [l[i] for i in order], loc="lower left", fontsize=5, frameon=False, ncol=1,
              handlelength=1.6, borderaxespad=0.2, labelspacing=0.25)
    # thumbnails above the plot, aligned with the tertiles
    for k, (P, F) in enumerate(expression_faces()):
        xf = ax.transData.transform((k, 0))[0]
        xf = fig.transFigure.inverted().transform((xf, 0))[0]
        a = fig.add_axes([xf - 0.07, 0.80, 0.14, 0.20])
        draw_mesh(a, P, F, edges=False)
    fig.savefig(OUT, bbox_inches="tight", pad_inches=0.01, dpi=300)
    (OUT.parent / "fig_famos_expr.sources.txt").write_text(
        "status: DATA\n" + "\n".join(src) + "\nthumbnails: GNM Head (mean), expression lower_face_region seed 2027, "
        f"RMS {TARGET_MM} mm; synthetic illustration, no number\n")
    if os.environ.get("FIG_PREVIEW"):
        fig.savefig(Path(os.environ["FIG_PREVIEW"]) / "fig_famos_expr.png", dpi=250, bbox_inches="tight")
    print(f"written {OUT}")


if __name__ == "__main__":
    main()
