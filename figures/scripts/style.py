"""Common style of the paper figures (visual quality pass of 14 October): serif typography as the body text
(STIX, similar to Times; ``mathtext`` stix), minimum size 7 pt in print (figures are saved at the width at which they
are included: 3.25 in for one column, 6.875 in for the full page), light grid, a single palette for the methods,
perceptual maps for continuous quantities."""

from __future__ import annotations

import matplotlib

COL_W, PAGE_W = 3.25, 6.875
FS = 7.0            # minimum size
FS_SMALL = 7.0      # nothing below 7 pt

# single palette: our method always red; the competitors with stable colors in all the figures
PAL = {"ours": "#c0392b", "icp": "#1f5fa6", "icp_cs": "#8fb3d9", "now": "#e08a1e", "now_orig": "#f2c38a",
       "nicp": "#2e8b57", "nicp_cs": "#8fcfa6", "ulrssm": "#7b5ea7", "ulrssm_cs": "#bcaad6", "fit": "#8c6d31",
       "gw": "#7f7f7f", "context": "#a6a6a6", "fr": "#222222", "text": "#333333"}
MARK = {"ours": "*", "icp": "o", "icp_cs": "o", "now": "s", "now_orig": "s", "nicp": "^", "nicp_cs": "^",
        "ulrssm": "D", "ulrssm_cs": "D", "fit": "P", "gw": "X"}
CMAP_DIST = "cividis"   # distances and continuous quantities (perceptual, readable in greyscale)


def apply() -> None:
    matplotlib.rcParams.update({
        "font.family": "serif", "font.serif": ["STIXGeneral", "Nimbus Roman", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": FS, "axes.titlesize": FS, "axes.labelsize": FS,
        "legend.fontsize": FS_SMALL, "xtick.labelsize": FS_SMALL, "ytick.labelsize": FS_SMALL,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "axes.grid": False, "grid.linewidth": 0.4, "grid.alpha": 0.35, "grid.color": "#999999",
        "legend.frameon": False, "legend.handlelength": 1.4, "legend.handletextpad": 0.4,
        "legend.columnspacing": 0.9, "legend.borderaxespad": 0.2, "lines.linewidth": 1.1,
        "pdf.fonttype": 42, "savefig.dpi": 300, "figure.dpi": 150})
