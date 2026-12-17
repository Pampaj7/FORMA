#!/usr/bin/env python3
"""Fig. supp:fig:cost_10k: wall-clock time for all the pairs of N = 10,000 meshes (Tab. supp:tab:cost, block N = 10,000),
points on a log axis (not bars: on a log scale the length of a bar depends on the origin of the axis), time written
next to the point, rows in the order of the table with FORMA-DGCNN after FORMA e2e.

    srun -p <partition> --cpus-per-task=2 --mem=4G --time=10 experiments/run.sh experiments/runs/evidence/posthoc/fig_supp/fig_cost_10k.py

Sources (no recomputation), as fig_pareto_v2.py: projections from ``cost_comparison_ext/scala_ext.csv``
(``wall_s_16core_1gpu``, 16 cores + 1 V100); e2e rows MEASURED: FORMA and FORMA-DGCNN from ``cost_comparison_ext/
e2e_synth/e2e_measured.csv`` (forma_dn_gpu_bk32, forma_dgcnn; = ``dgcnn.json``), vB fits GNM / FLAME 2023 from
``posthoc/cost_e2e/synth/synth_*_vb.json``.
Assert: the time formatted as in the table (s / min / h / d, one decimal) == cell "wall clock" of the .tex; FORMA-DGCNN
is not in the table: "1.25\\,min with DGCNN" (two decimals, as the text) in the .tex and ``a_muro_s`` of ``dgcnn.json``.
Outputs: ``figures/output/fig_cost_10k.{pdf,png,sources.txt,values.csv}``, one column (3.25 in).
"""

from __future__ import annotations

import json

import matplotlib.pyplot as plt

from supp_common import BLUE, EV, TEX, rel, save, style, tex_rows
from common import find, read_csv

CC = EV / "cost_comparison_ext" / "scala_ext.csv"
E2E = EV / "cost_comparison_ext" / "e2e_synth" / "e2e_measured.csv"
DG_JSON = E2E.parent / "dgcnn.json"
DG_TEXT = "{}\\,min with DGCNN"                     # Supp. cost, "End-to-end measurement"
FIT = EV / "posthoc" / "cost_e2e" / "synth"
LABEL = "supp:tab:cost"
N = "10000"
MIN, H, D = 60.0, 3600.0, 86400.0
GREY = "0.6"
# (label in the figure, row of the .tex without "10{,}000 & ", source: key of scala_ext / ("e2e", method) / json)
ROWS = [
    ("FORMA, GPU operators", "\\ours{FORMA} (operators on GPU)", "nostro_gpu"),
    ("FORMA, GPU operators (e2e)", "\\ours{FORMA} (operators on GPU)$^{\\mathrm{e2e}}$", ("e2e", "forma_dn_gpu_bk32")),
    ("FORMA-DGCNN (e2e)", None, ("e2e", "forma_dgcnn")),                  # not in the table: assert on the text
    ("FORMA, CPU operators", "\\ours{FORMA} (operators on CPU)", "nostro"),
    ("GNM fit$^\\dagger$ (e2e)", "GNM fit$^{\\dagger,\\mathrm{e2e}}$", FIT / "synth_gnm_vb.json"),
    ("FLAME 2023 fit$^\\dagger$ (e2e)", "FLAME 2023 fit$^{\\dagger,\\mathrm{e2e}}$", FIT / "synth_flame2023_vb.json"),
    ("LPIPS", "LPIPS", "lpips"),
    ("DINOv2", "DINOv2", "dinov2"),
    ("CLIP", "CLIP", "clip"),
    ("DreamSim", "DreamSim", "dreamsim"),
    ("Gromov–Wasserstein", "Gromov--Wasserstein", "gw"),
    ("Varifold", "Varifold", "varifold"),
    ("Rigid ICP + Chamfer", "Rigid ICP + Chamfer", "icp_anchor"),
    ("ULRSSM", "ULRSSM", "ulrssm"),
    ("NoW metrical (detector)", "NoW metrical (detector)", "now_metrical"),
    ("Pairwise NICP", "Pairwise NICP", "nicp_pair"),
]
XL = (30.0, 1.2e8)                                   # FORMA-DGCNN (75 s) not on the left border
W, H_ROW, TOP, BOTTOM, LEFT, RIGHT = style.COL_W, 0.135, 0.06, 0.34, 1.32, 0.08     # in


def wall(t: float) -> str:
    """As the wall clock column of the table: one decimal, s / min / h, days from 2 days up."""
    return (f"{t:.1f}\\,s" if t < MIN else f"{t / MIN:.1f}\\,min" if t < H else f"{t / H:.1f}\\,h" if t < 2 * D
            else f"{t / D:.1f}\\,d")


assert [wall(x) for x in (30, 2056.69, 108383, 207204)] == ["30.0\\,s", "34.3\\,min", "30.1\\,h", "2.4\\,d"]


def load() -> tuple[list, list]:
    cc, e2e, tex = read_csv(CC), read_csv(E2E), tex_rows(LABEL, ncol=2)
    block = [k for k in tex if isinstance(k, str) and k.startswith("10{,}000 & ")]
    n_tab = sum(t is not None for _, t, _ in ROWS)
    assert len(block) == n_tab, f"the block N = 10,000 has {len(block)} rows, the figure {n_tab}"
    src = ["status: wall-clock times, 16 cores + 1 V100; projected except the e2e rows (measured end to end on 10,000 synthetic "
           "meshes)", f"assert against {rel(TEX)}, Tab. {LABEL}, block N = 10,000, column wall clock; "
           f"FORMA-DGCNN against the text ({DG_TEXT.format('x.xx')}) and {rel(DG_JSON)}"]
    rows = []
    for lab, texlab, s in ROWS:
        if isinstance(s, str):
            i, r = find(cc, N=N, method=s)
            t, where = float(r["wall_s_16core_1gpu"]), f"{rel(CC)}:{i} (projected)"
        elif isinstance(s, tuple):
            i, r = find(e2e, metodo=s[1], N=N)
            t, where = float(r["a_muro_s"]), f"{rel(E2E)}:{i} (measured)"
        else:
            j = next(i for i, x in enumerate(s.read_text().splitlines(), 1) if x.startswith(' "a_muro_s"'))
            d = json.loads(s.read_text())
            assert d["n_mesh"] == int(N) and not d["fallite"], s
            t, where = float(d["a_muro_s"]), f"{rel(s)}:{j} (measured)"
        if texlab is None:
            d = json.loads(DG_JSON.read_text())
            assert d["n_mesh"] == int(N) and abs(d["a_muro_s"] - t) < 1e-9, f"{lab}: {rel(DG_JSON)} != {rel(E2E)}"
            txt = DG_TEXT.format(f"{t / MIN:.2f}")
            line = next(k for k, s in enumerate(TEX.read_text().splitlines(), 1) if txt in s)  # StopIteration: different
            txt = txt.replace(" with DGCNN", "")
        else:
            line, cells = tex[f"10{{,}}000 & {texlab}"]
            txt = wall(t)
            assert txt == cells[2], f"{lab}: {txt} != table {cells[2]}"
        rows.append(dict(lab=lab, t=t, txt=txt.replace("\\,", " "), ours=lab.startswith("FORMA"), src=where))
        src.append(f"{lab}: {t:.1f} s = {rows[-1]['txt']}; {where}; tex:{line} ok")
    return rows, src


def main() -> None:
    style.apply()
    rows, src = load()
    n = len(rows)
    h = TOP + BOTTOM + n * H_ROW
    fig = plt.figure(figsize=(W, h))
    ax = fig.add_axes([LEFT / W, BOTTOM / h, 1 - (LEFT + RIGHT) / W, n * H_ROW / h])
    ax.set_xscale("log")
    ax.set_xlim(*XL)
    ax.set_ylim(n - 0.4, -0.6)
    for y, r in enumerate(rows):
        c = BLUE if r["ours"] else GREY
        ax.plot(r["t"], y, "o", ms=3.2, color=c, mew=0)
        ax.text(r["t"] * 1.45, y, r["txt"], va="center", ha="left", color=BLUE if r["ours"] else "0.2")
    ax.set_yticks(range(n))
    ax.set_yticklabels([r["lab"] for r in rows])
    for t, r in zip(ax.get_yticklabels(), rows):
        t.set_color(BLUE if r["ours"] else "0.2")
    ax.tick_params(axis="y", length=0, pad=3)
    ax.spines["left"].set_visible(False)
    ax.set_xticks([MIN, H, D, 30 * D])
    ax.set_xticklabels(["1 min", "1 h", "1 day", "1 month"])
    ax.minorticks_off()
    ax.set_xlabel("wall clock, all pairs of 10,000 meshes", labelpad=2)
    fig.canvas.draw()
    r_, fb, ab = fig.canvas.get_renderer(), fig.bbox, ax.get_window_extent()
    for t in ax.get_yticklabels():
        assert t.get_window_extent(r_).x0 >= fb.x0, f"label outside the figure: {t.get_text()}"
    for t in ax.texts:
        assert t.get_window_extent(r_).x1 <= ab.x1, f"time outside the axis: {t.get_text()}"
    src.append(f"layout: one column, {W:.3f} x {h:.3f} in; points (no bars: arbitrary origin of the log axis), "
               f"axis from {XL[0]:.0f} s; FORMA {BLUE}, others {GREY}")
    vals = [(r["lab"], "measured end to end" if "(measured)" in r["src"] else "projected", r["t"], None, None,
             "s (wall clock, all pairs of 10,000 meshes, 16 cores + 1 V100)", r["src"]) for r in rows]
    save(fig, "fig_cost_10k", src, vals)


if __name__ == "__main__":
    main()
