#!/usr/bin/env python3
"""Fig. supp:fig:human_agreement (POST HOC, descriptive): agreement of every distance with the human choices, stratum form
against shape (column "Form vs. shape" of Tab. supp:tab:human_agreement), horizontal dot plot with 95 % CI.

    srun -p <partition> --cpus-per-task=2 --mem=4G --time=10 experiments/run.sh experiments/runs/evidence/posthoc/fig_supp/fig_human_agreement.py

Sources: ``posthoc/human_agreement/results.json`` (aggregates per method and stratum; no individual response) and, for
FORMA-DGCNN (Compact recipe, mean of the 3 seeds), ``posthoc/supp_fill/S52_human_agreement/results.json`` (``mean``).
Rows: all the methods of the table except FORMA-Compact s2, plus FORMA-DGCNN; FR, SR and the noise ceiling are lines /
band, not rows (the reference size alone is omitted: it coincides with FR in this stratum). Order by value within
every group (ties: order of ``ROWS``). Assert: every drawn estimate and CI == cell of the .tex at 3 decimals; the
FORMA-DGCNN rows, not yet in the .tex, against ``S52_human_agreement/rows.tex``.
Outputs: ``figures/output/fig_human_agreement.{pdf,png,sources.txt,values.csv}``, one column (3.25 in).
"""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
from matplotlib.transforms import blended_transform_factory

from supp_common import BLUE, DARK, EV, TEX, check, rel, save, style, tex_rows, triple
from common import json_line

SRC = EV / "posthoc" / "human_agreement" / "results.json"
DG_SRC = EV / "posthoc" / "supp_fill" / "S52_human_agreement" / "results.json"     # FORMA-DGCNN, mean of the seeds
DG_TEX = DG_SRC.parent / "rows.tex"
LABEL = "supp:tab:human_agreement"
UNIT = "share of responses in agreement (form vs. shape)"
ST = "F_vs_S"
# group in the json -> label; order of the table
GROUPS = [("FORMA", "FORMA"), ("registration", "registration and geometry"), ("fit", "morphable-model fits"),
          ("rendered", "rendered features"), ("control", "control")]
# key in the json -> (label in the figure, row of the .tex); Compact s2 omitted
ROWS = {
    "compact_s1234|dF": ("FORMA-Compact s1, $d_F$", "\\ours{FORMA-Compact}, s1, $d_F$"),
    "compact_s1234|dP": ("FORMA-Compact s1, $d_P$", "\\ours{FORMA-Compact}, s1, $d_P$"),
    "full|dF": ("FORMA-Full, $d_F$", "\\ours{FORMA-Full}, $d_F$"),
    "full|dP": ("FORMA-Full, $d_P$", "\\ours{FORMA-Full}, $d_P$"),
    "open|dF": ("FORMA-Open, $d_F$", "\\ours{FORMA-Open}, $d_F$"),
    "open|dP": ("FORMA-Open, $d_P$", "\\ours{FORMA-Open}, $d_P$"),
    "dgcnn|dF": ("FORMA-DGCNN, $d_F$", "\\ours{FORMA-DGCNN}, $d_F$"),          # from DG_SRC, assert on DG_TEX
    "dgcnn|dP": ("FORMA-DGCNN, $d_P$", "\\ours{FORMA-DGCNN}, $d_P$"),
    "dgcnn_open_s1234|dF": ("FORMA-DGCNN-Open, $d_F$", "\\ours{FORMA-DGCNN-Open}, $d_F$"),
    "dgcnn_open_s1234|dP": ("FORMA-DGCNN-Open, $d_P$", "\\ours{FORMA-DGCNN-Open}, $d_P$"),
    "icp_mm": ("Rigid ICP, mm", "Rigid ICP, mm"),
    "icp_cs": ("Rigid ICP, size-normalized", "Rigid ICP, size-normalized"),
    "icp_comp": ("Rigid ICP + composition", ("Rigid ICP, size-normalized", "\\quad + our composition")),
    "now": ("NoW metrical$^\\S$", "NoW metrical$^\\S$"),
    "varifold": ("Varifold, mm", "Varifold, mm"),
    "fit_gnm|direct": ("GNM fit$^\\dagger$, identity mesh", "GNM fit$^{\\dagger}$, identity mesh"),
    "fit_gnm|comp": ("GNM fit$^\\dagger$ + composition",
                     ("GNM fit$^{\\dagger}$, identity mesh", "\\quad + our composition$^{\\dagger}$")),
    "fit_flame2023|direct": ("FLAME 2023 fit$^\\dagger$, identity mesh", "FLAME 2023 fit$^{\\dagger}$, identity mesh"),
    "fit_flame2023|comp": ("FLAME 2023 fit$^\\dagger$ + composition",
                           ("FLAME 2023 fit$^{\\dagger}$, identity mesh", "\\quad + our composition$^{\\dagger}$")),
    "lpips": ("LPIPS (depth)", "LPIPS (depth)"),
    "dinov2": ("DINOv2 (depth)", "DINOv2 (depth)"),
    "clip": ("CLIP (shading)", "CLIP (shading)"),
    "dreamsim": ("DreamSim (shading)", "DreamSim (shading)"),
    "arcface": ("ArcFace (normals)", "ArcFace (normals)"),
    "size": ("Size alone", "Size alone"),
}
# reference lines: (block of the json, key, row of the .tex)
REFS = {"FR": (("references", "F"), "FR"), "SR": (("references", "S"), "SR"),
        "ceiling": (("ceiling", "loo_majority"), "Noise ceiling (leave-one-out majority)")}
H_ROW, GAP = 0.112, 0.35          # height of a row (in); extra space before every group (rows)
W, LEFT, RIGHT, TOP, BOTTOM = style.COL_W, 1.45, 0.08, 0.40, 0.34   # in


def cell(block: dict) -> tuple[float, float, float]:
    b = block[ST]
    return b["q"], b["ci_low"], b["ci_high"]


def src_lines(path_keys: tuple[str, ...], path=SRC) -> list[int]:
    """Lines of q, ci_low, ci_high of the stratum ``ST`` under ``path_keys`` in the json ``path``."""
    after = tuple(f'"{k}": {{' for k in path_keys) + (f'"{ST}": {{',)
    return [json_line(path, k, after)[0] for k in ("q", "ci_low", "ci_high")]


def src_line(path_keys: tuple[str, ...], path=SRC) -> str:
    return ", ".join(f"{k} {rel(path)}:{i}" for k, i in zip(("q", "ci_low", "ci_high"), src_lines(path_keys, path)))


def frag_rows(path) -> dict:
    """Rows ``label & cells \\\\`` of a .tex fragment (``rows.tex``): label -> (line, cells)."""
    out = {}
    for k, s in enumerate(path.read_text().splitlines(), 1):
        if "&" in s and "\\\\" in s and not s.lstrip().startswith("%"):
            cells = [c.strip() for c in s.split("\\\\")[0].split("&")]
            out[cells[0]] = (k, cells[1:])
    return out


def load() -> tuple[list, dict, dict, list]:
    d, dg = json.loads(SRC.read_text()), json.loads(DG_SRC.read_text())["mean"]
    tex, dg_tex = tex_rows(LABEL), frag_rows(DG_TEX)
    src = ["status: POST HOC, descriptive; stratum form against shape (F_vs_S); only aggregates per method",
           f"assert against {rel(TEX)}, Tab. {LABEL}, column Form vs. shape (3 decimals); FORMA-DGCNN (not yet "
           f"in the .tex) against {rel(DG_TEX)}"]
    unknown = set(d["methods"]) - set(ROWS) - {"compact_s2345|dF", "compact_s2345|dP"}
    if unknown:
        raise SystemExit(f"methods in the json without a row in the figure: {sorted(unknown)}")
    rows = []
    for key, (lab, texlab) in ROWS.items():
        if key.startswith("dgcnn|"):                       # FORMA-DGCNN: S52, mean of the 3 seeds
            rd = key.split("|")[1]
            v, group, path, pk = cell(dg[rd]), "FORMA", DG_SRC, ("mean", rd)
            line, cells = dg_tex[texlab]
            tl = f"{rel(DG_TEX)}:{line}"
        else:
            m = d["methods"][key]
            v, group, path, pk = cell(m), m["group"], SRC, ("methods", key)
            line, cells = tex[texlab]
            tl = f"tex:{line}"
        check(key, v, cells[0])
        rows.append(dict(key=key, lab=lab, group=group, v=v, ours=group == "FORMA", hollow=key.endswith("|dF"),
                         src=f"{rel(path)}:{src_lines(pk, path)[0]}"))
        src.append(f"{lab} [{key}]: {v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]; {src_line(pk, path)}; {tl} ok")
    refs, ref_src = {}, {}
    for name, ((blk, key), texlab) in REFS.items():
        v = cell(d[blk][key])
        line, cells = tex[texlab]
        if name == "ceiling":
            check(name, v, cells[0])
        else:                     # FR / SR: only the estimate (line); the CI of the table is that of the protocol
            assert f"{v[0]:.3f}" == triple(cells[0])[0], f"{name}: {v[0]:.3f} != {cells[0]}"
        refs[name], ref_src[name] = v, f"{rel(SRC)}:{src_lines((blk, key))[0]}"
        src.append(f"{name}: {v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]; {src_line((blk, key))}; tex:{line} ok")
    return rows, refs, ref_src, src


def main() -> None:
    style.apply()
    rows, refs, ref_src, src = load()
    # positions: from the top, one heading per group, rows ordered by value (decreasing; stable ties)
    y, ys, heads = 0.0, [], []
    for g, glab in GROUPS:
        y -= GAP if heads else 0.0
        heads.append((y, glab))
        y -= 1
        for r in sorted([r for r in rows if r["group"] == g], key=lambda r: -r["v"][0]):
            ys.append((y, r))
            y -= 1
    assert len(ys) == len(rows) == 25, len(ys)
    n = -y                                                    # occupied rows (with the spaces)
    h = TOP + BOTTOM + n * H_ROW
    fig = plt.figure(figsize=(W, h))
    ax = fig.add_axes([LEFT / W, BOTTOM / h, 1 - (LEFT + RIGHT) / W, n * H_ROW / h])
    ax.set_xlim(0, 1)
    ax.set_ylim(y + 0.5, 0.5)
    ax.set_yticks([yy for yy, _ in ys])
    ax.set_yticklabels([r["lab"] for _, r in ys])
    for t, (_, r) in zip(ax.get_yticklabels(), ys):
        t.set_color(BLUE if r["ours"] else DARK)
    ax.tick_params(axis="y", length=0, pad=3)
    ax.spines["left"].set_visible(False)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"])
    ax.set_xlabel("share of responses in agreement", labelpad=2)
    # band of the ceiling (it rises up to the label, above the axis), lines FR / SR, chance
    _, clo, chi = refs["ceiling"]
    top = blended_transform_factory(ax.transData, ax.transAxes)
    ax.axvspan(clo, chi, color="0.9", lw=0, zorder=0)
    band_top = 1 + (TOP - 0.04) / (n * H_ROW)
    ax.add_patch(plt.Rectangle((clo, 1), chi - clo, band_top - 1, transform=top, color="0.9", lw=0, clip_on=False,
                               zorder=0))
    ax.text(clo - 0.012, band_top, "leave-one-out majority\n(not an upper bound)", transform=top, ha="right",
            va="top", color="0.35", linespacing=0.95)
    for name, x, ha, dx in (("FR", refs["FR"][0], "center", 0), ("SR", refs["SR"][0], "left", 0.008)):
        ax.axvline(x, color="0.45", lw=0.6, zorder=1)
        ax.text(x + dx, 1.01, f"{name} {x:.3f}", transform=top, ha=ha, va="bottom", color="0.35")
    ax.axvline(0.5, color="0.45", lw=0.6, ls=(0, (3, 2)), zorder=1)
    ax.text(0.5, 1.01, "chance", transform=top, ha="center", va="bottom", color="0.35")
    for yy, r in ys:
        q, lo, hi = r["v"]
        c = BLUE if r["ours"] else DARK
        ax.plot([lo, hi], [yy, yy], color=c, lw=0.8, solid_capstyle="butt", zorder=3)
        ax.plot([q], [yy], ls="", marker="o", ms=3.6, mec=c, mew=0.8, mfc="white" if r["hollow"] else c, zorder=4)
    # group headings: on the left, aligned with the border of the figure
    lab_x = blended_transform_factory(fig.transFigure, ax.transData)
    for yy, glab in heads:
        ax.text(0.03 / W, yy, glab, transform=lab_x, ha="left", va="center", style="italic", color=DARK)
    # check: labels inside the figure and not overlapping the headings
    fig.canvas.draw()
    r_ = fig.canvas.get_renderer()
    fb = fig.bbox
    for t in ax.get_yticklabels() + ax.texts:
        b = t.get_window_extent(r_)
        assert b.x0 >= fb.x0 and b.x1 <= fb.x1 and b.y1 <= fb.y1, f"text outside the figure: {t.get_text()}"
    src.append(f"layout: one column, {W:.3f} x {h:.3f} in; {len(ys)} rows, {len(heads)} groups; FORMA {BLUE}, "
               f"d_P filled, d_F hollow; band = noise ceiling (CI), lines FR / SR at the estimate")
    glab = dict(GROUPS)
    vals = [(r["lab"], glab[r["group"]], *r["v"], UNIT, r["src"]) for _, r in ys]
    vals += [(name, "reference (line at the estimate)", refs[name][0], None, None, UNIT, ref_src[name])
             for name in ("FR", "SR")]
    vals += [("Noise ceiling (leave-one-out majority)", "reference (band = 95% CI)", *refs["ceiling"], UNIT,
              ref_src["ceiling"]), ("chance", "reference (dashed line)", 0.5, None, None, UNIT, "constant")]
    save(fig, "fig_human_agreement", src, vals)


if __name__ == "__main__":
    main()
