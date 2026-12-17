#!/usr/bin/env python3
"""supp:tab:cost: rows FORMA-DGCNN (Compact recipe, seed 1234; POST HOC / descriptive). No new measurement.

    experiments/run.sh experiments/runs/evidence/posthoc/supp_fill/cost/cost_fill.py

Projection: ``cost_comparison_ext/scala_ext.csv`` (method ``forma_dgcnn``, written by ``cc_pure.py`` with the formula of
scala_ext: mean times per mesh and per block of pairs of job <job>, Xeon 8168 + V100, 16 cores + 1 GPU), the same
columns and the same x FORMA (against ``nostro_gpu`` of scala_ext) as the projected rows. End to end:
``e2e_synth/e2e_measured.csv`` (``forma_dgcnn``, 10,000 meshes, job <job>), checked against ``e2e_synth/dgcnn.json``;
x FORMA as the row FORMA$^{e2e}$ (measured wall clock / projection of FORMA with GPU operators). Before: all the rows
printed in ``paper/main_paper_20261118.tex`` regenerated from the same sources and compared string by string (the
GNM / FLAME e2e rows at N = 10,000 from ``posthoc/cost_e2e/cost_rows.py``, unchanged). Standard library only.
"""
import csv
import json
import re
import sys
from pathlib import Path

THIS = Path(__file__).resolve().parent
REPO = THIS.parents[5]
EV = REPO / "experiments/runs/evidence"
EXT = EV / "cost_comparison_ext"
TEX = REPO / "paper/main_paper_20261118.tex"
sys.path.insert(0, str(EV / "posthoc/cost_e2e"))
import cost_rows  # noqa: E402

LAB = {"nostro_gpu": "\\ours{FORMA} (operators on GPU)", "nostro": "\\ours{FORMA} (operators on CPU)",
       "gnm_fit": "GNM fit$^\\dagger$", "flame_fit": "FLAME 2023 fit$^\\dagger$", "lpips": "LPIPS", "dinov2": "DINOv2",
       "clip": "CLIP", "dreamsim": "DreamSim", "gw": "Gromov--Wasserstein", "varifold": "Varifold",
       "icp_anchor": "Rigid ICP + Chamfer", "ulrssm": "ULRSSM", "now_metrical": "NoW metrical (detector)",
       "nicp_pair": "Pairwise NICP", "forma_dgcnn": "\\ours{FORMA-DGCNN}"}
E2E = {"forma_dn_gpu_bk32": "\\ours{FORMA} (operators on GPU)$^{\\mathrm{e2e}}$",
       "forma_dgcnn": "\\ours{FORMA-DGCNN}$^{\\mathrm{e2e}}$"}


def tn(n):
    return f"{n:,}".replace(",", "{,}")


def hours(s):
    """core-h / h: 3 significant digits, integer with thousands above 1,000 (as the printed rows)."""
    h = s / 3600
    return tn(round(h)) if h >= 1000 else f"{h:.3g}"


def wall(s):
    """As cc.fmt_h, with the units of the table."""
    if s >= 86400 * 2:
        return f"{s / 86400:,.1f}\\,d"
    if s >= 3600:
        return f"{s / 3600:,.1f}\\,h"
    if s >= 60:
        return f"{s / 60:.1f}\\,min"
    return f"{s:.1f}\\,s"


def times(x):
    return f"{x:.2f}" if x < 10 else tn(round(x))


def line(n, lab, cpu, gpu, w, x):
    return f"{tn(n)} & {lab} & {cpu} & {gpu} & {w} & {x} \\\\"


def main():
    S = {(int(r["N"]), r["method"]): r for r in csv.DictReader(open(EXT / "scala_ext.csv", newline=""))}
    M = {r["metodo"]: r for r in csv.DictReader(open(EXT / "e2e_synth/e2e_measured.csv", newline=""))
         if r["N"] == "10000"}
    dg = json.loads((EXT / "e2e_synth/dgcnn.json").read_text())
    assert float(M["forma_dgcnn"]["a_muro_s"]) == dg["a_muro_s"], "e2e_measured.csv != dgcnn.json"
    ref = {n: float(S[(n, "nostro_gpu")]["wall_s_16core_1gpu"]) for n in (100, 1000, 10000)}
    for (n, m), r in S.items():               # x FORMA of the csv = wall clock / projection of FORMA GPU of the same N
        assert abs(float(r["ratio_vs_nostro_gpu"]) - float(r["wall_s_16core_1gpu"]) / ref[n]) < 1e-9, (n, m)

    def proj(n, m):
        r = S[(n, m)]
        return line(n, LAB[m], hours(float(r["cpu_core_s"])), hours(float(r["gpu_s"])),
                    wall(float(r["wall_s_16core_1gpu"])), times(float(r["ratio_vs_nostro_gpu"])))

    def e2e(m):
        w = float(M[m]["a_muro_s"])
        return line(10000, E2E[m], "--", "--", wall(w), times(w / ref[10000]))

    fits = {l.split(" & ")[1]: l for l in cost_rows.rows().splitlines() if l.startswith("10{,}000 & ") and "standard"
            not in l and "measured" not in l}
    blk = TEX.read_text()
    blk = blk[blk.index("\\label{supp:tab:cost}"):]
    blk = blk[blk.index("\\midrule"):blk.index("\\bottomrule")]
    printed = [l.strip() for l in blk.splitlines() if re.match(r"\s*(100|1\{,\}000|10\{,\}000) & ", l)]
    got = []
    for l in printed:
        n, lab = int(l.split(" & ")[0].replace("{,}", "")), l.split(" & ")[1]
        if lab in E2E.values():
            got.append(e2e(next(k for k, v in E2E.items() if v == lab)))
        elif "\\mathrm{e2e}" in lab:            # fits measured end to end: rows of cost_rows.py, label with the e2e sign
            base = lab.replace("^{\\dagger,\\mathrm{e2e}}", "^\\dagger")
            got.append(fits[base].replace(base, lab))
        else:
            got.append(proj(n, next(k for k, v in LAB.items() if v == lab)))
    diff = [(a, b) for a, b in zip(printed, got) if a != b]
    ok = not diff and len(printed) == 43           # 14 + 14 + 15 rows in the three blocks
    new = [proj(n, "forma_dgcnn") for n in (100, 1000, 10000)] + [e2e("forma_dgcnn")]
    out = {"label": "POST HOC / descriptive", "table": "supp:tab:cost", "reproduction": {
        "printed_rows": len(printed), "regenerated_equal": len(printed) - len(diff), "diff": diff, "ok": ok},
        "forma_dgcnn": {"projection": {str(n): {k: float(S[(n, "forma_dgcnn")][k]) for k in
                                                ("cpu_core_s", "gpu_s", "wall_s_16core_1gpu", "ratio_vs_nostro_gpu")}
                                       for n in (100, 1000, 10000)},
                        "e2e_10000": {"wall_s": dg["a_muro_s"], "x_forma_projection": dg["a_muro_s"] / ref[10000],
                                      "job": M["forma_dgcnn"]["job"], "env": dg["env"]}},
        "reference_forma_gpu_projection_wall_s": ref}
    (THIS / "results.json").write_text(json.dumps(out, indent=1) + "\n")
    if not ok:
        raise SystemExit(f"reproduction NOT passed: {len(printed)} rows, {diff}")
    (THIS / "rows.tex").write_text(
        "% supp:tab:cost (POST HOC, descriptive): FORMA-DGCNN (Compact recipe, DGCNN encoder, seed 1234). Every\n"
        "% projected row after \\ours{FORMA} (operators on CPU) of its block; the e2e row after \\ours{FORMA} (operators on GPU)$^{\\mathrm{e2e}}$.\n"
        + "\n".join(new) + "\n")
    print(json.dumps(out["reproduction"]), flush=True)
    print((THIS / "rows.tex").read_text(), flush=True)


if __name__ == "__main__":
    main()
