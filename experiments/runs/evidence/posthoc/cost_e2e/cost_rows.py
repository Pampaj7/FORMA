#!/usr/bin/env python3
"""Rows of the cost tables at N = 10,000 (``rows.tex`` of this folder), from the included measurements.

    python3 experiments/runs/evidence/posthoc/cost_e2e/cost_rows.py            # writes rows.tex next to this file
    python3 experiments/runs/evidence/posthoc/cost_e2e/cost_rows.py --check    # compares with the existing rows.tex, writes nothing

Inputs (this folder): ``synth/synth_<model>_<variant>.json`` (fits measured end to end on 10,000 synthetic meshes),
``cpu/forma_e2e.json`` (FORMA measured end to end on the same meshes), ``cpu/sacct_summary.json`` (CPU estimate of
FORMA-DN from the job accounting), ``cpu/scale_inputs.json`` (projections and checks of other folders), and
``../retrieve_ext/metrics.csv`` (retrieval columns of Tab. 2). Standard library only.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FITS = (("gnm", "vb", "GNM fit$^\\dagger$"), ("flame2023", "vb", "FLAME 2023 fit$^\\dagger$"),
        ("gnm", "std", "GNM fit, standard"), ("flame2023", "std", "FLAME 2023 fit, standard"))


def load(rel):
    return json.loads((HERE / rel).read_text(encoding="utf-8"))


def wall(s):
    return "%.1f\\,min" % (s / 60) if s < 3600 else "%.1f\\,h" % (s / 3600)


def core_h(h):
    return "%.2f" % h if h < 10 else "%.0f" % h


def ci(r):
    return "\\ci{%.3f}{%.3f}{%.3f}" % (float(r["valore"]), float(r["ic_lo"]), float(r["ic_hi"]))


def rows():
    fit = {(m, v): load("synth/synth_%s_%s.json" % (m, v)) for m, v, _ in FITS}
    fe, sc, sa = load("cpu/forma_e2e.json"), load("cpu/scale_inputs.json"), load("cpu/sacct_summary.json")
    met = {}
    with open(HERE.parent / "retrieve_ext" / "metrics.csv", newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            met[(r["dataset"], r["shortlist"], r["ruolo"], r["metrica"])] = r
    icp, verify = sc["icp_all_pairs_wall_s"], sc["rigid_icp_verification_s"]
    L = ["% Rows at N = 10,000 written by cost_rows.py (this folder) from the included measurements; do not edit by hand.",
         "%",
         "% ---- Tab. 2 (retrieve_ext.tex). Time 'expressive / neutral': expressive = PROJECTION from the mean time per",
         "% FaMoS scan, neutral = MEASURED end to end on the synthetic meshes; + rigid ICP adds the verification time.",
         "% Factor = ICP on all pairs / row time. Retrieval columns from ../retrieve_ext/metrics.csv."]
    for m, _, lab in FITS[:2]:
        neutral, expr = fit[(m, "vb")]["a_muro_s"], sc["expressive_scans_projected_wall_s"][m]
        for hyb in (False, True):
            add = verify if hyb else 0.0
            role = "ibrido" if hyb else "solo"
            r1f, r1a = met[("famos", m, role, "rank1")], met[("ava", m, role, "rank1")]
            frac = ("%.1f\\%% / %.1f\\%%" % (100 * float(met[("famos", m, role, "fraction_coppie")]["valore"]),
                                            100 * float(met[("ava", m, role, "fraction_coppie")]["valore"]))) if hyb else "--"
            L.append("%s & %s & %s & %s & %s & %s / %s & %d / %d$\\times$ \\\\" % (
                "\\quad + rigid ICP, $k{=}10$" if hyb else lab, ci(r1f), ci(r1a), frac, ci(met[("famos", m, role, "mAP")]),
                wall(expr + add), wall(neutral + add), round(icp / (expr + add)), round(icp / (neutral + add))))
    ref = sc["forma_gpu_operators_projected_wall_s"]
    L += ["%",
          "% ---- supp:tab:cost, N = 10,000: CPU = core-h used (meshes + startup + pairs), GPU 0, wall clock measured;",
          "% x FORMA = against the PROJECTED row 'FORMA (operators on GPU)' of the table (cpu/scale_inputs.json)."]
    for m, v, lab in FITS:
        f = fit[(m, v)]
        if (m, v) == ("gnm", "std"):
            L.append("% optional rows, standard fit:")
        L.append("10{,}000 & %s & %s & 0 & %s & %.2f \\\\" % (lab, core_h(f["core_h"]), wall(f["a_muro_s"]), f["a_muro_s"] / ref))
    dn, dg = fe["dn"], fe["dgcnn"]
    lo, hi = sa["forma_dn"]["cpu_core_h_estimate"]
    L += ["%",
          "% ---- supp:tab:cost, section \"measured resources\" (N = 10,000, all rows MEASURED end to end).",
          "% Columns: CPU (core-h) | GPU (h) | wall clock | x FORMA. GPU (h) = time of the phases with the GPU. CPU of",
          "% FORMA-DN = estimate from the job accounting (cpu/sacct_summary.json); DGCNN: CPU-only phases - 1 core x wall clock.",
          "% x FORMA = against FORMA-DN measured (1 process, CPU phases in series; the fits on 16 processes).",
          "10{,}000 & FORMA-DN (measured) & %.2f--%.2f & %.3f & %s & 1.00 \\\\" % (lo, hi, dn["gpu_phases_s"] / 3600, wall(dn["wall_s"])),
          "10{,}000 & FORMA-DGCNN (measured) & %.4f--%.4f & %.4f & %s & %.2f \\\\" % (
              dg["cpu_only_phases_s"] / 3600, dg["wall_s"] / 3600, dg["gpu_phases_s"] / 3600, wall(dg["wall_s"]),
              dg["wall_s"] / dn["wall_s"])]
    for m, v, lab in FITS:
        f = fit[(m, v)]
        L.append("10{,}000 & %s (measured) & %s & 0 & %s & %.2f \\\\" % (lab, core_h(f["core_h"]), wall(f["a_muro_s"]),
                                                                       f["a_muro_s"] / dn["wall_s"]))
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="compare with the existing rows.tex instead of writing it")
    a = ap.parse_args()
    text, out = rows(), HERE / "rows.tex"
    if a.check:
        same = out.read_text(encoding="utf-8") == text
        print("rows.tex %s the output of cost_rows.py" % ("equal to" if same else "DIFFERENT from"))
        return 0 if same else 1
    out.write_text(text, encoding="utf-8")
    print("wrote", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
