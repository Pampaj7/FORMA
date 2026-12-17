#!/usr/bin/env python3
"""Massive models: FaMoS as a domain boundary, expression tertiles, with ``experiments/famos_domain/fd.py`` (imported,
unchanged).

    experiments/run.sh experiments/massive_eval/me_famos_expr.py analyze        (me.sbatch, step famos_expr; CPU only)
    experiments/run.sh experiments/massive_eval/me_famos_expr.py results

Only the names here. ``me_famos_id.setup``: the two models among ours in ``ei.COLUMNS`` (distances from ``me_famos_id``, c from
``calib/``), the paper's model (factorized s1234, three readings) among the competitors, ``ei.EVID`` -> ``massive_eval/famos_id``
(the check of the global metrics of ``fd.analyze`` is done against its ``metrics.csv``). Then ``fd.analyze`` once
per model and reading, ``fd.MAIN`` = that single column, outputs in ``massive_eval/famos_expr/<model>_<reading>``:
same 150 scans, same ``expr_mm`` labels and tertiles (0.862 / 3.315 mm), same replicates (seed 1234), same
gap share and same Delta_H - Delta_L interactions against ICP + Chamfer in mm and NoW metrical. Readings: d_F non
cal. (the one of the verdict in ``famos_domain/RULES.md``) and d_F cal. (the main reading of the massive models); the fd
H1 verdict for a single column is over the 2 combinations (ICP mm, NoW metrical) instead of the 4 of the two seeds.
``results``: ``famos_expr/metrics.csv`` and ``results.md`` (source = file:line of ``strata.csv``) and the check that the
rows of the paper's model and of the competitors coincide with ``famos_domain/strata.csv``.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

THIS = Path(__file__).resolve().parent
REPO = THIS.parents[1]
for _p in (THIS, REPO / "experiments/famos_domain"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import me_famos_id as mf  # noqa: E402  (ei and its paths)

EV = REPO / "experiments/runs/evidence"
OUT = EV / "massive_eval/famos_expr"
REF = EV / "famos_domain"
READS = (("form", "d_F uncalibrated"), ("form_cal", "d_F cal."))
COMP = ("icp|mm", "now_metrical|mm")


def analyze() -> None:
    import fd
    mf.setup()
    fd.LABEL.update({k: lab for k, lab, _, _ in mf.ei.COLUMNS})
    for m in mf.MASSIVE:
        for r, _ in READS:
            fd.MAIN = (f"{m}|{r}",)
            fd.EVID = OUT / f"{m}_{r}"
            fd.analyze()


def results() -> None:
    import numpy as np
    rows, ctrl = [], {}

    def read(p):
        with open(p, newline="") as fh:
            return list(csv.DictReader(fh))

    ref = {(r["colonna"], r["insieme"], r["metrica"]): r for r in read(REF / "strata.csv") if r["riga"] == "metrica"}
    for m in mf.MASSIVE:
        for r, lab in READS:
            p = OUT / f"{m}_{r}" / "strata.csv"
            S = read(p)
            # check: per-stratum metrics of the paper s1234 and of the competitors identical to famos_domain
            diff = [np.nanmax([abs(float(x[k] or "nan") - float(ref[x["colonna"], x["insieme"], x["metrica"]][k] or "nan"))
                               for k in ("valore", "ic_lo", "ic_hi")])
                    for x in S if x["riga"] == "metrica" and (x["colonna"], x["insieme"], x["metrica"]) in ref]
            ctrl[f"{m}_{r}"] = {"righe_compared": len(diff), "max_abs_diff": float(np.nanmax(diff)),
                                "verdicts": json.loads((OUT / f"{m}_{r}" / "summary.json").read_text())["verdicts"]}
            col = f"{m}|{r}"

            def add(kind, insieme, metrica, comp, x, i):
                rows.append({"modello": m, "lettura": lab, "analisi": "famos_expr", "riga": kind, "insieme": insieme,
                             "metrica": metrica, "contro": comp, "valore": float(x["valore"]),
                             "ic_lo": float(x["ic_lo"]) if x["ic_lo"] not in ("", "nan") else np.nan,
                             "ic_hi": float(x["ic_hi"]) if x["ic_hi"] not in ("", "nan") else np.nan,
                             "replicates_excluded": int(x["replicates_excluded"]), "contaminazione":
                                 "IN-DOMAIN" if m == "massive_main" else "near",
                             "fonte": f"{p.relative_to(REPO)}:{i + 2}"})

            for i, x in enumerate(S):
                if x["colonna"] == col and x["riga"] == "metrica" and x["insieme"].startswith(("expr:", "all", "quasi")) \
                        and x["metrica"] in ("AUC", "rank1"):
                    add("metrica", x["insieme"], x["metrica"], "-", x, i)
                for c in COMP:
                    if x["colonna"] != f"{col} - {c}":
                        continue
                    if x["riga"] in ("delta", "interaction") and x["insieme"].startswith(("expr:", "all", "quasi")) \
                            and x["metrica"] in ("AUC", "rank1"):
                        add(x["riga"], x["insieme"], x["metrica"], c, x, i)
                    elif x["riga"] == "decomposition" and x["insieme"].startswith("expr:"):
                        add(x["riga"], x["insieme"], x["metrica"], c, x, i)
    with open(OUT / "metrics.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (OUT / "controls.json").write_text(json.dumps(ctrl, indent=1) + "\n")
    write_md(rows, ctrl)


def write_md(rows: list, ctrl: dict) -> None:
    def get(m, lab, kind, ins, met, comp="-"):
        x = [r for r in rows if r["modello"] == m and r["lettura"] == lab and r["riga"] == kind and r["insieme"] == ins
             and r["metrica"] == met and r["contro"] == comp]
        return x[0] if len(x) == 1 else None

    def cell(r, sign=False):
        if r is None:
            return "-"
        f = "{:+.3f}" if sign else "{:.3f}"
        if r["ic_lo"] != r["ic_lo"]:
            return f.format(r["valore"])
        return f"{f.format(r['valore'])} [{f.format(r['ic_lo'])}, {f.format(r['ic_hi'])}]"

    with open(REF / "strata.csv", newline="") as fh:
        rr = [r for r in csv.DictReader(fh) if r["riga"] == "metrica"]
    L = ["# Massive models: FaMoS, expression tertiles (descriptive)", "",
         "Generated by `experiments/massive_eval/me_famos_expr.py results` (source = file:line of `strata.csv` in "
         "`<modello>_<lettura>/`, produced by `fd.analyze` unchanged; rules of `famos_domain/RULES.md`). 150 raw "
         "FaMoS TEST scans, 15 persons, `expr_mm` tertiles 0.862 / 3.315 mm, pair in the stratum of the more "
         "expressive scan; AUC_k = same person in stratum k against all pairs of different persons; 95% CI, 1000 "
         "subject-level replicates (seed 1234). Delta = massive - competitor (positive = massive better). Gap "
         "share = part of the global AUC gap (competitor - massive) that comes from the stratum (no CI, as in "
         "fd). **massive_main is IN-DOMAIN on FaMoS** (74 FaMoS TRAIN persons in training; TEST persons excluded), "
         "massive_open near (FLAME 2023 Open in training).", "",
         "| method | AUC L | AUC M | AUC H | AUC all |", "|---|---|---|---|---|"]
    for col, lab in (("icp|mm", "ICP + Chamfer in mm"), ("now_metrical|mm", "NoW metrical"),
                     ("factorized_s1234|form", "paper s1234, d_F uncalibrated")):
        c = {(r["insieme"]): r for r in rr if r["colonna"] == col and r["metrica"] == "AUC"}
        L.append(f"| {lab} (`famos_domain/strata.csv`) | " + " | ".join(
            f"{float(c[k]['valore']):.3f} [{float(c[k]['ic_lo']):.3f}, {float(c[k]['ic_hi']):.3f}]"
            for k in ("expr:L", "expr:M", "expr:H", "all")) + " |")
    for m in mf.MASSIVE:
        for _, lab in READS:
            L.append(f"| {m}, {lab} | " + " | ".join(cell(get(m, lab, "metrica", k, "AUC"))
                                                     for k in ("expr:L", "expr:M", "expr:H", "all")) + " |")
    L += ["", "| massive - competitor | dAUC L | dAUC M | dAUC H | AUC interaction (H - L) | gap share L/M/H "
          "| H1 verdict (fd, 2 combinations) |", "|---|---|---|---|---|---|---|"]
    for m in mf.MASSIVE:
        for r, lab in READS:
            v = ctrl[f"{m}_{r}"]["verdicts"]["expr"]
            for c in COMP:
                sh = [get(m, lab, "decomposition", f"expr:{k}", "gap_share_AUC", c) for k in "LMH"]
                L.append(f"| {m}, {lab} - {c} | " + " | ".join(
                    cell(get(m, lab, "delta", f"expr:{k}", "AUC", c), True) for k in "LMH")
                    + f" | {cell(get(m, lab, 'interaction', 'expr:H-L', 'AUC', c), True)} | "
                    + "/".join(f"{x['valore']:.2f}" if x else "-" for x in sh)
                    + f" | {v['verdict']} |")
    L += ["", "rank-1 per stratum (queries of the stratum, full gallery):", "",
          "| method | rank-1 L | rank-1 M | rank-1 H |", "|---|---|---|---|"]
    for m in mf.MASSIVE:
        for _, lab in READS:
            L.append(f"| {m}, {lab} | " + " | ".join(cell(get(m, lab, "metrica", f"expr:{k}", "rank1")) for k in "LMH")
                     + " |")
    L += ["", "## Checks", ""]
    for k, c in ctrl.items():
        L.append(f"- {k}: {c['righe_compared']} rows (paper s1234, s2345 absent, and competitors) against "
                 f"`famos_domain/strata.csv`, maximum gap {c['max_abs_diff']:.1e}.")
    L += ["- Global metrics of each column against `massive_eval/famos_id/metrics.csv`: internal check of "
          "`fd.analyze` (stops above 1e-12; `summary.json`, `controllo_metrics_globali_max_abs`).", ""]
    (OUT / "results.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("step", choices=("analyze", "results"))
    a = p.parse_args()
    analyze() if a.step == "analyze" else results()


if __name__ == "__main__":
    main()
