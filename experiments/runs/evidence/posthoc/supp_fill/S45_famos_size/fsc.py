#!/usr/bin/env python3
"""tab:famos_size (POST HOC, check only, no metric computed): for the five FORMA rows, the printed value
against the CSV row it comes from, the constant c and its source, and the same model / seed / c of the corresponding
row of supp:tab:famos_zs (block with calibrated c). Reads only CSV, JSON and the paper.

    experiments/run.sh -u experiments/runs/evidence/posthoc/supp_fill/S45_famos_size/fsc.py      (srun, CPU)
"""
from __future__ import annotations

import csv
import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[5]
sys.path[:0] = [str(REPO / "experiments/famos_domain"), str(REPO / "experiments/point_variants/dgcnn")]
import size_forma as sf  # noqa: E402
import ava_embed as ae  # noqa: E402

PAPER = REPO / "paper/main_paper_20261118.tex"
SIZE_CSV = sf.OUT / "size.csv"
OPEN_CSV = ae.OPEN_BASE / "famos_id" / "size_s1234_s2345.csv"
# row of tab:famos_size -> (key with size in the CSV, CSV, row of supp:tab:famos_zs in the calibrated block)
ROWS = {"Compact": ("factorized_s1234|form_cal", SIZE_CSV, r"\ours{FORMA-Compact} s1"),
        "Full": ("massive_main|form_cal", SIZE_CSV, r"\ours{FORMA-Full}$^{\mathrm{in}}$"),
        "Open": ("massive_open|form_cal", SIZE_CSV, r"\ours{FORMA-Open}"),
        "DGCNN": ("dgcnn_mean|form_cal", SIZE_CSV, r"\quad DGCNN mean"),
        "DGCNN-Open": ("dgcnnopen_s1234|form_cal", OPEN_CSV, r"\ours{FORMA-DGCNN-Open} s1")}
CI = r"\\ci\{\{?([^{}]*)\}?\}\{([^{}]*)\}\{([^{}]*)\}"


def f3(x: float, sign: bool = False) -> str:
    return sf._f(x, sign).replace("$-$", "-")


def table(label: str) -> str:
    src = PAPER.read_text()
    k = src.index(rf"\label{{{label}}}")
    return src[k:src.index(r"\end{tabular", k)]


def main() -> None:
    body = table("tab:famos_size")
    fs = {}
    for line in body.splitlines():
        m = re.match(r"\s*\\quad (\S+) & ([^&]+) & (.+) & ([^&]+) & (.+)\\\\", line)
        if m and m.group(1) in ROWS:
            fs[m.group(1)] = [x.strip().replace("$-$", "-") for x in m.groups()[1:]]
    zs = table("supp:tab:famos_zs").split(r"\midrule")[2]           # block with calibrated c
    zsr = {}
    for line in zs.splitlines():
        line = re.sub(r"\\cellcolor\{[^}]*\}", "", line).replace(r"\textbf", "")
        c = re.findall(CI, line)
        if len(c) == 8:
            zsr[line.split("&")[0].strip()] = c
    csvs = {}
    for p in (SIZE_CSV, OPEN_CSV):
        with open(p, newline="") as fh:
            csvs[p] = list(csv.DictReader(fh))
    out, ok_all = [], True
    for lab, (key, p, zlab) in ROWS.items():
        R = {r["metrica"]: r for r in csvs[p] if r["with_size"] == key}
        want = [f3(float(R["AUC"]["con"])), r"\ci{%s}{%s}{%s}" % (f3(float(R["AUC"]["delta"]), True),
                                                                  f3(float(R["AUC"]["ic_lo"])), f3(float(R["AUC"]["ic_hi"]))),
                f3(float(R["rank1"]["con"])), r"\ci{%s}{%s}{%s}" % (f3(float(R["rank1"]["delta"]), True),
                                                                    f3(float(R["rank1"]["ic_lo"])), f3(float(R["rank1"]["ic_hi"])))]
        got = [x.replace(r"\textbf{", "").rstrip("}") if x.startswith(r"\textbf") else x for x in fs.get(lab, [])]
        m = key.split("|")[0]
        if m == "dgcnn_mean":
            c = {s: sf.c_of(s) for s in sf.DG}
            c_src = {s: sf.MODELS[s][1] for s in sf.DG}
        elif m in sf.MODELS:
            c, c_src = sf.c_of(m), sf.MODELS[m][1]
        else:
            cal = json.loads(ae.calib_path(1234, True).read_text())
            c, c_src = cal["c_median"], str(ae.calib_path(1234, True).relative_to(REPO))
        c_csv = R["AUC"]["c"]
        zrow = zsr.get(zlab)
        z_same = None if zrow is None else (zrow[0][0] == want[2] and zrow[6][0] == want[0])
        ok = got == want
        ok_all &= ok and (z_same is not False)
        out.append({"row": lab, "paper": got, "csv_cells": want, "values_equal": ok, "csv_key": key,
                    "csv": str(p.relative_to(REPO)), "c": c, "c_csv": c_csv, "c_source": c_src,
                    "famos_zs_cal_row": zlab, "famos_zs_same_rank1_auc": z_same})
    json.dump({"rows": out, "ok": ok_all}, open(HERE / "check.json", "w"), indent=1, default=str)
    for r in out:
        print(json.dumps(r, default=str), flush=True)
    print(f"[fsc] ok = {ok_all}", flush=True)


if __name__ == "__main__":
    if not os.environ.get("SLURM_JOB_ID"):
        raise SystemExit("only inside Slurm (srun or sbatch)")
    main()
