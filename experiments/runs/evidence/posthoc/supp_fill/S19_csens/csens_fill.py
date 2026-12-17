#!/usr/bin/env python3
"""S19 supp:tab:csens: columns FORMA-DGCNN-Open (seed 1234, c = 0.3101) and FORMA-DGCNN (Compact recipe, mean of the 3
seeds) next to the 12 existing ones (POST HOC / descriptive). ``posthoc/gapfill/csens/csens_dg.py`` imported and unchanged
(``cs_eval`` unchanged, same nocrop rows, common mask, 1000 replicates per subject, fine grid 0.01-3, plateau
0.01), with the outputs in this folder; then the 12 existing columns against the .tex, cell by cell, and design notes (not included).

    v3_work/unified_gt/run.sh experiments/runs/evidence/posthoc/supp_fill/S19_csens/csens_fill.py run --workers 32  (READS THE GT)
    v3_work/unified_gt/run.sh experiments/runs/evidence/posthoc/supp_fill/S19_csens/csens_fill.py tex   (only the csv files of cs/)
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import date
from pathlib import Path

import pandas as pd

THIS = Path(__file__).resolve().parent
REPO = THIS.parents[5]
sys.path.insert(0, str(REPO / "experiments/runs/evidence/posthoc/gapfill/csens"))
import csens_dg as cg  # noqa: E402

TEX = REPO / "paper/main_paper_20261118.tex"
LABEL = "supp:tab:csens"
NEW = {"dgcnnopen_s1234": "\\ours{DGCNN-Open}", cg.MEAN: "\\ours{DGCNN}$^{\\mathrm{ind}}$"}
COLS = ("$c^\\star$", "$\\Delta$", "range")


def tex_rows() -> dict:
    """Domain rows of the table in the .tex: domain -> (line of the file, cells)."""
    L = TEX.read_text().splitlines()
    i = next(k for k, s in enumerate(L) if f"\\label{{{LABEL}}}" in s)
    j = next(k for k in range(i, len(L)) if L[k].strip().startswith("\\end{tabular"))
    out = {}
    for k in range(i, j):
        cells = [c.strip() for c in L[k].split("\\\\")[0].split("&")]
        if cells[0] in cg.cs_tex.DOMAIN.values():
            out[cells[0]] = (k + 1, cells)
    return out


def tex() -> None:
    rows = [r for r in (THIS / "rows.tex").read_text().splitlines() if r and not r.startswith("%")]
    paper = tex_rows()
    assert len(rows) == len(paper) == 5, (len(rows), len(paper))
    same, n_old = {}, 1 + 3 * len(cg.cs_tex.LABEL)
    for r in rows:
        cells = [c.strip() for c in r.split("\\\\")[0].split("&")]
        same[cells[0]] = cells[:n_old] == paper[cells[0]][1]
        assert len(cells) == n_old + 3 * len(NEW), r
    ok = all(same.values())
    if not ok:
        raise SystemExit(f"existing rows NOT reproduced: {same}")
    res = json.loads((THIS / "results.json").read_text())
    O = pd.read_csv(THIS / "cs/oracle.csv").set_index(["dominio", "colonna"])
    M = pd.read_csv(THIS / "cs/oracle_mean.csv").set_index(["dominio", "colonna"])
    seeds = [c for c in O.index.get_level_values(1).unique() if c.startswith("factorizeddgcnn")]
    c_open = res["c_cal"]["dgcnnopen_s1234"]
    c_dg = json.loads(M["c_cal_seeds"].iloc[0])
    head = [f"% {LABEL}: 5 domain rows; the first 12 columns are those of the paper (identical, reproduced), the last 6 "
            "are new (POST HOC, descriptive)",
            "% header: \\begin{tabular}{l|ccc|ccc|ccc|ccc|ccc|ccc}; after FORMA-Open add",
            f"%   & \\multicolumn{{3}}{{c|}}{{FORMA-DGCNN-Open, s1, $\\hat c = {c_open:.3f}$}} & "
            f"\\multicolumn{{3}}{{c}}{{FORMA-DGCNN$^{{\\mathrm{{ind}}}}$, $\\hat c = {min(c_dg.values()):.3f}$--"
            f"{max(c_dg.values()):.3f}}}",
            "%   (the FORMA-Open column changes from {c} to {c|}); row 2: + & $c^\\star$ & $\\Delta$ & range x 2"]
    (THIS / "rows.tex").write_text("\n".join(head + rows) + "\n")
    head_ = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True,
                           text=True).stdout.strip()
    rp = res["reproduction"]
    P = [f"# S19 {LABEL}: provenance of the new cells (POST HOC, DESCRIPTIVE)", "",
         f"pre-existing values reproduced: yes (the 12 existing columns recomputed in the same run and identical, cell "
         f"by cell, to the rows of paper/main_paper_20261118.tex: {same}; against c_sensitivity/oracle.csv "
         f"{rp['vs_c_sensitivity_oracle']['rows']} rows, maximum difference {rp['vs_c_sensitivity_oracle']['max_abs']:.1e}; "
         f"form_cal against the matrix {rp['form_cal_vs_matrix_max_abs']:.1e}; d_F(c cal.) rebuilt "
         f"{rp['dF_cal_rebuilt_max_abs']:.1e}).", "",
         f"Script: `experiments/runs/evidence/posthoc/supp_fill/S19_csens/csens_fill.py` (imports `posthoc/gapfill/csens/"
         f"csens_dg.py` and `experiments/c_sensitivity/cs_eval.py`, unchanged). Nocrop rows of the common mask, 1000 replicates "
         f"per subject (seeds of the matrix), fine grid 0.01-3, range = c within 0.01 of the maximum. Date "
         f"{date.today()}, HEAD {head_}.", "",
         f"FORMA-DGCNN-Open: seed 1234, calibrated c {c_open:.4f} (`dgcnn_open/calib_s1234.json`, c_median). "
         f"FORMA-DGCNN$^{{ind}}$: Compact recipe with DGCNN encoder, seeds {', '.join(seeds)}, calibrated c "
         f"{', '.join(f'{v:.4f}' for v in c_dg.values())} (`backbone_ablation/compact/calib/<seed>/calib.json`); c* and "
         "range on the fine curve averaged over the 3 seeds, Delta = mean over the seeds of rho_s(c*) - rho_s(c_s cal.) replicate by "
         "replicate, 95% percentile CI of the mean (it does not include the variation across seeds).", "",
         "| row | column | value [95% CI] | n | script | input |", "|---|---|---|---|---|---|"]
    for d, dl in cg.cs_tex.DOMAIN.items():
        for m, lab in NEW.items():
            r = (M if m == cg.MEAN else O).loc[(d, m)]
            n = f"{int(M.loc[(d, cg.MEAN)]['n_righe'])} nocrop rows"  # same rows for every model of the domain
            src = "cs/oracle_mean.csv (per seed: cs/oracle.csv)" if m == cg.MEAN else "cs/oracle.csv"
            per = ("; per seed, at its own c*: " + ", ".join(f"{O.loc[(d, s)]['c_oracolo']:.2f}" for s in seeds)) if m == cg.MEAN else ""
            perd = ("; per seed, at its own c*: " + ", ".join(f"{O.loc[(d, s)]['delta']:+.4f}" for s in seeds)) if m == cg.MEAN else ""
            P += [f"| {dl} | {lab} {COLS[0]} | {r['c_oracolo']:.4f}{per} | {n} | csens_fill.py | {src} |",
                  f"| {dl} | {lab} {COLS[1]} | {r['delta']:+.4f} [{r['delta_lo']:+.4f}, {r['delta_hi']:+.4f}] "
                  f"(rho cal. {r['rho_cal']:.4f}, rho c* {r['rho_oracolo']:.4f}){perd} | {n}, 1000 replicates | "
                  f"csens_fill.py | {src} |",
                  f"| {dl} | {lab} {COLS[2]} | {r['plateau_lo']:.4f}--{r['plateau_hi']:.4f} | {n} | csens_fill.py | "
                  f"{src} |"]
    (THIS / "design notes (not included)").write_text("\n".join(P) + "\n")
    print(f"[S19] existing rows identical to the .tex: {same}; written rows.tex, design notes (not included)", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("step", choices=("run", "tex"))
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    cg.THIS, cg.OUT = THIS, THIS / "cs"                # outputs here, not in gapfill/csens
    if a.step == "run":
        cg.run(a.workers)
        cg.report()                                    # check against c_sensitivity/oracle.csv, rows.tex, results.json
    tex()


if __name__ == "__main__":
    main()
