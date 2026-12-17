#!/usr/bin/env python3
"""S9 supp:tab:gtalign_keys: rows FORMA-DGCNN (Compact recipe, mean of the 3 seeds) - ICP and FORMA-DGCNN-Open (seed 1234)
- ICP, FR (d_F cal. - ICP mm) e SR (d_P - ICP size-norm.), HIFI3D e FaceScape (POST HOC / descriptive).

    v3_work/unified_gt/run.sh experiments/runs/evidence/posthoc/supp_fill/S9_gtalign_keys/gas_fill.py run --workers 32  (READS THE GT)
    v3_work/unified_gt/run.sh experiments/runs/evidence/posthoc/supp_fill/S9_gtalign_keys/gas_fill.py tex   (only the csv files of gas/)

``run``: ``experiments/gt_alignment_sensitivity/gas_eval.py`` imported and unchanged (same 18 variants + EDM recomputed in
memory, same nocrop rows, 1000 replicates per subject), with the DGCNN models registered as
``xdisc_dgcnn.setup_xdisc`` (native dev embeddings already saved) and the DGCNN contrasts added to ``CONTRASTS``; outputs in
``gas/``. Mean of the 3 seeds: delta = mean over the seeds of rho_s - rho(ICP), replicate by replicate (same replicates), 95%
percentile CI. ``tex``: rows with ``gas_tex.Tables`` (same rules of Range and Holds); gate: the existing contrasts against
``gt_alignment_sensitivity/contrasts.csv`` and their LaTeX rows against the .tex, before the new rows.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

THIS = Path(__file__).resolve().parent
REPO = THIS.parents[5]
for _p in ("experiments/gt_alignment_sensitivity", "experiments/runs/evidence/posthoc/xdisc_dgcnn"):
    sys.path.insert(0, str(REPO / _p))
import gas_tex as gt  # noqa: E402  (standard library only)

OUT = THIS / "gas"
TEX = REPO / "paper/main_paper_20261118.tex"
LABEL = "supp:tab:gtalign_keys"
VIEWS = "hifi3d,facescape"
MEAN = "DGCNN mean 3 seeds"
ICP = {"fr": ("form_cal", "mm_rigid_icp_chamfer", "d_F cal - ICP mm"), "sr": ("shape", "cs_rigid_icp_chamfer",
                                                                              "d_P - ICP cs")}
NEW_LAB = {MEAN: "\\ours{DGCNN}$^{\\mathrm{ind}}$", "DGCNN-Open s1": "\\ours{DGCNN-Open} s1"}
TOL = 1e-12


def seeds() -> dict:
    import xdisc_dgcnn as xd
    return {"c": xd.cols_c(), "o": {m: s for m, s in xd.cols_o().items() if s == 1234}}


def run(workers: int) -> None:
    import gas_eval as ge
    import xdisc_dgcnn as xd
    cd = xd.setup_xdisc()                              # DGCNN Compact (3 seeds) and DGCNN-Open in cd.TABLE / cd.COLS
    S = seeds()
    for g, (part, icp, tail) in ICP.items():
        ge.CONTRASTS += [(f"DGCNN s{s} {tail}", g, f"{m}|{part}", icp) for m, s in S["c"].items()]
        ge.CONTRASTS += [(f"DGCNN-Open s1 {tail}", g, f"{m}|{part}", icp) for m in S["o"]]
    ge.OUT = OUT
    cap = {}
    _replicas, _ranking = ge.replicas, ge.ranking

    def replicas(*a, **k):
        cap["R"] = _replicas(*a, **k)
        return cap["R"]

    def ranking(view, G, X, V, w):
        rho, tau, con, ctrl = _ranking(view, G, X, V, w)
        names = list(V)
        assert names[0] == "ref"
        R = cap["R"].reshape(len(X["counts"]), len(names), 2, -1)      # the last call of replicas is from ranking
        ci_ = {c: i for i, c in enumerate(cd.COLS)}
        for gi, (g, (part, icp, tail)) in enumerate(ICP.items()):
            D = R[:, :, gi, [ci_[f"{m}|{part}"] for m in S["c"]]].mean(-1) - R[:, :, gi, ci_[icp]]
            for vi, k in enumerate(names):
                d, s = D[:, vi], D[:, vi] - D[:, 0]
                con.append({"dominio": view, "variant": k, "gt": g, "contrast": f"{MEAN} {tail}", "delta": d[0],
                            "lo": ge.ci(d)[0], "hi": ge.ci(d)[1], "shift": s[0], "s_lo": ge.ci(s)[0],
                            "s_hi": ge.ci(s)[1]})
        return rho, tau, con, ctrl

    ge.replicas, ge.ranking = replicas, ranking
    sys.argv = [sys.argv[0], "--views", VIEWS, "--workers", str(workers)]
    ge.main()


def paper_rows() -> dict:
    """{"fr"/"sr": [cells of the rows of the .tex in the block]}."""
    L = TEX.read_text().splitlines()
    i = next(k for k, s in enumerate(L) if f"\\label{{{LABEL}}}" in s)
    out, g = {"fr": [], "sr": []}, None
    for s in L[i:]:
        s = s.strip()
        if s.startswith("\\end{tabular"):
            break
        if "Spearman with FR" in s or "Spearman with SR" in s:
            g = "fr" if "FR}" in s else "sr"
        elif g and "&" in s and "\\\\" in s:
            out[g].append([c.strip() for c in s.split("\\\\")[0].split("&")])
    return out


def tex() -> None:
    # gate 1: existing contrasts against the run of the paper (all the variants, HIFI3D and FaceScape)
    old = pd.read_csv(REPO / "experiments/runs/evidence/gt_alignment_sensitivity/contrasts.csv")
    new = pd.read_csv(OUT / "contrasts.csv")
    key, nums = ["dominio", "variant", "gt", "contrast"], ["delta", "lo", "hi", "shift", "s_lo", "s_hi"]
    mg = old[old["dominio"].isin(VIEWS.split(","))].merge(new, on=key, suffixes=("_old", ""), validate="one_to_one")
    n_old = int(old["dominio"].isin(VIEWS.split(",")).sum())
    dev = float(max(np.nanmax(np.abs(mg[c] - mg[c + "_old"])) for c in nums))
    nan_ok = all((mg[c].isna() == mg[c + "_old"].isna()).all() for c in nums)
    if len(mg) != n_old or not dev <= TOL or not nan_ok:
        raise SystemExit(f"existing contrasts NOT reproduced: {len(mg)}/{n_old} rows, difference {dev:.1e}")
    # gate 2: existing LaTeX rows (gas_tex on the new run) against the .tex, identical numerical cells
    gt.EV = OUT
    T = gt.Tables()
    S = {m: s for m, s in seeds()["c"].items()}
    extra = [(f"{n} {ICP[g][2]}", g, f"{lab} $-$ ICP, {'mm' if g == 'fr' else 'size-norm.'}")
             for g in ICP for n, lab in NEW_LAB.items()]
    P = paper_rows()
    same = {}
    for g in ICP:
        mine = [[c.strip() for c in r.split("\\\\")[0].split("&")] for r in T.key_rows(g)]
        same[g] = len(mine) == len(P[g]) and all(a[1:] == b[1:] for a, b in zip(mine, P[g]))
    if not all(same.values()):
        raise SystemExit(f"existing LaTeX rows different from the .tex: {same}")
    gt.KEYS = extra
    rows = {g: T.key_rows(g) for g in ICP}
    n_md = T.verify(gt.parse_md(OUT / "results.md"))          # the new cells too against results.md of the run
    L = [f"% {LABEL}: new rows (POST HOC, descriptive); numerical cells of the existing rows identical to the .tex",
         "% block Spearman with FR, after the row \\ours{Open} $-$ ICP, mm:"] + rows["fr"] + \
        ["% block Spearman with SR, after the row \\ours{Open} $-$ ICP, size-norm.:"] + rows["sr"]
    (THIS / "rows.tex").write_text("\n".join(L) + "\n")
    # PROVENANCE: one row per new cell
    con = {}
    for _, r in new.iterrows():
        con.setdefault((r["contrast"], r["gt"], r["dominio"]), {})[r["variant"]] = (r["delta"], r["lo"], r["hi"])
    head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True,
                          text=True).stdout.strip()
    nv = len(T.choices)
    Pv = [f"# S9 {LABEL}: provenance of the new cells (POST HOC, DESCRIPTIVE)", "",
          f"pre-existing values reproduced: yes (existing contrasts of HIFI3D and FaceScape against "
          f"gt_alignment_sensitivity/contrasts.csv, {len(mg)} rows x {len(nums)} quantities, maximum difference {dev:.1e}; "
          f"existing LaTeX rows regenerated with gas_tex identical in the numerical cells to paper/main_paper_20261118.tex: "
          f"{same}; {n_md} numbers of the existing and new rows equal to gas/results.md).", "",
          f"Script: `experiments/runs/evidence/posthoc/supp_fill/S9_gtalign_keys/gas_fill.py` (`gas_eval.py`, `gas_tex.py`, "
          f"`xdisc_dgcnn.setup_xdisc` unchanged). {nv} variants + EDM recomputed in memory with gas_eval; nocrop rows "
          f"of the common mask, 1000 replicates per subject (seeds of the matrix). Range = min/max of the point delta "
          f"over the {nv} variants; Holds = variants with the same CI status as the reference. Date {date.today()}, "
          f"HEAD {head}.", "",
          f"FORMA-DGCNN$^{{ind}}$: Compact recipe with DGCNN encoder, columns {', '.join(S)}; delta = mean over the 3 seeds "
          "of rho_s - rho(ICP) replicate by replicate, 95% percentile CI of the mean (it does not include the variation across seeds). "
          "FORMA-DGCNN-Open: seed 1234. FR: calibrated d_F against ICP mm; SR: d_P against ICP size-norm.", "",
          "| row | column | value [95% CI] | n | script | input |", "|---|---|---|---|---|---|"]
    for name, g, lab in extra:
        for d in gt.KEY_DOMS:
            rw = con[(name, g, d)]
            r0, e = rw["ref"], rw["edm"]
            var = {k: rw[k] for k in T.choices}
            mn, mx = min(var.items(), key=lambda x: x[1][0]), max(var.items(), key=lambda x: x[1][0])
            kept = sum(gt.side(x[1], x[2]) == gt.side(r0[1], r0[2]) for x in var.values())
            per = ""
            if name.startswith(MEAN):
                per = "; per seed " + ", ".join(
                    f"s{s} {con[(f'DGCNN s{s} {ICP[g][2]}', g, d)]['ref'][0]:+.4f}" for s in S.values())
            n = f"100 subjects {gt.MD_DOM[d]}, 1000 replicates"
            src = "gas/contrasts.csv"
            Pv += [f"| {lab} | {gt.MD_DOM[d]} Reference | {r0[0]:+.4f} [{r0[1]:+.4f}, {r0[2]:+.4f}]{per} | {n} | "
                   f"gas_fill.py | {src} (variant ref) |",
                   f"| {lab} | {gt.MD_DOM[d]} Range | [{mn[1][0]:+.4f} ({mn[0]}), {mx[1][0]:+.4f} ({mx[0]})] | {nv} "
                   f"variants | gas_fill.py | {src} |",
                   f"| {lab} | {gt.MD_DOM[d]} Holds | {kept}/{nv} | {nv} variants | gas_fill.py | {src} |",
                   f"| {lab} | {gt.MD_DOM[d]} EDM | {e[0]:+.4f} [{e[1]:+.4f}, {e[2]:+.4f}] | {n} | gas_fill.py | "
                   f"{src} (variant edm) |"]
    (THIS / "design notes (not included)").write_text("\n".join(Pv) + "\n")
    print(f"[S9] existing contrasts {len(mg)} rows, difference {dev:.1e}; existing LaTeX = .tex {same}; "
          f"{n_md} numbers (existing and new) = results.md; written rows.tex, design notes (not included)", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("step", choices=("run", "tex"))
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    if a.step == "run":
        run(a.workers)
    tex()


if __name__ == "__main__":
    main()
