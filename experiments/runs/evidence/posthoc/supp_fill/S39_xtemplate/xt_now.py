#!/usr/bin/env python3
"""Cells "--" of NoW metrical in supp:tab:xtemplate (same, Delta) from the ALREADY SAVED NoW distances (POST HOC, descriptive).

    v3_work/unified_gt/run.sh experiments/runs/evidence/posthoc/supp_fill/S39_xtemplate/xt_now.py --workers 32   (READS THE GT)

The NoW matrix of the common support (``ct_pairs.py --method now``: all the 499,500 pairs per source, 0 errors) also has
the pairs of the same template; ``ct_eval.evaluate`` for NoW computes only ``now_rows:same_native`` and
``now_rows:cross``. Here, with the functions of ``ct_eval`` imported unchanged (``mesh_list``, ``readings``, ``counts``,
``spearman_reps``, ``ci``, ``unseen``), rows and sets of ``evaluate`` (variant common, exclusions E4):
  * check, before the new numbers: ICP on the sets of compact_s1234 (same_transfer_unseen, cross_unseen, delta)
    and NoW ``now_rows:cross`` against ``cross_template/spearman.csv`` and ``deltas.csv`` (point and CI);
  * new, .tex rows: NoW ``same_transfer`` (same non-native template, different subjects) and delta = cross -
    same_transfer on the same replicates (the printed cross stays that of all the cross pairs);
  * NoW on the sets of compact_s1234 (as ICP/NICP with $^\\ast$): the row chosen by the authors on 19/11
    (``--variant compact``, default; it changes the printed cross); ``--variant all`` = the first proposal.
``--from-json``: only ``rows.tex`` (and the final copy in ``../rows_20261120/``) from ``results.json``, no recomputation.
Outputs here: ``results.json``, ``rows.tex``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

THIS = Path(__file__).resolve().parent
REPO = THIS.parents[5]
sys.path.insert(0, str(REPO / "experiments/cross_template"))
import ct_common as K  # noqa: E402
import ct_eval as E  # noqa: E402

TEX = REPO / "paper/main_paper_20261118.tex"
LABEL = "NoW metrical$^\\S$"
BASE = "compact_s1234"
TOL = 1e-9


def source(s: str, workers: int) -> dict:
    names, minfo = E.mesh_list(s, "common", True)
    R, _ = E.readings(s, "common", names)
    if "now" not in R:
        raise SystemExit(f"{s}: NoW matrix missing")
    sid = np.asarray([n.split("__")[0] for n in names])
    tpl = np.asarray([n.split("__")[1] for n in names])
    subj = sorted(set(sid))
    si = np.asarray([subj.index(x) for x in sid])
    gt = E.load_gt(K.SOURCES[s][2], subj)
    nat = K.SOURCES[s][1]
    # rows of evaluate: a < b with all the main readings finite
    ia, ib = np.triu_indices(len(names), 1)
    main_cols = [m for m in R if m != "now"]
    fin = np.all([np.isfinite(R[m][ia, ib]) for m in main_cols], axis=0)
    ia, ib = ia[fin], ib[fin]
    now_fin = np.isfinite(R["now"][ia, ib])
    if not now_fin.all():                     # the rows of now_rows coincide with those of evaluate only if NoW is complete
        raise SystemExit(f"{s}: {int((~now_fin).sum())} rows with non-finite NoW")
    sa, sb, ta, tb = si[ia], si[ib], tpl[ia], tpl[ib]
    G = {g: gt[g][sa, sb] for g in ("fr", "sr")}
    diff = sa != sb
    ua = np.asarray([E.unseen(BASE, t) for t in ta])
    ub = np.asarray([E.unseen(BASE, t) for t in tb])
    sets = {"same_transfer": diff & (ta == tb) & (ta != nat), "cross": diff & (ta != tb)}
    sets[f"cross_unseen:{BASE}"] = sets["cross"] & ua & ub
    sets[f"same_transfer_unseen:{BASE}"] = sets["same_transfer"] & ua & ub
    keys = list(sets)
    cnt = E.counts(len(subj), K.SOURCES[s][3])
    cols = ["icp", "now"]
    V = E.spearman_reps([R[m][ia, ib] for m in cols], G, sa, sb, cnt, [np.flatnonzero(sets[k]) for k in keys], workers)
    fr = {(m, k): V[:, ki, 0, mi] for ki, k in enumerate(keys) for mi, m in enumerate(cols)}

    def est(v):
        lo, hi = E.ci(v)
        return {"rho": float(v[0]), "lo": float(lo), "hi": float(hi)}

    out = {"n_meshes": minfo["n_meshes"], "n_subjects": len(subj), "seed": K.SOURCES[s][3],
           "n_rows": {k: int(v.sum()) for k, v in sets.items()},
           "spearman_fr": {f"{m}|{k}": est(fr[(m, k)]) for m in cols for k in keys}}
    a, b = f"cross_unseen:{BASE}", f"same_transfer_unseen:{BASE}"
    out["delta_fr"] = {"icp|cross_unseen - same_transfer_unseen": est(fr[("icp", a)] - fr[("icp", b)]),
                       "now|cross - same_transfer": est(fr[("now", "cross")] - fr[("now", "same_transfer")]),
                       "now|cross_unseen - same_transfer_unseen (informative)": est(fr[("now", a)] - fr[("now", b)])}
    # check against the CSV files of the benchmark (same run as the paper)
    sp = pd.read_csv(K.OUT / "spearman.csv")
    sp = sp[(sp["source"] == s) & (sp["variant"] == "common") & (sp["exclusions"].astype(str) == "True") & (sp["gt"] == "fr")]
    de = pd.read_csv(K.OUT / "deltas.csv")
    de = de[(de["source"] == s) & (de["variant"] == "common") & (de["exclusions"].astype(str) == "True") & (de["gt"] == "fr")]
    chk = {}
    for lab, mine, row in (
            ("icp same", out["spearman_fr"][f"icp|{b}"], sp[(sp["method"] == "icp") & (sp["set"] == b)]),
            ("icp cross", out["spearman_fr"][f"icp|{a}"], sp[(sp["method"] == "icp") & (sp["set"] == a)]),
            ("now cross", out["spearman_fr"]["now|cross"], sp[(sp["method"] == "now") & (sp["set"] == "now_rows:cross")])):
        r = row.iloc[0]
        chk[lab] = max(abs(mine["rho"] - r["rho"]), abs(mine["lo"] - r["lo"]), abs(mine["hi"] - r["hi"]))
    r = de[(de["method"] == "icp") & (de["set"] == a) & (de["vs"] == b)].iloc[0]
    d = out["delta_fr"]["icp|cross_unseen - same_transfer_unseen"]
    chk["icp delta"] = max(abs(d["rho"] - r["delta"]), abs(d["lo"] - r["lo"]), abs(d["hi"] - r["hi"]))
    out["reproduction_max_abs"] = chk
    print(f"[xt-now] {s}: rows {out['n_rows']}; reproduction {chk}", flush=True)
    return out


def pd3(x: dict) -> str:
    return rf"\pd{{{x['rho']:+.3f}}}{{{x['lo']:+.3f}}}{{{x['hi']:+.3f}}}"


# reading of the NoW row: (label, same, cross, delta) in results.json. "compact" = decision of the authors of 19/11
# (pairs $^\ast$ of FORMA-Compact s1, as ICP and NICP and as the delta of tab:xdisc of the main paper); "all" = first proposal.
VARIANTS = {"all": (LABEL, "now|same_transfer", "now|cross", "now|cross - same_transfer"),
            "compact": ("NoW metrical$^{\\S\\ast}$", f"now|same_transfer_unseen:{BASE}", f"now|cross_unseen:{BASE}",
                        "now|cross_unseen - same_transfer_unseen (informative)")}
NOTE = "% proposed note (replaces the sentence of $^\\S$): $^\\S$Oracle landmarks (projected from the original mesh)."
FINAL = THIS.parent / "rows_20261120" / "S39_xtemplate_now"


def write_rows(res: dict, variant: str) -> None:
    """rows.tex from the printed row (still "--" in same and Delta, cross = that of all the cross pairs)."""
    lab, ks, kc, kd = VARIANTS[variant]
    lines = TEX.read_text().splitlines()
    st = next(k for k, x in enumerate(lines) if "\\label{supp:tab:xtemplate}" in x)
    line = next(x for x in lines[st:] if x.startswith(LABEL + " & "))
    old = [c.strip() for c in line.split("\\\\")[0].split(" & ")[1:]]
    cells, vals = [], {}
    for k, s in enumerate(("hifi3d", "facescape", "faceverse")):
        printed = f"{res[s]['spearman_fr']['now|cross']['rho']:.3f}"
        if old[3 * k: 3 * k + 3] != ["--", printed, "--"]:
            raise SystemExit(f"{s}: printed cells {old[3 * k: 3 * k + 3]}, expected ['--', '{printed}', '--']")
        sp, d = res[s]["spearman_fr"], res[s]["delta_fr"][kd]
        cells += [f"{sp[ks]['rho']:.3f}", f"{sp[kc]['rho']:.3f}", pd3(d)]
        vals[s] = {"same": sp[ks], "cross": sp[kc], "delta": d, "n_rows_same": res[s]["n_rows"][ks.split("|")[1]],
                   "n_rows_cross": res[s]["n_rows"][kc.split("|")[1]], "seed": res[s]["seed"]}
    row = f"{lab} & " + " & ".join(cells) + " \\\\  %\n"
    (THIS / "rows.tex").write_text(row + (NOTE + "\n" if variant == "compact" else ""))
    if variant == "compact":
        FINAL.parent.mkdir(parents=True, exist_ok=True)
        (FINAL.parent / f"{FINAL.name}.rows.tex").write_text(row)
        (FINAL.parent / f"{FINAL.name}.json").write_text(json.dumps(
            {"label": "POST HOC / descriptive", "tabella": "supp:tab:xtemplate", "riga": lab, "lettura": variant,
             "insiemi": {"same": ks, "cross": kc, "delta": kd}, "fonte": "S39_xtemplate/results.json (job <job>)",
             "values": vals}, indent=1) + "\n")
    print(f"[xt-now] rows.tex ({variant}): {row.strip()}", flush=True)


def main() -> None:
    K.threads1()
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--variant", choices=sorted(VARIANTS), default="compact")
    p.add_argument("--from-json", action="store_true", help="only rows.tex from results.json (no recomputation)")
    a = p.parse_args()
    if a.from_json:
        res = json.loads((THIS / "results.json").read_text())
        if not res.get("_reproduction_superata"):
            raise SystemExit("[xt-now] results.json without a passed reproduction")
        write_rows(res, a.variant)
        return
    res = {s: source(s, a.workers) for s in ("hifi3d", "facescape", "faceverse")}
    worst = max(v for r in res.values() for v in r["reproduction_max_abs"].values())
    res["_reproduction_superata"] = bool(worst <= TOL)
    (THIS / "results.json").write_text(json.dumps(res, indent=1) + "\n")
    if worst > TOL:
        raise SystemExit(f"[xt-now] reproduction NOT passed (max {worst:.2e}): no row written")
    write_rows(res, a.variant)
    print(f"[xt-now] reproduction max {worst:.1e}", flush=True)


if __name__ == "__main__":
    main()
