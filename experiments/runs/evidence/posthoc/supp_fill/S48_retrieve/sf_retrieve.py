#!/usr/bin/env python3
"""New rows of ``supp:tab:retrieve`` ("Retrieve, then verify on FaMoS"): FORMA-DGCNN (Compact, s1234, d_F cal.) and
FORMA-DGCNN-Open (s1234, d_F cal.), rank-1 alone and with rigid ICP on the top-k (k = 3, 5, 10, 20), Delta against ICP on
all the pairs at k = 10 and 20. POST HOC, DESCRIPTIVE; no new ICP distance, latents already on disk.

    v3_work/unified_gt/run.sh experiments/runs/evidence/posthoc/supp_fill/S48_retrieve/sf_retrieve.py     (sf_retrieve.sbatch)

Protocol of ``experiments/retrieve_verify/rv.py`` / ``rv_tex.py`` unchanged: matrices of ``rv.load``, order and hybrid of
``rv.enc_order`` / ``rv.hybrid``, ``ei.retrieval``, replicates ``fe.bootstrap_counts(15, 1000, 1234)``, percentile CI,
Delta = hybrid - ICP on the same replicates (point before rounding). DGCNN shortlist: latents and c of
``rv_ext.famos_columns`` (s1234) and of ``rdo.famos`` (DGCNN-Open s1234), i.e. the matrices of ``supp:tab:retrieve_ext``.

Order: (0) the four printed rows redone and compared with the table (strings) and with
``retrieve_verify/metrics.csv``; if one does not match the script stops. (1) DGCNN rows; check: alone and k = 10 equal to
``posthoc/retrieve_ext/metrics.csv`` (DGCNN) and ``posthoc/retrieve_dgcnn_open/results.json`` (DGCNN-Open).
Outputs here (job <job>, s1): ``results.json``, ``rows.tex``.

Extension of 19/11/2026 (B1): rows of FORMA-DGCNN s2345 / s3456 (c of the seed, 0.4569 / 0.4605) and FORMA-DGCNN-Open
s2345 (c 0.307). In (0) also the two s1 rows redone and compared with ``rows.tex`` (strings) and ``results.json``
(unrounded values), which stay as they are; then the new rows, with the same check (1). Outputs: here
``results_other_seeds.json`` (full provenance); in ``supp_fill/rows_20261120/`` ``S48_retrieve_other_seeds.rows.tex``,
``.json`` (unrounded, without paths) and ``fig_retrieve_verify.values.csv`` (rank-1 per k of every row).
"""

from __future__ import annotations

import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

THIS = Path(__file__).resolve().parent
REPO = THIS.parents[5]
sys.path.insert(0, str(REPO / "experiments/runs/evidence/posthoc/retrieve_dgcnn_open"))
import rdo  # noqa: E402  (read only; puts rv_ext, ei, rv on the path)

rx, ei = rdo.rx, rdo.ei
EV = REPO / "experiments/runs/evidence"
RV_CSV = EV / "retrieve_verify" / "metrics.csv"
KS = (3, 5, 10, 20)
DELTA_KS = (10, 20)
TOL = 1e-12
DG_SEEDS = (1234, 2345, 3456)
DGO = {s: rdo.ae.column(s, True) for s in rdo.SEEDS}
DELIV = THIS.parent / "rows_20261120"
# (label, column): the printed rows, the s1 rows of rows.tex, then the new ones
OLD = [("\\ours{FORMA-Compact} s1, $c{=}1$", "factorized_s1234|form"),
       ("\\ours{FORMA-Compact} s2, $c{=}1$", "factorized_s2345|form"),
       ("\\ours{FORMA-Open}, cal.", "massive_open|form_cal"),
       ("\\ours{FORMA-Full}$^{\\mathrm{in}}$, cal.", "massive_main|form_cal")]
S1 = [("\\ours{FORMA-DGCNN} s1, cal.", "dgcnn_s1234"), ("\\ours{FORMA-DGCNN-Open} s1, cal.", DGO[1234])]
NEW = [("\\ours{FORMA-DGCNN} s2, cal.", "dgcnn_s2345"), ("\\ours{FORMA-DGCNN} s3, cal.", "dgcnn_s3456"),
       ("\\ours{FORMA-DGCNN-Open} s2, cal.", DGO[2345])]
# expected c: a different c means another calibration, not the matrices of retrieve_ext
C_EXP = {"dgcnn_s2345": 0.4569, "dgcnn_s3456": 0.4605, DGO[2345]: 0.307}
# FaMoS rank-1 alone / k = 10 printed in the paragraph "Other seeds" (paper/main_paper_20261118.tex)
TEXT = {"dgcnn_s2345": ("0.873", "0.920"), "dgcnn_s3456": ("0.853", "0.933"), DGO[2345]: ("0.933", "0.960")}
# printed rows of supp:tab:retrieve (paper/main_paper_20261118.tex)
PRINTED = [
    "\\ours{FORMA-Compact} s1, $c{=}1$ & 0.853 & 0.893 & 0.900 & 0.913 & 0.933 & \\ci{$-$0.033}{$-$0.060}{$-$0.007} & \\ci{$-$0.013}{$-$0.033}{+0.000} \\\\",
    "\\ours{FORMA-Compact} s2, $c{=}1$ & 0.820 & 0.887 & 0.913 & 0.927 & 0.933 & \\ci{$-$0.020}{$-$0.047}{+0.007} & \\ci{$-$0.013}{$-$0.027}{+0.000} \\\\",
    "\\ours{FORMA-Open}, cal. & 0.887 & 0.927 & 0.940 & 0.947 & 0.953 & \\ci{+0.000}{$-$0.020}{+0.020} & \\ci{+0.007}{+0.000}{+0.020} \\\\",
    "\\ours{FORMA-Full}$^{\\mathrm{in}}$, cal. & 0.880 & 0.920 & 0.920 & 0.933 & 0.940 & \\ci{$-$0.013}{$-$0.047}{+0.020} & \\ci{$-$0.007}{$-$0.027}{+0.013} \\\\"]


def signed(x: float) -> str:  # as rv_tex.signed
    s = f"{x:+.3f}"
    return "+0.000" if s == "-0.000" else s.replace("-", "$-$")


def plain(label: str) -> str:  # LaTeX label -> text (json / csv)
    return (label.replace("$c{=}1$", "c=1").replace("$^{\\mathrm{in}}$", " (in-domain)").replace("\\ours{", "")
            .replace("}", ""))


def ci(x: np.ndarray) -> tuple[float, float]:
    return tuple(float(v) for v in np.percentile(x[1:], [2.5, 97.5]))


def load() -> tuple[dict, np.ndarray, dict]:
    """Matrices of rv.load (ICP, Compact, Open, Full) + DGCNN s1234/s2345/s3456 (rv_ext) + DGCNN-Open s1234/s2345 (rdo)."""
    import rv
    import fact_paired as fp
    D0, subj, failed = rv.load()
    D = {k: D0[k] for k in ["icp|mm"] + [c for _, c in OLD]}
    src = {k: f"datasets/FAMOS/external_id/eval/dist/{k.split('|')[0]}.npz D_{k.split('|')[1]} (rv.load)" for k in D}
    names = [p.stem for _, _, p in ei.items(rx.S)]
    n = len(names)
    iu, ju = ei.pairs(n)
    cal = {}
    for sd in DG_SEEDS:                                  # as rv_ext.famos_columns
        col = f"dgcnn_s{sd}"
        p = ei.DATA / rx.S / "emb" / f"{col}.npz"
        with np.load(p) as z:
            if list(z["names"].astype(str)) != names:
                raise SystemExit(f"{p}: latents with different meshes")
            Z = np.asarray(z["Z"], np.float64)
        ckp, c = rx.dgcnn_calib(sd)
        cal[col] = c
        D[col] = rx.sym(fp.distances(Z, iu, ju, ckp, (c, c))["form_cal"], iu, ju, n)
        src[col] = f"datasets/FAMOS/external_id/eval/emb/{col}.npz; fact_paired.distances form_cal c={c:.4f}"
    Do, so, srco, cko = rdo.famos()
    if not np.array_equal(so, subj) or np.abs(Do[rx.ICP] - D["icp|mm"]).max() != 0.0:
        raise SystemExit("rdo.famos: subjects or ICP different from rv.load")
    for sd, m in DGO.items():
        D[m], src[m], cal[m] = Do[m], srco[m], rdo.calib(sd)[1]
    return D, subj, {"src": src, "c": cal, "rv_load_non_finite": failed, **cko}


def ladder(D: dict, subj: np.ndarray, col: str, W) -> dict:
    """Replicates (1 + N_BOOT) of rank-1 alone, hybrid at every k, Delta against full ICP at every k."""
    import rv
    full = W(ei.retrieval(D["icp|mm"], subj)[0])
    out = {"icp": full, "solo": W(ei.retrieval(D[col], subj)[0])}
    order = rv.enc_order(D[col])
    for k in KS:
        out[k] = W(ei.retrieval(rv.hybrid(order, D["icp|mm"], k), subj)[0])
        out[f"delta{k}"] = out[k] - full
    return out


def row(label: str, L: dict) -> str:
    cells = ["%.3f" % L["solo"][0]] + ["%.3f" % L[k][0] for k in KS]
    for k in DELTA_KS:
        d = L[f"delta{k}"]
        if abs(d[0] - (L[k][0] - L["icp"][0])) > 1e-12:
            raise SystemExit(f"{label} k={k}: Delta point different from hybrid - ICP")
        cells.append("\\ci{%s}{%s}{%s}" % (signed(d[0]), *(signed(v) for v in ci(d))))
    return f"{label} & " + " & ".join(cells) + " \\\\"


def main() -> None:
    import famos_eval as fe
    if not os.environ.get("SLURM_JOB_ID"):
        raise SystemExit("only in Slurm (real data)")
    t0 = time.time()
    D, subj, ck = load()
    bad = {k: ck["c"][k] for k, v in C_EXP.items() if abs(ck["c"][k] - v) > 5e-4}
    if bad:
        raise SystemExit(f"c different from the expected ones: {bad}")
    ns = len(set(subj))
    counts = np.concatenate([np.ones((1, ns), np.int64), fe.bootstrap_counts(ns, ei.N_BOOT, ei.BOOT_SEED)])
    wq = counts[:, subj].astype(np.float64)

    def W(x):
        return (wq @ x) / wq.sum(1)

    # (0) reproduction of the printed rows: strings and values of retrieve_verify/metrics.csv
    with open(RV_CSV, newline="") as fh:
        pub = {(r["tipo"], r["colonna"], r["verifier"], r["k"], r["metrica"]): (i, r)
               for i, r in enumerate(csv.DictReader(fh), 2)}
    rep, worst, Ls = {}, 0.0, {}
    for (label, col), printed in zip(OLD, PRINTED):
        Ls[col] = L = ladder(D, subj, col, W)
        got = row(label, L)
        cells = {}
        for name, x, key in ([("solo", L["solo"], ("solo", col, "-", "-", "rank1"))]
                             + [(f"k{k}", L[k], ("ibrido", col, "ICP + Chamfer in mm", str(k), "rank1")) for k in KS]
                             + [(f"delta{k}", L[f"delta{k}"], ("delta_vs_verifier", col, "ICP + Chamfer in mm", str(k),
                                                                "rank1")) for k in DELTA_KS]):
            i, r = pub[key]
            lo, hi = ci(x)
            d = max(abs(x[0] - float(r["valore"])), abs(lo - float(r["ic_lo"])), abs(hi - float(r["ic_hi"])))
            worst = max(worst, d)
            cells[name] = {"fonte": f"{rx.rel(RV_CSV)}:{i}", "max_abs": d}
        rep[col] = {"stampata": printed, "rifatta": got, "uguale": got == printed, "celle": cells}
    # (0b) s1 rows of DGCNN / DGCNN-Open (job <job>): strings of rows.tex, unrounded values of results.json
    s1_tex = [x for x in (THIS / "rows.tex").read_text().splitlines() if not x.startswith("%")]
    s1_val = json.loads((THIS / "results.json").read_text())["values"]
    for (label, col), printed in zip(S1, s1_tex):
        Ls[col] = L = ladder(D, subj, col, W)
        got, d = row(label, L), 0.0
        for k, x in L.items():
            v = s1_val[col][str(k)]
            d = max(d, abs(x[0] - v["valore"]), *(abs(a - b) for a, b in zip(ci(x), v["ic"])))
        worst = max(worst, d)
        rep[col] = {"stampata": printed, "rifatta": got, "uguale": got == printed,
                    "celle": {"tutte": {"fonte": f"{rx.rel(THIS / 'results.json')} values", "max_abs": d}}}
    ok = worst <= TOL and all(v["uguale"] for v in rep.values()) and len(rep) == len(OLD) + len(S1)
    print(f"[sf-retrieve] reproduction ok={ok} max_abs={worst:.2e}", flush=True)
    res = {"note": "POST HOC, descriptive", "reproduction": {"ok": bool(ok), "max_abs": worst, "righe": rep},
           "controlli": ck}
    if not ok:
        ei.atomic_json(THIS / "results_other_seeds.json", {**res, **ei.stamp()})
        raise SystemExit("printed rows not reproduced: no new numbers")
    # (1) new rows; check against supp:tab:retrieve_ext (alone and k = 10) for all the DGCNN rows, and against the
    # numbers printed in the paragraph "Other seeds"
    with open(rx.OUT / "metrics.csv", newline="") as fh:
        ext = {(r["dataset"], r["shortlist"], r["ruolo"], r["metrica"]): (i, r) for i, r in enumerate(csv.DictReader(fh), 2)}
    dgo = {(r["dataset"], r["shortlist"], r["ruolo"], r["metrica"]): r
           for r in json.loads((rdo.THIS / "results.json").read_text())["righe"]}
    cross, rows = {}, []
    for label, col in S1 + NEW:
        if col not in Ls:                                # the s1 rows are already in Ls from (0b)
            Ls[col] = ladder(D, subj, col, W)
        L = Ls[col]
        if (label, col) in NEW:
            rows.append(row(label, L))
            cross[f"{col}|testo"] = {"printed": TEXT[col], "rifatto": ("%.3f" % L["solo"][0], "%.3f" % L[10][0])}
        for role, x in (("solo", L["solo"]), ("ibrido", L[10])):
            if col.startswith("dgcnn_s"):
                i, r = ext[("famos", col, role, "rank1")]
                where = f"{rx.rel(rx.OUT / 'metrics.csv')}:{i}"
            else:
                r, where = dgo[("famos", col, role, "rank1")], f"{rx.rel(rdo.THIS / 'results.json')} rows"
            lo, hi = ci(x)
            cross[f"{col}|{role}"] = {"fonte": where, "valore": float(r["valore"]),
                                      "max_abs": max(abs(x[0] - float(r["valore"])), abs(lo - float(r["ic_lo"])),
                                                     abs(hi - float(r["ic_hi"])))}
    cross_ok = all(v["max_abs"] <= TOL if "max_abs" in v else v["printed"] == v["rifatto"] for v in cross.values())
    vals = {col: {str(k): ({"valore": float(x[0]), "ic": list(ci(x))} if len(x) > 1 else float(x[0]))
                  for k, x in L.items()} for col, L in Ls.items()}
    ei.atomic_json(THIS / "results_other_seeds.json", {**res, "controllo_retrieve_ext": {"ok": cross_ok, **cross},
                                                       "values": vals, "n_query": int(len(subj)), "n_soggetti": ns,
                                                       "replicates": ei.N_BOOT, "seme_bootstrap": ei.BOOT_SEED,
                                                       "seconds": time.time() - t0, **ei.stamp()})
    if not cross_ok:
        raise SystemExit("DGCNN alone / k = 10 different from supp:tab:retrieve_ext or from the text")
    # delivery: no paths, nodes or hashes
    DELIV.mkdir(exist_ok=True)
    c = ck["c"]
    L = ["% POST HOC, descriptive. Generated by sf_retrieve.py; rows to append to supp:tab:retrieve after the seed-1 rows.",
         "%% Shortlist d_F cal. (DGCNN Compact s2 c=%.3f, s3 c=%.3f; DGCNN-Open s2 c=%.3f), the matrices of "
         "supp:tab:retrieve_ext." % (c["dgcnn_s2345"], c["dgcnn_s3456"], c[DGO[2345]])] + rows
    (DELIV / "S48_retrieve_other_seeds.rows.tex").write_text("\n".join(L) + "\n")

    def cell(x):
        return {"valore": float(x[0]), "lo": ci(x)[0], "hi": ci(x)[1]}

    keys = ["solo"] + list(KS) + [f"delta{k}" for k in DELTA_KS]
    ei.atomic_json(DELIV / "S48_retrieve_other_seeds.json", {
        "label": "POST HOC / descriptive", "tabella": "supp:tab:retrieve",
        "fonte": f"sf_retrieve.py (job {os.environ['SLURM_JOB_ID']})", "n_query": int(len(subj)), "n_soggetti": ns,
        "replicates": ei.N_BOOT, "seme_bootstrap": ei.BOOT_SEED, "ic": "percentile 2.5 / 97.5, bootstrap over subjects",
        "icp_tutte_le_coppie": cell(Ls[OLD[0][1]]["icp"]),
        "righe": {plain(label): {"c": c[col], "riga_tex": r, **{("alone" if k == "solo" else str(k)): cell(Ls[col][k])
                                                                for k in keys}}
                  for (label, col), r in zip(NEW, rows)},
        "controlli": {"righe_esistenti_riprodotte": {"ok": bool(ok), "max_abs": worst, "righe": [plain(x) for x, _ in OLD + S1]},
                      "retrieve_ext_e_testo": {"ok": cross_ok,
                                               "max_abs": max(v["max_abs"] for v in cross.values() if "max_abs" in v),
                                               "testo": {plain(lb): {"printed": TEXT[col], "rifatto": cross[f"{col}|testo"]["rifatto"]}
                                                         for lb, col in NEW}}}})
    with open(DELIV / "fig_retrieve_verify.values.csv", "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["modello", "ruolo", "k", "rank1", "ic_lo", "ic_hi"])
        w.writerow(["rigid ICP, all pairs", "icp_all", 149, *cell(Ls[OLD[0][1]]["icp"]).values()])
        for label, col in OLD + S1 + NEW:
            for k in ("solo",) + KS:                      # k = 1: encoder alone (hybrid at k = 1 identical in rv)
                w.writerow([plain(label), "alone" if k == "solo" else "hybrid", 1 if k == "solo" else k,
                            *cell(Ls[col][k]).values()])
    print("\n".join(rows), flush=True)
    print(f"[sf-retrieve] check retrieve_ext and text ok={cross_ok}; {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
