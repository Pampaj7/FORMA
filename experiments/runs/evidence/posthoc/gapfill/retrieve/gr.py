#!/usr/bin/env python3
"""supp:tab:retrieve ("Retrieve, then verify on FaMoS"): rows of FORMA-DGCNN (Compact, mean of the seeds 1234 / 2345 /
3456) and FORMA-DGCNN-Open (s1234 in the table, s2345 in the caption), columns of ``rv_tex.py``. POST HOC, descriptive
(request of the authors of 5/11/2026, gapfill item 4).

    v3_work/unified_gt/run.sh -u experiments/runs/evidence/posthoc/gapfill/retrieve/gr.py        (gr.sbatch: CPU node)

Imported without changes: ``rv`` (``load``: ICP and columns of the table; ``enc_order``, ``hybrid``), ``ei.retrieval``,
``famos_eval.bootstrap_counts(15, ei.N_BOOT, ei.BOOT_SEED)`` (the replicates of the existing rows), ``rv_tex`` (rows,
k, ``signed``), ``rv_ext`` (``dgcnn_calib``, ``sym``). No new registration. Shortlist with size kept, d_F cal.
as in ``supp:tab:retrieve_ext``: DGCNN with the c of the seed (``backbone_ablation/compact/calib``) on the latents of
``rv_ext.py dgcnn``; DGCNN-Open with the c_median of ``calib_e230.json`` on the latents of ``open_famos_id.py embed``.
Mean of the DGCNN seeds: point = mean of the points, Delta replicate by replicate on the same replicates and then mean.

Order: (0) the four printed rows redone and compared as strings with the draft; if they do not match, no new rows.
(1) DGCNN and DGCNN-Open; checks: k = 10 and "alone" against ``posthoc/retrieve_ext/metrics.csv`` (DGCNN) and
``posthoc/retrieve_dgcnn_open/results.json`` (DGCNN-Open, 0.953 for s1234). Outputs here: ``results.json``, ``rows.tex``.
"""

from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

THIS = Path(__file__).resolve().parent
REPO = THIS.parents[5]
sys.path.insert(0, str(REPO / "experiments/retrieve_verify"))
import rv_ext as rx  # noqa: E402  (read only; puts ei, fact_paired, rv on the path)
import rv_tex  # noqa: E402  (read only: ROWS, KS, DELTA_KS, signed)
sys.path.append(str(REPO / "experiments/point_variants/dgcnn"))
import ava_embed as ae  # noqa: E402  (configuration of FORMA-DGCNN-Open)

ei = rx.ei
KS = tuple(int(k) for k in rv_tex.KS)
DK = tuple(int(k) for k in rv_tex.DELTA_KS)
DG, DGO = (1234, 2345, 3456), (1234, 2345)
FAM = ae.OPEN_BASE / "famos_id"
RDO = REPO / "experiments/runs/evidence/posthoc/retrieve_dgcnn_open/results.json"
# printed rows (draft main.tex, supp:tab:retrieve), in the order of rv_tex.ROWS
PRINTED = [
    "FORMA-Compact s1, $c{=}1$ & 0.853 & 0.893 & 0.900 & 0.913 & 0.933 & \\ci{$-$0.033}{$-$0.060}{$-$0.007} & "
    "\\ci{$-$0.013}{$-$0.033}{+0.000} \\\\",
    "FORMA-Compact s2, $c{=}1$ & 0.820 & 0.887 & 0.913 & 0.927 & 0.933 & \\ci{$-$0.020}{$-$0.047}{+0.007} & "
    "\\ci{$-$0.013}{$-$0.027}{+0.000} \\\\",
    "FORMA-Open, cal. & 0.887 & 0.927 & 0.940 & 0.947 & 0.953 & \\ci{+0.000}{$-$0.020}{+0.020} & "
    "\\ci{+0.007}{+0.000}{+0.020} \\\\",
    "FORMA-Full$^{\\mathrm{in}}$, cal. & 0.880 & 0.920 & 0.920 & 0.933 & 0.940 & \\ci{$-$0.013}{$-$0.047}{+0.020} & "
    "\\ci{$-$0.007}{$-$0.027}{+0.013} \\\\"]
TOL = 1e-12


def ci(x: np.ndarray) -> tuple:
    return tuple(float(v) for v in np.percentile(x[1:], [2.5, 97.5]))


def line(label: str, r: dict) -> str:
    """r: {'alone' | k: replicates of rank-1, ('d', k): replicates of Delta}; format of rv_tex."""
    cells = ["%.3f" % r["alone"][0]] + ["%.3f" % r[k][0] for k in KS]
    cells += ["\\ci{%s}{%s}{%s}" % (rv_tex.signed(r[("d", k)][0]), *(rv_tex.signed(v) for v in ci(r[("d", k)])))
              for k in DK]
    return f"{label} & " + " & ".join(cells) + " \\\\"


def main() -> None:
    if not os.environ.get("SLURM_JOB_ID"):
        raise SystemExit("only in Slurm (real data)")
    import rv
    import famos_eval as fe
    import fact_paired as fp
    D, subj, failed = rv.load()
    if failed["icp|mm"]:
        raise SystemExit("non-finite ICP (rv.hybrid wants a finite verifier)")
    names = [p.stem for _, _, p in ei.items(rx.S)]
    n, ns = len(subj), len(set(subj))
    iu, ju = ei.pairs(n)
    counts = np.concatenate([np.ones((1, ns), np.int64), fe.bootstrap_counts(ns, ei.N_BOOT, ei.BOOT_SEED)])
    wq = counts[:, subj].astype(np.float64)

    def W(x):                                              # (1 + N_BOOT,): point and replicates, as rv.main
        return (wq @ x) / wq.sum(1)

    icp = W(ei.retrieval(D["icp|mm"], subj)[0])

    def rows_of(De: np.ndarray) -> dict:
        order = rv.enc_order(De)
        r = {"alone": W(ei.retrieval(De, subj)[0])}
        for k in KS:
            r[k] = W(ei.retrieval(rv.hybrid(order, D["icp|mm"], k), subj)[0])
        r.update({("d", k): r[k] - icp for k in DK})
        return r

    # (0) printed rows
    rep = []
    for (label, col), want in zip(rv_tex.ROWS, PRINTED):
        got = line(label, rows_of(D[col]))
        rep.append({"stampata": want, "rifatta": got, "uguale": got == want})
    ok_rep = all(x["uguale"] for x in rep) and round(icp[0] * n) == 142
    print(f"[gr] reproduction of the printed rows: ok={ok_rep}; full ICP {icp[0]:.3f}", flush=True)
    if not ok_rep:
        ei.atomic_json(THIS / "results.json", {"reproduction": rep, **ei.stamp()})
        raise SystemExit("printed rows not reproduced: no new rows")

    # (1) DGCNN (Compact, d_F cal.) and DGCNN-Open (d_F cal.)
    def load_Z(p: Path) -> np.ndarray:
        with np.load(p) as z:
            if list(z["names"].astype(str)) != names:
                raise SystemExit(f"{p}: latents with different meshes")
            return np.asarray(z["Z"], np.float64)

    def dist(Z: np.ndarray, ckp: Path, c: float) -> np.ndarray:
        M = rx.sym(fp.distances(Z, iu, ju, ckp, (c, c))["form_cal"], iu, ju, n)
        return np.where(np.isfinite(M), M, np.inf)          # non-finite -> +inf, as rx.metrics

    R, src = {}, {}
    for s in DG:
        ckp, c = rx.dgcnn_calib(s)
        R[f"dgcnn_s{s}"] = rows_of(dist(load_Z(ei.DATA / rx.S / "emb" / f"dgcnn_s{s}.npz"), ckp, c))
        src[f"dgcnn_s{s}"] = f"datasets/FAMOS/external_id/eval/emb/dgcnn_s{s}.npz; form_cal c={c:.5f}"
    for s in DGO:
        m, cal = ae.column(s, True), json.loads(ae.calib_path(s, True).read_text())
        e = json.loads((FAM / f"embed_{m}.json").read_text())
        if not e["ok"] or Path(e["checkpoint"]).resolve() != Path(cal["checkpoint"]).resolve():
            raise SystemExit(f"{m}: FaMoS embeddings not validated or of another checkpoint")
        R[m] = rows_of(dist(load_Z(FAM / f"{m}.npz"), Path(cal["checkpoint"]), float(cal["c_median"])))
        src[m] = f"{FAM.relative_to(REPO)}/{m}.npz; form_cal c={float(cal['c_median']):.5f}"
    mean = {key: np.mean([R[f"dgcnn_s{s}"][key] for s in DG], axis=0) for key in R["dgcnn_s1234"]}

    # checks against the tables that already have the same shortlists at k = 10
    with open(rx.OUT / "metrics.csv", newline="") as fh:
        ext = {(r["dataset"], r["shortlist"], r["ruolo"], r["metrica"]): r for r in csv.DictReader(fh)}
    rdo = {(r["dataset"], r["shortlist"], r["ruolo"], r["metrica"]): r for r in json.loads(RDO.read_text())["righe"]}
    chk = {}
    for key, ref, fonte in [(f"dgcnn_s{s}", ext, rx.OUT / "metrics.csv") for s in DG] + \
                           [(ae.column(s, True), rdo, RDO) for s in DGO]:
        for role, x in (("solo", R[key]["alone"]), ("ibrido", R[key][10])):
            r = ref[("famos", key, role, "rank1")]
            chk[f"{key}|{role}|rank1"] = {"fonte": str(fonte.relative_to(REPO)), "valore": float(r["valore"]),
                                          "max_abs": max(abs(float(x[0]) - float(r["valore"])),
                                                         *(abs(a - float(b)) for a, b in zip(ci(x), (r["ic_lo"], r["ic_hi"]))))}
    ok_chk = all(v["max_abs"] <= TOL for v in chk.values())
    print(f"[gr] k = 10 and 'alone' against retrieve_ext / retrieve_dgcnn_open: ok={ok_chk}", flush=True)

    def dump(r: dict) -> dict:
        return {("alone" if k == "alone" else f"delta_k{k[1]}" if isinstance(k, tuple) else f"k{k}"):
                {"valore": float(x[0]), "ic": list(ci(x))} for k, x in r.items()}

    m1, m2 = ae.column(1234, True), ae.column(2345, True)
    tex = [line("FORMA-DGCNN$^{\\mathrm{ind}}$, cal.", mean), line("FORMA-DGCNN-Open, cal.", R[m1])]
    ei.atomic_json(THIS / "results.json", {
        "note": "POST HOC, descriptive. supp:tab:retrieve, rank-1 on FaMoS; verifier rigid ICP + Chamfer in mm",
        "reproduction": rep, "icp_completo_rank1": float(icp[0]), "controlli_k10": chk, "ok": bool(ok_chk),
        "fonti": src, "dgcnn_media_3_seeds": dump(mean), **{k: dump(v) for k, v in R.items()},
        "riga_seme_2345_open": line("FORMA-DGCNN-Open s2, cal.", R[m2]), **ei.stamp()})
    (THIS / "rows.tex").write_text("\n".join(tex) + "\n")
    print("\n".join(tex + [line(f"[seed] {k}", v) for k, v in R.items()]), flush=True)
    if not ok_chk:
        raise SystemExit("k = 10 different from the existing tables: rows not to be used")


if __name__ == "__main__":
    main()
