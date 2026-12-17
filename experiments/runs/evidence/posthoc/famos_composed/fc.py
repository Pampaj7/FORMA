#!/usr/bin/env python3
"""FaMoS, recognition: direct against composed reading (size + k shape) for the GNM fit, the FLAME 2023 fit and rigid ICP.
POST HOC, descriptive (request of the authors of 5/11/2026, answer to the circularity objection). Protocol of
``tab:famos_size``: 15 subjects, 150 scans, 11,175 pairs; rank-1, mAP (``ei.retrieval``), verification AUC (weights
of ``ei.evaluate``); 1000 replicates per subject, seed 1234 (``famos_eval.bootstrap_counts``, the existing rows);
Delta = composed - direct, paired replicate by replicate.

    v3_work/unified_gt/run.sh -u experiments/runs/evidence/posthoc/famos_composed/fc.py        (fc.sbatch: CPU node)

No new fit and no new registration; imported without changes ``rv_ext`` (paths, ``ei``), ``rv.load``,
``ma_fits.canonical``, ``ma.comp_rows``, ``fact_paired.calibration_bl``. Readings (the same as ``supp:tab:compmech``):
  * fits (vB, free expression, ``datasets/FAMOS/external_id/eval/fits/<m>.npz`` of ``rv_ext.py fits``): direct = FR
    between the canonical identity meshes, composed = sqrt(dS^2 + S_i S_j (k d_P)^2) with the k_canonica of
    ``posthoc/mm_agreement/fits/k.json`` (``ma_fits.canonical``: "fr" and "comp");
  * rigid ICP: direct = ICP + Chamfer in mm (``icp|mm``), composed = ``ma.comp_rows`` (S = centroid size of the patch,
    ``ei.scalars``; d = ICP cs (``icp|cs``) / CS_ref of the famos domain; k = icp_cs of ``factorized_calibration_bl.csv``).
No k recalibrated on FaMoS.

Order: (0) reproduction of the cells already printed (ICP mm and cs from ``external_famos_id/metrics.csv``, composed fits from
``posthoc/retrieve_ext/metrics.csv``, value and CI; strings of the draft; k of compmech); if they do not match, no rows.
(1) metrics and Delta. Outputs here: ``results.json``, ``rows.tex``.
"""

from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

THIS = Path(__file__).resolve().parent
REPO = THIS.parents[4]
sys.path.insert(0, str(REPO / "experiments/retrieve_verify"))
import rv_ext as rx  # noqa: E402  (read only; puts ei, fact_paired, mm_agreement on the path)

ei = rx.ei
EV = REPO / "experiments/runs/evidence"
METS = ("AUC", "rank1", "mAP")                            # order of the columns of rows.tex
LAB = {"gnm": "GNM fit$^\\dagger$", "flame2023": "FLAME 2023 fit$^\\dagger$", "icp": "Rigid ICP"}
# cells printed in the draft (tab:famos_size, tab:retrieve / supp:tab:retrieve_ext, supp:tab:compmech): point [CI]
PRINTED = {("icp", "diretta", "AUC"): "0.895", ("icp", "diretta", "rank1"): "0.947 [0.913, 0.980]",
           ("icp", "diretta", "mAP"): "0.822 [0.773, 0.873]",
           ("gnm", "composta", "rank1"): "0.960 [0.933, 0.987]", ("gnm", "composta", "mAP"): "0.840 [0.770, 0.896]",
           ("flame2023", "composta", "rank1"): "0.927 [0.880, 0.967]",
           ("flame2023", "composta", "mAP"): "0.771 [0.694, 0.836]"}
PRINTED_K = {"gnm": "1.569", "flame2023": "1.513", "icp": "1.708"}
TOL = 1e-12


def ci(x: np.ndarray) -> tuple:
    return tuple(float(v) for v in np.percentile(x[1:], [2.5, 97.5]))


def f3(v: float, sign: bool = False) -> str:
    """Format of tab:famos_size: point with sign, ends without '+', minus as $-$, zero without sign."""
    s = f"{v:+.3f}" if sign else f"{v:.3f}"
    if float(s) == 0:
        s = "0.000"
    return s.replace("-", "$-$")


def main() -> None:
    if not os.environ.get("SLURM_JOB_ID"):
        raise SystemExit("only in Slurm (real data)")
    import rv
    import famos_eval as fe
    import fact_paired as fp
    import blmm
    import ma
    import ma_fits as mf                                   # puts v3_work/canonical_gt on the path
    import cgt
    D, subj, failed = rv.load()                            # icp|mm (the matrices of rv)
    ei.COLUMNS = [("icp|cs", "ICP + Chamfer cs", "ICP", False)]
    cs_cols, it, failed_cs = ei.load_columns(rx.S)
    names = [p.stem for _, _, p in it]
    n, ns = len(subj), len(set(subj))
    iu, ju = ei.pairs(n)
    gen = subj[iu] == subj[ju]
    counts = np.concatenate([np.ones((1, ns), np.int64), fe.bootstrap_counts(ns, ei.N_BOOT, ei.BOOT_SEED)])
    wq = counts[:, subj].astype(np.float64)
    wp = [np.where(gen, c[subj[iu]], c[subj[iu]] * c[subj[ju]]).astype(np.float64) for c in counts]   # ei.evaluate

    def metrics(M: np.ndarray) -> dict:
        if not np.isfinite(M[iu, ju]).all():
            raise SystemExit("non-finite distances")
        r1, ap = ei.retrieval(M, subj)
        d = M[iu, ju]
        return {"rank1": (wq @ r1) / wq.sum(1), "mAP": (wq @ ap) / wq.sum(1),
                "AUC": np.asarray([fe.weighted_auc(-d, gen, w) for w in wp])}

    # columns: (method, reading) -> n x n matrix
    C, K, ck = {}, {}, {"rv_load_non_finite": failed, "icp_cs_non_finite": failed_cs}
    C[("icp", "diretta")] = D["icp|mm"]
    C[("icp", "cs")] = rx.sym(cs_cols["icp|cs"], iu, ju, n)
    sc = ei.scalars(rx.S)
    S_est = np.asarray([sc[blmm.rel(p)]["cs"] for _, _, p in it])
    cs_ref = float(blmm.params()["domains"]["famos"]["cs_ref"])
    ck["cs_ref_vs_controllo_icp"] = abs(cs_ref - json.loads((ei.EVID / "controls" / "icp.json").read_text())["cs_ref_mm"])
    K["icp"] = fp.calibration_bl()["icp_cs"]
    C[("icp", "composta")] = rx.sym(ma.comp_rows(S_est[iu], S_est[ju], cs_cols["icp|cs"], K["icp"], cs_ref), iu, ju, n)
    kc = json.loads(rx.KJSON.read_text())
    cn = cgt.Canon()
    for m in rx.FITS:
        p = ei.DATA / rx.S / "fits" / f"{m}.npz"
        with np.load(p) as z:
            if list(z["names"].astype(str)) != names:
                raise SystemExit(f"{p}: fits with different meshes")
            beta, used = np.asarray(z["vb_beta"], np.float64), np.asarray(z["region_vertices"])
        K[m] = kc[m]["k_canonica"]
        can = mf.canonical(cn, mf.full_model(m), beta, used, K[m])
        C[(m, "diretta")], C[(m, "composta")] = can["fr"], can["comp"]
        ck[f"canonica|{m}"] = {**can["ctrl"], "mesh_senza_fit": int((~np.isfinite(beta).all(1)).sum())}
    R = {k: metrics(M) for k, M in C.items()}

    # (0) reproduction
    rep = {}
    pubs = [(EV / "external_famos_id/metrics.csv", "colonna", "metrica",
             {("icp|mm", met): ("icp", "diretta", met) for met in METS} |
             {("icp|cs", met): ("icp", "cs", met) for met in METS})]
    pubs.append((EV / "posthoc/retrieve_ext/metrics.csv", "shortlist", "metrica",
                 {(m, met): (m, "composta", met) for m in rx.FITS for met in ("rank1", "mAP")}))
    for path, kcol, mcol, cells in pubs:
        with open(path, newline="") as fh:
            pub = {(r[kcol], r[mcol]): (i, r) for i, r in enumerate(csv.DictReader(fh), 2)   # retrieve_ext: FaMoS, da sola
                   if r.get("dataset", "famos") == "famos" and r.get("ruolo", "solo") == "solo"}
        for pk, rk in cells.items():
            i, r = pub[pk]
            x = R[rk[:2]][rk[2]]
            rep["|".join(rk)] = {"fonte": f"{path.relative_to(REPO)}:{i}", "valore": float(r["valore"]),
                                 "max_abs": max(abs(float(x[0]) - float(r["valore"])),
                                                *(abs(a - float(b)) for a, b in zip(ci(x), (r["ic_lo"], r["ic_hi"]))))}
    strs = {}
    for (m, rd, met), want in PRINTED.items():
        x = R[(m, rd)][met]
        got = f"{x[0]:.3f}" if " " not in want else "%.3f [%.3f, %.3f]" % (x[0], *ci(x))
        strs["|".join((m, rd, met))] = {"stampata": want, "rifatta": got, "uguale": got == want}
    for m, want in PRINTED_K.items():
        strs[f"k|{m}"] = {"stampata": want, "rifatta": f"{K[m]:.3f}", "uguale": f"{K[m]:.3f}" == want}
    ok_rep = all(v["max_abs"] <= TOL for v in rep.values()) and all(v["uguale"] for v in strs.values()) \
        and ck["cs_ref_vs_controllo_icp"] <= TOL
    print(f"[fc] reproduction: ok={ok_rep}; {json.dumps(rep)}; {json.dumps(strs)}", flush=True)

    # (1) metrics and paired Delta
    out, tex = {}, []
    for m in ("gnm", "flame2023", "icp"):
        o = {"k": K[m]}
        for rd in ("diretta", "composta"):
            o[rd] = {met: {"valore": float(R[(m, rd)][met][0]), "ic": list(ci(R[(m, rd)][met]))} for met in METS}
        dl = {met: R[(m, "composta")][met] - R[(m, "diretta")][met] for met in METS}
        o["delta_composta_meno_diretta"] = {met: {"valore": float(x[0]), "ic": list(ci(x)),
                                                  "quota_replicates_le_0": float((x[1:] <= 0).mean())} for met, x in dl.items()}
        out[m] = o
        tex.append(f"{LAB[m]}, direct & " + " & ".join(f"{f3(R[(m, 'diretta')][met][0])} & --" for met in METS) + " \\\\")
        tex.append(f"\\quad composed, $k{{=}}{K[m]:.3f}$ & " + " & ".join(
            f"{f3(R[(m, 'composta')][met][0])} & \\ci{{{f3(dl[met][0], True)}}}{{{f3(ci(dl[met])[0])}}}{{{f3(ci(dl[met])[1])}}}"
            for met in METS) + " \\\\")
    ei.atomic_json(THIS / "results.json", {
        "note": ("POST HOC, descriptive. FaMoS (15 subjects, 150 scans, 11,175 pairs): direct reading against "
                 "composed with the k of compmech (no recalibration on FaMoS). Delta = composed - direct, "
                 f"{ei.N_BOOT} replicates per subject, seed {ei.BOOT_SEED}, 95% percentile CI."),
        "columns_rows_tex": "method & AUC & Delta AUC & rank-1 & Delta rank-1 & mAP & Delta mAP",
        "reproduction": {"celle": rep, "stringhe": strs, "ok": bool(ok_rep)},
        "controlli": ck, "cs_ref_mm": cs_ref, "risultati": out if ok_rep else None, **ei.stamp()})
    if not ok_rep:
        raise SystemExit("[fc] reproduction NOT passed: no new rows (results.json)")
    (THIS / "rows.tex").write_text("\n".join(tex) + "\n")
    print("\n".join(tex), flush=True)


if __name__ == "__main__":
    main()
