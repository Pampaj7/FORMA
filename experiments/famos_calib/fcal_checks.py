#!/usr/bin/env python3
"""Checks of the internal review on the LDA calibration of ``fcal.py`` (chosen configuration: lam 0.01, k 16). POST HOC and
DESCRIPTIVE, after the results; no choice changes.

    v3_work/unified_gt/run.sh experiments/famos_calib/fcal_checks.py        (fcal.sbatch, FC_STEP=checks)

1. **Disjoint sequences** (leave-sequences-out): for each of the C(10, 5) = 252 splits of the 10 sequences into A and B,
   LDA estimated on the sequences A of the calibration only, evaluated on the test scans of the sequences B only
   (75 scans); at equal samples, the same LDA estimated on the sequences B (shared sequences). Next to it uncalibrated
   d_F, ICP mm and NoW metrical (default) on the same 75 scans. Bonus of the shared sequences = shared - disjoint.
2. **Bootstrap of the calibration subjects**: 200 replicates of the 73 subjects with replacement (copies = distinct
   identities), seed 1; test AUC and rank-1.
3. **Permuted labels**: LDA estimated with the calibration identities permuted (3 permutations).
4. **Near duplicates**: in the LDA space, distance between the per-subject means; nearest neighbour calibration ->
   calibration against test -> calibration (a test subject almost equal to a calibration one would lie far
   below the typical distance between calibration people).

Metrics on a subset of scans: AUC with weights 1 (``famos_eval.weighted_auc``) and mean rank-1
(``ei.retrieval``) with gallery = the other scans of the subset; no bootstrap of the test subjects.
Outputs: ``experiments/runs/evidence/famos_calib/controlli_audit.json`` and ``controlli_audit_lso.csv``.
"""

from __future__ import annotations

import csv
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fcal  # noqa: E402
import ei  # noqa: E402

LAM, K = 0.01, 16
N_BOOT, BOOT_SEED, N_PERM = 200, 1, 3


def main() -> None:
    import famos_eval as fe
    t0 = time.time()
    it = ei.items("eval")
    n = len(it)
    iu, ju = ei.pairs(n)
    tsub = np.asarray([x for x, _, _ in it])
    tseq = np.asarray([t for _, t, _ in it])
    subj = np.unique(tsub, return_inverse=True)[1]
    cols, _, _ = ei.load_columns("eval")
    ci = fcal.items()
    vc = np.asarray([v for v, _, _ in ci])
    sc = np.asarray([t for _, t, _ in ci])
    y = np.unique(vc, return_inverse=True)[1]
    if set(tsub) & set(vc):
        raise SystemExit("test subjects in the calibration")
    seqs = sorted(set(sc))
    if seqs != sorted(set(tseq)):
        raise SystemExit("calibration sequences different from the test ones")

    def met(x, m):
        """(AUC, rank-1) on the scans of the mask m; x = distances on all the pairs."""
        idx = np.flatnonzero(m)
        D = np.zeros((n, n))
        D[iu, ju] = D[ju, iu] = x
        Ds, s = D[np.ix_(idx, idx)], subj[idx]
        a, b = np.triu_indices(len(idx), 1)
        auc = fe.weighted_auc(-Ds[a, b], s[a] == s[b], np.ones(len(a)))
        return float(auc), float(ei.retrieval(Ds, s)[0].mean())

    ALL = np.ones(n, bool)
    out, rows = {}, []
    for m in ei.CKPT:
        with np.load(fcal.CAL / "emb" / f"{m}.npz") as z:
            if list(z["names"].astype(str)) != [p.stem for _, _, p in ci]:
                raise SystemExit(f"{m}: calibration latents with different meshes")
            Uc = np.asarray(z["Z"], np.float64)[:, 1:]
        with np.load(ei.DATA / "eval" / "emb" / f"{m}.npz") as z:
            Ut = np.asarray(z["Z"], np.float64)[:, 1:]

        def lda(U, yy):
            return fcal.pdist_u(Ut, fcal.fit(U, yy, "lda", LAM, K), iu, ju)

        ref = {"LDA": met(lda(Uc, y), ALL), "dF": met(cols[f"{m}|form"], ALL), "ICP": met(cols["icp|mm"], ALL),
               "NoW": met(cols["now_metrical|mm"], ALL)}
        # 1. disjoint sequences against shared sequences, at equal samples
        o = []
        for A in itertools.combinations(seqs, 5):
            B = [q for q in seqs if q not in A]
            mA, mB, tB = np.isin(sc, A), np.isin(sc, B), np.isin(tseq, B)
            r = {"modello": m, "A": "+".join(A), "B": "+".join(B)}
            for lab, x in (("LDA_disjoint", lda(Uc[mA], y[mA])), ("LDA_common", lda(Uc[mB], y[mB])),
                           ("dF", cols[f"{m}|form"]), ("ICP", cols["icp|mm"]), ("NoW", cols["now_metrical|mm"])):
                r[f"{lab}_AUC"], r[f"{lab}_rank1"] = met(x, tB)
            o.append(r)
        rows += o
        g = {k: np.asarray([r[k] for r in o]) for k in o[0] if k.endswith(("_AUC", "_rank1"))}
        prem = g["LDA_common_AUC"] - g["LDA_disjoint_AUC"]
        vs_now = g["LDA_disjoint_AUC"] - g["NoW_AUC"]
        vs_icp = g["LDA_disjoint_AUC"] - g["ICP_AUC"]
        q = lambda x: {"mediana": float(np.median(x)), "min": float(x.min()), "max": float(x.max())}  # noqa: E731
        lso = {k: q(v) for k, v in g.items()}
        lso.update({"bonus_sequences_common_AUC": q(prem),
                    "disjoint_meno_NoW_AUC": {**q(vs_now), "quota_sopra_0": float((vs_now > 0).mean())},
                    "disjoint_meno_ICP_AUC": {**q(vs_icp), "quota_sopra_0": float((vs_icp > 0).mean())},
                    "divisioni": len(o)})
        # 2. bootstrap of the calibration subjects
        rng = np.random.default_rng(BOOT_SEED)
        C = int(y.max()) + 1
        bs = []
        for _ in range(N_BOOT):
            pick = rng.integers(0, C, C)
            sel = np.concatenate([np.flatnonzero(y == c) for c in pick])
            yy = np.concatenate([np.full(int((y == c).sum()), k) for k, c in enumerate(pick)])
            bs.append(met(lda(Uc[sel], yy), ALL))
        bs = np.asarray(bs)
        boot = {"AUC_2.5_50_97.5": np.percentile(bs[:, 0], [2.5, 50, 97.5]).tolist(),
                "rank1_2.5_50_97.5": np.percentile(bs[:, 1], [2.5, 50, 97.5]).tolist(),
                "quota_AUC_<=_NoW": float((bs[:, 0] <= ref["NoW"][0]).mean()), "replicates": N_BOOT, "seme": BOOT_SEED}
        # 3. permuted labels (after the bootstrap, same generator)
        perm = [met(lda(Uc, rng.permutation(y)), ALL) for _ in range(N_PERM)]
        # 4. near duplicates in the LDA space
        P = fcal.fit(Uc, y, "lda", LAM, K)
        Mc = np.stack([(Uc @ P)[y == c].mean(0) for c in range(C)])
        Mt = np.stack([(Ut @ P)[subj == s].mean(0) for s in range(subj.max() + 1)])
        dcc = np.linalg.norm(Mc[:, None] - Mc[None], axis=2)
        np.fill_diagonal(dcc, np.inf)
        dtc = np.linalg.norm(Mt[:, None] - Mc[None], axis=2)
        nn = {"calib_calib_min": float(dcc.min(1).min()), "calib_calib_mediana": float(np.median(dcc.min(1))),
              "test_calib_min": float(dtc.min(1).min()), "test_calib_mediana": float(np.median(dtc.min(1)))}
        out[m] = {"riferimento_tutte_le_150": ref, "sequences_disjoint": lso, "bootstrap_calibration": boot,
                  "labels_permutate": perm, "near_piu_prossimo": nn}
        print(f"[fcal-checks] {m}: {json.dumps(out[m])}", flush=True)
    with open(fcal.EVID / "controlli_audit_lso.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    ei.atomic_json(fcal.EVID / "controlli_audit.json", {**out, "lam": LAM, "k": K, "seconds": time.time() - t0,
                                                         **ei.stamp()})
    print(f"[fcal-checks] done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
