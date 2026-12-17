#!/usr/bin/env python3
"""App. supp:tab:embdim, row "Held-out synthetic" (POST HOC / descriptive): m95 and PR of FORMA-DGCNN-Open (seed 1234)
and k95 on the synthetic held-out set for FORMA-Compact s1, FORMA-Open and FORMA-DGCNN-Open s1. No new embedding.

    v3_work/unified_gt/run.sh experiments/runs/evidence/posthoc/gapfill/embdim/gf_embdim.py     (gf_embdim.sbatch; READS THE GT)

Held-out embeddings and filters as ``emb_dim/ed2.held_basis`` (imported): Compact ``calib_heldout`` without crop, Open
``massive_eval/calib/open.npz`` and DGCNN-Open ``units_audit/dg_heldout.npz`` neutral without crop. m95, PR: ``ed.pca`` and
``ed.spectrum_stats`` of u = Z[:, 1:]. k95: Spearman with SR of d_P truncated to the first m PCA axes of the same held-out set
(``ed.dP_trunc``, grid ``ed.M_GRID``), on the pairs of the calibration rule of the model (same domain,
different identities and labels; Compact: ``fact_calib.calib_one`` and GT ``gt_sr.npz``; Open and DGCNN-Open:
``me_calib.calib`` and SR GT of the held-out set ``heldout.load_heldout``), restricted to the views of the filter above; k95 = the
smallest m from which on rho(m') >= 0.95 rho(full) ("stays above" rule of ``ed.analyze``), plus the first
crossing. Checks before the numbers: m95/PR of Compact and Open = printed (19 / 3.9, 22 / 3.7); c recomputed
on the same pairs = c of the calibration json files (the pairs and the GT are the right ones).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

THIS = Path(__file__).resolve().parent
REPO = THIS.parents[5]
EV = REPO / "experiments/runs/evidence"
for _p in (EV / "posthoc/emb_dim", REPO / "experiments/massive", REPO / "experiments/massive_eval", REPO / "v3_work/trainer/tools"):
    sys.path.insert(0, str(_p))
import ed  # noqa: E402
import ed2  # noqa: E402

PRINTED = {"factorized_s1234": (19, 3.9), "massive_open": (22, 3.7)}
CAL = {"factorized_s1234": None, "massive_open": EV / "massive_eval/calib/open.json",
       ed.DG: REPO / "experiments/runs/massive_release/release_open_dgcnn_geom/dev_eval_native/calib_e230.json"}


def pairs_compact(z) -> tuple:
    import fact_calib as fc
    from common import domain_of
    G, gpos, dpu_gt = fc.gt_sr()
    subj = [str(s) for s in z["subjects"]]
    topo = np.asarray([str(t) for t in z["topologies"]])
    keep = topo != "crop"
    dom = np.asarray([domain_of(s) for s in subj])
    g = np.asarray([gpos[s] for s in subj])
    i, j = np.triu_indices(len(subj), 1)
    k = (dom[i] == dom[j]) & (g[i] != g[j]) & (topo[i] != topo[j])
    ref = fc.calib_one("factorized_s1234", ed.HELD["factorized_s1234"], G, gpos, dpu_gt,
                       want=Path(str(z["checkpoint"])))["c_median"]
    return i[k], j[k], G[g[i[k]], g[j[k]]].astype(np.float64) * dpu_gt, keep, fc.dp_of(Path(str(z["checkpoint"]))), ref


def pairs_open(z, calj: dict) -> tuple:
    import heldout as H
    import sources as S
    rows = H.load_heldout(REPO / "datasets/MASSIVE_HELDOUT", calj["generators"])
    gt = rows["gt"]
    key = np.asarray([str(x) for x in z["key"]])
    dom = np.asarray([str(x) for x in z["domain"]])
    lab = np.asarray([str(x) for x in z["label"]])
    keep = (np.asarray([str(x) for x in z["expr"]]) == "neutral") & (lab != "crop")
    sr = np.stack([gt[k]["sr"] for k in key])
    i, j = np.triu_indices(len(key), 1)
    k = keep[i] & keep[j] & (dom[i] == dom[j]) & (key[i] != key[j]) & (lab[i] != lab[j])
    t = np.linalg.norm(sr[i[k]] - sr[j[k]], axis=1) / float(np.sqrt(S.Unified().A))
    return i[k], j[k], t, keep, float(calj["dp_per_unit"]), float(calj["c_median"])


def main() -> None:
    from scipy.stats import spearmanr
    out = {"label": "POST HOC / descriptive", "grid": list(ed.M_GRID), "models": {}}
    for pre, p in ed2.HELD.items():
        with np.load(p, allow_pickle=True) as z:
            z = {k: z[k] for k in z.files}
        Z = np.asarray(z["Z"], np.float64)
        if pre == "factorized_s1234":
            ia, ib, t, keep, dpu, c_ref = pairs_compact(z)
        else:
            ia, ib, t, keep, dpu, c_ref = pairs_open(z, json.loads(CAL[pre].read_text()))
        st = ed.spectrum_stats(ed.pca(Z[keep][:, 1:])[1])
        m_full = np.linalg.norm(Z[ia, 1:] - Z[ib, 1:], axis=1) * dpu
        c = float(np.median(t) / np.median(m_full))
        sel = keep[ia] & keep[ib]                       # pairs among the views of the PCA (Compact: without crop)
        V = ed.pca(Z[keep][:, 1:])[2]
        dm = ed.dP_trunc(Z, ia[sel], ib[sel], V, ed.M_GRID, dpu)
        cur = {m: float(spearmanr(dm[m], t[sel]).correlation) for m in ed.M_GRID}
        full = float(spearmanr(m_full[sel], t[sel]).correlation)
        ms = list(ed.M_GRID)
        ok = [cur[m] >= 0.95 * full for m in ms]
        reach = ms[max(i for i in range(len(ms)) if not all(ok[i:])) + 1] if not all(ok) else ms[0]
        out["models"][pre] = {"n_views": int(keep.sum()), "n_pairs_calib": int(len(ia)), "n_pairs_k95": int(sel.sum()),
                              "c_recomputed": c, "c_json": c_ref, **st, "rho_full": full, "rho": cur, "k95": reach,
                              "k95_first": min(m for m in ms if cur[m] >= 0.95 * full)}
        print(f"[gf-embdim] {pre}: {out['models'][pre]}", flush=True)
    M = out["models"]
    chk = {pre: {"computed": [M[pre]["m95"], round(M[pre]["PR"], 1)], "printed": list(v)} for pre, v in PRINTED.items()}
    chk.update({f"c|{pre}": {"recomputed": M[pre]["c_recomputed"], "json": M[pre]["c_json"]} for pre in M})
    ok = all(v["computed"] == v["printed"] for k, v in chk.items() if "|" not in k) and \
        all(abs(v["recomputed"] - v["json"]) <= 1e-9 for k, v in chk.items() if "|" in k)
    out["reproduction"] = {**chk, "ok": ok}
    (THIS / "results.json").write_text(json.dumps(out, indent=1) + "\n")
    if not ok:
        raise SystemExit(f"reproduction failed: {chk}")
    C, O, D = (M[k] for k in ("factorized_s1234", "massive_open", ed.DG))
    (THIS / "rows.tex").write_text(
        f"Held-out synthetic & {C['m95']} / {C['PR']:.1f} & {O['m95']} / {O['PR']:.1f} & {D['m95']} / {D['PR']:.1f} & "
        f"{C['k95']} & {O['k95']} & {D['k95']} \\\\\n")
    (THIS / "caption.md").write_text(
        "# Caption (1 sentence) and colored columns\n\nNo column colored by rank.\n\n"
        "On the held-out synthetic faces, $k_{95}$ uses the pairs of each model's calibration rule (same generator, "
        "different identities and labels, no crops; Open models: neutral views) and the PCA basis of the same views.\n")
    print(json.dumps(out["reproduction"], indent=1))


if __name__ == "__main__":
    main()
