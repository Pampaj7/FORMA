#!/usr/bin/env python3
"""Metric axioms on Ava-256 (POST HOC, DESCRIPTIVE; read-only on the frozen inputs): triangle
inequality, symmetry and identity for d_F (calibrated c) and d_P of FORMA-{Compact s1, Full, Open} and for rigid
ICP + Chamfer in mm.

    v3_work/unified_gt/run.sh experiments/metric_axioms/axioms_ava.py      (axioms_ava.sbatch; READS THE FR GT of Ava-256 for the check)

Meshes = the 200 subjects x 6 topologies of ``conf_eval.build_rows`` (``zes.Index``). Distances:
  * FORMA: ``fact_paired.distances`` on the embeddings and with the c of the specs used by ``ma.ava_view`` (Compact s1:
    ``columns.models`` of the frozen test; Full and Open: ``columns.desc_models`` of ``massive_eval/ava256/spec.json``);
    ``form_cal`` = d_F (mm), ``shape`` = d_P (dimensionless), on any ordered pair (i, j);
  * ICP: the matrix of ``fm_eval.geo_columns`` (``zes.facebench_distances`` on the blmm matrices in mm) completed with
    ``<work>/desc/icp_same_mm.npz`` (same topology) as ``fm_eval.geo_columns``. Computed ONCE per pair of
    different subjects (subject a < b, copied in both directions); for the same subject on different topologies in both
    directions (``matrices_same``, files ta->tb and tb->ta); d(a, a) never computed. No ICP recomputed.
Tests:
  * triangle: 10^5 triples of distinct meshes, seed ``SEED``, in two sets (``tutte``: 1,200 meshes; ``nocrop``: 1,000),
    the same triples for all the methods. UNORDERED triple {a, b, c} (the main reading): all three sides,
    v = max over the sides of (side - sum of the other two) / side; ICP symmetrized with the mean of the two directions (min and max
    as sensitivity; for different subjects the two directions are the same copy). Ordered triple (first version,
    labelled): only the side d(a,c), v = (d(a,c) - d(a,b) - d(b,c)) / d(a,c). Violation if v > ``TOL``; share,
    median, p99 and maximum of v on the violating triples; shares among three different identities and with at least one crop;
  * symmetry: |d(a,b) - d(b,a)| / mean of the two directions, median, p99 and maximum; FORMA on all the 719,400 pairs of
    distinct meshes; ICP only on the 3,000 pairs computed in both directions (same subject, different topologies;
    also the 2,000 without crop);
  * identity: max |d(a,a)| (FORMA), share of pairs of distinct meshes with d = 0 and minimum.
Check: Spearman (point) of d_F and of ICP against the FR GT on the nocrop rows of ``build_rows`` = ``rho`` of
``ava256_conf/desc/spearman.csv`` and ``massive_eval/ava256/desc/spearman.csv`` (step ``confirmatory (+inf)``).
Outputs in ``experiments/runs/evidence/posthoc/todo_20261029/``: ``g_axioms.csv``, ``g_controls.json``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
for _p in ("v3_work/trainer/tools", "experiments/baselines_mm", "experiments/ava256", "experiments/zs3dmm", "experiments/mm_agreement"):
    sys.path.insert(0, str(REPO / _p))
EV = REPO / "experiments/runs/evidence"
OUT = EV / "posthoc/todo_20261029"
SEED = 20261029
N_TRI = 100_000
TOL = 1e-9
FORMA = {"factorized_s1234": "Compact s1", "massive_main": "Full", "massive_open": "Open"}
SRC = {"factorized_s1234": EV / "ava256_conf/desc/spearman.csv", "massive_main": EV / "massive_eval/ava256/desc/spearman.csv",
       "massive_open": EV / "massive_eval/ava256/desc/spearman.csv", "icp": EV / "ava256_conf/desc/spearman.csv"}


def triplets(pool: np.ndarray, rng) -> np.ndarray:
    """N_TRI ordered triples of distinct meshes of the pool, uniform."""
    T = pool[rng.integers(0, len(pool), (2 * N_TRI, 3))]
    T = T[(T[:, 0] != T[:, 1]) & (T[:, 0] != T[:, 2]) & (T[:, 1] != T[:, 2])][:N_TRI]
    assert len(T) == N_TRI
    return T


def summary(v: np.ndarray) -> dict:
    return {"mediana": float(np.median(v)), "p99": float(np.percentile(v, 99)), "max": float(v.max())} if len(v) else \
        {"mediana": np.nan, "p99": np.nan, "max": np.nan}


def main() -> None:
    import blmm
    import conf_common as cc
    import conf_eval as ce
    import fact_paired as fp
    from scipy.stats import spearmanr
    import ma
    be = fp.be
    s0, s = cc.load(ma.AVA_SPEC0), cc.load(ma.AVA_SPEC)
    if not all(s0[k] == s[k] for k in ("subjects", "topologies", "gt", "boot_seed", "name")):
        raise SystemExit("descriptive spec different from the test")
    R = ce.build_rows(s, be.zes)
    idx, n = R["idx"], len(R["idx"].keys)
    topo = np.asarray([t for _, t in idx.keys])
    # --- distances
    dist = {}
    models = {"factorized_s1234": s["columns"]["models"]["factorized_s1234"],
              **{m: s["columns"]["desc_models"][m] for m in ("massive_main", "massive_open")}}
    for pre, m in models.items():
        Z, ck = ce.embeddings(cc.rp(m["embeddings"]), idx)
        if ck.resolve() != cc.rp(m["checkpoint"]).resolve():
            raise SystemExit(f"{pre}: embeddings with checkpoint {ck}, expected {m['checkpoint']}")
        if not np.isfinite(Z).all():
            raise SystemExit(f"{pre}: {int((~np.isfinite(Z).all(1)).sum())} non-finite embeddings")
        c = float(m["c"])
        for k, lab in (("form_cal", f"d_F {FORMA[pre]}"), ("shape", f"d_P {FORMA[pre]}")):
            dist[lab] = (lambda i, j, Z=Z, ck=ck, c=c, k=k: fp.distances(Z, i, j, ck, (c, c))[k], pre, k)
    name = blmm.register_spec(s["_path"])
    if s["columns"].get("blmm_root"):
        raise SystemExit("blmm_root in the spec: not expected")
    D = be.zes.facebench_distances(blmm.view_root(name) / "mm", "rigid_icp_chamfer", idx)
    with np.load(cc.work(s) / "desc" / "icp_same_mm.npz") as z:      # as fm_eval.geo_columns
        if [str(x) for x in z["subjects"]] != idx.subjects:
            raise SystemExit("icp_same_mm: different subjects")
        iu, ju = np.asarray(z["iu"]), np.asarray(z["ju"])
        for k, t in enumerate(str(x) for x in z["topologies"]):
            r = idx.rows(t)
            D[r[iu], r[ju]] = D[r[ju], r[iu]] = np.asarray(z["values_rigid_icp_chamfer"])[k]
    dist["ICP rigid, mm"] = (lambda i, j: D[i, j], "icp", "mm")
    off = ~np.eye(n, dtype=bool)
    ctrl = {"stamp": ma.stamp(), "mesh": n, "icp_coppie_ordered_finite": int(np.isfinite(D[off]).sum()),
            "icp_coppie_ordered_distinte": int(off.sum()), "icp_diagonale_finita": int(np.isfinite(np.diag(D)).sum())}
    # --- check: Spearman on the nocrop rows against the sources
    G = ce.gt_columns(s, R, be.zsum)["fr"]
    rows = np.flatnonzero((R["ta"] != "crop") & (R["tb"] != "crop") & np.isfinite(G))
    ia, ib = R["ia"][rows], R["ib"][rows]
    sp = {}
    for lab, (f, pre, k) in dist.items():
        if k == "shape":
            continue
        col = "mm_rigid_icp_chamfer" if pre == "icp" else f"{pre}|form_cal"
        q = pd.read_csv(SRC[pre])
        q = q[(q["gt"] == "fr") & (q["insieme_righe"] == "nocrop") & (q["passo"] == "confirmatory (+inf)") &
              (q["colonna"] == col)]
        x = f(ia, ib)
        rho = float(spearmanr(np.where(np.isfinite(x), x, np.inf), G[rows]).correlation)
        sp[lab] = {"rho": rho, "fonte": float(q["rho"].iloc[0]), "righe": int(len(rows)),
                   "abs": abs(rho - float(q["rho"].iloc[0])), "non_finite": int((~np.isfinite(x)).sum())}
    ctrl["spearman_vs_fonti"] = sp
    # --- tests
    rng = np.random.default_rng(SEED)
    pools = {"tutte": np.arange(n), "nocrop": np.flatnonzero(topo != "crop")}
    T = {k: triplets(p, rng) for k, p in pools.items()}
    a, b = np.triu_indices(n, 1)
    same = [(idx.rows(t1), idx.rows(t2)) for x, t1 in enumerate(blmm.TOPOLOGIES) for t2 in blmm.TOPOLOGIES[x + 1:]]
    sa = np.concatenate([r1 for r1, _ in same])                       # same subject, different topologies
    sb = np.concatenate([r2 for _, r2 in same])
    subj = np.asarray([x for x, _ in idx.keys])
    # symmetrized ICP (one direction for different subjects, two for the same subject): mean, and min and max as sensitivity
    for k, g in (("media", lambda x, y: (x + y) / 2), ("min", np.minimum), ("max", np.maximum)):
        dist[f"ICP rigid, mm, simmetrizzato {k}"] = (lambda i, j, g=g: g(D[i, j], D[j, i]), "icp_sym", "mm")
    out = []
    for lab, (f, pre, _) in dist.items():
        unit = "dimensionless" if lab.startswith("d_P") else "mm"
        constr = lab.startswith("d_P")                    # scaled Euclidean norm: triangle holds by construction
        for ins, t in T.items():
            if pre != "icp_sym":                          # ordered triple: only the side d(a,c) (first version)
                dac, dab, dbc = f(t[:, 0], t[:, 2]), f(t[:, 0], t[:, 1]), f(t[:, 1], t[:, 2])
                ok = np.isfinite(dac) & np.isfinite(dab) & np.isfinite(dbc) & (dac > 0)
                v = (dac[ok] - dab[ok] - dbc[ok]) / dac[ok]
                bad = v > TOL
                out.append({"metodo": lab, "unita": unit, "prova": "triangle, ordered triple (side d(a,c))",
                            "insieme": ins, "n": int(ok.sum()), "n_excluded": int((~ok).sum()), "quota": float(bad.mean()),
                            "n_violazioni": int(bad.sum()), "n_v_pos": int((v > 0).sum()), **summary(v[bad]),
                            "per_costruzione": constr,
                            "note": "v = (d(a,c) - d(a,b) - d(b,c)) / d(a,c) on the triples with v > TOL"})
            if pre == "icp":                              # not symmetric: the unordered triple only symmetrized
                continue
            # unordered triple {a, b, c}: all three sides, v = max over the sides of (side - sum of the others) / side
            L = np.stack([f(t[:, 1], t[:, 2]), f(t[:, 0], t[:, 2]), f(t[:, 0], t[:, 1])], 1)
            ok = np.isfinite(L).all(1) & (L > 0).all(1)
            v = ((2 * L - L.sum(1, keepdims=True)) / L).max(1)
            bad = ok & (v > TOL)
            three = (subj[t[:, 0]] != subj[t[:, 1]]) & (subj[t[:, 0]] != subj[t[:, 2]]) & (subj[t[:, 1]] != subj[t[:, 2]])
            crop = (topo[t] == "crop").any(1)
            out.append({"metodo": lab, "unita": unit, "prova": "triangle, unordered triple (three sides)", "insieme": ins,
                        "n": int(ok.sum()), "n_excluded": int((~ok).sum()), "quota": float(bad[ok].mean()),
                        "n_violazioni": int(bad.sum()), "n_v_pos": int((ok & (v > 0)).sum()), **summary(v[bad]),
                        "per_costruzione": constr,
                        "n_tre_identita": int((ok & three).sum()), "quota_tre_identita": float(bad[ok & three].mean()),
                        "n_identita_ripetuta": int((ok & ~three).sum()),
                        "quota_identita_ripetuta": float(bad[ok & ~three].mean()) if (ok & ~three).any() else np.nan,
                        "n_con_crop": int((ok & crop).sum()),
                        "quota_con_crop": float(bad[ok & crop].mean()) if (ok & crop).any() else np.nan,
                        "quota_violazioni_fra_tre_identita": float(three[bad].mean()) if bad.any() else np.nan,
                        "quota_violazioni_con_crop": float(crop[bad].mean()) if bad.any() else np.nan,
                        "note": "v = max over the three sides of (side - sum of the other two) / side; quota_tre_identita = "
                                "violations among the triples of three different identities; quota_violazioni_* = composition "
                                "of the violating triples"})
        if pre == "icp_sym":
            print(f"[axioms] {lab}: done", flush=True)
            continue
        nc = (topo[sa] != "crop") & (topo[sb] != "crop")
        sets = {"same subject, different topologies": (sa, sb), "same subject, different topologies, nocrop": (sa[nc], sb[nc])} \
            if pre == "icp" else {"all distinct pairs": (a, b)}
        for ins, (i, j) in sets.items():
            fw, bw = f(i, j), f(j, i)
            ok = np.isfinite(fw) & np.isfinite(bw)
            r = np.abs(fw[ok] - bw[ok]) / ((fw[ok] + bw[ok]) / 2)
            out.append({"metodo": lab, "unita": unit, "prova": "symmetry", "insieme": ins, "n": int(ok.sum()),
                        "n_excluded": int((~ok).sum()), "quota": float((r > 0).mean()), **summary(r),
                        "max_abs": float(np.abs(fw[ok] - bw[ok]).max()),
                        "mediana_abs": float(np.median(np.abs(fw[ok] - bw[ok]))),
                        "mediana_d": float(np.median((fw[ok] + bw[ok]) / 2)), "per_costruzione": pre != "icp",
                        "mediana_d_identita_different": float(np.nanmedian(D[a, b][subj[a] != subj[b]])) if pre == "icp" else np.nan,
                        "note": "|d(a,b) - d(b,a)| / mean of the two directions; quota = pairs with difference > 0; ICP: measurable "
                                "only on the same identity and different topologies"})
        dd = f(np.arange(n), np.arange(n))
        x = f(a, b) if pre != "icp" else D[off]
        x = x[np.isfinite(x)]
        out.append({"metodo": lab, "unita": unit, "prova": "identita'", "insieme": "all distinct pairs", "n": int(len(x)),
                    "quota": float((x == 0).mean()), "n_violazioni": int((x == 0).sum()), "min": float(x.min()),
                    "max_abs_daa": float(np.nanmax(np.abs(dd))) if np.isfinite(dd).any() else np.nan,
                    "n_daa_finite": int(np.isfinite(dd).sum()), "per_costruzione": pre != "icp",
                    "note": "quota = pairs of distinct meshes with d = 0; max_abs_daa = max |d(a,a)| (ICP: never computed)"})
        print(f"[axioms] {lab}: done", flush=True)
    # d_F is not a metric by construction: counterexample with the formula of fact_paired.distances (c = 1)
    S, z = np.array([1.0, 0.01, 1.0]), np.array([0.0, 1.5, 3.0])
    dF = lambda i, j: float(np.sqrt((S[i] - S[j]) ** 2 + S[i] * S[j] * (z[i] - z[j]) ** 2))
    ce_ = {"S": S.tolist(), "z": z.tolist(), "c": 1.0, "d_ac": dF(0, 2), "d_ab_piu_d_bc": dF(0, 1) + dF(1, 2)}
    assert ce_["d_ac"] > ce_["d_ab_piu_d_bc"], ce_
    ctrl["controesempio_dF"] = ce_
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(out).to_csv(OUT / "g_axioms.csv", index=False)
    ctrl.update(seme=SEED, n_terne=N_TRI, tol=TOL, terne_distinte={k: int(len(np.unique(t, axis=0))) for k, t in T.items()})
    (OUT / "g_controls.json").write_text(json.dumps(ctrl, indent=1, default=str) + "\n")
    print(f"[axioms] {json.dumps(ctrl, default=str)}", flush=True)
    if max(x["abs"] for x in sp.values()) > 1e-9:
        raise SystemExit("[axioms] Spearman different from the sources (g_controls.json)")


if __name__ == "__main__":
    main()
