#!/usr/bin/env python3
"""Metrics of the cross-template benchmark (PLAN.md sect. 4, 6, 7). READS THE GTs.

    v3_work/unified_gt/run.sh experiments/cross_template/ct_eval.py --sources hifi3d,facescape,faceverse --workers 32
    v3_work/unified_gt/run.sh experiments/cross_template/ct_eval.py --selftest

Per source and variant (``common`` = common support, MAIN; ``full`` = whole patch; PLAN E2c): meshes with
embeddings and with the main baselines (ICP, NICP on template), sha1 checked; EXCLUDED the transfers beyond the
amended threshold (E4, ``transfers.csv``); sensitivity analysis without exclusions on the common variant. GT: FR (mm) and SR
(Procrustes distance) of ``datasets/CANONICAL_GT/eval/<set>_{fr,sr}.npz`` per subject, from the original geometry;
check: FR and SR recomputed with ``train_fr_sr.factor`` on the native points of the evaluated subjects.

Readings (``readings``): for every encoder ``|dF`` (calibrated d_F, c of the model: declared for FR) and ``|dP`` (d_P:
declared for SR); ``icp`` (mean of the two directions, E1), ``nicp_template`` (declared for FR and SR); ``icp_ordered``
(ordered rows, like the benchmark); ``now`` (metrical NoW) only on its rows. Rows = unordered pairs of meshes
(a < b). Sets: ``same_native``, ``same_transfer`` (same non-native template, ``<native>_nicp`` included),
``cross``, ``cross_native``, ``cross_unseen:<model>`` and ``same_transfer_unseen:<model>`` (templates not seen by the
model, E3), ``pair:<A>|<B>``. Paired deltas: cross - same_native, cross - same_transfer, cross_unseen -
same_transfer_unseen (rule E6), pair(A, B) - 1/2 [pair(A, A) + pair(B, B)] (E2b). Post hoc secondary ones (after the
results, internal review): S1 ``cross_unseen_transf:<model>`` - same_transfer_unseen (no native side) and
S3 ``S3_cross`` - ``S3_same_transfer`` (only templates not seen by any encoder, same rows for all).

Bootstrap over identities (1,000 replicates + point, ``default_rng(seed)`` on the sorted subjects, seeds of the views of
fm_eval): Spearman weighted c_i c_j (mean ranks of the repeated rows and Pearson, like ``fm_eval._rep``, here in exact
weighted form: ``wspearman``), paired deltas on the same replicates. Invariance per ORDERED pair of templates (A
query, B gallery) on the identities present in both: AUC (genuine < impostor, ties 1/2; weights c_i and c_i c_j),
rank-1 (fixed gallery = all the identities of the block; the replicates weight the queries), ratio of the weighted medians genuine / impostor, medians in mm;
aggregates per replicate: all pairs, native query, transferred only, blocks not seen by the model, native
floor against ``<native>_nicp``.

Outputs in ``experiments/runs/evidence/cross_template/``: ``spearman.csv``, ``deltas.csv``, ``invariance.csv``,
``controls.json``; ``ct_report.py`` writes results.md.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time

import numpy as np
import pandas as pd

import ct_common as K

N_BOOT = 1000
GT_DIR = K.REPO / "datasets/CANONICAL_GT/eval"
ENC = ("compact_s1234", "compact_s2345", "full", "open")
GEOM = ("icp", "nicp_template")
DECLARED = {"dF": ("fr",), "dP": ("sr",), "icp": ("fr", "sr"), "icp_ordered": ("fr", "sr"), "nicp_template": ("fr", "sr"), "now": ("fr", "sr")}
_J: dict = {}


# ------------------------------------------------------------------------------------------- statistics

def wrank(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Mean ranks (1-based) of x with every value repeated w times: = rankdata(np.repeat(x, w)) per value."""
    o = np.argsort(x, kind="stable")
    u, inv = np.unique(x[o], return_inverse=True)
    gw = np.bincount(inv, weights=w[o], minlength=len(u))
    mid = np.cumsum(gw) - gw + (gw + 1.0) / 2.0
    r = np.empty(len(x))
    r[o] = mid[inv]
    return r


def wpearson(a: np.ndarray, b: np.ndarray, w: np.ndarray) -> float:
    W = w.sum()
    a, b = a - (w @ a) / W, b - (w @ b) / W
    den = np.sqrt((w @ (a * a)) * (w @ (b * b)))
    return float((w @ (a * b)) / den) if den > 0 else float("nan")


def wspearman(x: np.ndarray, g: np.ndarray, w: np.ndarray) -> float:
    k = w > 0
    if k.sum() < 3:
        return float("nan")
    x, g, w = x[k], g[k], w[k].astype(np.float64)
    return wpearson(wrank(x, w), wrank(g, w), w)


def wmedian(x: np.ndarray, w: np.ndarray) -> float:
    k = w > 0
    o = np.argsort(x[k])
    cw = np.cumsum(w[k][o])
    return float(x[k][o][np.searchsorted(cw, 0.5 * cw[-1])])


def ci(v: np.ndarray) -> tuple[float, float]:
    b = v[1:][np.isfinite(v[1:])]
    return tuple(np.percentile(b, [2.5, 97.5])) if len(b) else (np.nan, np.nan)


def counts(n: int, seed: int) -> np.ndarray:
    """(1 + N_BOOT, n): point (all 1) and replicates over identities."""
    rng = np.random.default_rng(seed)
    return np.vstack([np.ones(n, np.int64)] + [np.bincount(rng.integers(0, n, size=n), minlength=n)
                                                for _ in range(N_BOOT)])


# --------------------------------------------------------------------------------------------- data

def load_gt(gtset: str, sids: list[str]) -> dict:
    out = {}
    for g, key in (("fr", "mm_per_unit"), ("sr", "dP_per_unit")):
        unit = json.loads((GT_DIR / f"{gtset}_{g}.json").read_text())[key]
        with np.load(GT_DIR / f"{gtset}_{g}.npz") as z:
            pos = {str(s).split("_GTready")[0]: k for k, s in enumerate(z["names"])}
            ii = np.asarray([pos[s] for s in sids])
            out[g] = z["D_orig"].astype(np.float64)[np.ix_(ii, ii)] * float(unit)
    return out


def gt_control(source: str, sids: list[str], gt: dict) -> dict:
    """FR and SR recomputed (train_fr_sr.factor on the native points of the view) against the files, on the evaluated subjects."""
    import cgt
    import train_fr_sr as tfs
    cn = cgt.Canon()
    nat = cgt.native_points(K.SOURCES[source][2], cn)
    pos = {s: k for k, s in enumerate(nat["ids"])}
    ii = np.asarray([pos[s] for s in sids])
    F = tfs.factor(cn, nat["domain"], nat["P"][ii])
    out = {}
    for g, key in (("fr", "A"), ("sr", "Z")):
        X = F[key].astype(np.float64)
        G = (X ** 2).sum(1)[:, None] + (X ** 2).sum(1)[None, :] - 2.0 * X @ X.T
        D = np.sqrt(np.clip(G, 0.0, None) / cn.sp.A)
        np.fill_diagonal(D, 0.0)
        out[f"{g}_max_abs"] = float(np.abs(0.5 * (D + D.T) - gt[g]).max())
        out[f"{g}_median"] = float(np.median(gt[g][np.triu_indices(len(sids), 1)]))
    return out


def readings(source: str, variant: str, names: list[str]) -> tuple[dict, dict]:
    """({reading: D (n, n)}, {reading: ordered E}) on the order of ``names``; the sha1 of the meshes must match."""
    from ct_embed import calibrations
    cal = calibrations()
    hashes = {n: K.mesh_hash(K.mesh_dir(source, variant) / f"{n}.npz") for n in names}
    out, ordered = {}, {}
    with np.load(K.DATA / "embeddings" / f"{source}_{variant}.npz") as z:
        pos = {str(s): k for k, s in enumerate(z["names"])}
        ii = np.asarray([pos[n] for n in names])
        if any(str(z["hash"][k]) != hashes[n] for n, k in zip(names, ii)):
            raise SystemExit(f"{source}/{variant}: embeddings of changed meshes (different sha1): recompute ct_embed")
        for m in ENC:
            Z = z[f"Z_{m}"].astype(np.float64)[ii]
            S = np.exp(Z[:, 0])
            U = Z[:, 1:]
            sq = (U ** 2).sum(1)
            dP = np.sqrt(np.clip(sq[:, None] + sq[None, :] - 2.0 * U @ U.T, 0.0, None)) * cal[m]["dp_per_unit"]
            np.fill_diagonal(dP, 0.0)
            out[f"{m}|dP"] = dP
            out[f"{m}|dF"] = np.sqrt((S[:, None] - S[None, :]) ** 2 + S[:, None] * S[None, :] * (cal[m]["c"] * dP) ** 2)
    for m in GEOM + ("now",):
        hits = sorted((K.DATA / "pairs").glob(f"{source}_{variant}_{m}.npz")) + \
            sorted((K.DATA / "pairs").glob(f"{source}_{variant}_{m}_sub*.npz"))
        if not hits:
            continue
        with np.load(hits[0]) as z:
            pos = {str(s): k for k, s in enumerate(z["names"])}
            if not all(n in pos and str(z["hash"][pos[n]]) == hashes[n] for n in names):
                print(f"[ct-eval] {hits[0].name}: meshes missing or changed, reading {m} skipped", flush=True)
                continue
            ii = np.asarray([pos[n] for n in names])
            out[m] = z["D"][np.ix_(ii, ii)]
            if "E" in z.files and m == "icp":
                ordered["icp_ordered"] = z["E"][np.ix_(ii, ii)]
    return out, ordered


def mesh_list(source: str, variant: str, exclusions: bool) -> tuple[list[str], dict]:
    tr = pd.read_csv(K.OUT / "transfers.csv")
    tr = tr[(tr["source"] == source) & (tr["variant"] == variant)].copy()
    tr["name"] = tr["sid"] + "__" + tr["template"]
    with np.load(K.DATA / "embeddings" / f"{source}_{variant}.npz") as z:
        emb = set(map(str, z["names"]))
    failed = tr["failed"].notna() if "failed" in tr else pd.Series(False, index=tr.index)
    ok = tr[tr["name"].isin(emb) & ~failed]
    excl = ok[ok["excluded"].astype(bool)]
    if exclusions:
        ok = ok[~ok["excluded"].astype(bool)]
    info = {"variant": variant, "n_meshes": int(len(ok)), "n_excluded": int(len(excl)),
            "excluded_by_template": excl.groupby("template").size().to_dict(),
            "n_failed": int(failed.sum()), "n_without_embedding": int((~tr["name"].isin(emb)).sum())}
    return sorted(ok["name"]), info


def unseen(model: str, t: str) -> bool:
    """Connectivity of the template not seen in training by the model (PLAN E3); geometric methods: always."""
    return K.base_template(t) not in K.SEEN.get(model, set())


# ------------------------------------------------------------------------------------------- replicates

def _rep_spearman(k: int) -> np.ndarray:
    J = _J
    c = J["counts"][k]
    w_all = (c[J["ia"]] * c[J["ib"]]).astype(np.float64)
    out = np.full((len(J["sets"]), 2, len(J["cols"])), np.nan)
    for si, rows in enumerate(J["sets"]):
        w = w_all[rows]
        for gi, g in enumerate(("fr", "sr")):
            for mi, x in enumerate(J["cols"]):
                out[si, gi, mi] = wspearman(x[rows], J["gt"][g][rows], w)
    return out


def spearman_reps(cols: list, gt: dict, ia, ib, cnt, sets: list, workers: int) -> np.ndarray:
    global _J
    _J = {"cols": cols, "gt": gt, "ia": ia, "ib": ib, "counts": cnt, "sets": sets}
    with mp.get_context("fork").Pool(workers) as pool:
        return np.stack(pool.map(_rep_spearman, range(len(cnt)), chunksize=4))


def invariance_block(Dab: np.ndarray, cnt: np.ndarray) -> dict:
    """Replicates of AUC, rank-1, ratio and medians for a block (queries in rows, gallery in columns), identities
    aligned on the diagonal."""
    n = len(Dab)
    gen = np.diag(Dab)
    off = ~np.eye(n, dtype=bool)
    imp = Dab[off]
    ri, rj = np.nonzero(off)
    out = {k: np.full(len(cnt), np.nan) for k in ("auc", "rank1", "ratio", "gen_med", "imp_med")}
    for k, c in enumerate(cnt):
        cf = c.astype(np.float64)
        wi = cf[ri] * cf[rj]
        if cf.sum() == 0 or wi.sum() == 0:
            continue
        o = np.argsort(gen, kind="stable")
        gs, cw = gen[o], np.concatenate([[0.0], np.cumsum(cf[o])])
        lo = np.searchsorted(gs, imp, side="left")
        hi = np.searchsorted(gs, imp, side="right")
        # P(genuine < impostor), ties 1/2: genuine weighted c_i, impostors c_i c_j
        out["auc"][k] = float((wi * (cw[lo] + 0.5 * (cw[hi] - cw[lo]))).sum() / (wi.sum() * cf.sum()))
        # FIXED gallery (all the identities of the block, E4c-4): the replicates weight only the queries; with the gallery
        # resampled the replicates have smaller galleries and the rank-1 comes out biased upwards
        hit = (Dab.argmin(1) == np.arange(n)).astype(np.float64)
        out["rank1"][k] = float((cf * hit).sum() / cf.sum())
        out["gen_med"][k] = wmedian(gen, cf)
        out["imp_med"][k] = wmedian(imp, wi)
        out["ratio"][k] = out["gen_med"][k] / out["imp_med"][k]
    return out


# ----------------------------------------------------------------------------------------------- main

def evaluate(source: str, variant: str, exclusions: bool, workers: int) -> dict:
    t0 = time.time()
    names, minfo = mesh_list(source, variant, exclusions)
    R, RO = readings(source, variant, names)
    missing = [m for m in GEOM if m not in R]
    sid = np.asarray([n.split("__")[0] for n in names])
    tpl = np.asarray([n.split("__")[1] for n in names])
    subj = sorted(set(sid))
    si = np.asarray([subj.index(s) for s in sid])
    gt = load_gt(K.SOURCES[source][2], subj)
    nat = K.SOURCES[source][1]
    ia, ib = np.triu_indices(len(names), 1)
    main_cols = [m for m in R if m != "now"]
    fin = np.all([np.isfinite(R[m][ia, ib]) for m in main_cols], axis=0)
    ia, ib = ia[fin], ib[fin]
    sa, sb, ta, tb = si[ia], si[ib], tpl[ia], tpl[ib]
    G = {g: gt[g][sa, sb] for g in ("fr", "sr")}
    diff = sa != sb
    sets = {"same_native": diff & (ta == nat) & (tb == nat), "same_transfer": diff & (ta == tb) & (ta != nat),
            "cross": diff & (ta != tb), "cross_native": diff & (ta != tb) & ((ta == nat) | (tb == nat))}
    for m in ENC:                                  # PLAN E3: pairs with both templates not seen by the model
        ua = np.asarray([unseen(m, t) for t in ta])
        ub = np.asarray([unseen(m, t) for t in tb])
        sets[f"cross_unseen:{m}"] = sets["cross"] & ua & ub
        sets[f"same_transfer_unseen:{m}"] = sets["same_transfer"] & ua & ub
        # S1 (post hoc, after the results): unseen cross with BOTH sides transferred (no native side)
        sets[f"cross_unseen_transf:{m}"] = sets[f"cross_unseen:{m}"] & (ta != nat) & (tb != nat)
    # S3 (post hoc): only templates not seen by ANY of the 4 encoders, identical rows for all methods
    ua = np.asarray([all(unseen(e, t) for e in ENC) for t in ta])
    ub = np.asarray([all(unseen(e, t) for e in ENC) for t in tb])
    sets["S3_cross"] = sets["cross"] & ua & ub
    sets["S3_same_transfer"] = sets["same_transfer"] & ua & ub
    tset = sorted(set(tpl))
    for x in range(len(tset)):
        for y in range(x, len(tset)):
            A, B = tset[x], tset[y]
            sets[f"pair:{A}|{B}"] = diff & (((ta == A) & (tb == B)) | ((ta == B) & (tb == A)))
    keys = [k for k, v in sets.items() if v.sum() >= 3]
    cnt = counts(len(subj), K.SOURCES[source][3])
    cols = [R[m][ia, ib] for m in main_cols]
    V = spearman_reps(cols, G, sa, sb, cnt, [np.flatnonzero(sets[k]) for k in keys], workers)
    base = {"source": source, "variant": variant, "exclusions": exclusions}
    srows, drows = [], []
    kind_of = lambda m: m.split("|")[-1] if "|" in m else m  # noqa: E731

    def keep(key: str, m: str) -> bool:            # "unseen" sets: their encoder and the geometric methods (E4c-2)
        return ":" not in key or key.startswith("pair:") or key.split(":")[1] == m.split("|")[0] or "|" not in m

    for ki, key in enumerate(keys):
        for gi, g in enumerate(("fr", "sr")):
            for mi, m in enumerate(main_cols):
                if not keep(key, m):
                    continue
                v = V[:, ki, gi, mi]
                lo, hi = ci(v)
                srows.append({**base, "method": m, "gt": g, "declared": g in DECLARED[kind_of(m)], "set": key,
                              "n_rows": int(sets[key].sum()), "rho": v[0], "lo": lo, "hi": hi})

    def delta(m: str, g: str, a: str, b: str, d: np.ndarray, label: str = "") -> None:
        lo, hi = ci(d)
        drows.append({**base, "method": m, "gt": g, "declared": g in DECLARED[kind_of(m)], "set": label or a, "vs": b,
                      "delta": d[0], "lo": lo, "hi": hi, "p_le_0": float(np.mean(d[1:] <= 0))})

    for gi, g in enumerate(("fr", "sr")):
        for mi, m in enumerate(main_cols):
            col = lambda k: V[:, keys.index(k), gi, mi]  # noqa: E731
            for a, b in (("cross", "same_native"), ("cross", "same_transfer"), ("cross_native", "same_native"),
                         ("same_transfer", "same_native"), ("S3_cross", "S3_same_transfer")):
                if a in keys and b in keys:
                    delta(m, g, a, b, col(a) - col(b))
            for mm in ([m.split("|")[0]] if "|" in m else list(ENC)):
                a, b = f"cross_unseen:{mm}", f"same_transfer_unseen:{mm}"
                if a in keys and b in keys:
                    delta(m, g, a, b, col(a) - col(b))
                    if "|" in m and "icp" in main_cols:      # E4c-3: delta of the encoder - delta of the ICP, same rows
                        ci_ = main_cols.index("icp")
                        di = V[:, keys.index(a), gi, ci_] - V[:, keys.index(b), gi, ci_]
                        delta(m, g, a, "icp: same delta", (col(a) - col(b)) - di, label=f"{a} - {b}")
                a1 = f"cross_unseen_transf:{mm}"           # S1
                if a1 in keys and b in keys:
                    delta(m, g, a1, b, col(a1) - col(b))
            for x in range(len(tset)):             # E2b: pair(A, B) - 1/2 [pair(A, A) + pair(B, B)]
                for y in range(x + 1, len(tset)):
                    A, B = tset[x], tset[y]
                    k, ka, kb = f"pair:{A}|{B}", f"pair:{A}|{A}", f"pair:{B}|{B}"
                    if all(q in keys for q in (k, ka, kb)):
                        delta(m, g, k, "mean of the two same-template", col(k) - 0.5 * (col(ka) + col(kb)))
    # ICP on the ORDERED rows (E1, like blmm_pairs): every unordered pair with two rows
    if "icp_ordered" in RO:
        E = RO["icp_ordered"]
        oa, ob = np.nonzero(~np.eye(len(names), dtype=bool))
        ok = np.isfinite(E[oa, ob])
        oa, ob = oa[ok], ob[ok]
        s2a, s2b, t2a, t2b = si[oa], si[ob], tpl[oa], tpl[ob]
        d2 = s2a != s2b
        sets2 = {"same_native": d2 & (t2a == nat) & (t2b == nat), "same_transfer": d2 & (t2a == t2b) & (t2a != nat),
                 "cross": d2 & (t2a != t2b)}
        k2 = [k for k, v in sets2.items() if v.sum() >= 3]
        V2 = spearman_reps([E[oa, ob]], {g: gt[g][s2a, s2b] for g in ("fr", "sr")}, s2a, s2b, cnt,
                           [np.flatnonzero(sets2[k]) for k in k2], workers)
        for ki, key in enumerate(k2):
            for gi, g in enumerate(("fr", "sr")):
                v = V2[:, ki, gi, 0]
                lo, hi = ci(v)
                srows.append({**base, "method": "icp_ordered", "gt": g, "declared": True, "set": key,
                              "n_rows": int(sets2[key].sum()), "rho": v[0], "lo": lo, "hi": hi})
        for gi, g in enumerate(("fr", "sr")):
            if "cross" in k2 and "same_native" in k2:
                delta("icp_ordered", g, "cross", "same_native", V2[:, k2.index("cross"), gi, 0] - V2[:, k2.index("same_native"), gi, 0])
    # NoW: on its rows (subset), with the other methods on the same rows
    if "now" in R:
        ia2, ib2 = np.triu_indices(len(names), 1)
        ok = np.isfinite(R["now"][ia2, ib2]) & np.all([np.isfinite(R[m][ia2, ib2]) for m in main_cols], axis=0)
        ia2, ib2 = ia2[ok], ib2[ok]
        sa2, sb2, ta2, tb2 = si[ia2], si[ib2], tpl[ia2], tpl[ib2]
        d2 = sa2 != sb2
        sets2 = {"now_rows:same_native": d2 & (ta2 == nat) & (tb2 == nat), "now_rows:cross": d2 & (ta2 != tb2)}
        k2 = [k for k, v in sets2.items() if v.sum() >= 3]
        cols2 = main_cols + ["now"]
        V2 = spearman_reps([R[m][ia2, ib2] for m in cols2], {g: gt[g][sa2, sb2] for g in ("fr", "sr")}, sa2, sb2, cnt,
                           [np.flatnonzero(sets2[k]) for k in k2], workers)
        for ki, key in enumerate(k2):
            for gi, g in enumerate(("fr", "sr")):
                for mi, m in enumerate(cols2):
                    v = V2[:, ki, gi, mi]
                    lo, hi = ci(v)
                    srows.append({**base, "method": m, "gt": g, "declared": g in DECLARED[kind_of(m)], "set": key,
                                  "n_rows": int(sets2[key].sum()), "rho": v[0], "lo": lo, "hi": hi})
    # invariance: per ordered pair of templates, identities present in both; blocks in parallel
    irows = []
    gt_imp = {}
    agg: dict = {}
    pa = {s: k for k, s in enumerate(names)}
    tasks = []
    for m in list(R):
        for A in tset:
            for B in tset:
                if A == B:
                    continue
                ids = sorted(set(sid[tpl == A]) & set(sid[tpl == B]))
                if len(ids) < 3:
                    continue
                qa = np.asarray([pa[f"{s}__{A}"] for s in ids])
                qb = np.asarray([pa[f"{s}__{B}"] for s in ids])
                Dab = R[m][np.ix_(qa, qb)]
                if not np.isfinite(Dab).all():           # NoW on the subset: the identities with the computed row
                    keep = np.isfinite(Dab).sum(1) > 1
                    ids = [s for s, k in zip(ids, keep) if k]
                    Dab = Dab[np.ix_(keep, keep)]
                    if len(ids) < 3 or not np.isfinite(Dab).all():
                        continue
                tasks.append((m, A, B, ids, Dab, np.asarray([subj.index(s) for s in ids])))
    with mp.get_context("fork").Pool(workers) as pool:
        results = pool.starmap(invariance_block, [(Dab, cnt[:, cidx]) for *_, Dab, cidx in tasks], chunksize=1)
    for (m, A, B, ids, Dab, cidx), r in zip(tasks, results):
        agg.setdefault(m, []).append((A, B, r, len(ids)))
        if (A, B, len(ids)) not in gt_imp:
            gfr = gt["fr"][np.ix_(cidx, cidx)]
            gt_imp[(A, B, len(ids))] = float(np.median(gfr[~np.eye(len(ids), dtype=bool)]))
        row = {**base, "method": m, "query": A, "gallery": B, "n_ids": len(ids),
               "gt_fr_impostor_median_mm": gt_imp[(A, B, len(ids))]}
        for key, v in r.items():
            lo, hi = ci(v)
            row.update({key: v[0], f"{key}_lo": lo, f"{key}_hi": hi})
        irows.append(row)
    # aggregates: mean over the blocks, replicate by replicate; "non visti:<encoder>" (unseen) also for the geometric methods (E4c-2)
    floor = lambda A, B: {A, B} == {nat, f"{nat}_nicp"}  # noqa: E731
    selectors = [("ALL", lambda A, B: True), (f"{nat} (native)", lambda A, B: A == nat),
                 ("trasferiti", lambda A, B: A != nat and B != nat), ("pavimento native-autotrasferito", floor)]
    selectors += [(f"unseen:{e}", (lambda e: lambda A, B: unseen(e, A) and unseen(e, B))(e)) for e in ENC]
    allun = lambda t: all(unseen(e, t) for e in ENC)  # noqa: E731
    selectors.append(("S3 unseen by any", lambda A, B: allun(A) and allun(B)))
    aggv = {}
    for m, blocks in agg.items():
        for qname, sel in selectors:
            if qname.startswith("unseen:") and "|" in m and qname.split(":")[1] != m.split("|")[0]:
                continue
            bs = [(A, B, r, n) for A, B, r, n in blocks if sel(A, B)]
            if not bs:
                continue
            row = {**base, "method": m, "query": qname, "gallery": "ALL", "n_ids": len(subj), "n_blocks": len(bs),
                   "gallery_min": min(n for *_, n in bs), "gallery_max": max(n for *_, n in bs)}
            for key in ("auc", "rank1", "ratio", "gen_med", "imp_med"):
                v = np.mean([r[key] for _, _, r, _ in bs], axis=0)
                aggv[(m, qname, key)] = v
                lo, hi = ci(v)
                row.update({key: v[0], f"{key}_lo": lo, f"{key}_hi": hi,
                            f"{key}_min_block": float(np.min([r[key][0] for _, _, r, _ in bs]))})
            irows.append(row)
    # E4c-3: AUC of the encoder against the ICP on the same unseen blocks, and against its floor
    rel = []
    for e in ENC:
        q = f"unseen:{e}"
        for m in (f"{e}|dF", f"{e}|dP"):
            for ref, rq in (("icp", q), ("nicp_template", q), (m, "pavimento native-autotrasferito")):
                if (m, q, "auc") in aggv and (ref, rq, "auc") in aggv:
                    d = aggv[(m, q, "auc")] - aggv[(ref, rq, "auc")]
                    lo, hi = ci(d)
                    rel.append({**base, "method": m, "blocks": q, "vs": f"{ref} ({rq})", "delta_auc": d[0], "lo": lo,
                                "hi": hi, "p_le_0": float(np.mean(d[1:] <= 0))})
    ctrl = {"source": source, "variant": variant, "exclusions": exclusions, "meshes": minfo, "n_subjects": len(subj), "missing_methods": missing,
            "n_rows_main": int(len(ia)), "rows_dropped_nonfinite": int((~fin).sum()),
            "seconds": time.time() - t0}
    if exclusions and variant == "common":
        ctrl["gt_recomputed"] = gt_control(source, subj, gt)
    return {"spearman": srows, "deltas": drows, "invariance": irows, "relative": rel, "controls": ctrl}


def selftest() -> None:
    from scipy.stats import rankdata
    rng = np.random.default_rng(0)
    x, g = rng.normal(size=200), rng.normal(size=200)
    x[:20] = x[20:40]                                         # ties
    w = rng.integers(0, 4, size=200)
    a = rankdata(np.repeat(x, w))
    b = rankdata(np.repeat(g, w))
    ref = float(np.corrcoef(a, b)[0, 1])
    got = wspearman(x, g, w)
    assert abs(ref - got) < 1e-12, (ref, got)
    # invariance: block with zero genuine distances -> AUC 1, rank-1 1
    D = np.abs(rng.normal(size=(30, 30))) + 1.0
    np.fill_diagonal(D, 0.0)
    r = invariance_block(D, counts(30, 1)[:5])
    assert np.allclose(r["auc"], 1.0) and np.allclose(r["rank1"], 1.0), r
    # AUC = Mann-Whitney on the point
    D = rng.normal(size=(30, 30))
    gen, imp = np.diag(D), D[~np.eye(30, dtype=bool)]
    mw = ((gen[:, None] < imp[None, :]).sum() + 0.5 * (gen[:, None] == imp[None, :]).sum()) / (30 * len(imp))
    r = invariance_block(D, counts(30, 1)[:1])
    assert abs(r["auc"][0] - mw) < 1e-12, (r["auc"][0], mw)
    print(f"[ct-eval] selftest ok: wspearman {got:.6f} = {ref:.6f}, AUC {r['auc'][0]:.6f} = {mw:.6f}")


def main() -> None:
    K.threads1()
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--sources", default="hifi3d,facescape,faceverse")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--selftest", action="store_true")
    p.add_argument("--tag", default="", help="file suffix (e.g. _pilot)")
    p.add_argument("--variants", default="common,full")
    a = p.parse_args()
    if a.selftest:
        selftest()
        return
    selftest()
    out = {"spearman": [], "deltas": [], "invariance": [], "relative": [], "controls": []}
    for s in a.sources.split(","):
        for variant, excl in (("common", True), ("full", True), ("common", False)):
            if variant not in a.variants.split(","):
                continue
            r = evaluate(s, variant, excl, a.workers)
            for k in ("spearman", "deltas", "invariance", "relative"):
                out[k] += r[k]
            out["controls"].append(r["controls"])
            print(f"[ct-eval] {s} {variant} exclusions={excl}: {json.dumps(r['controls'])}", flush=True)
    for k in ("spearman", "deltas", "invariance", "relative"):
        pd.DataFrame(out[k]).to_csv(K.OUT / f"{k}{a.tag}.csv", index=False)
    K.save_json(K.OUT / f"controls{a.tag}.json", out["controls"])


if __name__ == "__main__":
    main()
