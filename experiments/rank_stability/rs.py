#!/usr/bin/env python3
"""Ranking stability of the same identity across topologies (DESCRIPTIVE, post hoc; no GT in the metrics).

    v3_work/unified_gt/run.sh experiments/rank_stability/rs.py xdisc --workers 16      (cross-discretization)
    v3_work/unified_gt/run.sh experiments/rank_stability/rs.py xtemplate --workers 16  (cross-template, due varianti)
    v3_work/unified_gt/run.sh experiments/rank_stability/rs.py report

Question: I take identity i in topology a and then in b; does the ordering of the OTHER identities (j != i, in a
reference topology r) by distance from i stay the same? For each method, identity i and pair (a, b), a != b,
over the j with both distances finite:
  (1) Spearman between D[i_a, j_r] and D[i_b, j_r];
  (2) overlap of the k nearest neighbours (k = 5, 10): |N_k(a) n N_k(b)| / k;
  (3) median of |rank_a(j) - rank_b(j)| (ranks 1..n-1).
Reference r: ``ref_fixed`` = the native/original topology for all; ``ref_a`` = the other identities in the same
topology as the query a, over all ORDERED pairs (a, b): the set of pairs with the others in b is the same
(swap of a and b), hence "others in a" and "others in b" coincide once aggregated. Per identity: mean over the
pairs (a, b); per method: median over the identities with per-identity bootstrap CI (1,000 replicates, seed 20261022);
paired differences FORMA - competitor: median of the per-identity differences, same replicates.

Distances already saved, no new distance computation:
  * ``xdisc``: the (subject, variant) matrices of ``experiments/cross_discretization/cd_eval.py`` (``setup``, ``view_data``,
    imported: fm_eval + plug-ins + NoW from cd_now), columns of the main table (``cd_eval.TABLE``, FR column; for
    ours also d_P), the 5 variants without crop, 4 domains;
  * ``xtemplate``: the matrices of ``experiments/cross_template`` (``ct_eval.readings`` on the non-excluded meshes, ``mesh_list``),
    10 templates per source, variants ``common`` and ``full``; subset of the template pairs both unseen by the
    model (``ct_eval.unseen``), with the competitors on the same rows.
Checks: the same row with the same topology (a = b) gives 1 (Spearman, overlap) and 0 (rank variation); the GT
FR as a "method" (distance between identities, equal in every topology) gives stability 1 by construction. The GT has no
noise model: the expected stability under its noise cannot be computed.

Outputs in ``experiments/runs/evidence/rank_stability/``: ``per_identity_<bench>.npz`` (per-identity values, local only),
``summary.csv``, ``deltas.csv``, ``controls.json``, ``results.md`` (the text from "## Lettura" onward is preserved).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

THIS = Path(__file__).resolve().parent
REPO = THIS.parents[1]
OUT = REPO / "experiments/runs/evidence/rank_stability"
KS = (5, 10)
METRICS = ("spearman", "overlap5", "overlap10", "rank_change")
N_BOOT, SEED = 1000, 20261022
MIN_OTHERS = 20


# ----------------------------------------------------------------------------------------------- metrics

def row_metrics(x: np.ndarray, y: np.ndarray) -> tuple:
    """(Spearman, overlap@5, overlap@10, median |delta rank|) between two rows of distances on the same identities."""
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < MIN_OTHERS:
        return (np.nan,) * 4
    x, y = x[ok], y[ok]
    rx, ry = rankdata(x), rankdata(y)
    a, b = rx - rx.mean(), ry - ry.mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    rho = float((a * b).sum() / den) if den > 0 else np.nan
    ox, oy = np.argsort(x, kind="stable"), np.argsort(y, kind="stable")
    ov = [len(set(ox[:k]) & set(oy[:k])) / k for k in KS]
    return (rho, *ov, float(np.median(np.abs(rx - ry))))


def pair_block(M: np.ndarray, qa: np.ndarray, qb: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """(n_query, 4): for each query q (position in the identity vector), the metrics between M[qa[q], ref] and
    M[qb[q], ref], excluding the identity itself (``ref`` is aligned with the identities: ref[q] = the same identity
    in the reference topology, -1 if missing)."""
    out = np.full((len(qa), 4), np.nan)
    valid_ref = ref >= 0
    for q in range(len(qa)):
        if qa[q] < 0 or qb[q] < 0:
            continue
        others = valid_ref.copy()
        others[q] = False
        cols = ref[others]
        out[q] = row_metrics(M[qa[q], cols], M[qb[q], cols])
    return out


def method_values(M: np.ndarray, pos: dict, ids: list, topos: list, pairs: list, ref_mode: str, ref_fixed: str) -> np.ndarray:
    """(n_ids, 4): mean over the pairs (a, b) of the metrics of each identity (NaN if no valid pair)."""
    idx = lambda t: np.asarray([pos.get((s, t), -1) for s in ids])  # noqa: E731
    acc = []
    for a, b in pairs:
        r = a if ref_mode == "ref_a" else ref_fixed
        acc.append(pair_block(M, idx(a), idx(b), idx(r)))
    A = np.stack(acc)                                       # (pairs, ids, 4)
    with np.errstate(all="ignore"):
        return np.nanmean(A, axis=0)


def boot_median(v: np.ndarray, counts: np.ndarray) -> tuple:
    """Weighted median (replicates per identity) and 95% CI; identities with NaN excluded."""
    ok = np.isfinite(v)
    vals = []
    for c in counts:
        w = c[ok]
        if w.sum() == 0:
            vals.append(np.nan)
            continue
        x = v[ok]
        o = np.argsort(x)
        cw = np.cumsum(w[o])
        vals.append(float(x[o][np.searchsorted(cw, 0.5 * cw[-1])]))
    vals = np.asarray(vals)
    b = vals[1:][np.isfinite(vals[1:])]
    lo, hi = np.percentile(b, [2.5, 97.5]) if len(b) else (np.nan, np.nan)
    return float(np.median(v[ok])) if ok.any() else np.nan, float(lo), float(hi), int(ok.sum())


def counts(n: int) -> np.ndarray:
    rng = np.random.default_rng(SEED)
    return np.vstack([np.ones(n, np.int64)] + [np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(N_BOOT)])


def summarize(bench: str, dom: str, subset: str, ref_mode: str, V: dict, ours: list, comps: list, cnt) -> tuple:
    """Summary rows (method x metric) and paired deltas FORMA - competitor."""
    S, D = [], []
    for m, X in V.items():
        for k, met in enumerate(METRICS):
            med, lo, hi, n = boot_median(X[:, k], cnt)
            S.append({"bench": bench, "dominio": dom, "sottoinsieme": subset, "riferimento": ref_mode, "metodo": m,
                      "metrica": met, "mediana": med, "lo": lo, "hi": hi, "n_identita": n})
    for o in ours:
        for c in comps:
            if o not in V or c not in V:
                continue
            for k, met in enumerate(METRICS):
                d = V[o][:, k] - V[c][:, k]
                med, lo, hi, n = boot_median(d, cnt)
                D.append({"bench": bench, "dominio": dom, "sottoinsieme": subset, "riferimento": ref_mode, "nostro": o,
                          "concorrente": c, "metrica": met, "delta_mediana": med, "lo": lo, "hi": hi, "n_identita": n})
    return S, D


def controls_check(M: np.ndarray, pos: dict, ids: list, t: str) -> float:
    """a = b: must give Spearman 1, overlap 1, variation 0 (maximum gap from the expected value)."""
    v = method_values(M, pos, ids, [t], [(t, t)], "ref_a", t)
    exp = np.array([1.0, 1.0, 1.0, 0.0])
    return float(np.nanmax(np.abs(v - exp)))


# ---------------------------------------------------------------------------------------- cross-discretization

def xdisc(workers: int) -> None:
    sys.path.insert(0, str(REPO / "experiments/cross_discretization"))
    import cd_eval as cd
    pdirs = cd.setup()
    cols = list(dict.fromkeys([cf for _, cf, _ in cd.TABLE if cf and cf != "oracle_size"] +
                              [cs for _, cf, cs in cd.TABLE if cs and cs != cf and cs != "oracle_size"]))
    label = {}
    for name, cf, cs in cd.TABLE:
        if cf:
            label.setdefault(cf, name)
        if cs and cs != cf:
            label.setdefault(cs, name + (" (SR reading)" if cf else ""))
    ours = [c for c in cols if c.split("|")[0].startswith(("factorized_", "massive_"))]
    comps = [c for c in cols if c not in ours]
    S, D, ctrl, per = [], [], {}, {}
    topos = list(cd.NOCROP)
    pairs = [(a, b) for a in topos for b in topos if a != b]
    for view in cd.VIEWS:
        t0 = time.time()
        X = cd.view_data(view, pdirs)
        idx = X["idx"]
        ids = list(idx.subjects)
        pos = idx.pos
        cnt = counts(len(ids))
        Dm = {c: X["D"][c] for c in cols if c in X["D"]}
        # GT FR as a method: distance between identities, equal in every topology (check: stability 1)
        g = np.full((len(idx.keys), len(idx.keys)), np.nan)
        rows = X["rows"]
        ia = np.asarray([pos[k] for k in zip(rows["subject_a"].astype(str), rows["topology_a"].astype(str))])
        ib = np.asarray([pos[k] for k in zip(rows["subject_b"].astype(str), rows["topology_b"].astype(str))])
        g[ia, ib] = X["gt"]["fr"]
        g[ib, ia] = X["gt"]["fr"]
        Dm["GT FR"] = g
        for ref_mode in ("ref_fixed", "ref_a"):
            V = {c: method_values(M, pos, ids, topos, pairs, ref_mode, "original") for c, M in Dm.items()}
            per[f"{view}|{ref_mode}"] = V
            s, d = summarize("xdisc", view, "tutte", ref_mode, V, ours, comps, cnt)
            S += s
            D += d
        ctrl[view] = {"same_topology_check_max_dev": {c: controls_check(M, pos, ids, "original")
                                                      for c, M in list(Dm.items())[:5]},
                      "gt_fr_stability_min_spearman": float(np.nanmin(per[f"{view}|ref_a"]["GT FR"][:, 0])),
                      "coverage_min_identities": {c: int(np.isfinite(v[:, 0]).sum()) for c, v in per[f"{view}|ref_a"].items()},
                      "seconds": time.time() - t0}
        print(f"[rs] xdisc {view}: {len(Dm)} methods, {time.time() - t0:.0f}s", flush=True)
    save("xdisc", S, D, ctrl, per, label)


# ---------------------------------------------------------------------------------------------- cross-template

def xtemplate(workers: int) -> None:
    sys.path.insert(0, str(REPO / "experiments/cross_template"))
    import ct_common as K
    import ct_eval as E
    ENC = E.ENC
    S, D, ctrl, per = [], [], {}, {}
    for source in K.SOURCES:
        for variant in K.VARIANTS:
            t0 = time.time()
            names, info = E.mesh_list(source, variant, True)
            R, _ = E.readings(source, variant, names)
            R = {m: M for m, M in R.items() if not m.endswith("|dP")} | {m: M for m, M in R.items() if m.endswith("|dP")}
            keys = [tuple(n.split("__")) for n in names]
            pos = {k: i for i, k in enumerate(keys)}
            ids = sorted({s for s, _ in keys})
            tpls = sorted({t for _, t in keys})
            nat = K.SOURCES[source][1]
            gt = E.load_gt(K.SOURCES[source][2], ids)["fr"]
            si = np.asarray([ids.index(s) for s, _ in keys])
            R["GT FR"] = gt[np.ix_(si, si)]
            cnt = counts(len(ids))
            ours = [m for m in R if "|" in m]
            comps = [m for m in R if "|" not in m and m != "GT FR"]
            pairs = [(a, b) for a in tpls for b in tpls if a != b]
            for ref_mode in ("ref_fixed", "ref_a"):
                V = {m: method_values(M, pos, ids, tpls, pairs, ref_mode, nat) for m, M in R.items()}
                per[f"{source}|{variant}|{ref_mode}|tutte"] = V
                s, d = summarize("xtemplate", f"{source}/{variant}", "tutte", ref_mode, V, ours, comps, cnt)
                S += s
                D += d
            # subset: template pairs both unseen by the model, other identities in a (all unseen)
            for e in ENC:
                up = [(a, b) for a, b in pairs if E.unseen(e, a) and E.unseen(e, b)]
                if not up:
                    continue
                mm = [m for m in R if m.startswith(e + "|")] + comps
                V = {m: method_values(R[m], pos, ids, tpls, up, "ref_a", nat) for m in mm}
                per[f"{source}|{variant}|ref_a|unseen:{e}"] = V
                s, d = summarize("xtemplate", f"{source}/{variant}", f"unseen:{e}", "ref_a", V,
                                 [m for m in mm if "|" in m], comps, cnt)
                S += s
                D += d
            ctrl[f"{source}/{variant}"] = {
                "meshes": info, "same_topology_check_max_dev": {m: controls_check(M, pos, ids, nat)
                                                                for m, M in list(R.items())[:5]},
                "gt_fr_stability_min_spearman": float(np.nanmin(per[f"{source}|{variant}|ref_a|tutte"]["GT FR"][:, 0])),
                "seconds": time.time() - t0}
            print(f"[rs] xtemplate {source}/{variant}: {len(R)} methods, {time.time() - t0:.0f}s", flush=True)
    save("xtemplate", S, D, ctrl, per, {})


def save(bench: str, S, D, ctrl, per, label) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(S).to_csv(OUT / f"summary_{bench}.csv", index=False)
    pd.DataFrame(D).to_csv(OUT / f"deltas_{bench}.csv", index=False)
    (OUT / f"controls_{bench}.json").write_text(json.dumps({"controls": ctrl, "labels": label}, indent=1, default=str) + "\n")
    np.savez_compressed(OUT / f"per_identity_{bench}.npz",
                        **{f"{k}::{m}": v for k, V in per.items() for m, v in V.items()})


# --------------------------------------------------------------------------------------------------- report

XT_LAB = {"compact_s1234|dF": "FORMA-Compact s1, d_F cal.", "compact_s2345|dF": "FORMA-Compact s2, d_F cal.",
          "full|dF": "FORMA-Full, d_F cal.", "open|dF": "FORMA-Open, d_F cal.",
          "compact_s1234|dP": "FORMA-Compact s1, d_P", "compact_s2345|dP": "FORMA-Compact s2, d_P",
          "full|dP": "FORMA-Full, d_P", "open|dP": "FORMA-Open, d_P", "icp": "Rigid ICP + Chamfer, mm (symmetric)",
          "nicp_template": "NICP to a template, mm", "now": "NoW metrical (oracle landmarks)", "GT FR": "GT FR (control)"}
OURS_MAIN = {"xdisc": ("factorized_s1234|form_cal", "factorized_s2345|form_cal", "massive_main|form_cal",
                       "massive_open|form_cal"),
             "xtemplate": ("compact_s1234|dF", "compact_s2345|dF", "full|dF", "open|dF")}
REF_COMPS = {"xdisc": ("mm_rigid_icp_chamfer", "plugin:now_metrical|mm"), "xtemplate": ("icp", "now")}


def fmt(r, k="mediana") -> str:
    return f"{r[k]:.3f} [{r['lo']:.3f}, {r['hi']:.3f}]" if np.isfinite(r[k]) else "n/a"


def report() -> None:
    L = ["# Ranking stability of the same identity across topologies (DESCRIPTIVE, post hoc)", "",
         "Code: `experiments/rank_stability/rs.py` (docstring: definitions). For each identity i and pair of topologies (a, b), "
         "a != b: Spearman between D[i_a, j_r] and D[i_b, j_r] over the other identities j, overlap of the 5 and 10 nearest neighbours, "
         "median of |delta rank|. Mean over the pairs per identity; median over the identities [95% bootstrap CI per "
         "identity, 1,000 replicates, seed 20261022]. Main reference `ref_fixed` (other identities in the "
         "original topology / in the native template); `ref_a` (others in the topology of the query, ordered pairs: "
         "equal, once aggregated, to 'others in b'). Only distances already saved; no GT in the metrics. Paired deltas: "
         "median of the per-identity differences (FORMA - competitor), same replicates.", ""]
    for bench, title in (("xdisc", "Cross-discretization benchmark (5 variants without crop)"),
                         ("xtemplate", "Cross-template benchmark")):
        f = OUT / f"summary_{bench}.csv"
        if not f.exists():
            continue
        S, D = pd.read_csv(f), pd.read_csv(OUT / f"deltas_{bench}.csv")
        info = json.loads((OUT / f"controls_{bench}.json").read_text())
        lab = {**info["labels"], **XT_LAB}
        L += [f"## {title}", "", "Checks: " + json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "meshes"}
                                                          for k, v in info["controls"].items()}, default=str)[:1500], ""]
        for (dom, sub), g in S.groupby(["dominio", "sottoinsieme"], sort=False):
            g = g[g["riferimento"] == ("ref_fixed" if sub == "tutte" else "ref_a")]
            if g.empty:
                continue
            L += [f"### {dom}, {sub} ({g['riferimento'].iloc[0]})", "",
                  "| method | Spearman | overlap@10 | overlap@5 | median |delta rank| | identities |", "|---|---|---|---|---|---|"]
            piv = {m: {r["metrica"]: r for _, r in gm.iterrows()} for m, gm in g.groupby("metodo", sort=False)}
            order = sorted(piv, key=lambda m: -piv[m]["spearman"]["mediana"] if np.isfinite(piv[m]["spearman"]["mediana"]) else 9)
            for m in order:
                q = piv[m]
                L.append(f"| {lab.get(m, m)} | {fmt(q['spearman'])} | {fmt(q['overlap10'])} | {fmt(q['overlap5'])} | "
                         f"{fmt(q['rank_change'])} | {int(q['spearman']['n_identita'])} |")
            L.append("")
            d = D[(D["dominio"] == dom) & (D["sottoinsieme"] == sub) & (D["riferimento"] == g["riferimento"].iloc[0])]
            if len(d):
                comp_s = g[(g["metrica"] == "spearman") & ~g["metodo"].isin(list(OURS_MAIN[bench]) + ["GT FR"])
                           & ~g["metodo"].str.contains(r"\|dP|\|shape")]
                best = comp_s.sort_values("mediana", ascending=False)["metodo"].iloc[0] if len(comp_s) else None
                L += [f"Paired deltas FORMA - competitor (best competitor by Spearman: {lab.get(best, best)}):", "",
                      "| ours | competitor | delta Spearman | delta overlap@10 |", "|---|---|---|---|"]
                for o in OURS_MAIN[bench]:
                    for c in [x for x in dict.fromkeys(list(REF_COMPS[bench]) + [best]) if x]:
                        r = {met: d[(d["nostro"] == o) & (d["concorrente"] == c) & (d["metrica"] == met)] for met in
                             ("spearman", "overlap10")}
                        if any(len(x) == 0 for x in r.values()):
                            continue
                        L.append(f"| {lab.get(o, o)} | {lab.get(c, c)} | {fmt(r['spearman'].iloc[0], 'delta_mediana')} | "
                                 f"{fmt(r['overlap10'].iloc[0], 'delta_mediana')} |")
                L.append("")
    md = OUT / "results.md"
    keep = ""
    if md.exists() and "## Lettura" in md.read_text():
        keep = md.read_text()[md.read_text().index("## Lettura"):]
    md.write_text("\n".join(L) + "\n" + keep)
    print(f"[rs] {md}: {len(L)} rows")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("stage", choices=("xdisc", "xtemplate", "selftest", "report"))
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    if a.stage == "selftest":
        rng = np.random.default_rng(0)
        x = rng.random(99)
        assert row_metrics(x, x) == (1.0, 1.0, 1.0, 0.0)
        r = row_metrics(x, -x)
        assert abs(r[0] + 1) < 1e-12 and r[1] == 0.0
        print("[rs] selftest ok")
        return
    if a.stage == "report":
        report()
        return
    {"xdisc": xdisc, "xtemplate": xtemplate}[a.stage](a.workers)


if __name__ == "__main__":
    main()
