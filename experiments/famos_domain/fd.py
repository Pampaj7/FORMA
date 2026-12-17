#!/usr/bin/env python3
"""FaMoS as a domain boundary: why on identity recognition (``experiments/external_famos_id``) ours is below
ICP mm and metrical NoW. Rules in ``experiments/runs/evidence/famos_domain/RULES.md`` (written before the numbers).

    experiments/run.sh experiments/famos_domain/fd.py stats --workers 16     (geometric statistics of the raw scans and of the patches)
    experiments/run.sh experiments/famos_domain/fd.py analyze                 (H1, H2, H3: csv, summary.json, results.md)
    (fd.sbatch: the two steps and the figure, CPU only)

No new distance: the 14 columns of ``ei.load_columns`` on the 11,175 pairs. **H1** (expression): label
``expr_mm`` of ``famos_test_view`` (registration against neutral of the subject, Procrustes), terciles of the 150 scans,
pair in the stratum of the more expressive one; AUC_k = same person of stratum k against all the pairs of different
persons; rank-1_k per query of the stratum; interaction Delta_H - Delta_L; almost neutral subset (L only). **H2**
(quality): same readings on the terciles of the irregularity of the border of the patch (pair in the stratum of the worse one),
plus Spearman between per-scan statistics and excess error. **H3** (size): |CS_i - CS_j| as the only predictor,
and the share of the advantage of ICP mm (metrical NoW) that disappears when the size is removed.

Per-scan values (labels, statistics) only in ``datasets/FAMOS/external_id/eval/dominio`` (outside git, MPI
license); in git only aggregates.
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import statistics
import sys
import time
from pathlib import Path

import numpy as np

THIS = Path(__file__).resolve().parent
EXPERIMENTS = THIS.parent
for _p in (EXPERIMENTS / "external_famos_id", EXPERIMENTS / "famos"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import ei  # noqa: E402  (adds famos, recon, protocols, baselines_mm to the path)
import famos_common as fc  # noqa: E402

EVID = EXPERIMENTS / "runs" / "evidence" / "famos_domain"
OUT = ei.DATA / "eval" / "dominio"
MANIFEST = fc.VIEW_DIR / "manifest.csv"
# readings of the verdict (RULES.md): uncal. d_F of the two seeds against the two best ones
MAIN = ("factorized_s1234|form", "factorized_s2345|form")
COMP = ("icp|mm", "now_metrical|mm")
STRATA = ("L", "M", "H")
FACTORS = {"expr": "H1 expression (expr_mm, mm)", "quality": "H2 irregularity of the patch boundary (q)"}
RAW_STATS = ("raw_n_vertices", "raw_n_faces", "raw_area_mm2", "raw_density_per_cm2", "raw_components",
             "raw_boundary_mm", "raw_boundary_loops")
PATCH_STATS = ("patch_area_mm2", "patch_components", "patch_boundary_loops", "patch_boundary_mm", "patch_q")
MARK = "<!-- da qui in giu': scritto a mano, conservato da fd.py analyze -->"
LABEL = {k: lab for k, lab, _, _ in ei.COLUMNS}


# ------------------------------------------------------------------------------------------ labels and statistics

def expr_labels() -> np.ndarray:
    """e_i = ``expr_mm`` of the ``scan`` row of test_view with the same subject, sequence and frame (order of
    ``ei.items``). Label only."""
    sp = json.loads(ei.spec_path("eval").read_text())
    with open(MANIFEST, newline="") as fh:
        idx = {(r["view_id"], r["seq"], int(r["frame"])): float(r["expr_mm"])
               for r in csv.DictReader(fh) if r["kind"] == "scan"}
    return np.asarray([idx[(v, t, int(sp["frames"][v][t]))] for v, t, _ in ei.items("eval")])


def mesh_stats(V: np.ndarray, F: np.ndarray) -> dict:
    """Area, used vertices, connected components (by shared vertices), border (edges of a single triangle):
    length and loops (components of the graph of the border edges)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]
    area = 0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1).sum()
    used = np.unique(F)
    E = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    Eu, cnt = np.unique(E, axis=0, return_counts=True)
    B = Eu[cnt == 1]

    def n_comp(edges: np.ndarray) -> int:
        if not len(edges):
            return 0
        a = coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(len(V), len(V)))
        _, lab = connected_components(a, directed=False)
        return int(len(np.unique(lab[np.unique(edges)])))

    return {"n_vertices": int(len(used)), "n_faces": int(len(F)), "area_mm2": float(area),
            "components": n_comp(Eu), "boundary_mm": float(np.linalg.norm(V[B[:, 0]] - V[B[:, 1]], axis=1).sum()),
            "boundary_loops": n_comp(B)}


def _stats_task(k: int) -> dict:
    raw, (_, _, patch) = ei.raw_of("eval")[k], ei.items("eval")[k]
    r = mesh_stats(*fc.read_obj(raw))
    with np.load(patch) as z:
        p = mesh_stats(z["V"].astype(np.float64), z["F"].astype(np.int64))
    return {"raw_n_vertices": r["n_vertices"], "raw_n_faces": r["n_faces"], "raw_area_mm2": r["area_mm2"],
            "raw_density_per_cm2": r["n_vertices"] / (r["area_mm2"] / 100.0), "raw_components": r["components"],
            "raw_boundary_mm": r["boundary_mm"], "raw_boundary_loops": r["boundary_loops"],
            "patch_area_mm2": p["area_mm2"], "patch_components": p["components"],
            "patch_boundary_loops": p["boundary_loops"], "patch_boundary_mm": p["boundary_mm"],
            "patch_q": p["boundary_mm"] / (2.0 * np.sqrt(np.pi * p["area_mm2"]))}


def stats(workers: int) -> None:
    t0 = time.time()
    it = ei.items("eval")
    with mp.Pool(workers) as pool:
        rows = pool.map(_stats_task, range(len(it)))
    ei.atomic_savez(OUT / "quality.npz", names=np.asarray([p.stem for _, _, p in it]), expr_mm=expr_labels(),
                    **{c: np.asarray([r[c] for r in rows], np.float64) for c in RAW_STATS + PATCH_STATS})
    print(f"[fd] stats: {len(rows)} scans -> {OUT / 'quality.npz'}, {time.time() - t0:.0f}s", flush=True)


# ------------------------------------------------------------------------------------------ analysis

def tertiles(x: np.ndarray) -> tuple[np.ndarray, tuple[float, float]]:
    """Stratum 0/1/2 (L, M, H) with the terciles ``statistics.quantiles(x, n=3)``: L if x <= t1, H if x > t2."""
    t1, t2 = statistics.quantiles(x.tolist(), n=3)
    return np.where(x <= t1, 0, np.where(x <= t2, 1, 2)), (float(t1), float(t2))


def ci(x: np.ndarray) -> tuple[float, float, int]:
    """Percentile CI on the finite replicates (0 is the point) and the number of excluded replicates."""
    r = x[1:][np.isfinite(x[1:])]
    lo, hi = np.percentile(r, [2.5, 97.5]) if len(r) else (np.nan, np.nan)
    return float(lo), float(hi), int(len(x) - 1 - len(r))


def wmean(v: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted mean per replicate (w: replicates x elements); nan where the weight is zero."""
    s = w.sum(1)
    return np.where(s > 0, (w @ v) / np.where(s > 0, s, 1.0), np.nan)


def auc_masked(score: np.ndarray, gen: np.ndarray, w: np.ndarray, keep: np.ndarray) -> float:
    import famos_eval as fe
    g, i = keep & gen & (w > 0), keep & ~gen & (w > 0)
    if not g.any() or not i.any():
        return np.nan
    return fe.weighted_auc(score[keep], gen[keep], w[keep])


def pair_far(d: np.ndarray, gen: np.ndarray) -> np.ndarray:
    """Per same-person pair: (unweighted) share of closer pairs of different persons, ties = 1/2."""
    di = np.sort(d[~gen])
    lo, hi = np.searchsorted(di, d[gen], "left"), np.searchsorted(di, d[gen], "right")
    return (lo + 0.5 * (hi - lo)) / len(di)


def spearman_boot(x: np.ndarray, y: np.ndarray, subj: np.ndarray, counts: np.ndarray) -> np.ndarray:
    from scipy.stats import spearmanr
    out = np.empty(len(counts))
    for b, c in enumerate(counts):
        k = np.repeat(np.arange(len(x)), c[subj])
        out[b] = spearmanr(x[k], y[k]).correlation if np.ptp(x[k]) > 0 and np.ptp(y[k]) > 0 else np.nan
    return out


def analyze() -> None:
    import famos_eval as fe
    t0 = time.time()
    cols, it, _ = ei.load_columns("eval")
    names = [p.stem for _, _, p in it]
    with np.load(OUT / "quality.npz") as z:
        if list(z["names"].astype(str)) != names:
            raise SystemExit("quality.npz: scans different from ei.items")
        Q = {k: np.asarray(z[k], np.float64) for k in z.files if k != "names"}
    if not np.allclose(Q["expr_mm"], expr_labels()):
        raise SystemExit("expr_mm different from the manifest")
    # H3: oracle size as an extra column (CS of the patch, the same as ICP cs)
    import blmm
    sc = ei.scalars("eval")
    cs = np.asarray([sc[blmm.rel(p)]["cs"] for _, _, p in it])
    subj_names = sorted({x for x, _, _ in it})
    subj = np.asarray([subj_names.index(x) for x, _, _ in it])
    n, ns = len(it), len(subj_names)
    iu, ju = ei.pairs(n)
    gen = subj[iu] == subj[ju]
    cols["oracle|cs"] = np.abs(cs[iu] - cs[ju])
    keys = [k for k, *_ in ei.COLUMNS] + ["oracle|cs"]
    LABEL["oracle|cs"] = "oracle size, abs(CS_i - CS_j)"
    counts = np.concatenate([np.ones((1, ns), np.int64), fe.bootstrap_counts(ns, ei.N_BOOT, ei.BOOT_SEED)])
    W = np.where(gen[None], counts[:, subj[iu]], counts[:, subj[iu]] * counts[:, subj[ju]]).astype(np.float64)
    wq = counts[:, subj].astype(np.float64)
    strata = {"expr": tertiles(Q["expr_mm"]), "quality": tertiles(Q["patch_q"])}
    low = strata["expr"][0] == 0                                  # almost neutral: only L of H1
    li = np.flatnonzero(low)
    sub_pairs = low[iu] & low[ju]
    R = {}                                                         # (column, key) -> replicates
    for key in keys:
        D = np.zeros((n, n))
        D[iu, ju] = D[ju, iu] = cols[key]
        r1, ap = ei.retrieval(D, subj)
        R[key, "all", "rank1"] = wmean(r1, wq)
        R[key, "all", "mAP"] = wmean(ap, wq)
        R[key, "all", "AUC"] = np.asarray([fe.weighted_auc(-cols[key], gen, w) for w in W])
        R[key, "all", "EER"] = np.asarray([ei.eer(cols[key], gen, w) for w in W])
        for fac, (s, _) in strata.items():
            ps = np.maximum(s[iu], s[ju])
            for k, st in enumerate(STRATA):
                R[key, f"{fac}:{st}", "rank1"] = wmean(r1 * (s == k), wq * (s == k))
                R[key, f"{fac}:{st}", "AUC"] = np.asarray(
                    [auc_masked(-cols[key], gen, w, ~gen | (ps == k)) for w in W])
                R[key, f"{fac}:{st}", "AUC_imp_strato"] = np.asarray(
                    [auc_masked(-cols[key], gen, w, ps == k) for w in W])
        # almost neutral: query and gallery in L; queries without same person in L excluded
        r1s, _ = ei.retrieval(D[np.ix_(li, li)], subj[li])
        has = np.asarray([(subj[li] == subj[q]).sum() > 1 for q in li])
        R[key, "quasi_neutro", "rank1"] = wmean(r1s * has, wq[:, li] * has)
        R[key, "quasi_neutro", "AUC"] = np.asarray([auc_masked(-cols[key], gen, w, sub_pairs) for w in W])
        print(f"[fd] {key}: AUC {R[key, 'all', 'AUC'][0]:.3f} (check against ei.py)", flush=True)
    # check: the global metrics must match metrics.csv of external_famos_id
    with open(ei.EVID / "metrics.csv", newline="") as fh:
        ref = {(r["colonna"], r["metrica"]): float(r["valore"]) for r in csv.DictReader(fh)}
    check = max(abs(R[k, "all", m][0] - v) for (k, m), v in ref.items())
    if check > 1e-12:
        raise SystemExit(f"global metrics different from external_famos_id/metrics.csv: {check}")

    srows, verdict = [], {}
    for key in keys:
        for (k2, part, met), x in R.items():
            if k2 != key:
                continue
            lo, hi, nx = ci(x)
            srows.append({"colonna": key, "metodo": LABEL[key], "insieme": part, "metrica": met, "valore": float(x[0]),
                          "ic_lo": lo, "ic_hi": hi, "replicates_excluded": nx, "riga": "metrica"})
    for ko in MAIN:
        for kc in [k for k, *_ in ei.COMPETITORS] + ["oracle|cs"]:
            for (k2, part, met), x in R.items():
                if k2 != ko or (kc, part, met) not in R:
                    continue
                d = R[ko, part, met] - R[kc, part, met]
                lo, hi, nx = ci(d)
                srows.append({"colonna": f"{ko} - {kc}", "metodo": f"{LABEL[ko]} - {LABEL[kc]}", "insieme": part,
                              "metrica": met, "valore": float(d[0]), "ic_lo": lo, "ic_hi": hi,
                              "replicates_excluded": nx, "riga": "delta"})
            for fac in strata:
                for met in ("AUC", "rank1"):
                    dl = R[ko, f"{fac}:L", met] - R[kc, f"{fac}:L", met]
                    dh = R[ko, f"{fac}:H", met] - R[kc, f"{fac}:H", met]
                    lo, hi, nx = ci(dh - dl)
                    srows.append({"colonna": f"{ko} - {kc}", "metodo": f"{LABEL[ko]} - {LABEL[kc]}",
                                  "insieme": f"{fac}:H-L", "metrica": met, "valore": float(dh[0] - dl[0]),
                                  "ic_lo": lo, "ic_hi": hi, "replicates_excluded": nx, "riga": "interaction"})
    # share of the global AUC gap per stratum (1 - AUC = weighted mean of the FAR of the same-person pairs)
    for ko in MAIN:
        for kc in COMP:
            fo, fcmp = pair_far(cols[ko], gen), pair_far(cols[kc], gen)
            for fac, (s, _) in strata.items():
                ps = np.maximum(s[iu], s[ju])[gen]
                tot = (fcmp - fo).sum()
                for k, st in enumerate(STRATA):
                    srows.append({"colonna": f"{ko} - {kc}", "metodo": f"{LABEL[ko]} - {LABEL[kc]}",
                                  "insieme": f"{fac}:{st}", "metrica": "gap_share_AUC",
                                  "valore": float((fcmp - fo)[ps == k].sum() / tot), "ic_lo": np.nan,
                                  "ic_hi": np.nan, "replicates_excluded": 0, "riga": "decomposition"})

    def row(col, part, met, kind):
        return next(r for r in srows if r["colonna"] == col and r["insieme"] == part and r["metrica"] == met
                    and r["riga"] == kind)

    for fac in strata:
        inter = [row(f"{ko} - {kc}", f"{fac}:H-L", "AUC", "interaction") for ko in MAIN for kc in COMP]
        below = [r["ic_hi"] < 0 for r in inter]
        v = "SUPPORTATA" if all(below) else "NON SUPPORTATA" if not any(below) else "PARZIALE"
        gap = [row(f"{ko} - {kc}", p, "AUC", "delta") for ko in MAIN for kc in COMP
               for p in ((f"{fac}:L", "quasi_neutro") if fac == "expr" else (f"{fac}:L",))]
        explains = v == "SUPPORTATA" and all(r["ic_hi"] >= 0 for r in gap)
        verdict[fac] = {"verdict": v, "explains_the_gap": explains,
                        "interazioni_AUC": {r["colonna"]: [r["valore"], r["ic_lo"], r["ic_hi"]] for r in inter},
                        "delta_AUC_basso": {f"{r['colonna']} @ {r['insieme']}": [r["valore"], r["ic_lo"], r["ic_hi"]]
                                            for r in gap}}

    # H3: share of the advantage due to size
    zrows = []
    for ko in MAIN:
        for tag, km, kn in (("ICP", "icp|mm", "icp|cs"), ("NoW", "now_metrical|mm", "now_original|mm")):
            for met in ("AUC", "rank1"):
                num = R[km, "all", met] - R[kn, "all", met]
                den = R[km, "all", met] - R[ko, "all", met]
                f = np.where(den != 0, num / np.where(den != 0, den, 1.0), np.nan)
                for q, x in (("numerator (with size - without)", num), ("denominator (competitor - ours)", den),
                             ("f = size share", f)):
                    lo, hi, nx = ci(x)
                    zrows.append({"nostro": ko, "family": tag, "metrica": met, "grandezza": q, "valore": float(x[0]),
                                  "ic_lo": lo, "ic_hi": hi, "replicates_excluded": nx})
    num_ok = next(r for r in zrows if r["family"] == "ICP" and r["metrica"] == "AUC"
                  and r["grandezza"].startswith("numeratore"))["ic_lo"] > 0
    f_icp = [next(r for r in zrows if r["nostro"] == ko and r["family"] == "ICP" and r["metrica"] == "AUC"
                  and r["grandezza"].startswith("f"))["valore"] for ko in MAIN]
    verdict["size"] = {"verdict": ("SUPPORTATA" if num_ok and min(f_icp) >= 0.5 else "PARZIALE" if num_ok
                                    else "NON SUPPORTATA"), "f_ICP_AUC": dict(zip(MAIN, f_icp)),
                       "numeratore_ICP_AUC_sopra_0": bool(num_ok)}

    # H2 (and continuous H1): Spearman between per-scan statistic and excess error x_i
    qrows = []
    gi, gj = iu[gen], ju[gen]
    for ko in MAIN:
        for kc in COMP:
            x = pair_far(cols[ko], gen) - pair_far(cols[kc], gen)
            xi = (np.bincount(gi, x, n) + np.bincount(gj, x, n)) / (np.bincount(gi, None, n) + np.bincount(gj, None, n))
            for st in ("expr_mm",) + RAW_STATS + PATCH_STATS:
                rho = spearman_boot(Q[st], xi, subj, counts)
                lo, hi, nx = ci(rho)
                qrows.append({"nostro": ko, "concorrente": kc, "statistica": st, "spearman": float(rho[0]),
                              "ic_lo": lo, "ic_hi": hi, "replicates_excluded": nx})
    desc = {st: {"mediana": float(np.median(Q[st])), "p5": float(np.percentile(Q[st], 5)),
                 "p95": float(np.percentile(Q[st], 95))} for st in ("expr_mm",) + RAW_STATS + PATCH_STATS}

    EVID.mkdir(parents=True, exist_ok=True)
    for fname, rows in (("strata.csv", srows), ("size.csv", zrows), ("quality.csv", qrows)):
        with open(EVID / fname, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    sizes = {fac: {"tagli": cut, "scans": [int((s == k).sum()) for k in range(3)],
                   "coppie_same_person": [int((np.maximum(s[iu], s[ju])[gen] == k).sum()) for k in range(3)]}
             for fac, (s, cut) in strata.items()}
    summary = {"n_scans": n, "n_subjects": ns, "n_pairs": len(iu), "n_genuine": int(gen.sum()), "strati": sizes,
               "quasi_neutro": {"scans": int(low.sum()), "soggetti_con_coppie": int(len(
                   [s for s in np.unique(subj[li]) if (subj[li] == s).sum() > 1])),
                   "coppie_same_person": int((sub_pairs & gen).sum())},
               "statistiche": desc, "verdicts": verdict, "controllo_metrics_globali_max_abs": check,
               "replicates": ei.N_BOOT, "seme": ei.BOOT_SEED, "seconds": time.time() - t0, **ei.stamp()}
    ei.atomic_json(EVID / "summary.json", summary)
    write_results(srows, zrows, qrows, summary)
    print(f"[fd] analyze: {json.dumps({k: v['verdict'] for k, v in verdict.items()})}, {time.time() - t0:.0f}s",
          flush=True)


def write_results(srows: list, zrows: list, qrows: list, summary: dict) -> None:
    def get(col, part, met, kind="metrica"):
        return next((r for r in srows if r["colonna"] == col and r["insieme"] == part and r["metrica"] == met
                     and r["riga"] == kind), None)

    def cell(r, sign=False):
        if r is None:
            return "-"
        f = "{:+.3f}" if sign else "{:.3f}"
        return f"{f.format(r['valore'])} [{f.format(r['ic_lo'])}, {f.format(r['ic_hi'])}]"

    keys = [k for k, *_ in ei.COLUMNS] + ["oracle|cs"]
    st = summary["strati"]
    L = ["# FaMoS as a domain boundary: expression, scan quality, size", "",
         "Generated by `experiments/famos_domain/fd.py analyze` (rules in `RULES.md`, written and committed before the numbers). "
         "Distances of `external_famos_id` (protocol <commit>), no new ones. DESCRIPTIVE reading; 95% percentile CI, "
         f"{summary['replicates']} replicates over subjects (seed {summary['seme']}). Check: global metrics equal to "
         f"`external_famos_id/metrics.csv` (maximum deviation {summary['controllo_metrics_globali_max_abs']:.1e}).", "",
         "## Verdicts", ""]
    for fac, lab in (("expr", "H1 expression"), ("quality", "H2 scan quality"), ("size", "H3 size")):
        v = summary["verdicts"][fac]
        extra = (f"; explains the gap: {'yes' if v['explains_the_gap'] else 'no'}" if "explains_the_gap" in v else
                 f"; f_ICP(AUC) = {', '.join(f'{x:.2f}' for x in v['f_ICP_AUC'].values())} (s1234, s2345)")
        L.append(f"- **{lab}**: {v['verdict']}{extra}.")
    for fac, title in FACTORS.items():
        s = st[fac]
        L += ["", f"## {title}", "",
              f"Terciles t1 = {s['tagli'][0]:.3f}, t2 = {s['tagli'][1]:.3f}; scans L/M/H "
              f"{'/'.join(map(str, s['scans']))}; same-person pairs per stratum (of the "
              f"{'more expressive' if fac == 'expr' else 'worse'} scan) {'/'.join(map(str, s['coppie_same_person']))}.",
              "", "AUC_k: same person of stratum k against all the pairs of different persons. rank-1_k: queries of the "
              "stratum, full gallery.", "",
              "| method | AUC L | AUC M | AUC H | rank-1 L | rank-1 M | rank-1 H |", "|---|---|---|---|---|---|---|"]
        for k in keys:
            L.append(f"| {LABEL[k]} | " + " | ".join(cell(get(k, f"{fac}:{x}", m)) for m in ("AUC", "rank1")
                                                     for x in STRATA) + " |")
        L += ["", "Delta ours - competitor per stratum (positive = ours better) and interaction Delta_H - Delta_L.",
              "", "| ours - competitor | dAUC L | dAUC M | dAUC H | AUC interaction | rank-1 interaction | "
              "share of the AUC gap L/M/H |", "|---|---|---|---|---|---|---|"]
        for ko in MAIN:
            for kc in [k for k, *_ in ei.COMPETITORS]:
                c = f"{ko} - {kc}"
                share = [get(c, f"{fac}:{x}", "gap_share_AUC", "decomposition") for x in STRATA]
                L.append(f"| {LABEL[ko]} - {LABEL[kc]} | "
                         + " | ".join(cell(get(c, f"{fac}:{x}", "AUC", "delta"), True) for x in STRATA)
                         + f" | {cell(get(c, f'{fac}:H-L', 'AUC', 'interaction'), True)}"
                         + f" | {cell(get(c, f'{fac}:H-L', 'rank1', 'interaction'), True)} | "
                         + ("/".join(f"{r['valore']:.2f}" for r in share) if share[0] else "-") + " |")
        if fac == "expr":
            qn = summary["quasi_neutro"]
            L += ["", f"### Almost neutral subset (L only: {qn['scans']} scans, {qn['soggetti_con_coppie']} "
                  f"subjects with at least one pair, {qn['coppie_same_person']} same-person pairs)", "",
                  "| method | rank-1 | AUC | d rank-1 (s1234 - method) | d AUC (s1234 - method) |", "|---|---|---|---|---|"]
            for k in keys:
                L.append(f"| {LABEL[k]} | {cell(get(k, 'quasi_neutro', 'rank1'))} | {cell(get(k, 'quasi_neutro', 'AUC'))}"
                         f" | {cell(get(f'{MAIN[0]} - {k}', 'quasi_neutro', 'rank1', 'delta'), True)}"
                         f" | {cell(get(f'{MAIN[0]} - {k}', 'quasi_neutro', 'AUC', 'delta'), True)} |")
        L += ["", "Secondary (AUC_k with only the pairs of different persons of the same stratum), for the readings of the "
              "verdict:", "", "| method | L | M | H |", "|---|---|---|---|"]
        for k in MAIN + COMP:
            L.append(f"| {LABEL[k]} | " + " | ".join(cell(get(k, f"{fac}:{x}", "AUC_imp_strato")) for x in STRATA)
                     + " |")
    L += ["", "## H3 size", "", "Size-only predictor (|CS_i - CS_j|, CS of the patch in mm):", "",
          "| rank-1 | mAP | AUC | EER |", "|---|---|---|---|",
          "| " + " | ".join(cell(get("oracle|cs", "all", m)) for m in ("rank1", "mAP", "AUC", "EER")) + " |", "",
          "Share of the advantage due to size, f = (with size - without) / (competitor with size - ours):", "",
          "| ours | family | metric | quantity | value [CI] |", "|---|---|---|---|---|"]
    for r in zrows:
        L.append(f"| {LABEL[r['nostro']]} | {r['family']} | {r['metrica']} | {r['grandezza']} | {cell(r, True)} |")
    L += ["", "## H2 (and continuous H1): Spearman between per-scan statistic and excess error", "",
          "x_i = c_i(ours) - c_i(competitor), c_i = mean share of pairs of different persons closer than the "
          "same-person pairs containing i; rho > 0 = the statistic grows where ours errs more.", "",
          "| statistic | median [p5, p95] | " + " | ".join(f"{LABEL[ko].split(',')[0]} - {LABEL[kc]}" for ko in MAIN
                                                    for kc in COMP) + " |", "|---|---|" + "---|" * 4]
    for s in ("expr_mm",) + RAW_STATS + PATCH_STATS:
        d = summary["statistiche"][s]
        cells = [next(r for r in qrows if r["nostro"] == ko and r["concorrente"] == kc and r["statistica"] == s)
                 for ko in MAIN for kc in COMP]
        L.append(f"| {s} | {d['mediana']:.4g} [{d['p5']:.4g}, {d['p95']:.4g}] | "
                 + " | ".join(f"{r['spearman']:+.2f} [{r['ic_lo']:+.2f}, {r['ic_hi']:+.2f}]" for r in cells) + " |")
    L += ["", "Files: `strata.csv` (metrics, deltas, interactions and decomposition per stratum), `size.csv`, `quality.csv`, "
          "`summary.json`, figure `fig_famos_expr.pdf` (`fig_famos_expr.py`).", ""]
    out = EVID / "results.md"
    tail = out.read_text().split(MARK, 1)[1] if out.exists() and MARK in out.read_text() else "\n"
    out.write_text("\n".join(L) + "\n" + MARK + tail)


# ------------------------------------------------------------------------------------------ main

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("step", choices=("stats", "analyze"))
    p.add_argument("--workers", type=int, default=16)
    a = p.parse_args()
    if a.step == "stats":
        stats(a.workers)
    else:
        analyze()


if __name__ == "__main__":
    main()
