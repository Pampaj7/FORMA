#!/usr/bin/env python3
"""Tables of the evaluation on NoW validation: (a) official NoW, (b) distances from the
scan, (c) rankings and concordance with NoW, (d) identity across reconstructions.

    experiments/run.sh experiments/recon/now_summarize.py

Protocol: ``experiments/runs/now_eval/protocol.md``, written before the numbers and copied at the top of
``summary.md``.  The bootstrap resamples the 20 subjects (1000 replicates, seed 1234) and the
same replicates serve all the rows, so the deltas are paired.  The functions of the
identity protocol (``weighted_auc``, ``bootstrap_counts``, ``ci``) are imported from
``experiments/zs3dmm/zs_expr_summarize.py``, not rewritten.

Inputs: ``now_official_<method>.csv`` and the per-vertex distances in
``<WORK_ROOT>/official`` (now_official.py), ``gt_<metric>_<method>.csv`` (now_latent.py,
now_geometric.py, now_arcface.py), the matrices between reconstructions in ``<WORK_ROOT>/pairs``.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))
sys.path.insert(0, str(THIS_DIR.parent / "zs3dmm"))

import now_common as common  # noqa: E402
from zs_expr_summarize import bootstrap_counts, ci, weighted_auc  # noqa: E402

# metric -> (prefix of the gt csv, column, matrix file, key in the matrix)
METRICS = {
    "latent_joint": ("latent_joint", "latent_joint", "latent_joint", "D"),
    "chamfer_raw": ("geometric", "chamfer_raw", "geometric", "chamfer_raw"),
    "icp_chamfer_mm": ("geometric", "icp_chamfer_mm", "geometric", "icp_chamfer_mm"),
    "arcface_normals": ("arcface_normals", "arcface_normals", "arcface_normals", "D"),
    "arcface_shaded": ("arcface_shaded", "arcface_shaded", "arcface_shaded", "D"),
}
LABEL = {
    "now": "official NoW (mm)",
    "latent_joint": "joint latent BFM+ICT",
    "chamfer_raw": "raw Chamfer (maxabs)",
    "icp_chamfer_mm": "ICP + Chamfer (mm)",
    "arcface_normals": "ArcFace on normal map",
    "arcface_shaded": "ArcFace on shaded render (secondary)",
}
PRIMARY_DELTA = ("latent_joint", "chamfer_raw")
BIN_MM = 0.0005  # resolution of the bootstrap median of the NoW distances


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--methods", type=str, default=",".join(common.METHODS))
    p.add_argument("--n-bootstrap", type=int, default=1000)
    p.add_argument("--seed", type=int, default=1234)
    return p.parse_args()


def fmt(point: float, lo: float, hi: float, digits: int = 3, signed: bool = False) -> str:
    f = f"{{:{'+' if signed else ''}.{digits}f}}"
    return f"{f.format(point)} [{f.format(lo)}, {f.format(hi)}]"


# ----------------------------------------------------------------------- loading

def load_table(methods, items) -> tuple[pd.DataFrame, list[str]]:
    """One row per (reconstruction, method): NoW per image and all the distances from the scan."""
    frames = []
    for m in methods:
        df = pd.DataFrame(common.read_rows(common.official_csv_path(m)))[["name", "now_median", "now_mean"]]
        for metric, (prefix, col, _, _) in METRICS.items():
            path = common.gt_csv_path(prefix, m)
            if not path.exists():
                print(f"[now-sum] WARNING: missing {path.name}, {metric} skipped for {m}", flush=True)
                continue
            df = df.merge(pd.DataFrame(common.read_rows(path))[["name", col]], on="name", how="outer")
        df["method"] = m
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    meta = pd.DataFrame([{"name": it.name, "subject": it.subject, "challenge": it.challenge} for it in items])
    df = df.merge(meta, on="name", how="left")
    cols = ["now_median", "now_mean"] + [c for c in METRICS if c in df]
    df[cols] = df[cols].astype(float)
    metrics = [c for c in METRICS if c in df and df[c].notna().all()]
    return df, metrics


def official_distances(method: str) -> dict[str, np.ndarray]:
    res = np.load(common.WORK_ROOT / "official" / f"{method}_computed_distances.npy", allow_pickle=True).item()
    return {str(f): np.asarray(d, dtype=np.float64) for f, d in zip(res["input_files"], res["computed_distances"])}


# ----------------------------------------------------------------------- (a) and NoW score

def now_stats(dists: dict, images: list[str], subj_of: dict, subjects: list[str], counts: np.ndarray) -> dict:
    """Median/mean/std of all the concatenated distances, plus bootstrap replicates (subjects)."""
    cat = np.concatenate([dists[i] for i in images])
    out = {"median": float(np.median(cat)), "mean": float(cat.mean()), "std": float(cat.std()),
           "n_images": len(images), "n_distances": int(cat.size)}
    edges = np.arange(0.0, cat.max() + 2 * BIN_MM, BIN_MM)
    H = np.zeros((len(subjects), len(edges) - 1))
    sums, ns = np.zeros(len(subjects)), np.zeros(len(subjects))
    s2i = {s: k for k, s in enumerate(subjects)}
    for i in images:
        k = s2i[subj_of[i]]
        H[k] += np.histogram(dists[i], bins=edges)[0]
        sums[k] += dists[i].sum()
        ns[k] += dists[i].size
    med, mean = [], []
    for c in counts:
        cum = np.cumsum(c @ H)
        j = int(np.searchsorted(cum, 0.5 * cum[-1]))
        med.append(0.5 * (edges[j] + edges[j + 1]))
        mean.append(float(c @ sums / (c @ ns)))
    out["median_reps"], out["mean_reps"] = np.asarray(med), np.asarray(mean)
    return out


# ----------------------------------------------------------------------- (c) concordance

def kendall_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Kendall tau per row between two orderings of the same k methods (rows = images)."""
    k = a.shape[1]
    num, n = 0.0, 0
    for i in range(k):
        for j in range(i + 1, k):
            num = num + np.sign(a[:, i] - a[:, j]) * np.sign(b[:, i] - b[:, j])
            n += 1
    return num / n


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


PREREGISTERED = ("3ddfa_v2", "synergynet", "prnet")


def concordance(dc, methods, metrics, names, by_name, s2i, counts):
    """Concordance with NoW on a set of methods: tau per image and Spearman per
    reconstruction, with bootstrap replicates over the subjects; plus the preregistered delta."""
    dc = dc[dc["method"].isin(methods)]
    wide = {col: dc.pivot(index="name", columns="method", values=col)[methods].loc[names]
            for col in ["now_median"] + metrics}
    img_s = np.asarray([s2i[by_name[n].subject] for n in names])
    rows_s = dc["s"].to_numpy()
    conc, reps = [], {}
    for metric in metrics:
        tau_i = kendall_rows(wide[metric].to_numpy(), wide["now_median"].to_numpy())
        t_reps = np.asarray([(c[img_s] * tau_i).sum() / c[img_s].sum() for c in counts])
        x, y = dc[metric].to_numpy(), dc["now_median"].to_numpy()
        rho = spearman(x, y)
        r_reps = np.asarray([spearman(x[idx], y[idx]) for idx in
                             (np.repeat(np.arange(len(x)), c[rows_s]) for c in counts)])
        reps[metric] = (t_reps, r_reps)
        conc.append({"metric": metric, "methods": "+".join(methods), "tau_image": float(tau_i.mean()),
                     **dict(zip(("tau_image_ci_low", "tau_image_ci_high"), ci(np.concatenate([[tau_i.mean()], t_reps])))),
                     "spearman": rho, **dict(zip(("spearman_ci_low", "spearman_ci_high"), ci(np.concatenate([[rho], r_reps])))),
                     **{f"spearman_{m}": spearman(dc.loc[dc["method"] == m, metric], dc.loc[dc["method"] == m, "now_median"])
                        for m in methods}})
    deltas = []
    a_, b_ = PRIMARY_DELTA
    if a_ in reps and b_ in reps:
        ra = next(r for r in conc if r["metric"] == a_)
        rb = next(r for r in conc if r["metric"] == b_)
        for col, j in (("tau_image", 0), ("spearman", 1)):
            d = reps[a_][j] - reps[b_][j]
            point = float(ra[col] - rb[col])
            lo, hi = ci(np.concatenate([[point], d]))
            deltas.append({"methods": "+".join(methods), "concordance": col, "delta": point,
                           "ci_low": lo, "ci_high": hi, "p_le0": float((d <= 0).mean())})
    return conc, reps, deltas


# ----------------------------------------------------------------------- (d) identity

def retrieval(D: np.ndarray, subj: np.ndarray, n_subj: int, queries: np.ndarray, gallery: np.ndarray):
    """rank of the correct subject for each query: query-subject distance = minimum over the meshes
    of that subject in the gallery, query excluded."""
    Dq = D[np.ix_(queries, gallery)].astype(np.float64)
    Dq[queries[:, None] == gallery[None, :]] = np.inf
    dS = np.full((len(queries), n_subj), np.inf)
    for s in range(n_subj):
        cols = subj[gallery] == s
        if cols.any():
            dS[:, s] = Dq[:, cols].min(axis=1)
    true = dS[np.arange(len(queries)), subj[queries]]
    keep = np.isfinite(true)
    rank = 1 + (dS < true[:, None]).sum(1) + 0.5 * ((dS == true[:, None]).sum(1) - 1)
    return queries[keep], rank[keep]


def recog_values(D, subj, n_subj, block, chal, counts) -> dict:
    n = len(subj)
    if block == "all":
        queries, gallery = np.arange(n), np.arange(n)
        iu, ju = np.triu_indices(n, 1)
    else:  # non-neutral queries, neutral gallery
        neutral = chal == "multiview_neutral"
        queries, gallery = np.flatnonzero(~neutral), np.flatnonzero(neutral)
        iu, ju = (x.ravel() for x in np.meshgrid(queries, gallery, indexing="ij"))
    q, rank = retrieval(D, subj, n_subj, queries, gallery)
    hit, ap, qs = (rank == 1).astype(float), 1.0 / rank, subj[q]
    sa, sb = subj[iu], subj[ju]
    score, gen = -D[iu, ju], sa == sb
    out = {"rank1": [hit.mean()], "map": [ap.mean()], "auc": [weighted_auc(score, gen, np.ones(len(score)))],
           "n_queries": len(q), "n_pairs": len(score), "n_genuine": int(gen.sum())}
    for c in counts:
        wq = c[qs].astype(np.float64)
        out["rank1"].append((wq * hit).sum() / wq.sum())
        out["map"].append((wq * ap).sum() / wq.sum())
        out["auc"].append(weighted_auc(score, gen, np.where(gen, c[sa], c[sa] * c[sb]).astype(np.float64)))
    for k in ("rank1", "map", "auc"):
        out[k] = np.asarray(out[k])
    return out


def _recog_task(task):
    key, D, subj, n_subj, block, chal, counts = task
    return key, recog_values(D, subj, n_subj, block, chal, counts)


def load_pair_matrix(metric: str, method: str, names: list[str]) -> np.ndarray | None:
    _, _, stem, key = METRICS[metric]
    path = common.pair_matrix_path(stem, method)
    if not path.exists():
        return None
    with np.load(path) as z:
        pos = {str(n): k for k, n in enumerate(z["names"])}
        idx = np.asarray([pos[n] for n in names])
        return np.asarray(z[key], dtype=np.float64)[np.ix_(idx, idx)]


# ----------------------------------------------------------------------- main

def main() -> None:
    args = parse_args()
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    items = common.load_items()
    subjects = common.subjects_of(items)
    s2i = {s: k for k, s in enumerate(subjects)}
    counts = bootstrap_counts(len(subjects), args.n_bootstrap, args.seed)
    df, metrics = load_table(methods, items)
    print(f"[now-sum] complete metrics: {metrics}", flush=True)

    # Common set: images with NoW and all metrics for all methods.
    ok = df.dropna(subset=["now_median"] + metrics).groupby("name")["method"].nunique()
    common_names = sorted(ok[ok == len(methods)].index)
    by_name = {it.name: it for it in items}
    subj_of_image = {it.image: it.subject for it in items}
    common_images = [by_name[n].image for n in common_names]
    dc = df[df["name"].isin(common_names)].copy()
    dc["s"] = dc["subject"].map(s2i)

    # (a) official NoW -----------------------------------------------------------------
    official, a_rows = {}, []
    for m in methods:
        dists = official_distances(m)
        official[m] = now_stats(dists, common_images, subj_of_image, subjects, counts)
        n_all = len(dists)
        all_stats = json.loads(common.official_csv_path(m).with_suffix(".json").read_text())["params"]
        for block, imgs in [("common", common_images)] + [
                (c, [i for i in common_images if f"/{c}/" in i]) for c in common.CHALLENGES]:
            cat = np.concatenate([dists[i] for i in imgs]) if imgs else np.zeros(1)
            a_rows.append({"method": m, "block": block, "n_images": len(imgs), "median": float(np.median(cat)),
                           "mean": float(cat.mean()), "std": float(cat.std())})
        a_rows.append({"method": m, "block": "tutte (json ufficiale)", "n_images": n_all,
                       **{k: all_stats["challenge_stats"]["all"][k] for k in ("median", "mean", "std")},
                       "missing": all_stats["num_missing_files"]})
    a_table = pd.DataFrame(a_rows)

    # (b) + (c) rankings -------------------------------------------------------------
    scores = {"now": {m: (official[m]["median"], official[m]["median_reps"]) for m in methods}}
    for metric in metrics:
        scores[metric] = {}
        for m in methods:
            sub = dc[dc["method"] == m]
            v, s = sub[metric].to_numpy(), sub["s"].to_numpy()
            reps = np.asarray([(c[s] * v).sum() / c[s].sum() for c in counts])
            scores[metric][m] = (float(v.mean()), reps)
    rank_rows, tau_rows = [], []
    now_point = np.asarray([scores["now"][m][0] for m in methods])
    now_reps = np.stack([scores["now"][m][1] for m in methods], axis=1)
    for metric, per in scores.items():
        point = np.asarray([per[m][0] for m in methods])
        reps = np.stack([per[m][1] for m in methods], axis=1)
        first = np.bincount(reps.argmin(1), minlength=len(methods)) / len(reps)
        for r, k in enumerate(np.argsort(point)):
            lo, hi = ci(np.concatenate([[point[k]], reps[:, k]]))
            rank_rows.append({"metric": metric, "rank": r + 1, "method": methods[k], "score": point[k],
                              "ci_low": lo, "ci_high": hi, "p_first": first[k]})
        if metric != "now":
            t_point = float(kendall_rows(point[None], now_point[None])[0])
            t_reps = kendall_rows(reps, now_reps)
            tau_rows.append({"metric": metric, "tau": t_point, "tau_boot_mean": float(t_reps.mean()),
                             "p_tau1": float((t_reps == 1).mean())})
    rank_table, tau_table = pd.DataFrame(rank_rows), pd.DataFrame(tau_rows)

    # Concordance per image and per reconstruction.  PRIMARY on the 3 preregistered methods;
    # with MICA (deviation from the protocol) secondary; MICA with Loop x2 as sensitivity.
    prereg = [m for m in PREREGISTERED if m in methods]
    conc, conc_reps, deltas_c = concordance(dc, prereg, metrics, common_names, by_name, s2i, counts)
    conc_all, _, deltas_all = concordance(dc, methods, metrics, common_names, by_name, s2i, counts)
    mica_last, sens = {}, None
    if "mica" in methods:
        for col in ["now_median"] + metrics:
            w = dc.pivot(index="name", columns="method", values=col)[methods].loc[common_names]
            mica_last[col] = int((w.to_numpy().argmax(1) == methods.index("mica")).sum())
        loop_path = common.gt_csv_path("latent_joint", "mica_loop2")
        if loop_path.exists():
            loop = {r["name"]: float(r["latent_joint"]) for r in common.read_rows(loop_path)}
            dl = dc.copy()
            is_mica = dl["method"] == "mica"
            dl.loc[is_mica, "latent_joint"] = dl.loc[is_mica, "name"].map(loop).to_numpy()
            sens_conc, _, _ = concordance(dl, methods, ["latent_joint"], common_names, by_name, s2i, counts)
            sub = dc[is_mica].set_index("name").loc[common_names]
            native, looped = sub["latent_joint"].to_numpy(), np.asarray([loop[n] for n in common_names])
            ss = sub["s"].to_numpy()
            pen = native - looped
            pen_reps = np.asarray([(c[ss] * pen).sum() / c[ss].sum() for c in counts])
            others = dc[dc["method"].isin(prereg)].groupby("method")["latent_joint"].mean()
            wl = dl.pivot(index="name", columns="method", values="latent_joint")[methods].loc[common_names]
            sens = {"conc": sens_conc[0], "penalty": float(pen.mean()),
                    "penalty_ci": ci(np.concatenate([[pen.mean()], pen_reps])),
                    "native_mean": float(native.mean()), "loop_mean": float(looped.mean()),
                    "others": others.to_dict(),
                    "mica_last_loop": int((wl.to_numpy().argmax(1) == methods.index("mica")).sum())}

    # (d) identity across reconstructions -----------------------------------------------------
    tasks = []
    for m in methods:
        names = [n for n in common_names]
        subj = np.asarray([s2i[by_name[n].subject] for n in names])
        chal = np.asarray([by_name[n].challenge for n in names])
        for metric in metrics:
            D = load_pair_matrix(metric, m, names)
            if D is None:
                print(f"[now-sum] WARNING: matrix {metric} {m} missing", flush=True)
                continue
            for block in ("all", "neutral_gallery"):
                tasks.append(((m, metric, block), D, subj, len(subjects), block, chal, counts))
    rec = {}
    with mp.get_context("fork").Pool(min(int(os.environ.get("SLURM_CPUS_PER_TASK", "4")), 16)) as pool:
        for key, vals in pool.imap_unordered(_recog_task, tasks):
            rec[key] = vals
    rec_rows, rec_deltas = [], []
    for (m, metric, block), v in sorted(rec.items()):
        r = {"method": m, "metric": metric, "block": block, "n_queries": v["n_queries"],
             "n_pairs": v["n_pairs"], "n_genuine": v["n_genuine"]}
        for k in ("rank1", "map", "auc"):
            r[k], (r[f"{k}_ci_low"], r[f"{k}_ci_high"]) = float(v[k][0]), ci(v[k])
        rec_rows.append(r)
        if metric != "latent_joint" and (m, "latent_joint", block) in rec:
            a = rec[(m, "latent_joint", block)]
            r = {"method": m, "block": block, "baseline": metric}
            for k in ("rank1", "map", "auc"):
                d = a[k] - v[k]
                r[k], (r[f"{k}_ci_low"], r[f"{k}_ci_high"]) = float(d[0]), ci(d)
                r[f"{k}_p_le0"] = float((d[1:] <= 0).mean())
            rec_deltas.append(r)
    rec_table, rec_delta_table = pd.DataFrame(rec_rows), pd.DataFrame(rec_deltas)

    # Outputs ----------------------------------------------------------------------------
    out = common.OUT_ROOT
    a_table.to_csv(out / "official.csv", index=False)
    rank_table.to_csv(out / "ranking.csv", index=False)
    tau_table.to_csv(out / "ranking_kendall.csv", index=False)
    pd.DataFrame(conc + conc_all + ([sens["conc"]] if sens else [])).to_csv(out / "concordance.csv", index=False)
    pd.DataFrame(deltas_c + deltas_all).to_csv(out / "concordance_paired.csv", index=False)
    rec_table.to_csv(out / "recognition.csv", index=False)
    rec_delta_table.to_csv(out / "recognition_paired.csv", index=False)

    L = [(out / "protocol.md").read_text().rstrip(), "\n---\n", "# Results\n",
         f"Methods: {', '.join(methods)}. Common set: {len(common_names)} images out of {len(items)} "
         f"(reconstructed by all methods and with all metrics), {len(subjects)} subjects. "
         f"95% CI bootstrap over the subjects, {args.n_bootstrap} replicates, seed {args.seed}.\n",
         "## (a) Official NoW error (mm)\n",
         "| method | block | images | median | mean | std |", "| --- | --- | --- | --- | --- | --- |"]
    for r in a_rows:
        L.append(f"| {r['method']} | {r['block']} | {r['n_images']} | {r['median']:.3f} | {r['mean']:.3f} | {r['std']:.3f} |")
    sc_path = out / "official_selfcheck.json"
    if sc_path.exists():
        sc = json.loads(sc_path.read_text())
        L.append("\nCheck of the official code (scan as a prediction of itself): "
                 + "; ".join(f"{Path(r['image']).parts[0]} median {r['median_mm']:.4f} mm, max {r['max_mm']:.4f} mm"
                             for r in sc) + ".")

    L += ["\n## (b) Reconstruction-scan distance and (c) ranking of the methods\n",
          "Score: NoW = official median over the common set; the others = mean of the distances per "
          "reconstruction. Small = better. `p_first` = fraction of replicates in which the method is first.\n",
          "| metric | " + " | ".join(f"{k + 1}." for k in range(len(methods)))
          + " | Kendall tau with NoW (point; bootstrap mean; P(tau=1)) |",
          "| --- | " + " | ".join("---" for _ in methods) + " | --- |"]
    taus = tau_table.set_index("metric") if not tau_table.empty else None
    for metric in ["now"] + metrics:
        sub = rank_table[rank_table["metric"] == metric].sort_values("rank")
        d = 2 if metric in ("now", "icp_chamfer_mm") else 4
        cells = [f"{r.method} {fmt(r.score, r.ci_low, r.ci_high, d)} ({r.p_first:.2f})" for r in sub.itertuples()]
        t = "-" if metric == "now" else (f"{taus.loc[metric, 'tau']:+.2f}; {taus.loc[metric, 'tau_boot_mean']:+.2f}; "
                                         f"{taus.loc[metric, 'p_tau1']:.2f}")
        L.append(f"| {LABEL[metric]} | " + " | ".join(cells) + f" | {t} |")

    def conc_md(rows, ms):
        out = ["| metric | tau per image [CI] | Spearman [CI] | " + " | ".join(f"Spearman {m}" for m in ms) + " |",
               "| --- | --- | --- | " + " | ".join("---" for _ in ms) + " |"]
        for r in rows:
            out.append(f"| {LABEL[r['metric']]} | {fmt(r['tau_image'], r['tau_image_ci_low'], r['tau_image_ci_high'])} | "
                       f"{fmt(r['spearman'], r['spearman_ci_low'], r['spearman_ci_high'])} | "
                       + " | ".join(f"{r[f'spearman_{m}']:.3f}" for m in ms) + " |")
        return out

    def delta_md(ds):
        return (f"\nPreregistered paired delta {LABEL[PRIMARY_DELTA[0]]} - {LABEL[PRIMARY_DELTA[1]]}: "
                + "; ".join(f"{r['concordance']} {fmt(r['delta'], r['ci_low'], r['ci_high'], signed=True)} "
                            f"(P<=0 {r['p_le0']:.3f})" for r in ds) + ".")

    L += ["\n### PRIMARY: concordance with NoW on the 3 preregistered methods\n",
          f"Methods: {', '.join(prereg)} (those of the protocol). Per image: Kendall tau between the order of the methods "
          "by the metric and by the median NoW error of the image, averaged over the images. Per reconstruction: "
          "Spearman over all reconstructions of the methods; next to it the Spearman within each method.\n",
          *conc_md(conc, prereg)]
    if deltas_c:
        L.append(delta_md(deltas_c))
    if "mica" in methods:
        L += ["\n### Secondary: with MICA (deviation from the protocol)\n",
              "MICA was not among the preregistered methods: it was added later (deviation 1). The sign of the "
              "concordance of the latent depends on MICA: the latent puts MICA LAST (largest distance from the scan "
              f"of the 4 methods) in {mica_last.get('latent_joint', 0)} images out of {len(common_names)}, NoW in "
              f"{mica_last['now_median']}; the other metrics in "
              + ", ".join(f"{mica_last[m]} ({LABEL[m]})" for m in metrics if m != "latent_joint") + ".\n",
              *conc_md(conc_all, methods)]
        if deltas_all:
            L.append(delta_md(deltas_all))
    if sens:
        r = sens["conc"]
        lo, hi = sens["penalty_ci"]
        L += ["\n### Sensitivity: tessellation history of MICA\n",
              "The FLAME crop of MICA has fewer triangles than the target and goes through a 1->4 midpoint subdivision "
              "(faceted surface) before the decimation. Variant: two Loop steps (`igl.loop`, smoothed surface, "
              "`--subdivision loop2`), same decimation, all the "
              f"{len(common_names)} immagini.\n",
              f"- MICA latent from the scan: midpoint {sens['native_mean']:.3f}, Loop x2 {sens['loop_mean']:.3f}; "
              f"penalty of the midpoint history {sens['penalty']:+.3f} [{lo:+.3f}, {hi:+.3f}] (bootstrap CI over the subjects). "
              "Reference, the other methods: " + ", ".join(f"{m} {v:.3f}" for m, v in sens["others"].items()) + ".",
              f"- with Loop x2 the latent puts MICA last in {sens['mica_last_loop']} images out of {len(common_names)} "
              f"(midpoint: {mica_last.get('latent_joint', 0)}).",
              f"- tau per image of the latent on the 4 methods with MICA Loop x2: "
              f"{fmt(r['tau_image'], r['tau_image_ci_low'], r['tau_image_ci_high'])}; Spearman "
              f"{fmt(r['spearman'], r['spearman_ci_low'], r['spearman_ci_high'])}."]

    L += ["\n## (d) Identity across reconstructions\n",
          "Retrieval: query = each reconstruction, distance from the subject = minimum over the other reconstructions of that "
          "subject, rank among 20 subjects (chance: rank-1 0.05). Verification: AUC over all pairs i < j. "
          "Block `neutral_gallery`: non-neutral queries, gallery and pairs only towards multiview_neutral.\n"]
    for block in ("all", "neutral_gallery"):
        L += [f"\n### Block {block}\n", "| method | metric | rank-1 | mAP | verification AUC | queries / pairs |",
              "| --- | --- | --- | --- | --- | --- |"]
        sub = rec_table[rec_table["block"] == block]
        for m in methods:
            for metric in metrics:
                rr = sub[(sub["method"] == m) & (sub["metric"] == metric)]
                if rr.empty:
                    continue
                r = rr.iloc[0]
                L.append(f"| {m} | {LABEL[metric]} | " + " | ".join(fmt(r[k], r[f"{k}_ci_low"], r[f"{k}_ci_high"])
                                                                for k in ("rank1", "map", "auc"))
                         + f" | {r['n_queries']} / {r['n_pairs']} |")
        L += ["\nPaired deltas latent - baseline:\n",
              "| method | baseline | rank-1 delta (P<=0) | mAP delta (P<=0) | AUC delta (P<=0) |", "| --- | --- | --- | --- | --- |"]
        sub = rec_delta_table[rec_delta_table["block"] == block] if not rec_delta_table.empty else rec_delta_table
        for r in sub.itertuples():
            L.append(f"| {r.method} | {LABEL[r.baseline]} | " + " | ".join(
                f"{fmt(getattr(r, k), getattr(r, k + '_ci_low'), getattr(r, k + '_ci_high'), signed=True)} "
                f"({getattr(r, k + '_p_le0'):.3f})" for k in ("rank1", "map", "auc")) + " |")
    (out / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"[now-sum] wrote {out / 'summary.md'}", flush=True)


if __name__ == "__main__":
    main()
