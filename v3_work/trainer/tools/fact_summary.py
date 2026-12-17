#!/usr/bin/env python3
"""Summary of the runs of factorized_protocol.md (factorized, factorized2, ctrlfr; s1234, s2345; steps 10,548 and 21,096)
next to the baselines in mm (experiments/runs/evidence/baselines_mm) and to e108, with the same columns.

    experiments/run.sh v3_work/trainer/tools/fact_summary.py

From the embeddings of the arms (``form`` step of ablations/c3f/eval_body.sh, ``c3f_eval/form_*``):
  * graded, mesh-pair level without crop and cross-topology (``nocrop_cross`` of E12), GT FR, SR, maxabs, per-subject
    bootstrap CI (tools/eval_factorized.boot_rows, 1000 replicates, seed 1234): HIFI3D (primary, FR),
    FaceScape dev neutral, FaceVerse with expressions. Distance: d_F for the factorized ones (also d_P), ||z|| for ctrlfr;
  * rank-1 without crop (zs_expr_summarize: retrieval across different topologies, imported functions): HIFI3D, FaceScape dev
    with expressions, FaceVerse with expressions; the distance is the same as in the graded one;
  * dev score (as in the ablation protocol, here from the embeddings): mean of the maxabs graded of the neutral and
    rank-1 with expressions, FaceScape dev;
  * FaMoS TEST (``c3f_eval/famos/<tag>``) and NoW tau (``c3f_eval/now/<tag>``) if present.
Amendment 4: calibrated d_F (``form_cal``, c of factorized_calibration.csv, tools/fact_calib.py; ``form_cal_ls`` with
the least-squares c) for the factorized ones at the last checkpoint and for C3M (e123, e205, descriptive); verdict
labels from the paired deltas against the baselines in mm (factorized_paired.csv, tools/fact_paired.py); size
analysis (a)-(c), "shape beyond size" rule and dual rule from the same rows. Amendment 5: compositions with the k
of the held-out (factorized_calibration_bl.csv), SR against NICP and ICP cs, exploratory section NOT preregistered after
the preregistered ones (factorized_explore.csv, factorized_calibration_test.csv of fact_paired.py). Writes
experiments/runs/evidence/trainer_v3/factorized_results.md and factorized_results.csv.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

THIS = Path(__file__).resolve().parent
TRAINER = THIS.parent
REPO = TRAINER.parents[1]
for _p in (TRAINER, THIS, REPO / "experiments/zs3dmm"):
    sys.path.insert(0, str(_p))

import eval_factorized as ef  # noqa: E402
import fact_calib  # noqa: E402
import factorized_v3 as fz  # noqa: E402

EV = REPO / "experiments/runs/evidence/trainer_v3"
EVAL = EV / "ablations/c3f_eval"
RUNS = EV / "ablations/c3f_runs"
BL = REPO / "experiments/runs/evidence/baselines_mm"
G = REPO / "datasets/CANONICAL_GT/eval"
ARMS = ("factorized", "factorized2", "ctrlfr", "dual")
SEEDS = (1234, 2345)
EPOCHS = ("036", "072")
STEPS = {"036": 10548, "072": 21096}
DOMS = {"hifi": ("form_hifi", "hifi3d", "HIFI3D/eval_view"), "devfs": ("form_devfs", "facescape", "DEV_FACESCAPE/eval_view"),
        "devfs_expr": ("form_devfs_expr", "facescape", "DEV_FACESCAPE/expr_view"),
        "fv": ("form_fv_expr", "faceverse", "FACEVERSE_ZS/expr_view")}
# C3M (descriptive): (epoch, steps); 293 steps per epoch, 60,000 in total
C3M = (("123", 36039), ("205", 60000))
NB, SEED = 1000, 1234
MARGIN = 0.03                       # amendment 4: non-inferiority on the lower end of the CI of the delta
COMP_EST = "estimated size + ICP cs cal."      # amendment 5: competitor of condition (c)
VERDICT_BL = ("ICP + Chamfer in mm", "NICP on template in mm")
BL_ROWS = (("scale_e108", "e108 (size-blind)"), ("mm_rigid_icp_chamfer", "ICP + Chamfer in mm"),
           ("mm_nicp_p2tri", "NICP per pair in mm"), ("mm_nicp_template", "NICP on template in mm"),
           ("cs_nicp_p2tri", "NICP per pair, mode cs"), ("est_cs", "estimated size (not oracle)"),
           ("oracle_size", "oracle size"), ("chamfer_eval", "Chamfer eval"))
BL_GROUP = {"hifi": "nocrop_cross", "devfs": "nocrop_cross", "fv": "mesh_pair_nocrop"}
BL_DOMAIN = {"hifi": "hifi3d", "devfs": "facescape", "fv": "faceverse"}


def vname(arm: str, seed: int) -> str:
    return arm + ("" if seed == 1234 else f"s{seed}")


def calib_key(arm: str, seed: int, e: str) -> str:
    """Key of fact_calib.CKPTS (and prefix of the columns of fact_paired)."""
    return f"factorizedc3m_e{e}" if arm == "factorizedc3m" else f"{arm}_s{seed}"


def embeddings(dom: str, arm: str, seed: int, e: str) -> Path | None:
    root = EVAL / DOMS[dom][0]
    hits = sorted(root.glob(f"data_*/scale_v3{vname(arm, seed)}fulle{e}*/zs_zeroshot/embeddings.npz"))
    return hits[0] if hits else None


def load_emb(path: Path):
    with np.load(path, allow_pickle=True) as z:
        return (np.asarray(z["Z"], np.float64), [str(s) for s in z["subjects"]], [str(t) for t in z["topologies"]],
                Path(str(z["checkpoint"])))


def model_D(Z: np.ndarray, i: np.ndarray, j: np.ndarray, head: str, dpu: float, cal: dict | None = None) -> dict:
    """fz.model_distances; with ``cal`` (row of factorized_calibration.csv) also calibrated d_F, primary and LS c."""
    out = fz.model_distances(Z, i, j, head, dpu)
    if cal is not None and head in fz.FACTORIZED:
        S = np.exp(np.asarray(Z, np.float64)[:, 0])
        for k, c in (("form_cal", cal["c_median"]), ("form_cal_ls", cal["c_ls"])):
            out[k] = fz.form_distance(S[i], S[j], c * out["shape"])
    return out


def head_of(ckpt: Path):
    import torch
    head = torch.load(ckpt, map_location="cpu", weights_only=False)["args"].get("head", "embed")
    return head, (ef.dp_from_ckpt(ckpt) if head in fz.FACTORIZED else float("nan"))


FORM_DIST = {"factorized": "form", "factorized2": "form", "ctrlfr": "z", "dual": "zf", "factorizedc3m": "form"}
SHAPE_DIST = {"factorized": "shape", "factorized2": "shape", "ctrlfr": "z", "dual": "u", "factorizedc3m": "shape"}
NOW_DIST = {"factorized": (("", "u"),), "factorized2": (("", "u"),), "dual": (("", "u"), ("_zf", "zf")),
            "factorizedc3m": (("", "u"),)}
# reference form distance after amendment 4: calibrated d_F for the factorized ones
REF_DIST = {"factorized": "form_cal", "factorized2": "form_cal", "ctrlfr": "z", "dual": "zf", "factorizedc3m": "form_cal"}


def graded(dom: str, path: Path, cal: dict | None = None) -> list[dict]:
    Z, subj, topo, ckpt = load_emb(path)
    head, dpu = head_of(ckpt)
    subjects = sorted(set(subj))
    pos = {s: k for k, s in enumerate(subjects)}
    i, j = np.triu_indices(len(Z), 1)
    si, sj = np.asarray([pos[s] for s in subj])[i], np.asarray([pos[s] for s in subj])[j]
    ti, tj = np.asarray(topo)[i], np.asarray(topo)[j]
    keep = (si != sj) & (ti != tj) & (ti != "crop") & (tj != "crop")
    i, j, si, sj = i[keep], j[keep], si[keep], sj[keep]
    _, set_name, view = DOMS[dom]
    gts = {"fr": ef.load_gt(G / f"{set_name}_fr.npz", subjects), "sr": ef.load_gt(G / f"{set_name}_sr.npz", subjects),
           "maxabs": ef.load_gt(REPO / "datasets" / view / "gt_matrix.npz", subjects)}
    return ef.boot_rows(model_D(Z, i, j, head, dpu, cal), gts, si, sj, len(subjects), NB, SEED)


def rank1(dom: str, path: Path, cal: dict | None = None) -> dict:
    import zs_expr_summarize as zes
    from zs_stage import TOPOLOGIES
    Z, subj, topo, ckpt = load_emb(path)
    head, dpu = head_of(ckpt)
    idx = zes.Index(sorted(set(subj)))
    order = np.asarray([list(zip(subj, topo)).index(k) for k in idx.keys])
    Z = Z[order]
    n = len(Z)
    i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    Ds = model_D(Z, i.ravel(), j.ravel(), head, dpu, cal)
    nocrop = [t for t in TOPOLOGIES if t != "crop"]
    pairs = [(a, b) for a in nocrop for b in nocrop if a != b]
    counts = zes.bootstrap_counts(len(idx.subjects), NB, SEED)
    out = {}
    for k, d in Ds.items():
        D = d.reshape(n, n)
        v = zes.recognition_values(zes.retrieval_queries(D, idx, pairs), zes.verification_pairs(D, idx, pairs), idx, counts)
        out[k] = {"rank1": v["rank1"][0], "rank1_ci": [float(x) for x in np.percentile(v["rank1"][1:], [2.5, 97.5])],
                  "auc": v["auc"][0]}
    return out


def famos(arm: str, seed: int, e: str) -> list[dict]:
    p = EVAL / "famos" / f"v3{vname(arm, seed)}e{e}" / "graded.csv"
    return list(csv.DictReader(open(p))) if p.exists() else []


def now_tau(arm: str, seed: int, e: str, sfx: str = ""):
    p = EVAL / "now" / f"v3{vname(arm, seed)}e{e}{sfx}" / "concordance.csv"
    if not p.exists():
        return None
    for r in csv.DictReader(open(p)):
        if r["metric"] == "latent_joint" and r["methods"] == "3ddfa_v2+synergynet+prnet":
            return float(r["tau_image"]), float(r["tau_image_ci_low"]), float(r["tau_image_ci_high"])
    return None


def baselines() -> list[dict]:
    rows = list(csv.DictReader(open(BL / "spearman.csv")))
    out = []
    for dom in ("hifi", "devfs", "fv"):
        for m, lab in BL_ROWS:
            for gt in ("fr", "sr", "maxabs"):
                hit = [r for r in rows if r["domain"] == BL_DOMAIN[dom] and r["group"] == BL_GROUP[dom]
                       and r["method"] == m and r["gt"] == gt]
                if hit:
                    r = hit[0]
                    out.append({"dom": dom, "method": lab, "gt": gt, "point": float(r["point"]),
                                "ci_low": float(r["ci_low"]), "ci_high": float(r["ci_high"])})
    return out


def fmt(p, lo, hi):
    return f"{p:.3f} [{lo:.3f}, {hi:.3f}]"


def runs():
    """(arm, seed, epoch, steps): the C3F arms at 10,548 and 21,096 steps, then C3M (descriptive)."""
    for arm in ARMS:
        for seed in SEEDS:
            for e in EPOCHS:
                yield arm, seed, e, STEPS[e]
    for e, steps in C3M:
        yield "factorizedc3m", 1234, e, steps


def famos_dist(method: str, arm: str, seed: int, e: str) -> str:
    """Name of the distance of a row of graded.csv of eval_famos_v3 (``v3<tag>full[_<d>]`` -> d)."""
    pre = f"v3{vname(arm, seed)}e{e}full"
    if method == pre:
        return "z"
    return method[len(pre) + 1:] if method.startswith(pre + "_") else method


def dlab(r: dict) -> str:
    return f"{float(r['delta']):+.3f} [{float(r['ci_low']):+.3f}, {float(r['ci_high']):+.3f}]"


def verdict(P: list, key: str, dist: str) -> str:
    """Amendment 4, sec. 4: above / on par / below the baselines in mm (paired delta on HIFI3D FR)."""
    out = []
    for b in VERDICT_BL:
        hit = [r for r in P if r["domain"] == "hifi3d" and r["gt"] == "fr" and r["kind"] == "rho" and r["arm"] == key
               and r["distance"] == dist and r["baseline"] == b]
        if hit:
            lo, hi = float(hit[0]["ci_low"]), float(hit[0]["ci_high"])
            out.append(f"{'above' if lo > 0 else 'below' if hi < 0 else 'on par with'} {b.replace('NICP on template', 'NICP tpl')} "
                       f"({dlab(hit[0])})")
    return "; ".join(out) or "-"


def explore_section(P: list, cal: dict, kbl: dict) -> list[str]:
    """Amendment 5, sec. 3: exploratory NOT preregistered, after the preregistered sections. (i) partial (a) of
    d_P alone (factorized_paired.csv); (ii) d_F(c) on the grid of c (factorized_explore.csv); (iii) "ideal" c and k
    on the test (factorized_calibration_test.csv)."""
    md = ["", "## Exploratory, not preregistered (motivated by the dependence of (a) on c)", "",
          "Post hoc analysis (amendment 5, sec. 3), after the numbers of amendment 4: it changes no verdict. "
          "HIFI3D `nocrop_cross`, GT FR, rows and replicates of `fact_paired.py`.", ""]
    f = lambda r: fmt(float(r["arm_point"]), float(r["arm_ci_low"]), float(r["arm_ci_high"])) if r else "-"  # noqa: E731
    g = lambda r: dlab(r) if r else "-"  # noqa: E731

    def get(rows, key, dist, kind, b):
        hit = [r for r in rows if r["domain"] == "hifi3d" and r["gt"] == "fr" and r["kind"] == kind and r["arm"] == key
               and r["distance"] == dist and r["baseline"] == b]
        return hit[0] if hit else None

    # (i)
    md += ["### (i) Partial (a) of d_P alone", "",
           "| arm | distance | (a) partial | - ICP mm | - NICP cs | - ICP cs |", "| --- | --- | --- | --- | --- | --- |"]
    for key, d in [(f"{a}_s{s}", "shape") for a in ("factorized", "factorized2") for s in SEEDS] + \
            [(f"factorizedc3m_e{e}", "shape") for e, _ in C3M] + [(f"dual_s{s}", "u") for s in SEEDS]:
        v = get(P, key, d, "partial", "-")
        if v:
            md.append(f"| {key} | {d} | {f(v)} | " + " | ".join(
                g(get(P, key, d, "partial", b)) for b in ("ICP + Chamfer in mm", "NICP per pair (cs)", "ICP + Chamfer (cs)"))
                + " |")
    for lab in ("ICP + Chamfer in mm", "ICP + Chamfer (cs)", "NICP per pair (cs)"):
        v = get(P, "baseline", lab, "partial", "-")
        if v:
            md.append(f"| {lab} (baseline) | - | {f(v)} | - | - | - |")
    # (ii)
    xp = EV / "factorized_explore.csv"
    X = list(csv.DictReader(open(xp))) if xp.exists() else []
    md += ["", "### (ii) Sensitivity to c of d_F(c) = sqrt((S_i - S_j)^2 + S_i S_j (c d_P)^2)", "",
           f"Criterion at c: the conditions of the \"shape beyond size\" rule computed with d_F(c) (descriptive). "
           "`*` = c of the checkpoint (held-out, rounded to the nearest grid value). `factorized_explore.csv`.", "",
           "| arm | c | (a) partial | (a) - ICP mm | (a) - NICP cs | Spearman FR | - estimated + ICP cs cal. | "
           "criterion at c |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    xkeys = list(dict.fromkeys((r["arm"], r["distance"]) for r in X if r["domain"] == "hifi3d"))
    crit_c = {}
    for key, d in xkeys:
        c = float(d.split("form_at_c")[1])
        grid = sorted({float(dd.split("form_at_c")[1]) for kk, dd in xkeys if kk == key})
        own = cal.get(key, {}).get("c_median")
        star = "*" if own is not None and c == min(grid, key=lambda x: abs(x - own)) else ""
        a, b1, b2 = (get(X, key, d, "partial", b) for b in ("-", "ICP + Chamfer in mm", "NICP per pair (cs)"))
        r0, r1 = get(X, key, d, "rho", "-"), get(X, key, d, "rho", COMP_EST)
        ok = None if not (b1 and b2 and r1) else (float(b1["ci_low"]) > 0 and float(b2["ci_low"]) > 0
                                                   and float(r1["ci_low"]) > -MARGIN)
        crit_c[(key, c)] = ok
        md.append(f"| {key} | {c:g}{star} | {f(a)} | {g(b1)} | {g(b2)} | {f(r0)} | {g(r1)} | "
                  f"{'-' if ok is None else ('satisfied' if ok else 'not satisfied')} |")
    if not X:
        md.append("| pending | - | - | - | - | - | - | - |")
    # (iii)
    tp = EV / "factorized_calibration_test.csv"
    T = list(csv.DictReader(open(tp))) if tp.exists() else []
    md += ["", "### (iii) Domain error of the calibration (information, not a parameter)", "",
           "\"Ideal\" scale on the test = median(d_P GT) / median(d_P of the method) on the rows of the mask (d_P GT = "
           "GT-SR x dP_per_unit), against c (models) and k (cs baselines) of the synthetic held-out. It is not used for any "
           "distance.", "", "| method | held-out | HIFI3D | ratio | FaceScape dev | ratio |",
           "| --- | --- | --- | --- | --- | --- |"]
    for m in dict.fromkeys(r["method"] for r in T):
        key = m.split(" ")[0]
        ho = {"cs_rigid_icp_chamfer": kbl.get("icp_cs", {}).get("k_median"),
              "cs_nicp_p2tri": kbl.get("nicp_cs", {}).get("k_median")}.get(m, cal.get(key, {}).get("c_median"))
        ho = float(ho) if ho not in (None, "") else None
        cells = []
        for dom in ("hifi3d", "facescape"):
            hit = [r for r in T if r["method"] == m and r["domain"] == dom]
            v = float(hit[0]["scale_test"]) if hit else None
            cells += [f"{v:.3f}" if v is not None else "-", f"{v / ho:.2f}" if v is not None and ho else "-"]
        md.append(f"| {m} | {f'{ho:.3f}' if ho else '-'} | " + " | ".join(cells) + " |")
    if not T:
        md.append("| pending | - | - | - | - | - |")
    for key in dict.fromkeys(k for k, _ in xkeys):
        hit = [r for r in T if r["method"] == f"{key} shape" and r["domain"] == "hifi3d"]
        if hit:
            ct = float(hit[0]["scale_test"])
            c = min((cc for kk, cc in crit_c if kk == key), key=lambda x: abs(x - ct))
            ok = crit_c[(key, c)]
            md.append(f"\n{key}: with the c of the grid closest to the c on the HIFI3D test ({ct:.3f} -> c = {c:g}) the "
                      f"criterion is {'-' if ok is None else ('satisfied' if ok else 'not satisfied')} (table (ii)).")
    return md


def intro(P: list) -> list[str]:
    """Title and opening paragraph of factorized_results.md; P = rows of factorized_paired.csv."""
    # seeds of the replicates of fact_paired (those of blmm_eval per domain), from the seed column
    pseeds = ", ".join(f"{d} {s}" for d, s in dict.fromkeys((r["domain"], r["seed"]) for r in P))
    return ["# Results of factorized_protocol.md (amendments 1-5)", "",
            "Generated by `v3_work/trainer/tools/fact_summary.py`. EMA weights. 95% per-subject bootstrap CI (1000 replicates): "
            "seed 1234 for graded and rank-1 computed here; paired deltas (also in the verdict), size analysis, "
            "dual rule and exploratory use rows and replicates of `fact_paired.py`, with the seed of "
            f"`experiments/baselines_mm/blmm_eval.py` per domain ({pseeds or 'pending'}; column `seed` of "
            "`factorized_paired.csv`). Graded: mesh-pair level, without crop, different topologies (the `nocrop_cross` of E12), "
            "computed from the embeddings. Model distances: raw d_F (`form`), calibrated d_F (`form_cal`, primary c "
            "of amendment 4; `form_cal_ls` with the least-squares c) and d_P (`shape`) for factorized/factorized2/C3M, "
            "||z|| for ctrlfr, ||z_F|| (FR) and ||u|| (SR) for dual. C3M (factorized on the scaling run, one seed) is "
            "descriptive, outside the rules.", ""]


def main() -> None:
    rows, missing, famos_ch = [], [], {}
    cal = fact_calib.load()
    for arm, seed, e, steps in runs():
        tag = f"{arm} s{seed} {steps}"
        c = cal.get(calib_key(arm, seed, e)) if e == "072" or arm == "factorizedc3m" else None
        for dom in ("hifi", "devfs", "fv"):
            p = embeddings(dom, arm, seed, e)
            if p is None:
                missing.append(f"{tag} {dom}")
                continue
            for r in graded(dom, p, c):
                if r["level"] == "mesh_pair":
                    rows.append({"arm": arm, "seed": seed, "steps": steps, "dom": dom, "kind": "graded", **r})
        for dom in ("hifi", "devfs_expr", "fv"):
            p = embeddings(dom, arm, seed, e)
            if p is not None:
                for k, v in rank1(dom, p, c).items():
                    rows.append({"arm": arm, "seed": seed, "steps": steps, "dom": dom, "kind": "rank1",
                                 "distance": k, "gt": "-", "point": v["rank1"], "ci_low": v["rank1_ci"][0],
                                 "ci_high": v["rank1_ci"][1]})
        for r in famos(arm, seed, e):
            # chamfer_full / chamfer_stable: Chamfer of experiments/famos/famos_eval.py on the patch, NOT mm_chamfer of the
            # baselines (amendment 4, sec. 3): out of the arm rows, only once further below
            if r["method"] in ("chamfer_full", "chamfer_stable"):
                famos_ch.setdefault((r["method"], r["gt"], r["block"]), r)
                continue
            rows.append({"arm": arm, "seed": seed, "steps": steps, "dom": "famos", "kind": f"graded {r['block']}",
                         "distance": famos_dist(r["method"], arm, seed, e), "gt": r["gt"],
                         "point": float(r["spearman"]), "ci_low": float(r["ci_low"]), "ci_high": float(r["ci_high"])})
        # NoW: u for the factorized ones, z for ctrlfr; dual on u (now/<tag>) and on z_F (now/<tag>_zf)
        for sfx, dist in NOW_DIST.get(arm, (("", "z"),)):
            t = now_tau(arm, seed, e, sfx)
            if t:
                rows.append({"arm": arm, "seed": seed, "steps": steps, "dom": "now", "kind": "tau",
                             "distance": dist, "gt": "-", "point": t[0], "ci_low": t[1], "ci_high": t[2]})
    keys = ["arm", "seed", "steps", "dom", "kind", "distance", "gt", "point", "ci_low", "ci_high"]
    with open(EV / "factorized_results.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    bl = baselines()
    pp = EV / "factorized_paired.csv"
    P = list(csv.DictReader(open(pp))) if pp.exists() else []
    md = intro(P)
    last = [r for r in rows if r["steps"] == 21096]
    c3m = [r for r in rows if r["arm"] == "factorizedc3m"]

    def cell(arm, seed, dom, kind, dist, gt, src=None, steps=None):
        src = (c3m if arm == "factorizedc3m" else last) if src is None else src
        hit = [r for r in src if r["arm"] == arm and r["seed"] == seed and r["dom"] == dom and r["kind"] == kind
               and r["distance"] == dist and r["gt"] == gt and steps in (None, r["steps"])]
        return fmt(hit[0]["point"], hit[0]["ci_low"], hit[0]["ci_high"]) if hit else "-"

    # ---- calibration
    md += ["## Calibration of the d_P scale (amendment 4, sec. 1)", "",
           "c = median(d_P GT) / median(d_P model) on pairs of SYNTHETIC held-out of the training (100 subjects per "
           "domain, same domain, different subjects and labels; `tools/fact_calib.py`, "
           "`factorized_calibration.csv`); c_LS = least squares without intercept (sensitivity); c per domain "
           "descriptive. Never the test domains.", "",
           "| checkpoint | c | c_LS | c bfm | c ict | c gnm | median d_P GT | median d_P model | pairs |",
           "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for k in fact_calib.CKPTS:
        r = cal.get(k)
        md.append(f"| {k} | " + (" | ".join(f"{r[c]:.3f}" for c in ("c_median", "c_ls", "c_median_bfm", "c_median_ict",
                                                                        "c_median_gnm", "median_dP_gt", "median_dP_model"))
                                + f" | {int(r['n_pairs'])} |" if r else "pending | - | - | - | - | - | - | - |"))
    # ---- k of the compositions (amendment 5)
    md += ["", "k of the compositions (amendment 5, sec. 1): same held-out meshes and pairs, ICP + Chamfer and per-pair "
           "NICP in cs mode (`fact_calib.py bl`), k = median(d_P GT) / median(d_P baseline), d_P baseline = "
           "distance / CS_ref at centroid size 1; NICP on 6000 fixed pairs (`icp_cs_sub`: ICP on the same ones). "
           "Compositions with the primary k; k_LS only reported.", "",
           "| baseline | k | k_LS | k bfm | k ict | k gnm | median d_P GT | median d_P baseline | pairs | failed |",
           "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    kb = EV / "factorized_calibration_bl.csv"
    kbl = {r["key"]: r for r in csv.DictReader(open(kb))} if kb.exists() else {}
    for k in ("icp_cs", "nicp_cs", "icp_cs_sub"):
        r = kbl.get(k)
        md.append(f"| {k} | " + (" | ".join(f"{float(r[c]):.3f}" for c in ("k_median", "k_ls", "k_median_bfm", "k_median_ict",
                                                                            "k_median_gnm", "median_dP_gt", "median_dP_bl"))
                                 + f" | {r['n_pairs']} | {r['n_failed']} |" if r else
                                 "pending | - | - | - | - | - | - | - | - |"))
    # ---- primary HIFI3D
    md += ["", "## HIFI3D, GT FR (primary), last checkpoint", "",
           "Verdict (amendment 4, sec. 4): paired delta against ICP + Chamfer in mm and NICP on template in mm (same "
           "rows and replicates, `factorized_paired.csv`): above if the CI lies above 0, below if it lies below, on par otherwise.",
           "", "| arm | seed | distance | Spearman with FR | verdict | SR (d_P, u, z) | maxabs |",
           "| --- | --- | --- | --- | --- | --- | --- |"]
    for arm, seed, e, steps in runs():
        if e == "036":
            continue
        dists = ("form", "form_cal", "form_cal_ls") if arm in fz.FACTORIZED + ("factorizedc3m",) else (FORM_DIST[arm],)
        key = calib_key(arm, seed, e)
        lab = f"{arm} e{e}" if arm == "factorizedc3m" else arm
        for d in dists:
            md.append(f"| {lab} | {seed} | {d} | {cell(arm, seed, 'hifi', 'graded', d, 'fr', steps=steps)} | {verdict(P, key, d)} | "
                      f"{cell(arm, seed, 'hifi', 'graded', SHAPE_DIST[arm], 'sr', steps=steps)} | "
                      f"{cell(arm, seed, 'hifi', 'graded', d, 'maxabs', steps=steps)} |")
    md += ["", "Baselines (experiments/runs/evidence/baselines_mm, same columns):", "",
           "| method | FR | SR | maxabs |", "| --- | --- | --- | --- |"]
    for _, lab in BL_ROWS:
        c = {r["gt"]: fmt(r["point"], r["ci_low"], r["ci_high"]) for r in bl if r["dom"] == "hifi" and r["method"] == lab}
        if c:
            md.append(f"| {lab} | {c.get('fr', '-')} | {c.get('sr', '-')} | {c.get('maxabs', '-')} |")
    # ---- calibrated table with the paired deltas
    # amendment 5, sec. 2: for SR first the size-invariant competitors (NICP and ICP cs)
    cmp_fr = ("ICP + Chamfer in mm", "NICP on template in mm", "oracle size", "oracle size + ICP cs cal.",
              COMP_EST, "estimated size + NICP cs cal.")
    cmp_by_gt = {"fr": cmp_fr, "sr": ("NICP per pair (cs)", "ICP + Chamfer (cs)") + cmp_fr}

    def prow(dom, gt, kind, key, dist, cmp_bl):
        rr = {r["baseline"]: r for r in P if r["domain"] == dom and r["gt"] == gt and r["kind"] == kind
              and r["arm"] == key and r["distance"] == dist}
        if "-" not in rr:
            return None
        v = rr["-"]
        return (fmt(float(v["arm_point"]), float(v["arm_ci_low"]), float(v["arm_ci_high"])),
                [dlab(rr[b]) if b in rr else "-" for b in cmp_bl])

    keys_tab = [(f"{a}_s{s}", d) for a in ("factorized", "factorized2") for s in SEEDS for d in ("form_cal", "form")] + \
        [(f"factorizedc3m_e{e}", d) for e, _ in C3M for d in ("form_cal", "form")] + \
        [(f"ctrlfr_s{s}", "z") for s in SEEDS] + [(f"dual_s{s}", "zf") for s in SEEDS]
    md += ["", "## HIFI3D FR and SR with calibrated d_F: paired deltas (amendments 4 and 5)", "",
           "Rows and replicates of `fact_paired.py` (common mask). Compositions (amendment 5): d_F = sqrt((S_i - "
           "S_j)^2 + S_i S_j d_P^2) with d_P = k_ICP x ICP + Chamfer cs / CS_ref (oracle S of FR or estimated from the mesh) "
           "or k_NICP x per-pair NICP cs / CS_ref (estimated S), k from the synthetic held-out. For SR the first columns "
           "are the size-invariant competitors. delta [95% CI].", ""]
    for gt in ("fr", "sr"):
        cmp_bl = cmp_by_gt[gt]
        md += [f"### GT {gt.upper()}", "", "| arm | distance | Spearman | " + " | ".join(cmp_bl) + " |",
               "| --- | --- | --- | " + " | ".join("---" for _ in cmp_bl) + " |"]
        for key, d in keys_tab:
            d = d if gt == "fr" else {"form_cal": "shape", "form": None, "z": "z", "zf": "u"}[d]
            x = prow("hifi3d", gt, "rho", key, d, cmp_bl) if d else None
            if x:
                md.append(f"| {key} | {d} | {x[0]} | " + " | ".join(x[1]) + " |")
        md.append("")
    # ---- size analysis
    md += ["## Size analysis (amendment 4, sec. 2), GT FR", "",
           "(a) partial Spearman given the oracle (ranks regressed on rank(|delta log S|) and rank^2, Pearson of the "
           "residuals); (b) Spearman in the lower quintile of |delta log S|; (c) raw Spearman against the calibrated "
           "compositions (amendment 5). "
           f"Criterion \"shape beyond size\" (HIFI3D only, per seed): delta of (a) against ICP mm and against NICP cs with "
           f"CI above 0, and raw delta against {COMP_EST} with lower end > -{MARGIN}; the composition with NICP "
           "is descriptive. FaceScape dev and FaMoS TEST: secondary.", ""]
    sz_keys = [(f"ctrlfr_s{s}", "z") for s in SEEDS] + \
        [(f"{a}_s{s}", "form_cal") for a in ("factorized", "factorized2") for s in SEEDS] + \
        [(f"dual_s{s}", "zf") for s in SEEDS] + [(f"factorizedc3m_e{e}", "form_cal") for e, _ in C3M]

    def get(dom, kind, key, dist, b):
        hit = [r for r in P if r["domain"] == dom and r["gt"] == "fr" and r["kind"] == kind and r["arm"] == key
               and r["distance"] == dist and r["baseline"] == b]
        return hit[0] if hit else None

    crit = {}
    for dom, title in (("hifi3d", "HIFI3D"), ("facescape", "FaceScape dev"), ("famos", "FaMoS TEST, scan gallery -> scan")):
        if not any(r["domain"] == dom for r in P):
            continue
        md += [f"### {title}", "",
               "| arm | distance | (a) partial | (a) - ICP mm | (a) - NICP cs | (b) quintile | (b) - ICP mm | "
               "(c) Spearman | - oracle + ICP cs cal. | - estimated + ICP cs cal. | - estimated + NICP cs cal. | criterion |",
               "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for key, d in sz_keys:
            pts = {k: get(dom, k, key, d, "-") for k in ("partial", "q20", "rho")}
            if not all(pts.values()):
                continue
            ref = {(k, b): get(dom, k, key, d, b) for k in ("partial", "q20", "rho") for b in
                   ("ICP + Chamfer in mm", "NICP per pair (cs)", "oracle size + ICP cs cal.", COMP_EST,
                    "estimated size + NICP cs cal.")}
            ok = None
            if dom == "hifi3d" and ref[("partial", "ICP + Chamfer in mm")] and ref[("partial", "NICP per pair (cs)")] \
                    and ref[("rho", COMP_EST)]:
                ok = (float(ref[("partial", "ICP + Chamfer in mm")]["ci_low"]) > 0
                      and float(ref[("partial", "NICP per pair (cs)")]["ci_low"]) > 0
                      and float(ref[("rho", COMP_EST)]["ci_low"]) > -MARGIN)
                crit[key] = ok
            f = lambda r: fmt(float(r["arm_point"]), float(r["arm_ci_low"]), float(r["arm_ci_high"]))  # noqa: E731
            g = lambda r: dlab(r) if r else "-"  # noqa: E731
            md.append(f"| {key} | {d} | {f(pts['partial'])} | {g(ref[('partial', 'ICP + Chamfer in mm')])} | "
                      f"{g(ref[('partial', 'NICP per pair (cs)')])} | {f(pts['q20'])} | "
                      f"{g(ref[('q20', 'ICP + Chamfer in mm')])} | {f(pts['rho'])} | "
                      f"{g(ref[('rho', 'oracle size + ICP cs cal.')])} | {g(ref[('rho', COMP_EST)])} | "
                      f"{g(ref[('rho', 'estimated size + NICP cs cal.')])} | "
                      f"{'-' if ok is None else ('satisfied' if ok else 'not satisfied')} |")
        md += ["", "Baselines on the same rows:", "", "| method | (a) partial | (b) quintile | Spearman |",
               "| --- | --- | --- | --- |"]
        for lab in dict.fromkeys(r["distance"] for r in P if r["domain"] == dom and r["arm"] == "baseline"):
            c = {}
            for k in ("partial", "q20", "rho"):
                hit = [r for r in P if r["domain"] == dom and r["gt"] == "fr" and r["kind"] == k and r["arm"] == "baseline"
                       and r["distance"] == lab]
                c[k] = fmt(float(hit[0]["arm_point"]), float(hit[0]["arm_ci_low"]), float(hit[0]["arm_ci_high"])) \
                    if hit else "- (null by construction)" if k == "partial" and lab == "oracle size" else "-"
            md.append(f"| {lab} | {c['partial']} | {c['q20']} | {c['rho']} |")
        md.append("")
    md += ["Verdict \"shape beyond size\" on HIFI3D (both seeds):", ""]
    for arm, d in (("ctrlfr", "z"), ("factorized", "form_cal"), ("factorized2", "form_cal"), ("dual", "zf")):
        v = [crit.get(f"{arm}_s{s}") for s in SEEDS]
        out = "pending" if None in v else "yes" if all(v) else "no" if not any(v) else "discordant"
        md.append(f"- {arm} ({d}): {out} (" + ", ".join(f"s{s} {'-' if x is None else ('yes' if x else 'no')}"
                                                         for s, x in zip(SEEDS, v)) + ")")
    # ---- dual rule
    md += ["", "## Dual rule (amendment 4, sec. 5)", "",
           f"dual is adopted only if in both seeds the lower end of every delta below is > -{MARGIN}; "
           "otherwise, or if unresolved, factorized with calibrated d_F is chosen.", ""]
    rule = [(dom, gt, kind, a, ref.format(s=s), s) for s in SEEDS for dom, gt, kind, a, ref in
            (("hifi3d", "fr", "rho", "zf", "ctrlfr_s{s}|z"), ("hifi3d", "sr", "rho", "u", "factorized_s{s}|shape"),
             ("hifi3d", "fr", "partial", "zf", "factorized_s{s}|form_cal"),
             ("facescape", "fr", "rho", "zf", "factorized_s{s}|form_cal"),
             ("facescape", "sr", "rho", "u", "factorized_s{s}|shape"))]
    have_dual = any(r["arm"].startswith("dual_") for r in P)
    if not have_dual:
        md.append("**pending** the dual rows (z_F and u) in `factorized_paired.csv`.")
    else:
        md += ["| seed | domain | GT | measure | dual | reference | delta [CI] | > -0.03 |",
               "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        res = []
        for dom, gt, kind, a, ref, s in rule:
            hit = [r for r in P if r["domain"] == dom and r["gt"] == gt and r["kind"] == kind and r["arm"] == f"dual_s{s}"
                   and r["distance"] == a and r["baseline"] == f"braccio {ref}"]
            ok = float(hit[0]["ci_low"]) > -MARGIN if hit else None
            res.append(ok)
            md.append(f"| {s} | {dom} | {gt.upper()} | {kind} | {a} | {ref} | {dlab(hit[0]) if hit else 'missing'} | "
                      f"{'-' if ok is None else ('yes' if ok else 'no')} |")
        # amendment 5, sec. 4: a false outcome decides ("no") even with missing rows
        dec = ("dual is adopted" if all(x is True for x in res) else
               "no, calibrated factorized is chosen" + (" (even with missing rows)" if None in res else "")
               if False in res else "unresolved (missing rows): calibrated factorized is chosen")
        md += ["", f"**Outcome: {dec}.**"]
    # ---- secondary domains
    for dom, title in (("devfs", "FaceScape dev (neutral)"), ("fv", "FaceVerse with expressions")):
        md += ["", f"## {title}, graded, last checkpoint", "",
               "| arm | seed | FR | FR calibrated d_F | SR | maxabs |", "| --- | --- | --- | --- | --- | --- |"]
        for arm, seed, e, steps in runs():
            if e == "036":
                continue
            d = FORM_DIST[arm]
            lab = f"{arm} e{e}" if arm == "factorizedc3m" else arm
            md.append(f"| {lab} | {seed} | {cell(arm, seed, dom, 'graded', d, 'fr', steps=steps)} | "
                      f"{cell(arm, seed, dom, 'graded', 'form_cal', 'fr', steps=steps) if d == 'form' else '-'} | "
                      f"{cell(arm, seed, dom, 'graded', SHAPE_DIST[arm], 'sr', steps=steps)} | "
                      f"{cell(arm, seed, dom, 'graded', d, 'maxabs', steps=steps)} |")
        for _, lab in BL_ROWS:
            c = {r["gt"]: fmt(r["point"], r["ci_low"], r["ci_high"]) for r in bl if r["dom"] == dom and r["method"] == lab}
            if c:
                md.append(f"| {lab} (baseline) | - | {c.get('fr', '-')} | - | {c.get('sr', '-')} | {c.get('maxabs', '-')} |")
    md += ["", "## Rank-1 recognition without crop and dev score, last checkpoint", "",
           "| arm | seed | distance | HIFI3D | FaceScape dev expr. | FaceVerse expr. | dev score |",
           "| --- | --- | --- | --- | --- | --- | --- |"]
    for arm, seed, e, steps in runs():
        if e == "036":
            continue
        src = c3m if arm == "factorizedc3m" else last
        for d in dict.fromkeys((FORM_DIST[arm], REF_DIST[arm], SHAPE_DIST[arm])):
            hit = lambda dom, k, g, dd=d: [r for r in src if r["arm"] == arm and r["seed"] == seed and r["steps"] == steps  # noqa: E731
                                           and r["dom"] == dom and r["kind"] == k and r["distance"] == dd and r["gt"] == g]
            a, b = hit("devfs", "graded", "maxabs"), hit("devfs_expr", "rank1", "-")
            dev = f"{(a[0]['point'] + b[0]['point']) / 2:.3f}" if a and b else "-"
            lab = f"{arm} e{e}" if arm == "factorizedc3m" else arm
            md.append(f"| {lab} | {seed} | {d} | {cell(arm, seed, 'hifi', 'rank1', d, '-', src, steps=steps)} | "
                      f"{cell(arm, seed, 'devfs_expr', 'rank1', d, '-', src, steps=steps)} | {cell(arm, seed, 'fv', 'rank1', d, '-', src, steps=steps)} | "
                      f"{dev} |")
    md += ["", "## FaMoS TEST (scan gallery -> scan) and NoW, last checkpoint", "",
           "Values of `eval_famos_v3.py` (raw d_F; the calibrated one and the paired deltas in the sections of amendment 4 and "
           "at the end). The Chamfers of `experiments/famos/famos_eval.py` on the patch (whole, stable region) are ANOTHER "
           "Chamfer, not the `mm_chamfer` of the baselines in mm: reported once, with their name.", "",
           "| arm | seed | distance | FaMoS FR | FaMoS SR | NoW tau |", "| --- | --- | --- | --- | --- | --- |"]
    for arm, seed, e, steps in runs():
        if e == "036":
            continue
        src = c3m if arm == "factorizedc3m" else last
        mine = [r for r in src if r["arm"] == arm and r["seed"] == seed and r["steps"] == steps]
        dists = sorted({r["distance"] for r in mine if r["dom"] == "famos"})
        tau = [r for r in mine if r["dom"] == "now"]
        lab = f"{arm} e{e}" if arm == "factorizedc3m" else arm
        for d in dists or ["-"]:
            tt = [r for r in tau if r["distance"] == d] or [r for r in tau if r["distance"] in ("u", "z")]
            t = fmt(tt[0]["point"], tt[0]["ci_low"], tt[0]["ci_high"]) if tt else "-"
            md.append(f"| {lab} | {seed} | {d} | {cell(arm, seed, 'famos', 'graded scan gallery -> scan', d, 'fr', src, steps=steps)} | "
                      f"{cell(arm, seed, 'famos', 'graded scan gallery -> scan', d, 'sr', src, steps=steps)} | {t} |")
    for m, lab in (("chamfer_full", "Chamfer of famos_eval.py, whole patch (not mm_chamfer)"),
                   ("chamfer_stable", "Chamfer of famos_eval.py, stable region (not mm_chamfer)")):
        c = {g: famos_ch[(m, g, "scan gallery -> scan")] for g in ("fr", "sr") if (m, g, "scan gallery -> scan") in famos_ch}
        if c:
            md.append(f"| {lab} | - | - | " + " | ".join(
                fmt(float(c[g]["spearman"]), float(c[g]["ci_low"]), float(c[g]["ci_high"])) if g in c else "-"
                for g in ("fr", "sr")) + " | - |")
    fb = [r for r in csv.DictReader(open(BL / "spearman.csv")) if r["domain"] == "famos" and r["group"] == "scan gallery -> scan"]
    for m, lab in BL_ROWS:
        c = {r["gt"]: fmt(float(r["point"]), float(r["ci_low"]), float(r["ci_high"])) for r in fb if r["method"] == m}
        if c:
            md.append(f"| {lab} (baseline) | - | - | {c.get('fr', '-')} | {c.get('sr', '-')} | - |")
    if P:
        md += ["", "## Paired deltas arm - baseline, raw Spearman (same rows and replicates as baselines_mm)", "",
               "Generated by `tools/fact_paired.py`: rows and seed of `experiments/baselines_mm/blmm_eval.py` (FaMoS: block scan "
               "gallery -> scan of `blmm_eval.famos`), common mask (rows with all the distances finite). "
               "delta [95% CI] (P(delta <= 0)).", ""]
        D = [r for r in P if r["kind"] == "rho" and r["baseline"] != "-" and not r["baseline"].startswith("braccio")]
        bls = list(dict.fromkeys(r["baseline"] for r in D))
        for dom in dict.fromkeys(r["domain"] for r in D):
            for gt in ("fr", "sr"):
                bd = [b for b in bls if any(r["domain"] == dom and r["baseline"] == b for r in D)]
                md += [f"### {dom}, GT {gt.upper()}", "", "| arm | distance | point | " + " | ".join(bd) + " |",
                       "| --- | --- | --- | " + " | ".join("---" for _ in bd) + " |"]
                for key in dict.fromkeys((r["arm"], r["distance"]) for r in D if r["domain"] == dom and r["gt"] == gt):
                    rr = {r["baseline"]: r for r in D if r["domain"] == dom and r["gt"] == gt and (r["arm"], r["distance"]) == key}
                    first = next(iter(rr.values()))
                    md.append(f"| {key[0]} | {key[1]} | {float(first['arm_point']):.3f} | " + " | ".join(
                        f"{dlab(rr[b])} ({float(rr[b]['p_le0']):.2f})" if b in rr else "-" for b in bd) + " |")
                md.append("")
        ctl = EV / "factorized_paired_controls.json"
        if ctl.exists():
            md += ["Checks of fact_paired.py: " + "; ".join(json.loads(ctl.read_text())), ""]
    md += explore_section(P, cal, kbl)
    md += ["", "## Missing", "", ", ".join(missing) if missing else "none", "",
           "Full values (also 10,548 steps, d_P, FaMoS per block): `factorized_results.csv`; deltas and size "
           "analysis: `factorized_paired.csv`."]
    (EV / "factorized_results.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
