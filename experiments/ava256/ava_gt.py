#!/usr/bin/env python3
"""Unit, size, quality, split and FR / SR GT of Ava-256.

    v3_work/unified_gt/run.sh experiments/ava256/ava_gt.py          (after ava_neutral.py neutral)

CONFIRMATORY: do not evaluate before the confirmatory protocol (README). Data and GT only: no model, no
baseline (not even "size only"), no performance metric. The only statistics concern the GT itself.

Choices: README, choices 4-6 and section "Changes of 11 October" (decisions BEFORE any evaluation).
1. Unit: **u = 1 (mm), declared** by analogy with Multiface (same lab and same topology family, mm
   in ``domains.py``) and for the consistency of the centroid size of the region with the FLAME mean in mm (E12 ``size_cv.csv``).
   The literal rule of E12 is also reported (63 mm / median IPD, ``cgt.nearest_unit``): a global scale, which within
   the tolerance does not change the Spearmans. Checks: IPD, intercanthal width (iBUG 39-42) and biorbital width (36-45) from the
   proxies of ``cgt.eye_proxies`` against the FLAME mean with the same construction; scale of the canonical similarity of
   ``correspond`` (template of the first capture -> FLAME mean).
2. Fixed split (``ava_common.split``): 56 calibration subjects (NICP template, region of fit B, L_d, cs_ref) and
   200 evaluation subjects, by sha256 of the sid with a declared salt.
3. GT: ``train_fr_sr.factor`` on the points of the unified region of the neutrals (domain frame ``u``, R = I, t = 0; the
   robust rigid alignment by identity towards mu follows), written by ``train_fr_sr.save_eval`` in the Ava-256 GT folder
   (NOT ``datasets/CANONICAL_GT/eval``): ``ava256_eval_*`` on the 200 evaluation subjects (the GT of the test), ``ava256_all_*`` on
   all 256 (reliability and size); ``identity_check`` on 400 pairs (seed 1234).
4. Size (256): centroid size (S of FR), IPD and height of the aligned region; CV with 95% bootstrap CI over subjects
   (1000 replicates, seed 1234); one row in the format of ``experiments/runs/evidence/e12/size_cv.csv``.
5. Quality: valid subjects; **stability of the neutral over ALL the frames** of the segment (distance g from the medoid, mm;
   flagged whoever has a frame beyond 1 mm); outliers (centroid size, IPD, distance from mu after Procrustes beyond median +-
   5 x 1.4826 MAD). Removed the MAD rule on the distance between the even and odd halves of the neutral (consecutive frames: not
   informative). Flagged subjects stay in the GT; their ids are in ``datasets/AVA256/gt/quality_flags.json`` (outside
   git), only the counts in git.
6. GT reliability (GT against GT only, 256 subjects): FR / SR of the repeated neutral (EXP_eye_neutral) and with the Multiface
   map, Spearman on the pairs i < j; FR distance between neutral and repeated neutral of the same person against the
   median of the distances between persons; how many persons have their own repeated neutral as nearest neighbour. It is an
   estimate of the noise between segments of the same session, NOT a ceiling for the Spearmans of the methods: views and GT come from the
   same neutral.

Outputs: ``datasets/AVA256/gt/`` (``ava256_{eval,all}_{fr,sr}.npz`` + json, names = view ids, id950000-;
``*_centroid_size.npz``; ``ids.json``; ``split.json``; ``frame.json`` with domain u, R, t like ``frames.json`` of E12;
``quality_flags.json``; ``diagnostics/``); in git ``experiments/ava256/{gt_summary.json, size_cv.csv, split.json}`` (aggregate
numbers and ids, no geometry).
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
for _p in (THIS_DIR, REPO_ROOT / "v3_work" / "canonical_gt"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import ava_common as ac  # noqa: E402
import cgt  # noqa: E402
import train_fr_sr as tfs  # noqa: E402
from cgt import C, Canon, domains  # noqa: E402

NAME = "ava256"
U_MM = 1.0                                   # declared (choice 1 of the docstring)
CORR_NPZ = ac.DATA_ROOT / "corr" / f"{NAME}.npz"
TEMPLATE = ac.DATA_ROOT / "template.npz"
DIAG_DIR = ac.GT_DIR / "diagnostics"
SUMMARY = ac.SUMMARY_DIR / "gt_summary.json"
SIZE_CSV = ac.SUMMARY_DIR / "size_cv.csv"
SPLIT_JSON = ac.SUMMARY_DIR / "split.json"
E12_SIZE_CSV = REPO_ROOT / "experiments" / "runs" / "evidence" / "e12" / "size_cv.csv"
N_BOOT, SEED = 1000, 1234
MAD_K = 5.0
STABILITY_MM = 1.0
# iBUG 36, 39, 42, 45 among the 12 proxies of cgt.eye_proxies (EYE_R = 36-41, EYE_L = 42-47)
EX_R, EN_R, EN_L, EX_L = 0, 3, 6, 9
ANTHRO_MM = {"ipd": 63.0, "intercanthal": (31.0, 33.0), "biocular": (87.0, 91.0)}


def q(x) -> dict:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    return {"n": int(len(x)), "mean": float(x.mean()), "sd": float(x.std(ddof=1)), "min": float(x.min()),
            "p5": float(np.percentile(x, 5)), "median": float(np.median(x)), "p95": float(np.percentile(x, 95)),
            "max": float(x.max())}


def widths(P: np.ndarray, idx: np.ndarray) -> dict:
    """IPD, intercanthal and biorbital width (n,) from the 12 eye proxies."""
    d = lambda a, b: np.linalg.norm(P[:, idx[a]] - P[:, idx[b]], axis=1)  # noqa: E731
    return {"ipd": cgt.ipd(P, idx), "intercanthal": d(EN_R, EN_L), "biocular": d(EX_R, EX_L)}


def spearman(A: np.ndarray, B: np.ndarray) -> float:
    iu = np.triu_indices(len(A), 1)
    ra = np.argsort(np.argsort(A[iu])).astype(float)
    rb = np.argsort(np.argsort(B[iu])).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def mad_flags(x: np.ndarray) -> np.ndarray:
    med = np.nanmedian(x)
    mad = 1.4826 * np.nanmedian(np.abs(x - med))
    return np.abs(x - med) > MAD_K * mad


def boot_cv(x: np.ndarray, rng) -> list[float]:
    n = len(x)
    cv = [float(x[i].std(ddof=1) / x[i].mean()) for i in (rng.integers(0, n, n) for _ in range(N_BOOT))]
    return [float(np.percentile(cv, 2.5)), float(np.percentile(cv, 97.5))]


def content_sha256(path: Path) -> str:
    """sha256 of the content of a GT (``D_orig`` float32 and names): stable across reruns, the npz file is not (dates
    in the zip). It is the fingerprint to quote in the protocol (and the one checked by ``ava_freeze.verify_frozen``)."""
    with np.load(path) as z:
        h = hashlib.sha256(np.ascontiguousarray(z["D_orig"], dtype="<f4").tobytes())
        h.update("\n".join(str(s) for s in z["names"]).encode())
    return h.hexdigest()


def load() -> dict:
    """Points of the unified region (new map and Multiface map) of the neutrals and of the repeated neutrals (native units),
    stability of the neutral (distances from the medoid of all finite frames)."""
    with np.load(CORR_NPZ) as z:
        maps = {"new": (z["vidx_unified"], z["bary_unified"]), "mf": (z["vidx_multiface"], z["bary_multiface"])}
    caps = ac.captures()
    out = {"caps": caps, "valid": [], "rep_ok": [], "stab_max": [], "kept_frac": [], "P": [], "P_mf": [], "P_rep": []}
    nan = np.full((ac.N_VERTS, 3), np.nan)
    for c in caps:
        with np.load(ac.NEUTRAL_DIR / f"{c['ava_id']}.npz") as z:
            ok = bool(z["valid"])
            rep = "V_repeat" in z.files
            Vn = z["V_neutral"].astype(np.float64) if ok else nan
            Vr = z["V_repeat"].astype(np.float64) if rep else nan
            out["stab_max"].append(float(z["neutral_dist_to_medoid_mm"].max()) if ok else np.nan)
            out["kept_frac"].append(len(z["neutral_kept"]) / max(int(z["neutral_finite"].sum()), 1) if ok else np.nan)
        out["valid"].append(ok)
        out["rep_ok"].append(rep and ok)
        out["P"].append(C.bary_interp(Vn, *maps["new"]))
        out["P_mf"].append(C.bary_interp(Vn, *maps["mf"]))
        out["P_rep"].append(C.bary_interp(Vr, *maps["new"]))
    for k in ("P", "P_mf", "P_rep"):
        out[k] = np.stack(out[k])
    for k in ("valid", "rep_ok", "stab_max", "kept_frac"):
        out[k] = np.asarray(out[k])
    return out


def units(cn: Canon, P: np.ndarray, eyes: dict) -> dict:
    """u = 1 declared; anatomical checks and literal rule of E12 (reported, not used)."""
    W = widths(P, eyes["idx"])
    ipd_med = float(np.median(W["ipd"]))
    est = cgt.IPD_REF_MM / ipd_med
    name, _, ratio = cgt.nearest_unit(est)
    flame = domains.flame()
    P_fl = (flame["V"] * 1000.0)[cn.sp.z["flame_vidx"]][None]
    Wf = {k: float(v[0]) for k, v in widths(P_fl, eyes["idx"]).items()}
    with np.load(TEMPLATE) as z, np.load(CORR_NPZ) as zc:
        M = C.bary_interp(z["V"], zc["vidx_unified"], zc["bary_unified"])
    Wt = {k: float(v[0]) for k, v in widths(M[None], eyes["idx"]).items()}
    s_canon = json.loads((ac.DATA_ROOT / "corr" / f"{NAME}.json").read_text())["canonical"]["s"]
    return {"u": U_MM, "unit": "millimetres (declared)",
            "reason": "analogy with Multiface (same lab, same topology family, mm in domains.py) and "
                      "consistency of the centroid size of the region with the FLAME mean in mm (size, below)",
            "e12_literal_rule": {"ipd_native_median": ipd_med, "u_63_over_ipd": est, "nearest_power_of_ten": name,
                                 "ratio_to_power_of_ten": ratio, "tolerance": cgt.UNIT_TOL,
                                 "note": "global scale within the tolerance: does not change the Spearmans within the domain"},
            "widths_mm": {k: q(v * U_MM) for k, v in W.items()},
            "widths_flame_mean_same_proxies_mm": Wf,
            "template_over_median_width": {k: Wt[k] / float(np.median(W[k])) for k in Wt},
            "anthropometric_reference_mm": ANTHRO_MM,
            "eye_proxy_distance_on_flame_mm": [float(x) for x in eyes["proxy_mm"]],
            "canonical_similarity_s_template_to_flame": s_canon,
            "note": "proxy = nearest point of the unified region to the iBUG landmark on the FLAME mean (E12 2b); "
                    "the template has the size of the first capture (only the ratio to the median in git)"}


def domain_frame(cn: Canon, u: float) -> dict:
    """(u, R, t) like ``frames.json`` of E12: Umeyama without scale from u * map(template) to the FLAME mean (mm)."""
    flame = domains.flame()
    P_flame = flame["V"][cn.sp.z["flame_vidx"]] * 1000.0
    w_flame = C.vertex_areas(P_flame, cn.sp.z["F"])
    with np.load(TEMPLATE) as z, np.load(CORR_NPZ) as zc:
        M = C.bary_interp(z["V"], zc["vidx_unified"], zc["bary_unified"])
    _, R, t = C.umeyama(u * M, P_flame, w_flame, scale=False)
    return {"u": u, "R": R.tolist(), "t": t.tolist(), "unit_source": "declared: mm (ava_gt.py, choice 1)",
            "description": "f = u * R @ p + t (p frame and unit of the data, the views); like experiments/runs/evidence/e12/"
                           "frames.json; the FR GT does not depend on R, t (the robust rigid alignment by identity follows). Used by the "
                           "tools in mm (baselines_mm, scale table), after the protocol"}


def aligned(F: dict, cn: Canon) -> np.ndarray:
    return F["A"].astype(np.float64).reshape(len(F["A"]), -1, 3) / np.sqrt(cn.sp.w)[None, :, None]


def subset(F: dict, rows: np.ndarray) -> dict:
    return {k: v[rows] for k, v in F.items()}


def clean_gt_dir() -> None:
    """Removes the GTs of a previous run (old names included): the folder contains only those of this one."""
    if ac.GT_DIR.exists():
        for p in ac.GT_DIR.iterdir():
            if p.is_dir():
                shutil.rmtree(p)
            elif p.suffix in (".npz", ".json"):
                p.unlink()


def main() -> None:
    if ac.FROZEN.exists():
        raise SystemExit(f"{ac.FROZEN}: GT and views frozen, not rewriting them (requires a decision)")
    rng = np.random.default_rng(SEED)
    cn = Canon()
    data = load()
    caps, valid = data["caps"], data["valid"]
    iv = np.flatnonzero(valid)
    eyes = cgt.eye_proxies(cn)
    un = units(cn, data["P"][iv], eyes)
    cn.frames[NAME] = {"u": U_MM, "R": np.eye(3).tolist(), "t": [0.0, 0.0, 0.0]}
    sp = ac.split()
    pos = {caps[i]["ava_id"]: k for k, i in enumerate(iv)}
    ie = np.array([pos[a] for a in sp["evaluation"] if a in pos])
    ic = np.array([pos[a] for a in sp["calibration"] if a in pos])
    ids = [caps[i]["view_id"] for i in iv]

    # GT: all valid subjects (reliability, size) and the 200 evaluation subjects (the GT of the test)
    clean_gt_dir()
    ac.GT_DIR.mkdir(parents=True, exist_ok=True)
    F = tfs.factor(cn, NAME, data["P"][iv])
    tfs.EVAL_DIR = ac.GT_DIR                       # same writer, Ava-256 folder
    D = tfs.save_eval(f"{NAME}_all", ids, F, cn.sp.A)
    D_eval = tfs.save_eval(f"{NAME}_eval", [ids[k] for k in ie], subset(F, ie), cn.sp.A)
    rows = [{"view_id": caps[i]["view_id"], "ava_id": caps[i]["ava_id"], "capture": caps[i]["capture"]} for i in iv]
    C.save_json(ac.GT_DIR / "ids.json", {"note": "rows of ava256_all_* (all valid subjects) and of ava256_eval_* (evaluation)",
                                         "all": rows, "eval": [rows[k] for k in ie]})
    split = {"rule": f"sha256(SPLIT_SALT + sid) in increasing order: the first {ac.N_CALIB} are for calibration",
             "salt": ac.SPLIT_SALT, "n_calibration": int(len(ic)), "n_evaluation": int(len(ie)),
             "calibration": [rows[k]["ava_id"] for k in ic], "evaluation": [rows[k]["ava_id"] for k in ie],
             "calibration_view_ids": [rows[k]["view_id"] for k in ic],
             "evaluation_view_ids": [rows[k]["view_id"] for k in ie],
             "use": "calibration: ONLY NICP template, region of fit B, L_d and cs_ref; never evaluated, by any method"}
    C.save_json(ac.GT_DIR / "split.json", split)
    C.save_json(SPLIT_JSON, split)
    C.save_json(ac.GT_DIR / "frame.json", domain_frame(cn, U_MM))
    pr = rng.choice(len(iv), size=(400, 2))
    ident = tfs.identity_check(F, tfs._W(cn), pr[pr[:, 0] != pr[:, 1]])
    iu = np.triu_indices(len(iv), 1)
    iue = np.triu_indices(len(ie), 1)

    # size (format of size_cv.csv of E12), all valid subjects
    a = aligned(F, cn)
    cs, ip, h = F["S"], cgt.ipd(a, eyes["idx"]), cn.height(a)
    row = {"set": NAME, "n": len(iv)}
    for k, v in (("centroid_size", cs), ("ipd", ip), ("height", h)):
        row.update({f"{k}_mean_mm": float(v.mean()), f"{k}_sd_mm": float(v.std(ddof=1)),
                    f"{k}_cv": float(v.std(ddof=1) / v.mean())})
    row["corr_cs_ipd"] = float(np.corrcoef(cs, ip)[0, 1])
    pd.DataFrame([row]).to_csv(SIZE_CSV, index=False)
    e12 = pd.read_csv(E12_SIZE_CSV)
    size = {"row": row, "cv_ci95": {k: boot_cv(v, np.random.default_rng(SEED)) for k, v in
                                    (("centroid_size", cs), ("ipd", ip), ("height", h))},
            "centroid_size_vs_flame_mean": float(cs.mean() / float(e12.set_index("set").loc["flame", "centroid_size_mean_mm"])),
            "e12_centroid_size_mean_mm": {r["set"]: float(r["centroid_size_mean_mm"]) for _, r in e12.iterrows()},
            "e12_centroid_size_cv": {r["set"]: float(r["centroid_size_cv"]) for _, r in e12.iterrows()}}

    # quality: stability over all frames and outliers; flagged subjects listed outside git, not excluded
    _, _, rms_mu = cn.sp.align(data["P"][iv])
    crit = {"centroid_size": cs, "ipd": ip, "rms_to_mu_after_procrustes": rms_mu}
    flags = {k: mad_flags(np.asarray(v, dtype=float)) for k, v in crit.items()}
    flags["neutral_frame_over_1mm"] = data["stab_max"][iv] > STABILITY_MM
    flagged = sorted({caps[iv[j]]["ava_id"] for f in flags.values() for j in np.flatnonzero(f)})
    C.save_json(ac.GT_DIR / "quality_flags.json", {k: [caps[iv[j]]["ava_id"] for j in np.flatnonzero(f)]
                                                   for k, f in flags.items()})
    quality = {"n_captures": len(caps), "n_valid": int(valid.sum()),
               "n_invalid": int((~valid).sum()),
               "robust_rigid": {"converged_fraction": float(F["conv"].mean()),
                                "iterations": q(F["it"]), "angle_deg": q(F["angle"])},
               "stability_rule": f"distance g (unified GT, mm) of ALL the finite frames of EXP_neutral_peak from the medoid; "
                                 f"flagged whoever has one beyond {STABILITY_MM:g} mm",
               "stability_max_dist_mm": q(data["stab_max"][iv]), "kept_fraction": q(data["kept_frac"][iv]),
               "anomaly_rule": f"beyond median +- {MAD_K:g} x 1.4826 MAD (centroid size, IPD, distance from mu)",
               "n_flagged_by_rule": {k: int(f.sum()) for k, f in flags.items()}, "n_flagged": len(flagged),
               "n_flagged_in_evaluation": int(len(set(flagged) & set(split["evaluation"]))),
               "flagged_ids": "datasets/AVA256/gt/quality_flags.json (outside git)",
               "criteria_stats": {k: q(v) for k, v in crit.items()},
               "non_finite_points": int((~np.isfinite(data["P"][iv])).sum())}

    # GT reliability (GT against GT, all valid subjects)
    DIAG_DIR.mkdir(parents=True, exist_ok=True)
    tfs.EVAL_DIR = DIAG_DIR
    rel = {}
    ir = np.flatnonzero(data["rep_ok"][iv])               # positions (among the valid ones) with the repeated neutral
    F_rep = tfs.factor(cn, NAME, data["P_rep"][iv[ir]])
    D_rep = tfs.save_eval(f"{NAME}_repeat", [ids[k] for k in ir], F_rep, cn.sp.A)
    a_rep = aligned(F_rep, cn)
    within = np.sqrt(np.einsum("v,nv->n", cn.W, ((a[ir] - a_rep) ** 2).sum(-1)))
    sq = np.sqrt(cn.W)[None, :, None]
    X, Y = (sq * a).reshape(len(a), -1), (sq * a_rep).reshape(len(a_rep), -1)
    cross = np.sqrt(np.clip((Y ** 2).sum(1)[:, None] + (X ** 2).sum(1)[None] - 2 * Y @ X.T, 0, None))
    between = D["fr"][iu]
    rel["repeat_eye_neutral"] = {
        "n": int(len(ir)),
        "spearman_fr": spearman(D["fr"][np.ix_(ir, ir)], D_rep["fr"]),
        "spearman_sr": spearman(D["sr"][np.ix_(ir, ir)], D_rep["sr"]),
        "within_person_fr_mm": q(within), "between_person_fr_mm": q(between),
        "within_over_between_median": float(np.median(within) / np.median(between)),
        "nearest_neutral_is_own_fraction": float(np.mean(cross.argmin(1) == ir))}
    F_mf = tfs.factor(cn, NAME, data["P_mf"][iv])
    D_mf = tfs.save_eval(f"{NAME}_mfmap", ids, F_mf, cn.sp.A)
    rel["multiface_index_map"] = {"spearman_fr": spearman(D["fr"], D_mf["fr"]),
                                  "spearman_sr": spearman(D["sr"], D_mf["sr"]),
                                  "abs_diff_fr_mm": q(np.abs(D["fr"] - D_mf["fr"])[iu])}
    rel["note"] = ("statistics of the GT only, no model nor baseline. Estimate of the noise between different segments of the "
                   "same session (EXP_neutral_peak against EXP_eye_neutral, which also contains expression): it is NOT a "
                   "ceiling for the Spearmans of the methods, because views and GT come from the same neutral")

    gt = {"n_all": len(iv), "n_eval": int(len(ie)), "n_calibration": int(len(ic)),
          "ids": "datasets/AVA256/gt/ids.json (id950000 + row of 256_ids.csv)",
          "eval_fr_mm": q(D_eval["fr"][iue]), "eval_sr_dP": q(D_eval["sr"][iue]),
          "all_fr_mm": q(D["fr"][iu]), "all_sr_dP": q(D["sr"][iu]), "identity_check": ident,
          "content_sha256": {f"{s}_{k}": content_sha256(ac.GT_DIR / f"{NAME}_{s}_{k}.npz")
                             for s in ("eval", "all") for k in ("fr", "sr")},
          "files": "datasets/AVA256/gt/ava256_{eval,all}_{fr,sr}.npz (D_orig / maximum, json with the unit), "
                   "*_centroid_size.npz, split.json, frame.json"}
    summ = {"definition": __doc__.split("Outputs:")[0].strip(), "units": un, "size": size, "quality": quality,
            "gt": gt, "gt_reliability": rel}
    C.save_json(SUMMARY, summ)
    print(json.dumps({"u": U_MM, "e12_literal_u": un["e12_literal_rule"]["u_63_over_ipd"], "n_valid": quality["n_valid"],
                      "split": [len(ic), len(ie)], "n_flagged": quality["n_flagged_by_rule"], "size_row": row,
                      "cv_ci95": size["cv_ci95"], "eval_fr_mm_median": gt["eval_fr_mm"]["median"],
                      "content_sha256": gt["content_sha256"],
                      "reliability": {k: v for k, v in rel.items() if k != "note"}}, indent=1, default=float)[:4000],
          flush=True)


if __name__ == "__main__":
    main()
