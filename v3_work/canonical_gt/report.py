#!/usr/bin/env python3
"""E12: ``experiments/runs/evidence/e12/summary.md`` from the csv files of gt.py and methods.py.

    v3_work/unified_gt/run.sh v3_work/canonical_gt/report.py          (run.sbatch, step ``report``)

If ``conclusions.md`` exists (written by hand, on the numbers below) it goes on top. Tables only: no number
recomputed here.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

import cgt

E = cgt.EVID_DIR
GT_LABEL = {"maxabs": "maxabs (legacy)", "unified": "unified (full Procrustes)", "F": "F (form, mm)",
            "F_centered": "F centered", "F_rig_ls": "F + LS rigid", "F_rig_rob": "F + robust rigid",
            "S": "S (size-free)", "EDM": "EDM", "EDM_s": "scale-free EDM", "F_json": "canonical with the json",
            "F_pure": "pure F (capture frame)", "raw": "raw (build_zs_gt)", "size_only": "size only",
            "height_only": "height only"}
MAIN_GTS = ("maxabs", "unified", "F", "S", "EDM", "EDM_s")
VAR_GTS = ("F_centered", "F_rig_ls", "F_rig_rob")
METHOD_LABEL = {
    "arcface_shaded_3v": "ArcFace shaded (3 views)", "arcface_normals_3v": "ArcFace normal map (3 views)",
    "scale_e036": "BFM+ICT+GNM e036", "scale_e072": "BFM+ICT+GNM e072", "scale_e108": "BFM+ICT+GNM e108",
    "joint": "BFM+ICT joint <job>", "joint@bfm": "joint <job> (BFM conv.)",
    "joint@ict": "joint <job> (ICT conv.)", "chamfer_eval": "Chamfer eval",
    "fb_chamfer": "Chamfer faceBench 4096 pt", "fb_rigid_icp_chamfer": "rigid ICP + Chamfer",
    "fb_nicp_p2tri": "ICP + NICP P2Tri", "nicp_template": "NICP on template", "uni3d": "Uni3D-g",
    "openshape": "OpenShape PointBERT", "shapedna_k50": "ShapeDNA k=50", "shapedna_k100": "ShapeDNA k=100",
    "chamfer_full": "Chamfer whole (4096 pt)", "chamfer_stable": "Chamfer stable region"}
# rows only in the csv files (competitor ablations)
CSV_ONLY = ("uni3d_rx90", "openshape_rx90", "openshape_yzswap", "shapedna_k50_l1", "shapedna_k100_l1", "hks", "wks")
GROUPS = {"hifi3d": ("nocrop_cross", "all_cross", "subject_pair_mean"),
          "faceverse": ("mesh_pair_nocrop", "subject_pair_mean_nocrop"),
          "facescape": ("nocrop_cross", "all_cross", "subject_pair_mean")}
DOM_LABEL = {"hifi3d": "HIFI3D", "faceverse": "FaceVerse with expressions (secondary)", "facescape": "FaceScape dev"}


def ci(r, signed=False, digits=3) -> str:
    f = f"{{:+.{digits}f}}" if signed else f"{{:.{digits}f}}"
    return f"{f.format(r['point'])} [{f.format(r['ci_low'])}, {f.format(r['ci_high'])}]"


def table(header: list[str], rows: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "| " + " | ".join(["---"] * len(header)) + " |"] + \
           ["| " + " | ".join(r) + " |" for r in rows]


def section_frames(md: list) -> None:
    un = pd.read_csv(E / "units.csv")
    tr = pd.read_csv(E / "transforms_check.csv")
    g = json.loads((E / "gt.json").read_text())
    md += ["## 1. GT-F frames and units (checks a and b)", "",
           "`canonical_transforms.json` recomputed from the mean template of each domain (same procedure as "
           "`unified.py`): the transform depends only on the domain.", ""]
    md += table(["domain", "declared unit", "s json", "s recomputed (rel. diff.)", "max |diff R|", "max |diff t| mm",
                 "rotation (degrees)"],
                [[r.domain, r.units_declared, f"{r.s_json:.6g}", f"{r.s_recomputed:.6g} ({r.rel_diff_s:.1e})",
                  f"{r.max_abs_diff_R:.1e}", f"{r.max_abs_diff_t_mm:.1e}", f"{r.rotation_deg:.1f}"] for r in tr.itertuples()])
    e = g["eyes"]
    md += ["", f"IPD: eye centres = mean of the 6 iBUG contour landmarks, carried over to the nearest vertex "
               f"of the region (substitute distance on the FLAME mean: median "
               f"{np.median(e['proxy_distance_mm']):.2f} mm, maximum {max(e['proxy_distance_mm']):.2f} mm). IPD of the "
               f"FLAME mean: {e['flame_ipd_exact_mm']:.1f} mm with the exact landmarks, {e['flame_ipd_proxy_mm']:.1f} mm with the "
               f"substitutes. The json scale is `s = u * k`: `k` = size of the FLAME mean / size of the domain mean.", ""]
    md += table(["domain", "mean IPD (native units)", "mm/unit from 63 mm", "nearest power of 10 (ratio)",
                 "u used (mm/unit)", "source", "mean IPD in mm with u", "k = s json / u", "mean rigid -> FLAME mean, RMS mm"],
                [[r.domain, f"{r.ipd_template_native:.5g}", f"{r.mm_per_unit_from_ipd63:.4g}",
                  f"{r.nearest_power_of_ten} ({r.ratio_ipd_estimate_over_power:.3f})", f"{r.u_used_mm:.6g}", r.unit_source,
                  f"{r.ipd_template_mm_with_u:.1f}" + (" (beyond 15%)" if r.ipd_disagrees_15pct else ""),
                  f"{r.k_json_over_u:.3f}", f"{r.rigid_mean_to_flame_mean_rms_mm:.2f}"] for r in un.itertuples()])
    md.append("")


def section_size(md: list) -> None:
    s = pd.read_csv(E / "size_cv.csv")
    g = json.loads((E / "gt.json").read_text())
    md += ["## 2. Face size within each domain (check c)", "",
           "In the GT-F frame (physical mm; on real captures after the robust rigid transform). Area-weighted centroid size "
           "of the region, IPD, height (max y - min y of the region). CV = std. dev. / mean; expected 4-8%.", ""]
    md += table(["set", "n", "centroid size mm (CV)", "IPD mm (CV)", "height mm (CV)", "corr(CS, IPD)"],
                [[r.set, str(r.n), f"{r.centroid_size_mean_mm:.1f} ({100 * r.centroid_size_cv:.1f}%)",
                  f"{r.ipd_mean_mm:.1f} ({100 * r.ipd_cv:.1f}%)", f"{r.height_mean_mm:.1f} ({100 * r.height_cv:.1f}%)",
                  f"{r.corr_cs_ipd:.2f}"] for r in s.itertuples()])
    md += ["", "Per-identity rigid transforms (Pinocchio effect) and pose, evaluation sets: median [p95].", ""]
    rows = []
    for name in ("hifi3d", "faceverse", "facescape", "famos"):
        x = g["sets"][name]
        rows.append([name, f"{x['rigid_ls']['angle_deg']['median']:.2f} [{x['rigid_ls']['angle_deg']['p95']:.2f}]",
                     f"{x['rigid_ls']['offset_mm']['median']:.2f} [{x['rigid_ls']['offset_mm']['p95']:.2f}]",
                     f"{x['rigid_rob']['angle_ls_vs_rob_deg']['median']:.2f} [{x['rigid_rob']['angle_ls_vs_rob_deg']['p95']:.2f}]",
                     f"{x['rigid_rob']['downweighted_area']['median']:.3f}",
                     f"{x['rigid_rob']['converged_fraction']:.3f}",
                     f"{x['pose_spread']['angle_from_mean_rotation_deg']['median']:.2f} [{x['pose_spread']['angle_from_mean_rotation_deg']['p95']:.2f}]",
                     f"{x['pose_spread']['centroid_from_median_mm']['median']:.2f} [{x['pose_spread']['centroid_from_median_mm']['p95']:.2f}]"])
    md += table(["set", "LS rigid: angle (degrees)", "LS rigid: centroid from mu (mm)", "LS vs robust (degrees)",
                 "downweighted area (robust)", "robust converged", "rotation spread (degrees)",
                 "centroid spread (mm)"], rows)
    md += ["", "Median of the pair distances of the pool (units of each GT):", ""]
    gts = ["maxabs", "unified", "F", "F_centered", "F_rig_ls", "F_rig_rob", "S", "EDM", "EDM_s", "F_pure"]
    md += table(["set"] + [GT_LABEL[k] for k in gts],
                [[n] + [f"{g['sets'][n]['median_pair'][k]:.3g}" if k in g["sets"][n]["median_pair"] else "-" for k in gts]
                 for n in ("hifi3d", "faceverse", "facescape", "famos")])
    md += ["", "Checks: " + "; ".join(f"{k} = {v:.1e}" for k, v in g["checks"].items()) + ".", ""]


def section_corr(md: list) -> None:
    c = pd.read_csv(E / "gt_corr.csv")
    md += ["## 3. Spearman between GTs", "",
           "100 evaluated subjects (4,950 pairs; FaMoS: 15 of TEST, 105 pairs), 95% per-subject bootstrap CI "
           "(1000 replicates, seed 1234); in square brackets the CI, after the slash the point estimate on the whole pool (500; "
           "FaMoS 95).", ""]
    cols = ("maxabs", "unified", "F", "S", "EDM", "EDM_s", "size_only", "height_only")
    for s in ("hifi3d", "faceverse", "facescape", "famos_test"):
        x = c[c["set"] == s]
        names = sorted(set(x["gt_a"]) | set(x["gt_b"]), key=lambda k: list(GT_LABEL).index(k))

        def cell(a, b):
            if a == b:
                return "1"
            r = x[((x["gt_a"] == a) & (x["gt_b"] == b)) | ((x["gt_a"] == b) & (x["gt_b"] == a))]
            if not len(r):
                return "-"
            r = r.iloc[0]
            return f"{r['point']:.3f} [{r['ci_low']:.2f}, {r['ci_high']:.2f}] / {r['pool_point']:.3f}"
        md += [f"**{s}**", ""]
        md += table(["GT"] + [GT_LABEL[k] for k in cols if k in names],
                    [[GT_LABEL[a]] + [cell(a, b) for b in cols if b in names] for a in names])
        md.append("")


def section_ident(md: list) -> None:
    i = pd.read_csv(E / "ident.csv")
    p = pd.read_csv(E / "ident_paired.csv")
    d = json.loads((E / "ident.json").read_text())
    md += ["## 4. Arbiter: identifiability on repeated real captures", "",
           "Verification AUC (genuine = same person, different sequences), rank-1 (each capture against all the others), "
           "intra / inter ratio (medians; lower = better). 95% per-person bootstrap CI (1000 replicates, seed "
           "1234), the same replicates for all GTs.", ""]
    for s in ("famos95_first", "famos15_test_first", "famos95_kept", "multiface_take"):
        x = i[i["set"] == s]
        if not len(x):
            continue
        r0 = x.iloc[0]
        md += [f"**{s}**: {r0['n_persons']} persons, {r0['n_captures']} captures, {r0['n_genuine']} genuine pairs, "
               f"{r0['n_impostor']} impostor.", ""]
        gts = list(dict.fromkeys(x["gt"]))
        md += table(["GT", "AUC", "rank-1", "intra / inter"],
                    [[GT_LABEL[g]] + [ci(x[(x["gt"] == g) & (x["metric"] == m)].iloc[0]) for m in ("auc", "rank1", "ratio")]
                     for g in gts])
        if s in d["decision"]:
            dec = d["decision"][s]
            best = dec["auc_best"]
            md += ["", f"Paired differences against the best by AUC ({GT_LABEL[best]}):", ""]
            rows = []
            for g in gts:
                if g == best:
                    continue
                cells = []
                for m in ("auc", "ratio"):
                    r = p[(p["set"] == s) & (p["a"] == best) & (p["b"] == g) & (p["metric"] == m)].iloc[0]
                    cells.append(f"{r['diff']:+.4f} [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]")
                rows.append([GT_LABEL[g]] + cells)
            md += table([f"{GT_LABEL[best]} - GT", "delta AUC", "delta intra / inter"], rows)
            md += ["", f"Rule: {json.dumps(dec, ensure_ascii=False)}", ""]
        md.append("")


def section_methods(md: list) -> None:
    R = pd.read_csv(E / "methods_spearman.csv")
    P = pd.read_csv(E / "methods_paired.csv")
    md += ["## 5. Existing methods with all GTs", "",
           "Same rows, same subjects, same replicates as the existing summaries (one seed per domain and group, that "
           "of e108 - Chamfer eval); only the GT changes. 95% per-subject bootstrap CI, 1000 replicates. Rows only in the "
           f"csv files: {', '.join(CSV_ONLY)}.", ""]
    for dom, groups in GROUPS.items():
        for grp in groups:
            x = R[(R["domain"] == dom) & (R["group"] == grp)]
            if not len(x):
                continue
            methods = [m for m in dict.fromkeys(x["method"]) if m not in CSV_ONLY]
            methods.sort(key=lambda m: -float(x[(x["method"] == m) & (x["gt"] == "F")]["point"].iloc[0]))
            md += [f"### {DOM_LABEL[dom]}, {grp}", "", "Spearman with the GT (sorted by GT-F):", ""]
            md += table(["method"] + [GT_LABEL[g] for g in MAIN_GTS],
                        [[METHOD_LABEL.get(m, m)] + [ci(x[(x["method"] == m) & (x["gt"] == g)].iloc[0]) for g in MAIN_GTS]
                         for m in methods])
            md += ["", "Variants of F:", ""]
            md += table(["method"] + [GT_LABEL[g] for g in VAR_GTS],
                        [[METHOD_LABEL.get(m, m)] + [ci(x[(x["method"] == m) & (x["gt"] == g)].iloc[0]) for g in VAR_GTS]
                         for m in methods])
            for ref in ("scale_e108", "chamfer_eval"):
                y = P[(P["domain"] == dom) & (P["group"] == grp) & (P["b"] == ref)]
                if not len(y):
                    continue
                for gts, what in ((MAIN_GTS, ""), (VAR_GTS, ", variants of F")):
                    md += ["", f"Paired deltas method - {METHOD_LABEL[ref]}{what} (P(delta <= 0) in parentheses):", ""]
                    rows = []
                    for m in methods:
                        if m == ref:
                            continue
                        cells = []
                        for g in gts:
                            r = y[(y["a"] == m) & (y["gt"] == g)].iloc[0]
                            cells.append(f"{ci(r, True)} ({r['p_le0']:.3f})")
                        rows.append([METHOD_LABEL.get(m, m)] + cells)
                    md += table([f"method - {METHOD_LABEL[ref]}"] + [GT_LABEL[g] for g in gts], rows)
            md.append("")


def section_controls(md: list) -> None:
    c = pd.read_csv(E / "methods_controls.csv")
    agg = c.groupby("source")["abs_diff"].agg(["count", "max"]).reset_index()
    md += ["## 6. Reproduction checks (maxabs and unified GT)", ""]
    md += table(["source", "numbers compared", "max |diff|"],
                [[r.source, str(int(r.count)), f"{r.max:.1e}"] for r in agg.itertuples()])
    md.append("")


def main() -> None:
    md = ["# E12: canonical GT (9 October 2026)", "",
          "Protocol: `protocol.md` (sections 0-5 and Amendment 1, written before the numbers; hashes in "
          "`protocol.sha256` and `protocol_amend1.sha256`). Code: `v3_work/canonical_gt/` (gt.py, methods.py, "
          "report.py; checks in check_cgt.py). GT matrices: `datasets/CANONICAL_GT/` (outside git).", ""]
    if (E / "conclusions.md").exists():
        md += [(E / "conclusions.md").read_text().strip(), ""]
    for f in (section_frames, section_size, section_corr, section_ident, section_methods, section_controls):
        try:
            f(md)
        except FileNotFoundError as e:
            md += [f"({f.__name__}: {e.filename} missing)", ""]
    (E / "summary.md").write_text("\n".join(md) + "\n")
    print(f"[e12-report] {E / 'summary.md'}: {len(md)} lines")


if __name__ == "__main__":
    main()
