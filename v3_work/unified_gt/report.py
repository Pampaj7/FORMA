#!/usr/bin/env python3
"""Writes ``experiments/runs/evidence/e8/summary.md`` from the json and csv files of the previous steps.

    v3_work/unified_gt/run.sh v3_work/unified_gt/report.py

The conclusions are in ``experiments/runs/evidence/e8/conclusions.md`` (written by hand after reading the
numbers) and are copied on top; everything else is generated, no number written by hand.
"""

from __future__ import annotations

import json
from datetime import date

import numpy as np
import pandas as pd

import ugt as C
import domains

E = C.EVID_DIR


def fmt(p, lo=None, hi=None, signed=False):
    f = "{:+.3f}" if signed else "{:.3f}"
    if lo is None or not np.isfinite(lo):
        return f.format(p)
    return f"{f.format(p)} [{f.format(lo)}, {f.format(hi)}]"


def table(header: list[str], rows: list[list]) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    out += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    return out


def rot_angle(R) -> float:
    R = np.asarray(R)
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def section_corr(L: list[str]) -> None:
    reg = json.loads((C.DATA_ROOT / "flame_region.json").read_text())
    ct = json.loads((C.DATA_ROOT / "canonical_transforms.json").read_text())
    R = ct["region"]
    L += ["## 1. Face region and correspondences", ""]
    L += [f"- **Official masks found:** `v2_work/genflame/official/FLAME_masks.pkl`. Mask `face`: "
          f"{reg['n_face_mask']} vertices, empty intersection with ears, neck, eyeballs and `boundary` "
          f"(23 vertices in common with `scalp`, on the border of the forehead).",
          f"- **Interior of eyes and mouth** removed with a geometric rule (visibility from a cone of 75 degrees "
          f"around +z, occluders = whole head with the eyeballs): {reg['n_interior']} vertices "
          f"({reg['interior_in_lips']} in the lips, {reg['interior_in_eye_region']} around the eyes). "
          f"FLAME region: **{reg['n_region']} vertices**, {reg['area_mm2']:.0f} mm^2. Figure: `flame_region.png`.",
          f"- **Unified region** (covered by all 8 domains): **{R['n_unified']} vertices**, "
          f"{R['area_unified_on_flame_mm2']:.0f} mm^2 on the FLAME mean "
          f"({R['area_unified_on_flame_mm2'] / R['area_flame_region_mm2']:.0%} of the area of the FLAME region). "
          f"Vertices lost only because of one domain: "
          + ", ".join(f"{d} {n}" for d, n in R["uncovered_only_by_domain"].items() if n)
          + f". Without the BFM constraint: {R['variant_without_bfm']['n_vertices']} vertices, "
          f"{R['variant_without_bfm']['area_on_flame_mm2']:.0f} mm^2 (saved as `ridx_nobfm`, not used). "
          f"Figure: `unified_region.png`.", ""]
    rows = []
    for d in domains.DOMAINS:
        if d == "flame":
            continue
        j = json.loads((C.CORR_DIR / f"{d}.json").read_text())
        lm = j["landmarks"]
        c = j["chamfer_mm"]
        rows.append([d, j["n_template_vertices"], lm["n_used"],
                     f"{lm['residual_after_similarity_mm']['median']:.2f} -> {lm['residual_after_nicp_mm']['median']:.2f} "
                     f"(p95 {lm['residual_after_nicp_mm']['p95']:.2f})",
                     f"{lm['held_out_before_mm']['median']:.2f} -> {lm['held_out_after_nicp_mm']['median']:.2f} "
                     f"(p95 {lm['held_out_after_nicp_mm']['p95']:.2f}, n={lm['n_held_out']})",
                     f"{c['region_to_template']['mean']:.2f} / {c['region_to_template']['p95']:.2f}",
                     f"{c['template_to_region']['median']:.2f} / {c['template_to_region']['p95']:.2f}",
                     f"{j['coverage']['n_covered']}/{j['coverage']['n_region']}",
                     f"{j['distortion']['log_area_ratio_abs_median']:.3f} / {j['distortion']['flipped_triangles']}"])
    L += ["Checks of the correspondences (mm at the scale of the FLAME mean). Landmarks: median of the residual "
          "after the similarity only -> after NICP, on the used landmarks and on 20% held OUT of a second NICP. "
          "Chamfer: deformed region -> template (mean / p95, covered vertices) and template -> region "
          "(median / p95, vertices of the template in the footprint of the region; the tail comes from nostrils and "
          "deep eye sockets, which the FLAME region does not have). Distortion: median of |log area ratio| of the "
          "FLAME triangles / flipped triangles. Figures: `corr_<domain>.png`.", ""]
    L += table(["domain", "template vertices", "landmarks", "landmark residual", "held-out landmarks",
                "Chamfer region->template", "Chamfer template->region", "covered", "distortion / flipped"], rows)
    L += [""]


def section_canon(L: list[str]) -> None:
    ct = json.loads((C.DATA_ROOT / "canonical_transforms.json").read_text())
    L += ["## 2. Canonical transforms", "",
          "`datasets/UNIFIED_GT/canonical_transforms.json`: " + ct["description"], ""]
    rows = []
    for d, c in ct["domains"].items():
        rows.append([d, f"{c['s']:.6g}", f"{rot_angle(c['R']):.1f}", "yes" if c["flip_faces"] else "no",
                     f"{c['residual_to_flame_mean_mm']['rms_area_weighted']:.2f}", c["units_in"]])
    L += table(["domain", "scale s", "rotation (degrees)", "flip_faces", "residual towards the FLAME mean (mm, rms)",
                "units of the data"], rows)
    L += ["", "The residual is the shape difference between the mean of the domain and that of FLAME after the similarity "
          "(not an error): it is the part that the unified GT sees as distance between the means.", ""]
    chk = E / "canonical_check.json"
    if chk.exists():
        ck = json.loads(chk.read_text())
        L += ["Reader-side check (`check_canonical.py`): one DATA mesh per domain taken from disk, transformed "
              "with the json (and faces flipped if `flip_faces`), no other alignment. Mean normal of the front "
              "triangles along +z (1 = outward), RMS from the FLAME mean on the unified region (includes the identity "
              "difference; a wrong axis would give tens of mm).", ""]
        L += table(["domain", "mesh", "normal z", "RMS from the FLAME mean (mm)"],
                   [[d, r["mesh"], f"{r['normal_z']:.4f}", f"{r['rms_to_flame_mm']:.2f}"] for d, r in ck.items()])
        L += [""]


def section_gt(L: list[str], ev: dict) -> None:
    man = json.loads((C.DATA_ROOT / "shapes" / "manifest.json").read_text())
    sp = ev["space"]
    L += ["## 3. Unified GT", "",
          f"- s_i: neutral shape -> barycentric map on the unified region ({sp['n_vertices']} vertices) -> "
          f"area-weighted similarity Procrustes towards the global mean mu -> sqrt(area) weights. mu = generalized "
          f"Procrustes of the means of the training domains (flame, bfm, ict, gnm, facescape), at FLAME scale and frame. "
          f"Total area A = {sp['area_mm2']:.0f} mm^2. g_ij = ||s_i - s_j|| / sqrt(A): area-weighted RMS, in mm.",
          "- Data: `datasets/UNIFIED_GT/` (`unified_space.npz`, `shapes/<set>.npz`, `gt/<set>_unified*.npz` in the format "
          "of `load_gt_distance_matrix`). Code: `v3_work/unified_gt/`.", ""]
    rows = []
    for name, m in man.items():
        rows.append([name, m["n"], f"{m['rms_to_mu_mm']['median']:.2f}",
                     "-" if "linear_vs_mesh_max_abs" not in m else f"{m['linear_vs_mesh_max_abs']:.1e}",
                     "-" if "weights_vs_stored_max_abs" not in m else f"{m['weights_vs_stored_max_abs']:.1e}"])
    L += table(["set", "identities", "RMS from mu (mm, median)", "linear map vs generated mesh (max |diff|)",
                "mesh from the weights vs mesh on disk (max |diff|, units of the domain)"], rows)
    L += [""]


def section_a(L: list[str], ev: dict) -> None:
    L += ["## 4. (a) Agreement between GTs on the same evaluation subjects", "",
          "Spearman over the 4,950 pairs of the 100 evaluated subjects (95% per-subject bootstrap CI, 1000 replicates, "
          "seed 1234) and, point estimate only, over the 124,750 pairs of the pool of 500. Rows 1-5 change one ingredient "
          "at a time from maxabs to the unified one (intermediate GTs of `native_gt.py`, on the `original` patch of the views); "
          "all the pairs in `evidence.json`.", ""]
    # the chain: one ingredient at a time from maxabs to the unified one (native_gt.py), plus coef and the variant
    chain = [("maxabs", "coef", "maxabs against coefficients"),
             ("unified", "coef", "unified against coefficients"),
             ("unified", "maxabs", "**unified against maxabs**"),
             ("maxabs", "native_maxabs_rms", "1. mean of the norms -> RMS (same maxabs normalization)"),
             ("native_maxabs_rms", "native_sim", "2. maxabs -> similarity Procrustes (native patch)"),
             ("native_sim", "native_sim_area", "3. uniform vertices -> area weights"),
             ("native_sim_area", "native_sim_area_region", "4. whole patch -> footprint of the unified region"),
             ("native_sim_area_region", "unified", "5. native vertices -> FLAME map (same region)"),
             ("unified", "unified_pairwise", "variant: per-pair Procrustes instead of towards mu")]
    rows = []
    for dom, r in ev["a"].items():
        for a, b, lab in chain:
            k = f"{a}|{b}" if f"{a}|{b}" in r["spearman_eval"] else f"{b}|{a}"
            v = r["spearman_eval"][k]
            rows.append([dom, lab, fmt(v["point"], v["ci_low"], v["ci_high"]), f"{r['spearman_pool500'][k]:.3f}"])
    L += table(["domain", "GT", "Spearman (100 subjects)", "Spearman (pool 500)"], rows)
    L += [""]
    for dom, r in ev["a"].items():
        u = r["unified_mm"]
        L.append(f"- {dom}: unified g on the 100 subjects median {u['median']:.2f} mm (min {u['min']:.2f}, "
                 f"p5 {u['p5']:.2f}, max {u['max']:.2f}); per-pair / global variant, median ratio "
                 f"{r['pairwise_over_global_median']:.3f}, Pearson {r['pearson_unified_vs_pairwise']:.4f}.")
    v = ev["variant_cross_domain"]
    L += [f"- Variant with per-pair Procrustes against global, cross-domain sample ({v['n_shapes']} shapes, 100 per "
          f"set): Spearman {v['spearman_all']:.4f} on all the pairs, {v['spearman_cross_domain_pairs']:.4f} on the "
          f"pairs between different domains; median ratio {v['pairwise_over_global_median']:.3f}.", ""]


def section_b(L: list[str], ev: dict) -> None:
    b = ev["b"]
    L += ["## 5. (b) Near-duplicates across domains (training of the scaling run against test)", "",
          f"Training pools (split `experiments/data_scale/split_scale_all.json`): " +
          ", ".join(f"{d} {n}" for d, n in b["pool_sizes"].items()) +
          ". Unified distances in mm; for each test identity the nearest neighbour in each pool.", ""]
    for dom in ("hifi3d", "faceverse"):
        r = b[dom]
        rows = [["within the test (99 others)", fmt(r["nn_within_test100"]["median"]), fmt(r["nn_within_test100"]["min"]),
                 fmt(r["nn_within_test100"]["p5"])],
                ["within the pool of 500 (499 others)", fmt(r["nn_within_pool500"]["median"]),
                 fmt(r["nn_within_pool500"]["min"]), fmt(r["nn_within_pool500"]["p5"])]]
        for d, q in r["nn_train_full"].items():
            rows.append([f"training {d} (all)", fmt(q["median"]), fmt(q["min"]), fmt(q["p5"])])
        for n, per in r["nn_train_eqsize"].items():
            for d, q in per.items():
                rows.append([f"training {d}, {n} identities (median over 50 subsamples)", fmt(q["median"]),
                             fmt(q["min"]), fmt(q["p5"])])
        L += [f"**{dom}** ({r['n_test']} test identities)", ""]
        L += table(["nearest neighbour in", "median", "minimum", "p5"], rows)
        L += ["", f"- test identities with the training neighbour closer than the neighbour within the pool of 500: "
              f"{r['n_train_closer_than_within500']}/{r['n_test']}; closer than the minimum of the whole test: "
              f"{r['n_train_below_min_within500']}; domain of the nearest neighbour (whole pools): "
              + ", ".join(f"{d} {n}" for d, n in r["argmin_domain_full"].items()) + "."]
        rows = []
        for k, v in r["paired_eqsize"].items():
            rows.append([k, f"{v['ratio_geomean']:.3f}", fmt(v["mean_log_ratio"], v["ci_low"], v["ci_high"], True),
                         f"{v['frac_first_closer']:.2f}"])
        L += ["", "At equal size, per test identity: ratio between the distances from the neighbour (first / second "
              "domain), geometric mean and bootstrap CI over the test subjects of the mean log-ratio.", ""]
        L += table(["comparison", "ratio (geom. mean)", "mean log-ratio [95% CI]",
                    "fraction with the first closer"], rows)
        L += [""]


def section_c(L: list[str], ev: dict) -> None:
    c = ev["c"]
    doms = c["domains"]
    M = np.array(c["means_mm"])
    L += ["## 6. (c) Distances between the means of the domains (mm, unified space)", ""]
    L += table([""] + doms, [[d] + [f"{M[i, j]:.2f}" for j in range(len(doms))] for i, d in enumerate(doms)])
    L += ["", "Internal spread (same metric):", ""]
    rows = [[n, s["n"], f"{s['pairwise_median']:.2f}", f"{s['nn_median']:.2f}", f"{s['to_template_mean_median']:.2f}",
             f"{s['empirical_mean_vs_template_mean']:.2f}"] for n, s in c["spread"].items()]
    L += table(["set", "identities", "median distance between pairs", "nearest neighbour (median)",
                "distance from the template mean (median)", "empirical mean vs template mean"], rows)
    L += ["", "Median distance of the test identities from the means of the domains:", ""]
    rows = [[t] + [f"{v[d]:.2f}" for d in doms] for t, v in c["test_to_means_median"].items()]
    L += table(["test"] + doms, rows)
    L += [""]


def section_methods(L: list[str]) -> None:
    R = pd.read_csv(E / "methods_spearman.csv")
    P = pd.read_csv(E / "methods_paired.csv")
    G = pd.read_csv(E / "methods_gt_diff.csv")
    K = pd.read_csv(E / "methods_controls.csv")
    from eval_methods import LABEL
    L += ["## 7. Existing methods with the unified GT (request of the internal review, high priority)", "",
          "Primary GT = maxabs (declared); the unified one is secondary. Same subjects, same rows and same "
          "bootstrap replicates as the existing summaries (one seed per domain and group: that of the published "
          "difference e108 - Chamfer eval); only the GT column changes. Code: `eval_methods.py`; csv: "
          "`methods_*.csv`. 95% per-subject bootstrap CI, 1000 replicates.", ""]
    for (dom, group), sub in R.groupby(["domain", "group"], sort=False):
        piv = {g: sub[sub["gt"] == g].set_index("method")
               for g in ("maxabs", "unified", "unified_pairwise", "coef", "native_sim", "native_sim_area",
                         "native_sim_area_region")}
        order_u = piv["unified"]["point"].sort_values(ascending=False)
        rk_m = piv["maxabs"]["point"].rank(ascending=False).astype(int)
        rk_u = piv["unified"]["point"].rank(ascending=False).astype(int)
        gd = G[(G["domain"] == dom) & (G["group"] == group) & (G["gt_a"] == "unified") & (G["gt_b"] == "maxabs")]
        gd = gd.set_index("method")
        rows = []
        for m in order_u.index:
            x, u, c, q = piv["maxabs"].loc[m], piv["unified"].loc[m], piv["coef"].loc[m], piv["unified_pairwise"].loc[m]
            ns, na, nr = piv["native_sim"].loc[m], piv["native_sim_area"].loc[m], piv["native_sim_area_region"].loc[m]
            d = gd.loc[m]
            rows.append([LABEL.get(m, m), fmt(x.point, x.ci_low, x.ci_high), fmt(u.point, u.ci_low, u.ci_high),
                         fmt(d.point, d.ci_low, d.ci_high, True), f"{q.point:.3f}", f"{ns.point:.3f}",
                         f"{na.point:.3f}", f"{nr.point:.3f}", f"{c.point:.3f}", f"{rk_m[m]} -> {rk_u[m]}",
                         int(u.n_nan)])
        L += [f"### {dom}, {group}", ""]
        L += table(["method", "maxabs GT", "unified GT", "unified - maxabs (paired)", "per-pair unified",
                    "native sim.", "native sim. + area", "native sim. + area, unified region", "coef GT",
                    "rank maxabs -> unified", "NaN"], rows)
        for ref in ("chamfer_eval", "scale_e108"):
            pp = P[(P["domain"] == dom) & (P["group"] == group) & (P["b"] == ref)]
            if not len(pp):
                continue
            rows = []
            for m in order_u.index:
                if m == ref:
                    continue
                a = pp[(pp["a"] == m) & (pp["gt"] == "maxabs")]
                b = pp[(pp["a"] == m) & (pp["gt"] == "unified")]
                if not len(a):
                    continue
                a, b = a.iloc[0], b.iloc[0]
                rows.append([LABEL.get(m, m), f"{fmt(a.point, a.ci_low, a.ci_high, True)} ({a.p_le0:.3f})",
                             f"{fmt(b.point, b.ci_low, b.ci_high, True)} ({b.p_le0:.3f})"])
            L += ["", f"Paired deltas against {LABEL.get(ref, ref)} (P(<=0) in parentheses):", ""]
            L += table(["method - " + LABEL.get(ref, ref), "maxabs GT", "unified GT"], rows)
        L += [""]
    L += ["### Checks (maxabs and coef GT: the published numbers must be reproduced)", ""]
    L += table(["domain", "row", "published", "recomputed", "|diff|"],
               [[r.domain, r.what, f"{r.published:.4f}", f"{r.recomputed:.4f}", f"{r.abs_diff:.1e}"]
                for r in K.itertuples()])
    L += [""]


def main() -> None:
    ev = json.loads((E / "evidence.json").read_text())
    L = [f"# E8: unified GT and cross-domain checks ({date.today().isoformat()})", "",
         "Plan: `design notes (not included)`, sections 3 and 13 (E8). Generated by `v3_work/unified_gt/report.py`; "
         "the conclusions on top from `conclusions.md`.", ""]
    concl = E / "conclusions.md"
    if concl.exists():
        L += [concl.read_text().strip(), ""]
    section_corr(L)
    section_canon(L)
    section_gt(L, ev)
    section_a(L, ev)
    section_b(L, ev)
    section_c(L, ev)
    if (E / "methods_spearman.csv").exists():
        section_methods(L)
    (E / "summary.md").write_text("\n".join(L) + "\n")
    print(f"[report] written {E / 'summary.md'}")


if __name__ == "__main__":
    main()
