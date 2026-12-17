#!/usr/bin/env python3
"""Three values of 22/11 for the supplementary (POST HOC, descriptive). Outputs in ``../rows_20261122/``: only aggregated
numbers, no path, node or commit.

    v3_work/unified_gt/run.sh experiments/runs/evidence/posthoc/supp_fill/R22/r22.py icp        (read-only, saved CSV files)
    v3_work/unified_gt/run.sh experiments/runs/evidence/posthoc/supp_fill/R22/r22.py detector   (read-only, saved CSV files)
    v3_work/unified_gt/run.sh experiments/runs/evidence/posthoc/supp_fill/R22/r22.py template   (READS the raw Ava-256 data)
    (r22.sbatch)

``icp``: FORMA-Full / FORMA-Open - composed rigid ICP, FR, Ava-256 nocrop: the rows of point 7 already computed by
``experiments/fit_audit/fa.py ava`` (``fit_audit/composition/ava_deltas.csv``: rows, mask and 1,000 replicates per subject of the
frozen run, seed 20261011), with the checks of that run (``fit_audit/ava_controls.json``). No recomputation.

``detector``: per-mesh time of the landmark chain of NoW with the detector (frontal render, png, insightface ``det_10g``
+ ``1k3d68``, back-projection) from the raw rows of ``cost_comparison_ext/tempi.csv`` (same node type and same 60
HIFI3D meshes as the per-mesh times of supp:tab:cost, one thread): per mesh and phase the median of the 3 runs (run 0 excluded), then
median and IQR across the meshes, as ``cc.py report``. Check: the phase ``rilevamento`` reproduces the row of ``results.md``.

``template``: the Ava-256 template (``ava_neutral.py template``: rigid mean of the EXP_neutral_peak frames per capture,
then similarity GPA in the frame of the first capture) rebuilt on the 256 captures and on the 56 calibration ones
(``split.json``), with the SAME anchor (frame and size of the first of the 256: the literal procedure anchors the GPA to the first
capture of the set, and the change of anchor alone already moves the rotation). Check: the one on the 256 reproduces
``template.npz`` and the R of ``gt/frame.json``. Metrics on the 1,478 points of the region with the area weights: RMS after
weighted similarity and after weighted rigid alignment, angle of the rigid alignment, angle between the domain R (``ava_gt.domain_frame``: the rotation
that orients the inputs). Context: 40 random subsets of 56 (declared seed) and the 200 evaluation subjects, same
anchor. The map template -> region stays that of the 256 (``corr/ava256.npz``): redoing the correspondence on the new
template is outside this computation.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

THIS = Path(__file__).resolve().parent
REPO = THIS.parents[5]
EV = REPO / "experiments/runs/evidence"
OUT = THIS.parent / "rows_20261122"
NOTE = "POST HOC, descriptive"


def write(name: str, obj: dict, tex: str | None = None) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(obj, indent=1, default=float) + "\n")
    if tex is not None:
        (OUT / f"{name}.rows.tex").write_text(tex)
    print(json.dumps(obj, indent=1, default=float)[:3000], flush=True)


def pd3(d: float, lo: float, hi: float) -> str:
    return f"\\pd{{{d:+.3f}}}{{{lo:+.3f}}}{{{hi:+.3f}}}"


# ------------------------------------------------------------------------------------------ (4) composed ICP

def step_icp() -> None:
    import pandas as pd
    D = pd.read_csv(EV / "posthoc/fit_audit/composition/ava_deltas.csv")
    ctrl = json.loads((EV / "posthoc/fit_audit/ava_controls.json").read_text())
    sp = pd.read_csv(EV / "massive_eval/ava256/desc/spearman.csv")
    sp = sp[(sp["insieme_righe"] == "nocrop") & (sp["passo"] == "confirmatory (+inf)") & (sp["gt"] == "fr")]
    assert ctrl["boot_seed"] == 20261011 and ctrl["n_boot"] == 1000 and ctrl["rows_nocrop_mask"] == 398000
    assert ctrl["spearman_vs_frozen_max_abs"]["rho"] < 1e-12 and ctrl["spearman_vs_frozen_max_abs"]["ic_hi"] < 1e-12
    assert np.allclose(ctrl["R1_s1234"]["frozen"], ctrl["R1_s1234"]["here"], atol=1e-12)
    out, tex = {}, []
    for arm, label in (("massive_main", "FORMA-Full"), ("massive_open", "FORMA-Open")):
        r = D[(D["colonna_a"] == f"{arm}|form_cal") & (D["colonna_b"] == "comp_icp_cs_est") & (D["gt"] == "fr")]
        assert len(r) == 1
        r = r.iloc[0]
        assert int(r["n_righe"]) == 398000 and int(r["n_boot"]) == 1000
        assert abs(r["delta"] - (r["rho_a"] - r["rho_b"])) < 1e-12
        rho_frozen = float(sp[sp["colonna"] == f"{arm}|form_cal"]["rho"].iloc[0])     # Spearman of the evaluation of the large models
        assert abs(rho_frozen - r["rho_a"]) < 1e-12
        out[label] = {"rho_forma": r["rho_a"], "rho_icp_composto": r["rho_b"], "delta": r["delta"],
                      "ic_lo": r["ic_lo"], "ic_hi": r["ic_hi"], "quota_replicates_le0": r["p_le0"], "pd": pd3(
                          r["delta"], r["ic_lo"], r["ic_hi"])}
        tex.append(f"% {label} - composed rigid ICP (FR, Ava-256): {out[label]['pd']}")
    obj = {"label": NOTE, "frase": "supp, Composed rigid ICP: 'FORMA-Full and FORMA-Open remain higher in point "
                                       "estimate, by 0.023 and 0.024'",
           "fonte": "fit_audit/fa.py ava (point 7, request of 27/10), no recomputation",
           "dominio": "ava256", "insieme_righe": "nocrop", "lettura": "confirmatory (+inf)", "n_righe": 398000,
           "n_soggetti": 200, "replicates": 1000, "seme_bootstrap": 20261011,
           "ic": "percentile 2.5 / 97.5, bootstrap over subjects, paired (same replicates)",
           "icp_composto": "estimated size of the mesh + k ICP cs 1.708 (comp_icp_cs_est)",
           "controlli": {"spearman_vs_corsa_congelata_max_abs": ctrl["spearman_vs_frozen_max_abs"],
                         "R1_s1234_riprodotto": True, "rho_forma_vs_massive_eval": "equal within 1e-12",
                         "delta_uguale_rho_a_meno_rho_b": True},
           "values": out}
    tex.insert(0, "% POST HOC, descriptive. Paired 95% subject-bootstrap intervals (1,000 frozen replicates, seed "
                  "20261011), Ava-256, 398,000 no-crop rows.")
    tex.append("% Sentence: FORMA-Full and FORMA-Open remain higher in point estimate, by "
               f"{out['FORMA-Full']['pd']} and {out['FORMA-Open']['pd']}; both intervals include zero.")
    write("icp_composed_forma_full_open", obj, "\n".join(tex) + "\n")


# ------------------------------------------------------------------------------------------ (5) detector

CHAIN = ("render", "scrittura_png", "lettura_png", "rilevamento", "ripiego", "retroproiezione")


def step_detector() -> None:
    import pandas as pd
    cc = EV / "cost_comparison_ext"
    t = pd.read_csv(cc / "tempi.csv")
    t = t[(t["method"] == "now_metrical") & (t["level"] == "mesh") & (t["rep"] > 0)]
    per = t.groupby(["item", "phase"])["s"].median().unstack()          # mesh x phase, median of the runs
    assert per[list(CHAIN)].notna().all().all()
    n_reps = t.groupby(["item", "phase"])["s"].size()
    assert (n_reps == 3).all()
    st = lambda x: {"n_mesh": int(len(x)), "mediana_ms": 1e3 * float(np.median(x)),  # noqa: E731
                    "p25_ms": 1e3 * float(np.percentile(x, 25)), "p75_ms": 1e3 * float(np.percentile(x, 75)),
                    "media_ms": 1e3 * float(np.mean(x))}
    det = st(per["rilevamento"].to_numpy())
    chain = st(per[list(CHAIN)].sum(1).to_numpy())
    tot = st(per.sum(1).to_numpy())                     # all the per-mesh phases of NoW: the row totale_cpu of results.md
    assert abs(tot["mediana_ms"] - 637.2) < 0.05
    # check: the row "now_metrical | rilevamento" (column "tutti") of results.md: 384.5 ms [379.7 ms, 388.7 ms]
    assert abs(det["mediana_ms"] - 384.5) < 0.05 and abs(det["p25_ms"] - 379.7) < 0.05 and abs(det["p75_ms"] - 388.7) < 0.05
    envs = {p: json.loads((cc / "parts" / f"{p}.json").read_text())["env"] for p in ("det_render", "detect", "now")}
    cpus = sorted({e["cpu"] for e in envs.values()})
    assert len(cpus) == 1 and all(e["threads"]["OMP_NUM_THREADS"] == "1" for e in envs.values())
    groups = sorted({i.split("/")[1] for i in per.index})
    obj = {"label": NOTE, "fonte": "cost_comparison_ext (cc.py det-render, cc_detect.py, now; measurement of 27/10), "
                                       "no new measurement",
           "detector": "insightface buffalo_l: det_10g (640 x 640) + landmark_3d_68 (68 iBUG points), onnxruntime on CPU, "
                       "intra_op_num_threads = 1; fallback to the box of the hit pixels if no face is found (0 on these meshes)",
           "cpu": cpus[0], "thread": 1, "gpu": "none",
           "mesh": f"HIFI3D, sample of the per-mesh times of supp:tab:cost ({', '.join(groups)}; 20 per topology)",
           "statistica": "per mesh and phase the median of 3 runs after 1 warm-up; then median and IQR (p25-p75) "
                         "across the meshes",
           "solo_detector": det,
           "render_detector_retroproiezione": {"fasi": list(CHAIN), **chain,
                                               "note": "only the landmark chain, NOT the per-mesh cost of NoW"},
           "note_cost_per_mesh_now": {"fasi": sorted(per.columns), **tot,
                                       "note": "all the per-mesh phases of NoW metrical (also loading, surface, "
                                               "crop): the row totale_cpu of results.md (637.2 ms)"},
           "controllo": "solo_detector reproduces the row of cost_comparison_ext/results.md (384.5 ms [379.7, 388.7]); "
                        "the per-mesh total of NoW reproduces totale_cpu (637.2 ms)"}
    tex = ("% POST HOC, descriptive. Per-mesh time of the landmark detector (one CPU thread, same node type as "
           "supp:tab:cost, 60 HIFI3D meshes, median [IQR] of per-mesh medians of 3 runs after a warm-up).\n"
           f"% detector only: {det['mediana_ms']:.0f} ms [{det['p25_ms']:.0f}, {det['p75_ms']:.0f}]\n"
           f"% render + detector + back-projection (landmark chain only, not the per-mesh cost of NoW): "
           f"{chain['mediana_ms']:.0f} ms [{chain['p25_ms']:.0f}, {chain['p75_ms']:.0f}]\n"
           f"% for reference, all per-mesh stages of metrical NoW: {tot['mediana_ms']:.0f} ms "
           f"[{tot['p25_ms']:.0f}, {tot['p75_ms']:.0f}]\n")
    write("detector_time_per_mesh", obj, tex)


# ------------------------------------------------------------------------------------------ (6) template

GPA_ITERS, GPA_TOL = 10, 1e-6           # ava_neutral.py (domains.multiface)
N_CALIB, N_SUBSETS, SUBSET_SEED = 56, 40, 20261122   # context: random subsets of 56 subjects


def gpa(per: np.ndarray, used: np.ndarray, C, anchor: np.ndarray | None = None) -> tuple[np.ndarray, int]:
    """The loop of ``ava_neutral.stage_template`` (copied: the function writes template.npz). ``anchor`` (check):
    frame and size of another capture, which does not enter the mean; None = the first of the set, as the original."""
    anchor = per[0] if anchor is None else anchor
    mean = anchor
    for it in range(GPA_ITERS):
        aligned = [C.apply_sim(X, *C.umeyama(X[used], mean[used])) for X in per]
        new = np.mean(aligned, axis=0)
        new = C.apply_sim(new, *C.umeyama(new[used], anchor[used]))
        if np.abs(new - mean)[used].max() < GPA_TOL:
            break
        mean = new
    return mean, it + 1


def angle_deg(R: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1.0, 1.0))))


def step_template(workers: int = 16) -> None:
    sys.path[:0] = [str(REPO / "experiments/ava256"), str(REPO / "v3_work/unified_gt"), str(REPO / "experiments/famos")]
    import ava_common as ac
    import ava_neutral as an
    import domains
    import ugt as C
    from shapes import Space
    F = ac.topology()
    used = np.unique(F)
    an._ST["used"] = used                                     # as stage_template, before the fork
    caps = [c["capture"] for c in ac.captures()]
    with mp.get_context("fork").Pool(workers) as pool:
        per = np.stack(pool.map(an.capture_mean, caps, chunksize=4))
    ok = np.isfinite(per[:, used]).all((1, 2))
    assert ok.all()
    T256, it256 = gpa(per, used, C)
    with np.load(ac.DATA_ROOT / "template.npz") as z:
        Tref, caps_ref = z["V"], [str(x) for x in z["captures"]]
    assert caps_ref == caps
    rep_max = float(np.abs(T256 - Tref)[used].max())
    split = json.loads((REPO / "experiments/ava256/split.json").read_text())
    ids = [c["ava_id"] for c in ac.captures()]
    assert split["calibration"] == ac.split()["calibration"] and len(split["calibration"]) == 56
    ic = np.array([ids.index(a) for a in split["calibration"]])          # row order, as for the 256
    ie = np.array([ids.index(a) for a in split["evaluation"]])
    assert len(ie) == 200 and not set(ie) & set(ic)

    sp = Space()
    with np.load(ac.DATA_ROOT / "corr" / "ava256.npz") as z:
        vidx, bary = z["vidx_unified"], z["bary_unified"]
    W = sp.W                                                  # normalized area weights of the 1,478 points
    fl = domains.flame()
    P_flame = fl["V"][sp.z["flame_vidx"]] * 1000.0
    w_flame = C.vertex_areas(P_flame, sp.z["F"])
    frame = json.loads((ac.GT_DIR / "frame.json").read_text())

    def region(T):
        return C.bary_interp(T, vidx, bary)

    def dom_R(T):                                             # ava_gt.domain_frame with u = 1
        return C.umeyama(frame["u"] * region(T), P_flame, w_flame, scale=False)[1]

    R256 = dom_R(T256)
    frame_rep = float(np.abs(R256 - np.asarray(frame["R"])).max())
    assert rep_max < 1e-6 and frame_rep < 1e-9, (rep_max, frame_rep)
    Pb = region(T256)

    def compare(Ta) -> dict:
        """Ta against the template of the 256 on the 1,478 points of the region, area weights W."""
        Pa = region(Ta)
        rms = lambda X: float(np.sqrt(W @ ((X - Pb) ** 2).sum(1)))           # noqa: E731
        sim = C.umeyama(Pa, Pb, W)
        rig = C.umeyama(Pa, Pb, W, scale=False)
        return {"rms_dopo_similarita_regione_mm": rms(C.apply_sim(Pa, *sim)),
                "rms_dopo_rigida_regione_mm": rms(C.apply_sim(Pa, *rig)),
                "rotazione_rigida_regione_deg": angle_deg(rig[1]),
                "domain_R_angle_deg": angle_deg(dom_R(Ta) @ R256.T)}

    a0 = per[0]                                                # same anchor: the first of the 256, as T256
    res = {"56_calibration_same_anchor": compare(gpa(per[ic], used, C, anchor=a0)[0]),
           "200_evaluation_same_anchor": compare(gpa(per[ie], used, C, anchor=a0)[0]),
           "56_calibration_procedura_letterale": compare(gpa(per[ic], used, C)[0]),
           "256_only_anchor_changed": compare(gpa(per, used, C, anchor=per[ic[0]])[0])}
    rng = np.random.default_rng(SUBSET_SEED)
    sub = [compare(gpa(per[np.sort(rng.choice(len(caps), N_CALIB, replace=False))], used, C, anchor=a0)[0])
           for _ in range(N_SUBSETS)]
    dist = {k: {"mediana": float(np.median([s[k] for s in sub])), "p5": float(np.percentile([s[k] for s in sub], 5)),
                "p95": float(np.percentile([s[k] for s in sub], 95))} for k in sub[0]}
    # the similarity removes frame and size of the anchor: the RMS after similarity must not depend on the anchor
    lit, same = res["56_calibration_procedura_letterale"], res["56_calibration_same_anchor"]
    anchor_dep = abs(lit["rms_dopo_similarita_regione_mm"] - same["rms_dopo_similarita_regione_mm"])
    assert anchor_dep < 0.01, anchor_dep
    obj = {"label": NOTE + "; changes nothing in the protocol",
           "procedura": "ava_neutral.py template: per capture mean of the EXP_neutral_peak frames rigidly aligned "
                        "(used vertices) to the first; similarity GPA (10 iterations, tol 1e-6). Same anchor = frame and size "
                        "of the first of the 256 captures (that of the original template), which does not enter the mean unless "
                        "it is in the set",
           "insiemi": {"tutti": len(caps), "calibration": int(len(ic)), "evaluation": int(len(ie)),
                       "first_of_256_is_calibration": bool(ic[0] == 0)},
           "controlli": {"template_256_vs_template_npz_max_abs_mm": rep_max,
                         "R_dominio_256_vs_frame_json_max_abs": frame_rep,
                         "rms_similarity_literal_minus_same_anchor_mm": anchor_dep},
           "metrics": "on the 1,478 points of the unified region with the area weights (correspondence map of the 256 for "
                       "both templates): weighted RMS after weighted similarity and after weighted rigid alignment (Umeyama), angle "
                       "of the rigid alignment, angle between the domain R (frame.json: rotation of the inputs, ava_gt.domain_frame). "
                       "NOT FR (FR uses the robust rigid alignment towards mu). Size not reported: it is that of the anchor capture",
           "values": res,
           "sottoinsiemi_casuali_56": {"n": N_SUBSETS, "seme": SUBSET_SEED, "estrazione": "56 of the 256 without "
                                       "replacement, default_rng(seme).choice", "ancora": "first of the 256", **dist}}
    write("ava_template_56_vs_256", obj, tex_template(res, dist))


def tex_template(res: dict, dist: dict) -> str:
    v, e = res["56_calibration_same_anchor"], res["200_evaluation_same_anchor"]
    lit, anc = res["56_calibration_procedura_letterale"], res["256_only_anchor_changed"]
    d = lambda k, f: f"{dist[k]['mediana']:{f}} ({dist[k]['p5']:{f}}--{dist[k]['p95']:{f}})"  # noqa: E731
    return ("% POST HOC, descriptive. Ava-256 mean template from the 56 calibration subjects against the one from all "
            "256 (same procedure, same reference capture), on the 1,478 facial-region points with area weights.\n"
            f"% RMS after similarity alignment {v['rms_dopo_similarita_regione_mm']:.3f} mm; after rigid alignment "
            f"{v['rms_dopo_rigida_regione_mm']:.3f} mm; rigid rotation {v['rotazione_rigida_regione_deg']:.2f} deg; "
            f"input orientation (domain rotation) differs by {v['domain_R_angle_deg']:.2f} deg.\n"
            f"% context, 40 random sets of 56 subjects (seed {SUBSET_SEED}), median (p5--p95): RMS after similarity "
            f"{d('rms_dopo_similarita_regione_mm', '.2f')} mm, domain rotation {d('domain_R_angle_deg', '.2f')} deg; "
            f"200 evaluation subjects: {e['rms_dopo_similarita_regione_mm']:.2f} mm, "
            f"{e['domain_R_angle_deg']:.2f} deg.\n"
            f"% literal procedure (reference = first calibration capture): domain rotation "
            f"{lit['domain_R_angle_deg']:.2f} deg, dominated by the change of reference capture alone "
            f"({anc['domain_R_angle_deg']:.2f} deg with all 256 subjects).\n")


def main() -> None:
    step = sys.argv[1]
    {"icp": step_icp, "detector": step_detector, "template": step_template}[step]()


if __name__ == "__main__":
    main()
