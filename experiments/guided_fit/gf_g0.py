#!/usr/bin/env python3
"""G0 of the FORMA-guided fit (sec. A7 of the plan; POST HOC): judges, B0, gradient, pilot squashing, Stage -1.

    v3_work/unified_gt/run.sh experiments/guided_fit/gf_g0.py repro    (gf_g0.sbatch; READS THE HIFI3D GTs, test included)
    v3_work/unified_gt/run.sh experiments/guided_fit/gf_g0.py pilot    (after gf_vb.sbatch and gf_embed.sbatch; GT of the pilot only)

``repro`` (b): nocrop rows of supp:tab:mm / tab:main (``ma.setup`` + ``ma.load('hifi3d')``, 98,224 pairs between different
topologies, cross-discretization), canonical reading of the vb_beta of fit_e1.npz with ``Judge`` (= ``ma_fits.canonical``),
pointwise Spearman (= ``fact_paired._rep`` with weights 1) against the cells of ``canonical_appendix/spearman.csv``: GNM fit FR
on the identity meshes (refined), composed GNM fit (k_can), FORMA-Open d_F cal. from the loaded column and from the teacher
recomputed from the embeddings (``gf_common.teacher``). Then the original variant (100 evaluated subjects, 4,950 pairs):
GT recomputed with ``Judge.gt`` against the saved one, rho_FR of the three readings. No choice.
``pilot`` (c, d, e, Stage -1): on the pilot (``vb_pilot.npz``, ``embed_open/embeddings.npz``): determinism checks
(vB redone against fit_e1.npz, Z recomputed on CPU against the HIFI3D store), B0 (lam_r = 0, init vB) and B0 from z = 0
(diagnostic), gradient of E_rel against finite differences on 10 Z ~ N(0, 1), r_shape and r_size of vB, rho_FR of the
mixture d_mix = sqrt(w d_hat^2 + (1 - w) FR_comp,vB^2) for w = 0, 0.1, ..., 1.
Outputs (aggregates only): ``experiments/guided_fit/G0_<stage>.json``; ``pilot_ids.json`` (ids only); checkpoints in WORK.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

import gf_common as G
import gf_opt as O

OUT = G.THIS


def stamp() -> dict:
    return G.stamp()


def paper_cells() -> dict:
    """Comparison cells of canonical_appendix/spearman.csv with the line of the file (1 = header)."""
    lines = G.SPEARMAN_CSV.read_text().splitlines()
    want = {"gnm|canonica|fr": "vb_refined_fr", "gnm|canonica|comp": "vb_comp", "massive_open|form_cal": "open"}
    out = {}
    for n, ln in enumerate(lines[1:], start=2):
        r = ln.split(",")
        if r[0] == G.VIEW and r[4] in want and r[5] == "fr":
            out[want[r[4]]] = {"rho": float(r[6]), "riga": f"{G.SPEARMAN_CSV.relative_to(G.REPO)}:{n}", "n_righe": int(r[2])}
    return out


def stage_repro() -> dict:
    import blmm
    import ma
    import ma_fits as mf
    J = G.Judge()
    ns = ma.setup()
    X = ma.load(G.VIEW, ns)
    rows, ia, ib, gt = X["rows"], X["ia"], X["ib"], X["gt"]
    can = mf.canonical(J.cn, J.fmod, mf.betas(G.VIEW, G.MODEL, X["keys"]), J.used, J.k)
    Z, ck = G.load_embeddings(G.OPEN_EMB, X["keys"])
    T = G.teacher(Z, ck)
    col = {"vb_refined_fr": can["fr"][ia, ib][rows], "vb_comp": can["comp"][ia, ib][rows],
           "open": X["cols"]["massive_open|form_cal"][rows]}
    ref = paper_cells()
    out = {"stamp": stamp(), "righe": int(len(rows)), "definition_righe": "nocrop of ma.load (cross-topology)"}
    for c, x in col.items():
        r = G.spearman(x, gt[rows])
        out[c] = {"rho": r, "paper": ref[c], "abs_diff": abs(r - ref[c]["rho"]), "pass": abs(r - ref[c]["rho"]) <= 1e-3}
    t = T["dF"][ia, ib][rows]
    out["open_teacher_recomputed"] = {"rho": G.spearman(t, gt[rows]), "max_abs_vs_colonna_mm": float(np.abs(t - col["open"]).max())}
    # original variant: 100 evaluated subjects, 4,950 pairs
    subj = blmm.subjects(G.VIEW)
    keys = [(s, "original") for s in subj]
    fit = J.fits(mf.betas(G.VIEW, G.MODEL, keys))
    g = J.gt(subj)
    with np.load(G.REPO / "datasets/CANONICAL_GT/eval/hifi3d_fr.npz") as z:
        pos = {str(s): k for k, s in enumerate(z["names"])}
        ii = [pos[s] for s in subj]
        saved = np.asarray(z["D_orig"], np.float64)[np.ix_(ii, ii)] * ma.mm_per_unit(G.REPO / "datasets/CANONICAL_GT/eval/hifi3d_fr.npz")
    Zo, _ = G.load_embeddings(G.OPEN_EMB, keys)
    To = G.teacher(Zo, ck)
    FR = G.upper(g["fr"])
    out["original"] = {"n_soggetti": len(subj), "n_coppie": int(len(FR)),
                       "gt_recomputed_vs_salvata_max_abs_mm": float(np.abs(g["fr"] - saved).max()),
                       "rho_fr": {"vb_refined_fr": G.spearman(G.upper(fit["fr"]), FR),
                                  "vb_comp": G.spearman(G.upper(fit["comp"]), FR),
                                  "open": G.spearman(G.upper(To["dF"]), FR)}}
    out["pass"] = all(out[c]["pass"] for c in col)
    return out


def stage_pilot() -> dict:
    import bp
    with np.load(G.WORK / "vb_pilot.npz") as z:
        vb = {k: np.asarray(z[k]) for k in z.files}
    with np.load(G.WORK / "vb_control.npz") as z:
        ctl = {k: np.asarray(z[k]) for k in z.files}
    subj = [str(s) for s in vb["subjects"]]
    out = {"stamp": stamp(), "n_pilota": len(subj)}
    # pilot_ids.json: ids only, the rule and the failures
    (OUT / "pilot_ids.json").write_text(json.dumps({
        "regola": "HIFI3D eval_view pool (500 with GT) minus blmm.subjects (100 evaluated) minus blmm.template_subjects (100: "
                  "they contain the 12 configuration ones of the competitors and the 10 of the vB pilot); permutation "
                  f"rng({G.PILOT_SEED}) of the sorted candidates; the first {G.PILOT_N} with a valid vB fit",
        "n_candidati": len(G.pilot_candidates()), "provati": [str(s) for s in vb["tried"]],
        "falliti": [str(s) for s in vb["failed"]], "pilota": subj}, indent=1) + "\n")
    # determinism checks
    with np.load(bp.out_dir(G.VIEW, G.MODEL) / "fit_e1.npz") as z:
        pos = {(str(s), str(t)): i for i, (s, t) in enumerate(zip(z["subjects"], z["topologies"]))}
        ref = np.asarray(z["vb_beta"])[[pos[(str(s), "original")] for s in ctl["subjects"]]]
    out["controllo_vb_rifatto"] = {"n": int(len(ref)), "max_abs_dbeta": float(np.abs(ctl["beta"] - ref).max()),
                                   "max_closed_rel": float(max(ctl["closed_rel"].max(), vb["closed_rel"].max()))}
    emb = G.WORK / "embed_open" / "embeddings.npz"
    Zc, _ = G.load_embeddings(emb, [(str(s), "original") for s in ctl["subjects"]])
    Zr, ck = G.load_embeddings(G.OPEN_EMB, [(str(s), "original") for s in ctl["subjects"]])
    dc, dr = G.teacher(Zc, ck)["dF"], G.teacher(Zr, ck)["dF"]
    out["controllo_embedding_cpu"] = {"n": int(len(Zc)), "max_abs_dZ": float(np.abs(Zc - Zr).max()),
                                      "max_abs_ddF_mm": float(np.abs(dc - dr).max()), "mediana_dF_mm": float(np.median(G.upper(dr)))}
    # judges and teacher on the pilot
    J = G.Judge()
    W = J.cn.W
    gt = J.gt(subj)
    Zp, ck = G.load_embeddings(emb, [(s, "original") for s in subj])
    T = G.teacher(Zp, ck)
    FR = G.upper(gt["fr"])
    fit_vb = J.fits(vb["beta"])
    m_vb = G.metrics(fit_vb, gt, W)
    out["e_vb_pilota"] = m_vb
    out["maestro_pilota"] = {"rho_fr": G.spearman(G.upper(T["dF"]), FR), "rho_sr": G.spearman(G.upper(T["dP"]), G.upper(gt["sr"])),
                             "mdae_mm": float(np.median(np.abs(G.upper(T["dF"]) - FR))),
                             "bias_mm": float(np.median(G.upper(T["dF"]) - FR)), "c": T["c"]}
    # Stage -1
    comp = G.upper(fit_vb["comp"])
    out["stage_m1"] = {f"{w:.1f}": G.spearman(np.sqrt(w * G.upper(T["dF"]) ** 2 + (1 - w) * comp ** 2), FR)
                       for w in np.round(np.arange(0, 1.01, 0.1), 1)}
    # B0
    prob = O.Problem(vb, J, T["dF"], G.HUBER_DELTA)
    prob.realign(torch.as_tensor(vb["beta"]))
    out["coerenza_points"] = {"max_abs_mm": float(np.abs(prob.aligned(torch.as_tensor(vb["beta"])).detach().numpy() -
                                                        fit_vb["a"]).max())}
    res = {}
    for name, z0 in (("b0", vb["beta"]), ("b0_da_zero", np.zeros_like(vb["beta"]))):
        t0 = time.time()
        r = O.optimize(prob, z0, 0.0, G.WORK / f"ckpt_{name}.pt", arm=name)
        f = J.fits(r["z"])
        m = G.metrics(f, gt, W)
        rel = np.linalg.norm(r["z"] - vb["beta"], axis=1) / np.linalg.norm(vb["beta"], axis=1)
        res[name] = {"dbeta_rel_max": float(rel.max()), "dbeta_rel_mediana": float(np.median(rel)),
                     "metrics": m, "delta_metrics": {k: m[k] - m_vb[k] for k in m if not k.startswith("n_")},
                     "max_abs_delta_metrics": float(max(abs(m[k] - m_vb[k]) for k in m if not k.startswith("n_"))),
                     "e_data_finale_vs_vb": float(prob.e_data(torch.as_tensor(r["z"])).mean() -
                                                  prob.e_data(torch.as_tensor(vb["beta"])).mean()),
                     "loss_primo_ultimo": [float(r["loss"][0]), float(r["loss"][-1])], "secondi": time.time() - t0}
        res[name]["pass"] = res[name]["dbeta_rel_max"] < 1e-4 or res[name]["max_abs_delta_metrics"] < 2e-3
    out["c_b0"] = res
    # gradient of E_rel
    rng = np.random.default_rng(O.SEED)
    gc = [O.grad_check(prob, rng.standard_normal(vb["beta"].shape)) for _ in range(10)]
    out["d_gradiente"] = {"rel": [g["rel"] for g in gc], "rel_max": max(g["rel"] for g in gc),
                          "max_coord_rel_max": max(g["max_coord_rel"] for g in gc),
                          "frac_huber_lineare": [g["frac_huber_lineare"] for g in gc],
                          "pass": max(g["rel"] for g in gc) < 1e-3}
    out["pass"] = {"c": res["b0"]["pass"], "d": out["d_gradiente"]["pass"]}
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("stage", choices=("repro", "pilot"))
    a = p.parse_args()
    stamp()                                         # refuses immediately if the code is not committed
    torch.set_num_threads(int(__import__("os").environ.get("UGT_THREADS", "8")))
    out = stage_repro() if a.stage == "repro" else stage_pilot()
    (OUT / f"G0_{a.stage}.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(f"[gf-g0] {a.stage}: {json.dumps(out, default=float)[:3000]}", flush=True)


if __name__ == "__main__":
    main()
