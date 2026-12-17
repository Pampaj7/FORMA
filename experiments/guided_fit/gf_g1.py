#!/usr/bin/env python3
"""Arms of the guided fit, G1 on the pilot and beyond (POST HOC; plan A5-A7 with the amendments of 31/10/2026).

    v3_work/unified_gt/run.sh experiments/guided_fit/gf_g1.py freeze-b                 (b of the unbiased teacher: once, then commit)
    v3_work/unified_gt/run.sh experiments/guided_fit/gf_g1.py conv --arm b0 [--factor 2]  (convergence: STEPS versus factor x STEPS)
    v3_work/unified_gt/run.sh experiments/guided_fit/gf_g1.py grid --arm c_unbiased_win   (lam_r of LAMS, one json per arm)
    v3_work/unified_gt/run.sh experiments/guided_fit/gf_g1.py run  --arm c_unbiased_win --lam 1 [--set pilot]
    v3_work/unified_gt/run.sh experiments/guided_fit/gf_g1.py read --arm read_teacher|read_mix
    v3_work/unified_gt/run.sh experiments/guided_fit/gf_g1.py select                   (rule and stop of A7 from the grid json files)
    v3_work/unified_gt/run.sh experiments/guided_fit/gf_g1.py winfo | selftest
    (gf_g1.sbatch, GF_CMDS)

Amendments of 31/10 (decision of the authors): ``STEPS`` = 3,200 steps for all arms (if B0 and the chosen lam_r are
at convergence, ``conv``); E_rel on the covered points only (renormalized W_in, ``Judge.inside``) in all the C arms
below, evaluation on the 1,478 points; primary UNBIASED teacher: b x d_F cal. of FORMA-Open, b = median(true FR) /
median(d_F) over the pilot pairs, frozen in ``TEACHER_SCALE_JSON`` (``freeze-b``) before use.
Arms (d_hat constant over the pairs of the batch; pose from vB; ``gf_opt.optimize`` from beta_vB):
  * ``c_unbiased_win`` (PRIMARY): d_hat = b d_F;  ``c_forma_fr_win`` (secondary): d_hat = raw d_F;
  * ``c_self_win``: d_hat = canonical composed FR of the vB fits (k_can);  ``c_oracle_win``: d_hat = true FR (pilot only);
  * ``c_anchor``: each identity of the batch alone against frozen anchors (``--anchors``: npz with ``z``, ``subjects`` and
    ``embeddings`` = encodings of the anchors), d_hat = b d_F batch x anchors, W_in. On HIFI3D the anchors are the guided
    fits of the pilot; on Ava-256 (only in G3) they will be the 56 calibration subjects (``template_subjects`` of the spec),
    with their own vb_*.npz and their own encodings: not prepared here, Ava is not touched before G3;
  * ``b0``: lam_r = 0 (same optimization); ``b_prior``: lambda_p x s (``--lam`` = s), closed form;
    ``b_kappa``: beta_vB x kappa (``--lam`` = kappa);
  * readings without fit (mandatory): ``read_teacher`` = d_F read directly; ``read_mix`` = sqrt(w d_F^2 + (1 - w)
    FR_comp,vB^2), w = ``W_MIX`` frozen by Stage -1 of the pilot (G0_pilot.json:47).
  * not in the grid (available): ``c_forma_fr`` (full W), ``c_forma_fr_scaled`` (median over the batch of FR_comp,vB),
    ``c_forma_fr_affine``. C_FORMA-SR NOT implemented (deviation from A5).
Metrics (``metrics``): ``gf_common.metrics`` (1,478 points), judge on the covered points (``metrics_inside``), "where"
(``gf_common.dove``), extrapolated share of the displacement (``extrap_share``), agreement with the teacher rho(FR_fit, d_hat) and
coupling of the residuals corr(FR_fit - FR, d_hat - FR), cost (seconds, threads). Convergence (``conv``): the same
setting at STEPS and factor x STEPS, passes if |d err_id| / err_id < 0.5% and |d rho_FR| < 0.002, plus the loss plateau
(|L_end - L_end-400| / |L_end| < 1e-5). Selection (``select``, A7): per C arm the maximum direct rho_FR with median
err_id <= 1.05 x B0 (1,478 points; also the version with the covered points), on ties the smallest lam_r; stop if
no lam_r of the primary improves r_shape by at least 0.05 under the constraint.
Amendment E5 (31/10, decision of the authors; choices in E5_CHOICES.md): ``c_sr_win`` (new PRIMARY) = E_rel on the shape only
(``gf_opt.ShapeProblem``, closed-form Procrustes inside the loss) with target kappa_T c d_P of FORMA-Open (kappa_T
frozen by ``freeze-kappa`` on the pilot in ``teacher_kappa_pilot.json``); ``c_self_sr_win``: target k_can x canonical d_P
of vB; ``c_oracle_sr_win``: true SR; reading ``read_hyb`` = size of the vB fits + shape of FORMA-Open. Stages ``freeze-kappa``,
``e5check`` (numerical checks), ``anchor-diag`` (C_anchor on the pilot), ``select-e5`` (selection and stop of E5).
Outputs: json of aggregates (``--out``; default WORK/g1/); checkpoints with fingerprint in WORK/ckpt/.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

import gf_common as G
import gf_opt as O

STEPS = 3200                                 # amendment of 31/10 (was 800)
LAMS = (0.03, 0.1, 0.3, 1.0, 3.0)
B_PRIOR_S = (1.0, 0.5, 0.25, 0.1, 0.03, 0.01)
B_KAPPA = tuple(np.round(np.arange(1.0, 2.01, 0.1), 1))
W_MIX = 0.6                                  # Stage -1 of the pilot (G0_pilot.json:47), frozen
CONV_ERR, CONV_RHO, PLATEAU = 0.005, 0.002, 1e-5
ERR_TOL, R_SHAPE_MIN = 1.05, 0.05            # constraint and stop of A7
TEACHER_SCALE_JSON = G.THIS / "teacher_scale_pilot.json"
AFFINE_JSON = G.THIS / "affine_pilot.json"
CKPT = G.WORK / "ckpt"
GRID_ARMS = ("c_unbiased_win", "c_forma_fr_win", "c_self_win", "c_oracle_win")
# amendment E5 (31/10): term on the shape only (gf_opt.ShapeProblem), choices in E5_CHOICES.md
SR_ARMS = ("c_sr_win", "c_self_sr_win", "c_oracle_sr_win")
DELTA_S = 0.01                               # Huber of the shape term, units of d_P (A4)
KAPPA_JSON = G.THIS / "teacher_kappa_pilot.json"
C_ARMS = GRID_ARMS + SR_ARMS + ("c_anchor", "c_forma_fr", "c_forma_fr_scaled", "c_forma_fr_affine")
B_ARMS = ("b0", "b_prior", "b_kappa")
READ_ARMS = ("read_teacher", "read_mix", "read_hyb")


# ------------------------------------------------------------------------------------------------ data

def load_set(name: str, J, with_gt: bool = True) -> dict:
    """vB (``vb_<name>.npz``), FORMA-Open teacher (pilot: CPU encodings of gf_embed; test: HIFI3D store), canonical
    readings of vB and, if ``with_gt``, the GT. A batch other than the pilot must be disjoint from the pilot."""
    with np.load(G.WORK / f"vb_{name}.npz") as z:
        vb = {k: np.asarray(z[k]) for k in z.files}
    subj = [str(s) for s in vb["subjects"]]
    if name != "pilot" and set(subj) & set(json.loads((G.THIS / "pilot_ids.json").read_text())["pilota"]):
        raise SystemExit(f"{name}: pilot identities in the batch")
    emb = G.WORK / "embed_open" / "embeddings.npz" if name == "pilot" else G.OPEN_EMB
    Z, ck = G.load_embeddings(emb, [(s, "original") for s in subj])
    return {"name": name, "vb": vb, "subj": subj, "Z": Z, "ck": ck, "emb": emb, "T": G.teacher(Z, ck),
            "fit_vb": J.fits(vb["beta"]), "gt": J.gt(subj) if with_gt else None}


def teacher_scale() -> float:
    if not TEACHER_SCALE_JSON.exists():
        raise SystemExit(f"{TEACHER_SCALE_JSON} missing: run freeze-b first (and commit)")
    return float(json.loads(TEACHER_SCALE_JSON.read_text())["b"])


def freeze_b(D: dict) -> dict:
    """b = median(true FR) / median(d_F cal. FORMA-Open) over the pilot pairs; written only once."""
    if TEACHER_SCALE_JSON.exists():
        raise SystemExit(f"{TEACHER_SCALE_JSON} already exists: b is frozen")
    if D["name"] != "pilot":
        raise SystemExit("b is estimated on the pilot")
    FR, dF = G.upper(D["gt"]["fr"]), G.upper(D["T"]["dF"])
    out = {"b": float(np.median(FR) / np.median(dF)), "mediana_FR_mm": float(np.median(FR)),
           "mediana_dF_mm": float(np.median(dF)), "n_coppie": int(len(FR)), "n_identita": len(D["subj"]),
           "regola": "b = median(true FR) / median(d_F cal. FORMA-Open) over the pairs i < j of the HIFI3D pilot "
                     "(pilot_ids.json), frozen; unbiased teacher = b x d_F (amendment of 31/10/2026)",
           "stamp": G.stamp()}
    TEACHER_SCALE_JSON.write_text(json.dumps(out, indent=1) + "\n")
    return out


def teacher_kappa() -> float:
    if not KAPPA_JSON.exists():
        raise SystemExit(f"{KAPPA_JSON} missing: run freeze-kappa first (and commit)")
    return float(json.loads(KAPPA_JSON.read_text())["kappa_T"])


def freeze_kappa(D: dict) -> dict:
    """kappa_T = median(true SR) / median(c d_P of FORMA-Open) over the pilot pairs; written only once."""
    if KAPPA_JSON.exists():
        raise SystemExit(f"{KAPPA_JSON} already exists: kappa_T is frozen")
    if D["name"] != "pilot":
        raise SystemExit("kappa_T is estimated on the pilot")
    SR, cdP = G.upper(D["gt"]["sr"]), D["T"]["c"] * G.upper(D["T"]["dP"])
    out = {"kappa_T": float(np.median(SR) / np.median(cdP)), "mediana_SR": float(np.median(SR)),
           "mediana_c_dP": float(np.median(cdP)), "c": D["T"]["c"], "n_coppie": int(len(SR)),
           "regola": "kappa_T = median(true SR, GT d_P on the 1,478 points) / median(c d_P FORMA-Open) over the pairs i < j of the "
                     "HIFI3D pilot, frozen; target of C_SR = kappa_T c d_P (amendment E5 of 31/10/2026)",
           "stamp": G.stamp()}
    KAPPA_JSON.write_text(json.dumps(out, indent=1) + "\n")
    return out


def hyb(D: dict) -> np.ndarray:
    """HYB = sqrt((S_i - S_j)^2 + S_i S_j (c d_P)^2): S = canonical centroid size of the vB fits, d_P and c of FORMA-Open."""
    S, cdP = D["fit_vb"]["S"], D["T"]["c"] * D["T"]["dP"]
    return np.sqrt((S[:, None] - S[None]) ** 2 + S[:, None] * S[None] * cdP ** 2)


def teacher_of(arm: str, D: dict) -> np.ndarray:
    """d_hat (n, n) of the arm on the batch ``D`` (SR arms: in units of d_P)."""
    dF, comp = D["T"]["dF"], D["fit_vb"]["comp"]
    if arm == "c_sr_win":
        return teacher_kappa() * D["T"]["c"] * D["T"]["dP"]
    if arm == "c_self_sr_win":
        return G.k_can() * D["fit_vb"]["dp"]
    if arm == "c_oracle_sr_win":
        if D["name"] != "pilot":
            raise SystemExit("c_oracle only on the pilot")
        return D["gt"]["sr"]
    if arm == "read_hyb":
        return hyb(D)
    if arm in ("c_forma_fr", "c_forma_fr_win", "read_teacher"):
        return dF
    if arm in ("c_unbiased_win", "c_anchor"):
        return teacher_scale() * dF
    if arm == "c_self_win":
        return comp
    if arm == "c_oracle_win":
        if D["name"] != "pilot":
            raise SystemExit("c_oracle only on the pilot")
        return D["gt"]["fr"]
    if arm == "c_forma_fr_scaled":
        return dF * np.median(G.upper(comp)) / np.median(G.upper(dF))
    if arm == "c_forma_fr_affine":
        c = json.loads(AFFINE_JSON.read_text())       # not frozen: to be written and committed before use
        out = c["a_mm"] + c["b"] * dF
        np.fill_diagonal(out, 0.0)
        return out
    if arm == "read_mix":
        return np.sqrt(W_MIX * dF ** 2 + (1 - W_MIX) * comp ** 2)
    raise SystemExit(f"arm without a teacher: {arm}")


def w_in(J) -> np.ndarray:
    return np.where(J.inside, J.cn.W, 0.0)


def anchor_problem(D: dict, J, anchors: Path) -> tuple[O.Problem, dict]:
    """C_anchor: anchors = aligned points of frozen guided fits (``anchors``: z, subjects, embeddings), d_hat = b d_F
    between batch and anchors (same encoder checkpoint), E_rel on W_in."""
    with np.load(anchors) as z:
        za, subj_a = np.asarray(z["z"]), [str(s) for s in z["subjects"]]
        emb = Path(str(z["embeddings"])) if "embeddings" in z.files else G.WORK / "embed_open" / "embeddings.npz"
    if set(subj_a) & set(D["subj"]):
        raise SystemExit("anchors and batch not disjoint")
    Za, ck = G.load_embeddings(emb, [(s, "original") for s in subj_a])
    if ck.resolve() != D["ck"].resolve():
        raise SystemExit(f"anchors encoded with {ck}, batch with {D['ck']}")
    n = len(D["Z"])
    dF = teacher_scale() * G.teacher(np.concatenate([D["Z"], Za]), ck)["dF"][:n, n:]
    prob = O.Problem(D["vb"], J, None, G.HUBER_DELTA, w_rel=w_in(J), anchors=(J.points(za), dF))
    return prob, {"anchors": str(anchors), "n_ancore": len(subj_a), "anchors_sha": O.sha(za)}


# ------------------------------------------------------------------------------------------------ arms

def shape_problem(arm: str, D: dict, J, unscaled: bool = False) -> O.ShapeProblem:
    """SR arms (E5): E_rel on the shape with W_in, scale CS(mu)^2 (``unscaled``: 1, documentation only)."""
    s2 = 1.0 if unscaled else float(J.cn.centroid_size(J.cn.mu[None])[0]) ** 2
    return O.ShapeProblem(D["vb"], J, teacher_of(arm, D), DELTA_S, w_rel=w_in(J), scale2=s2)


def fit_arm(arm: str, lam: float, D: dict, J, steps: int = STEPS, schedule: str = "const",
            anchors: Path | None = None, unscaled: bool = False) -> dict:
    """Final z of the arm on the batch (with checkpoint) and the cost: elapsed time, CPU time of the process (all
    threads), step it restarted from (> 0 = checkpoint reused)."""
    vb = D["vb"]
    t0, c0 = time.time(), time.process_time()
    if arm == "b_kappa":
        return {"z": lam * vb["beta"], "secondi": time.time() - t0, "secondi_cpu": time.process_time() - c0}
    if arm == "b_prior":
        s2 = float(vb["sigma"]) ** 2
        k = vb["H"].shape[1]
        z = np.stack([-np.linalg.solve(H + (lam - 1.0) * s2 * np.eye(k), q) for H, q in zip(vb["H"], vb["q"])])
        return {"z": z, "secondi": time.time() - t0, "secondi_cpu": time.process_time() - c0}
    info = {}
    if arm == "c_anchor":
        prob, info = anchor_problem(D, J, anchors)
    elif arm == "b0":
        prob, lam = O.Problem(vb, J, None, G.HUBER_DELTA), 0.0
    elif arm in SR_ARMS:
        prob = shape_problem(arm, D, J, unscaled)
    else:
        w_rel = w_in(J) if arm.endswith("_win") else None
        prob = O.Problem(vb, J, teacher_of(arm, D), G.HUBER_DELTA, w_rel=w_rel)
    CKPT.mkdir(parents=True, exist_ok=True)
    tag = f"{arm}{'_noscale' if unscaled else ''}_{D['name']}"
    r = O.optimize(prob, vb["beta"], lam, O.ckpt_path(CKPT, tag, lam, steps, schedule), steps=steps, schedule=schedule,
                   arm=tag)
    L = r["loss"]
    return {"z": r["z"], "secondi": time.time() - t0, "secondi_cpu": time.process_time() - c0,
            "thread": torch.get_num_threads(), "passo_iniziale_cache": r["passo_iniziale"], "loss_ultimo": float(L[-1]),
            "plateau_400": float(abs(L[-1] - L[-401]) / abs(L[-1])) if len(L) > 400 else None,
            "loss_std_ultimi100": float(np.std(L[-100:])), "config": r["config"], **info}


def metrics(z: np.ndarray, D: dict, J, d_hat: np.ndarray | None, sr: bool = False) -> dict:
    """``sr``: agreement with the teacher and residuals on the shape distance (canonical d_P of the fits versus true SR)."""
    fit = J.fits(z)
    gt, W = D["gt"], J.cn.W
    out = {**G.metrics(fit, gt, W), **G.metrics_inside(fit, gt, W, J.inside), **G.dove(fit["a"], gt["a"], W),
           "estrapolazione": G.extrap_share(fit["a"], D["fit_vb"]["a"], W, J.inside),
           "dz_rel_da_vb_mediana": float(np.median(np.linalg.norm(z - D["vb"]["beta"], axis=1) /
                                                    np.linalg.norm(D["vb"]["beta"], axis=1)))}
    if d_hat is not None:
        k = "dp" if sr else "fr"
        fr, FR, dh = G.upper(fit[k]), G.upper(gt["sr" if sr else "fr"]), G.upper(d_hat)
        out["rho_maestro"] = G.spearman(fr, dh)
        out["accoppiamento_residui"] = float(np.corrcoef(fr - FR, dh - FR)[0, 1])
        out["accordo_su"] = "SR (d_P)" if sr else "FR"
    return out


def run_one(arm: str, lam: float, D: dict, J, steps: int, schedule: str, anchors: Path | None,
            unscaled: bool = False) -> dict:
    r = fit_arm(arm, lam, D, J, steps, schedule, anchors, unscaled)
    dh = teacher_of(arm, D) if arm in C_ARMS and arm != "c_anchor" else None
    return {"braccio": arm + ("_noscale" if unscaled else ""), "lam": float(lam), "lotto": D["name"], "steps": steps,
            "schedule": schedule, "calcolo": {k: v for k, v in r.items() if k != "z"},
            "metrics": metrics(r["z"], D, J, dh, sr=arm in SR_ARMS), "z": r["z"]}


def conv(arm: str, lam: float, D: dict, J, steps: int, schedule: str, factor: int = 2) -> dict:
    """The same setting at ``steps`` and ``factor`` x ``steps``: relative delta of err_id, delta rho_FR, plateau, z."""
    a, b = (run_one(arm, lam, D, J, s, schedule, None) for s in (steps, factor * steps))
    ma, mb = a["metrics"], b["metrics"]
    move = np.linalg.norm(b["z"] - D["vb"]["beta"], axis=1)
    dz = np.linalg.norm(a["z"] - b["z"], axis=1) / np.maximum(move, 1e-300)
    d_err = abs(ma["err_id_median_mm"] - mb["err_id_median_mm"]) / mb["err_id_median_mm"]
    d_rho = abs(ma["rho_fr"] - mb["rho_fr"])
    pl = a["calcolo"].get("plateau_400")
    return {"braccio": arm, "lam": lam, "schedule": schedule, "steps": [steps, factor * steps],
            "d_err_id_rel": d_err, "d_rho_fr": d_rho, "plateau_400": pl,
            "dz_rel_shift": {"mediana": float(np.median(dz)), "max": float(dz.max())},
            "pass": bool(d_err < CONV_ERR and d_rho < CONV_RHO and pl is not None and pl < PLATEAU),
            "soglie": {"err_id_rel": CONV_ERR, "rho_fr": CONV_RHO, "plateau_400": PLATEAU},
            "corte": {k: v for k, v in a.items() if k != "z"}, "lunghe": {k: v for k, v in b.items() if k != "z"}}


def grid(arm: str, D: dict, J) -> dict:
    vals = {"b_prior": B_PRIOR_S, "b_kappa": B_KAPPA}.get(arm, LAMS)
    rows = []
    for lam in vals:
        r = run_one(arm, lam, D, J, STEPS, "const", None)
        r.pop("z")
        rows.append(r)
        print(f"[gf-g1] {arm} {lam}: rho_FR {r['metrics']['rho_fr']:.4f} r_shape {r['metrics']['r_shape']:.3f} "
              f"err_id {r['metrics']['err_id_median_mm']:.3f}", flush=True)
    return {"braccio": arm, "lotto": D["name"], "values": [float(v) for v in vals], "righe": rows}


def select(root: Path) -> dict:
    """Rule of A7 from the ``grid`` json files in ``root`` (G1_grid_<braccio>.json) and from B0 (G1_conv_b0.json, STEPS steps)."""
    b0 = json.loads((root / "G1_conv_b0.json").read_text())["corte"]["metrics"]
    out = {"b0": {k: b0[k] for k in ("rho_fr", "rho_fr_in", "r_shape", "err_id_median_mm", "err_id_median_in_mm")}}
    for arm in GRID_ARMS:
        g = json.loads((root / f"G1_grid_{arm}.json").read_text())
        res = {}
        for key, rk, ref in (("err_id_median_mm", "rho_fr", "1478"), ("err_id_median_in_mm", "rho_fr_in", "coperti")):
            ok = [r for r in g["righe"] if r["metrics"][key] <= ERR_TOL * b0[key]]
            best = max(ok, key=lambda r: (round(r["metrics"][rk], 12), -r["lam"])) if ok else None
            res[ref] = {"lam_scelto": best["lam"] if best else None, "rho": rk,
                        "rho_fr": best["metrics"][rk] if best else None,
                        "r_shape": best["metrics"]["r_shape"] if best else None,
                        "err_id_rel_b0": best["metrics"][key] / b0[key] if best else None,
                        "lam_ammessi": [r["lam"] for r in ok]}
        out[arm] = res
    prim = json.loads((root / "G1_grid_c_unbiased_win.json").read_text())["righe"]
    gain = [r["metrics"]["r_shape"] - b0["r_shape"] for r in prim
            if r["metrics"]["err_id_median_mm"] <= ERR_TOL * b0["err_id_median_mm"]]
    out["stop_A7"] = {"best_guadagno_r_shape_sotto_vincolo": max(gain) if gain else None, "soglia": R_SHAPE_MIN,
                      "stop": not gain or max(gain) < R_SHAPE_MIN}
    return out


# ------------------------------------------------------------------------------------------------ E5

def select_e5(root: Path) -> dict:
    """Rule of A7 for the SR arms (G1bis_grid_<braccio>.json) and stop of E5: C_SR >= C_self-SR + 0.01 in rho_FR,
    >= HYB - 0.01 (G1bis_read_hyb.json), err_id <= 1.05 x B0 (G1_conv_b0.json)."""
    b0 = json.loads((root / "G1_conv_b0.json").read_text())["corte"]["metrics"]
    out = {"b0": {k: b0[k] for k in ("rho_fr", "r_shape", "err_id_median_mm")}}
    for arm in SR_ARMS:
        g = json.loads((root / f"G1bis_grid_{arm}.json").read_text())["righe"]
        ok = [r for r in g if r["metrics"]["err_id_median_mm"] <= ERR_TOL * b0["err_id_median_mm"]]
        best = max(ok, key=lambda r: (round(r["metrics"]["rho_fr"], 12), -r["lam"])) if ok else None
        out[arm] = {"lam_scelto": best["lam"] if best else None, "lam_ammessi": [r["lam"] for r in ok],
                    **({k: best["metrics"][k] for k in ("rho_fr", "r_shape", "err_id_median_mm")} if best else {}),
                    "err_id_rel_b0": best["metrics"]["err_id_median_mm"] / b0["err_id_median_mm"] if best else None}
    h = json.loads((root / "G1bis_read_hyb.json").read_text())["rho_fr"]
    p, s = out["c_sr_win"], out["c_self_sr_win"]
    ok_self = p.get("rho_fr") is not None and s.get("rho_fr") is not None and p["rho_fr"] - s["rho_fr"] >= 0.01
    ok_hyb = p.get("rho_fr") is not None and p["rho_fr"] >= h - 0.01
    out["stop_E5"] = {"rho_C_SR": p.get("rho_fr"), "rho_C_self_SR": s.get("rho_fr"), "rho_HYB": h,
                      "C_SR_meno_C_self_SR": (p["rho_fr"] - s["rho_fr"]) if p.get("rho_fr") is not None and s.get("rho_fr") is not None
                      else None,
                      "C_SR_meno_HYB": p["rho_fr"] - h if p.get("rho_fr") is not None else None,
                      "batte_C_self_SR_di_0_01": ok_self, "non_sotto_HYB_di_0_01": ok_hyb,
                      "vincolo_err_id": p.get("lam_scelto") is not None,
                      "stop": not (ok_self and ok_hyb and p.get("lam_scelto") is not None)}
    return out


def e5check(D: dict, J) -> dict:
    """Checks of E5: d_SR at vB = SR judge (full W), scale and translation invariance of the term (vB and 10 random
    Z), gradient against finite differences (10 Z ~ N(0, 1)), gap SR_in / SR."""
    import torch as T
    prob = shape_problem("c_sr_win", D, J)
    vb = D["vb"]["beta"]
    s = prob.shapes(T.as_tensor(vb)).detach()
    full = prob.dsr(s, prob.W).numpy()
    judge = G.upper(D["fit_vb"]["dp"])
    rng = np.random.default_rng(O.SEED)
    Zs = [rng.standard_normal(vb.shape) for _ in range(10)]
    inv = [O.scale_invariance(prob, z) for z in [vb] + Zs]
    gc = [O.grad_check(prob, z) for z in Zs]
    sr_in = prob.dsr(s, prob.W_rel).numpy() / full
    return {"dSR_vb_contro_giudice_max_abs": float(np.abs(full - judge).max()), "mediana_giudice_dP": float(np.median(judge)),
            "scala_rel_max": max(x["scala_rel_max"] for x in inv), "traslazione_rel_max": max(x["traslazione_rel_max"] for x in inv),
            "gradiente_rel": [g["rel"] for g in gc], "gradiente_rel_max": max(g["rel"] for g in gc),
            "frac_huber_lineare": [g["frac_huber_lineare"] for g in gc],
            "SRin_su_SR_vb": {"mediana": float(np.median(sr_in)), "p05": float(np.percentile(sr_in, 5)),
                              "p95": float(np.percentile(sr_in, 95))},
            "scale2": prob.scale2, "kappa_T": teacher_kappa(), "k_can": G.k_can(),
            "pass": bool(np.abs(full - judge).max() < 1e-6 and max(x["scala_rel_max"] for x in inv) < 1e-6
                         and max(g["rel"] for g in gc) < 1e-3)}


def anchor_diag(D: dict, J, lam: float, n_free: int = 10) -> dict:
    """C_anchor on the pilot (diagnostic): the first ``n_free`` identities fitted alone against the others as frozen
    anchors (joint fit of C_SR at ``lam``), lam_anchor = 2 lam; comparison with the joint fit of the same identities."""
    vb = D["vb"]
    zj = fit_arm("c_sr_win", lam, D, J)["z"]
    n = len(vb["beta"])
    fr, an = np.arange(n_free), np.arange(n_free, n)
    sub = {k: (v[fr] if isinstance(v, np.ndarray) and v.ndim and len(v) == n else v) for k, v in vb.items()}
    tgt = teacher_of("c_sr_win", D)[np.ix_(fr, an)]
    prob = O.ShapeProblem(sub, J, None, DELTA_S, w_rel=w_in(J), anchors=(zj[an], tgt),
                          scale2=float(J.cn.centroid_size(J.cn.mu[None])[0]) ** 2)
    t0 = time.time()
    r = O.optimize(prob, sub["beta"], 2 * lam, O.ckpt_path(CKPT, "c_anchor_sr_pilot10", 2 * lam, STEPS), steps=STEPS,
                   arm="c_anchor_sr_pilot10")
    za = zj.copy()
    za[fr] = r["z"]
    move = np.linalg.norm(zj[fr] - vb["beta"][fr], axis=1)
    mj, ma = metrics(zj, D, J, None), metrics(za, D, J, None)
    keys = ("rho_fr", "rho_sr", "r_shape", "err_id_median_mm", "mdae_mm", "dove_coppie_mediana")
    return {"lam_congiunto": lam, "lam_anchor": 2 * lam, "n_libere": n_free, "n_ancore": len(an), "secondi": time.time() - t0,
            "dz_anchor_vs_congiunto_rel_shift": {"mediana": float(np.median(np.linalg.norm(r["z"] - zj[fr], axis=1) / move)),
                                                       "max": float(np.max(np.linalg.norm(r["z"] - zj[fr], axis=1) / move))},
            "congiunto": {k: mj[k] for k in keys}, "anchor_sostituite": {k: ma[k] for k in keys},
            "plateau_400": float(abs(r["loss"][-1] - r["loss"][-401]) / abs(r["loss"][-1]))}



def winfo(D: dict, J) -> dict:
    """Gap between the target (estimate of FR on the 1,478 points) and FR_fit on W_in: median of FR_in / FR over the batch pairs,
    for the vB fits and for the GT; area share of the covered points."""
    Wi = w_in(J) / w_in(J).sum()

    def fr(a, W):
        S = (np.sqrt(W)[None, :, None] * a).reshape(len(a), -1)
        G2 = (S ** 2).sum(1)[:, None] + (S ** 2).sum(1)[None] - 2.0 * S @ S.T
        return G.upper(np.sqrt(np.clip(G2, 0.0, None)))

    out = {"quota_area_coperta": float(J.cn.W[J.inside].sum()), "n_coperti": int(J.inside.sum())}
    for key, a in (("vb", D["fit_vb"]["a"]), ("gt", D["gt"]["a"])):
        r = fr(a, Wi) / fr(a, J.cn.W)
        out[f"FRin_su_FR_{key}"] = {"mediana": float(np.median(r)), "p05": float(np.percentile(r, 5)),
                                    "p95": float(np.percentile(r, 95))}
    return out


# ------------------------------------------------------------------------------------------------ test

def selftest(J) -> dict:
    """1) checkpoint of another configuration (the internal review's case: lam_r 1 then 3 on the same file) -> ValueError;
    2) different steps on the same file -> ValueError; 3) simulated preemption (stop after 100 steps, resume to 200) = straight
    run of 200; 4) C_anchor runs (10 pilot identities against 30 pilot anchors, 20 steps); 5) b_prior at s = 1
    = vB."""
    D = load_set("pilot", J, with_gt=False)
    vb = D["vb"]
    prob = O.Problem(vb, J, D["T"]["dF"], G.HUBER_DELTA)
    root = G.WORK / "selftest"
    root.mkdir(parents=True, exist_ok=True)
    for p in root.glob("*.pt"):
        p.unlink()
    out = {}
    ck = root / "a.pt"
    O.optimize(prob, vb["beta"], 1.0, ck, steps=100)
    for name, kw in (("altro_lam", {"lam_r": 3.0, "steps": 100}), ("altri_steps", {"lam_r": 1.0, "steps": 200})):
        try:
            O.optimize(prob, vb["beta"], ckpt=ck, **kw)
            out[name] = "NON rifiutato"
        except ValueError as exc:
            out[name] = f"rifiutato: {exc}"[:160]
    ck2 = root / "b.pt"
    O.optimize(prob, vb["beta"], 1.0, ck2, steps=200, stop_after=100)
    zr = O.optimize(O.Problem(vb, J, D["T"]["dF"], G.HUBER_DELTA), vb["beta"], 1.0, ck2, steps=200)["z"]  # "new" process
    zs = O.optimize(O.Problem(vb, J, D["T"]["dF"], G.HUBER_DELTA), vb["beta"], 1.0, None, steps=200)["z"]
    out["resume_vs_diritta_max_abs"] = float(np.abs(zr - zs).max())
    # anchors: 10 pilot identities against the other 30, z of the anchors = vB (only the code path)
    sub = {k: (v[:10] if isinstance(v, np.ndarray) and v.ndim and len(v) == len(vb["subjects"]) else v) for k, v in vb.items()}
    np.savez(root / "anchors.npz", z=vb["beta"][10:], subjects=vb["subjects"][10:])
    Ds = {**D, "vb": sub, "subj": D["subj"][:10], "Z": D["Z"][:10], "name": "selftest"}
    pa, _ = anchor_problem(Ds, J, root / "anchors.npz")
    ra = O.optimize(pa, sub["beta"], 1.0, None, steps=20)
    out["anchor"] = {"coppie": int(len(pa.d_hat)), "loss": [float(ra["loss"][0]), float(ra["loss"][-1])],
                     "dz_max": float(np.abs(ra["z"] - sub["beta"]).max())}
    zp = fit_arm("b_prior", 1.0, D, J)["z"]
    out["b_prior_s1_vs_vb_max_abs"] = float(np.abs(zp - vb["beta"]).max())
    out["pass"] = (out["altro_lam"].startswith("rifiutato") and out["altri_steps"].startswith("rifiutato")
                   and out["resume_vs_diritta_max_abs"] == 0.0 and out["b_prior_s1_vs_vb_max_abs"] < 1e-8)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("stage", choices=("freeze-b", "selftest", "run", "conv", "grid", "read", "select", "winfo",
                                      "freeze-kappa", "e5check", "anchor-diag", "select-e5"))
    p.add_argument("--arm", default="c_unbiased_win", choices=C_ARMS + B_ARMS + READ_ARMS)
    p.add_argument("--lam", type=float, default=1.0)
    p.add_argument("--set", default="pilot")
    p.add_argument("--steps", type=int, default=STEPS)
    p.add_argument("--factor", type=int, default=2)
    p.add_argument("--schedule", default="const", choices=("const", "cosine"))
    p.add_argument("--anchors", type=Path, default=None)
    p.add_argument("--unscaled", action="store_true", help="SR arms without CS(mu)^2 (documentation only, E5_CHOICES)")
    p.add_argument("--out", type=Path, default=None, help="json of aggregates (default WORK/g1/<...>.json)")
    a = p.parse_args()
    st = G.stamp()
    torch.set_num_threads(int(os.environ.get("UGT_THREADS", "8")))
    if a.stage == "select":
        res = select(G.THIS)
    elif a.stage == "select-e5":
        res = select_e5(G.THIS)
    else:
        J = G.Judge()
        D = load_set(a.set, J, with_gt=a.stage != "selftest")
        if a.stage == "selftest":
            res = selftest(J)
        elif a.stage == "freeze-b":
            res = freeze_b(D)
        elif a.stage == "freeze-kappa":
            res = freeze_kappa(D)
        elif a.stage == "e5check":
            res = e5check(D, J)
        elif a.stage == "anchor-diag":
            res = anchor_diag(D, J, a.lam)
        elif a.stage == "winfo":
            res = winfo(D, J)
        elif a.stage == "read":
            dh, FR = G.upper(teacher_of(a.arm, D)), G.upper(D["gt"]["fr"])
            res = {"braccio": a.arm, "lotto": a.set, "rho_fr": G.spearman(dh, FR), "mdae_mm": float(np.median(np.abs(dh - FR))),
                   "bias_mm": float(np.median(dh - FR)), "w_mix": W_MIX if a.arm == "read_mix" else None,
                   "note": "read_teacher: raw d_F (b d_F has the same rho); read_hyb: S of the vB fits + c d_P of FORMA-Open"}
        elif a.stage == "conv":
            res = conv(a.arm, a.lam, D, J, a.steps, a.schedule, a.factor)
        elif a.stage == "grid":
            res = grid(a.arm, D, J)
        else:
            res = run_one(a.arm, a.lam, D, J, a.steps, a.schedule, a.anchors, a.unscaled)
            (G.WORK / "g1").mkdir(parents=True, exist_ok=True)
            np.savez(G.WORK / "g1" / f"z_{a.arm}_{a.set}_lam{a.lam:g}_s{a.steps}_{a.schedule}.npz", z=res.pop("z"),
                     subjects=np.asarray(D["subj"]), embeddings=str(D["emb"]))   # per subject: outside git
    res["stamp"] = st
    out = a.out or G.WORK / "g1" / f"{a.stage}_{a.arm}_{a.set}_lam{a.lam:g}_s{a.steps}_{a.schedule}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1, default=float) + "\n")
    print(f"[gf-g1] {a.stage} -> {out}: {json.dumps(res, default=float)[:2500]}", flush=True)


if __name__ == "__main__":
    main()
