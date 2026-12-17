#!/usr/bin/env python3
"""vB fit of GNM Head on HIFI3D (original) with the hook that saves the final correspondences, weights and pose (POST HOC).

    experiments/outlineB/run_o3d.sh experiments/guided_fit/gf_vb.py pilot   --workers 16   (gf_g0.sbatch; no GT read)
    experiments/outlineB/run_o3d.sh experiments/guided_fit/gf_vb.py control --workers 16

Per mesh exactly ``bp_fit_e1._one`` (NICP registration, variant A ``bp.fit_registered``, variant B ``bp.fit_loop`` with
the frozen values ``bp.LOOP['gnm']``, criteria of ``bp_fit_e1.failure``): bp.py is NOT modified. The hook replaces,
in the process, ``bp.fit_corr`` and ``bp.weighted_rigid`` with wrappers that record the arguments (S, Y, w) of the last
call of ``fit_corr`` (the last outer iteration of B) and the poses computed inside it: the pose of the last coefficient
solve is the second-to-last one (the last one is the final pose recomputed at line 480 of bp.py). With that pose
(R_s, t_s) the vB energy in the identity coefficients only (neutral view: expression and jaw at zero) is

    E(beta) = sum_m w_m ||(S (mu + B beta))_m - y_m||^2 + sigma^2 ||beta||^2,  y = (Y - t_s) R_s,  sigma = LOOP sigma,

a quadratic beta' H beta + 2 q' beta + c0: we save H, q, c0, sum w (no points) and the vB beta, whose
minimum -H^-1 q must coincide with the vB beta (check ``closed_rel``).

``pilot``: candidates of ``gf_common.pilot_candidates`` in the declared order until ``PILOT_N`` valid vB fits.
``control``: the first ``N_CONTROL`` evaluated original meshes, only to compare beta with ``fit_e1.npz`` (determinism).
``test``: the 100 evaluated original meshes (for G2 and C_anchor; not run yet).
Output ``WORK/vb_<set>.npz`` (outside git).
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import time

import numpy as np

import gf_common as G
import bp
import blmm
import bp_fit_e1 as e1

_REC: dict = {}
_fit_corr, _weighted_rigid = bp.fit_corr, bp.weighted_rigid


def _rec_fit_corr(S, Y, w, *a, **k):
    _REC.update(S=S, Y=np.asarray(Y).copy(), w=np.asarray(w).copy(), poses=[])
    return _fit_corr(S, Y, w, *a, **k)


def _rec_weighted_rigid(X, Y, w):
    R, t = _weighted_rigid(X, Y, w)
    _REC.setdefault("poses", []).append((R.copy(), t.copy()))
    return R, t


bp.fit_corr, bp.weighted_rigid = _rec_fit_corr, _rec_weighted_rigid


def quadratic(S, Y, w, R, t, ctx: dict, sigma: float) -> dict:
    """H, q, c0 of the vB energy in the identity coefficients at pose (R, t) (see the module docstring)."""
    import scipy.sparse as sp
    k = ctx["k_id"]
    S = sp.csr_matrix(S)
    y = (Y - t) @ R
    A, b = bp.region_system(ctx, 0.0, k)                     # (n_r, 3, k), (n_r, 3): B and mu on the region
    SA = (S @ A.reshape(len(b), -1)).reshape(-1, 3, k)
    u = S @ b - y
    H = np.einsum("m,mdk,mdl->kl", w, SA, SA) + sigma ** 2 * np.eye(k)
    q = np.einsum("m,mdk,md->k", w, SA, u)
    return {"H": H, "q": q, "c0": float(w @ (u * u).sum(1)), "sw": float(w.sum())}


def _one(task):
    subject, path = task
    ctx, cfg = e1._C["ctx"], bp.LOOP[G.MODEL]
    t0 = time.perf_counter()
    out = {"subject": subject, "fail": ""}
    try:
        Vin, Fin, Xs, Y, nd = e1.inputs(G.VIEW, subject, "original", path, ctx)
        fa = bp.fit_registered(Y, ctx, False)
        out["fail"] = e1.failure(fa) and f"A: {e1.failure(fa)}"
        if not out["fail"]:
            fb = bp.fit_loop(Vin, Fin, Xs, fa, ctx, False, cfg["sigma"], cfg["tau"], cfg["iters"])
            out["fail"] = e1.failure(fb, loop=True)
            if not out["fail"]:
                Rs, ts = _REC["poses"][-2]
                Qd = quadratic(_REC["S"], _REC["Y"], _REC["w"], Rs, ts, ctx, cfg["sigma"])
                closed = -np.linalg.solve(Qd["H"], Qd["q"])
                out.update(Qd, beta=np.asarray(fb["beta"]), beta_va=np.asarray(fa["beta"]), R_s=Rs, t_s=ts, R=fb["R"],
                           t=fb["t"], rms=fb["rms"], kept=fb["kept"], nicp=nd,
                           closed_rel=float(np.linalg.norm(closed - fb["beta"]) / np.linalg.norm(fb["beta"])),
                           final_is_last=bool(np.allclose(_REC["poses"][-1][0], fb["R"]) and
                                              np.allclose(_REC["poses"][-1][1], fb["t"])))
    except Exception as exc:  # noqa: BLE001
        out["fail"] = f"{type(exc).__name__}: {exc}"
    out["seconds"] = time.perf_counter() - t0
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("set", choices=("pilot", "control", "test"))
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    out = G.WORK / f"vb_{a.set}.npz"
    if out.exists():
        print(f"[gf-vb] {out} already exists, skipping", flush=True)
        return
    prm = blmm.params()
    with np.load(bp.out_dir(G.VIEW, G.MODEL) / "fit.npz") as z:
        reg = np.asarray(z["region_vertices"])
    e1._C.update(prm=prm, ctx=bp.context(G.VIEW, G.MODEL, reg, prm))
    cand = {"pilot": G.pilot_candidates, "control": G.control_subjects, "test": lambda: blmm.subjects(G.VIEW)}[a.set]()
    t0 = time.time()
    res, k = [], 0
    with mp.get_context("fork").Pool(a.workers) as pool:
        while sum(not r["fail"] for r in res) < (G.PILOT_N if a.set == "pilot" else len(cand)) and k < len(cand):
            need = (G.PILOT_N if a.set == "pilot" else len(cand)) - sum(not r["fail"] for r in res)
            batch = cand[k:k + need]
            k += len(batch)
            res += pool.map(_one, [(s, blmm.mesh_path(G.VIEW, s, "original")) for s in batch], chunksize=1)
    ok = [r for r in res if not r["fail"]]
    fails = [f"{r['subject']}: {r['fail']}" for r in res if r["fail"]]
    keys = ("beta", "beta_va", "H", "q", "c0", "sw", "R_s", "t_s", "R", "t", "rms", "kept", "nicp", "closed_rel",
            "final_is_last", "seconds")
    blmm.atomic_savez(out, subjects=np.asarray([r["subject"] for r in ok]), failed=np.asarray(fails, dtype="U300"),
                      tried=np.asarray([r["subject"] for r in res]), sigma=bp.LOOP[G.MODEL]["sigma"],
                      **{key: np.stack([np.asarray(r[key], dtype=np.float64) for r in ok]) for key in keys})
    out.with_suffix(".txt").write_text("".join(f"{r['subject']}\n" for r in ok))      # for gf_embed.sbatch
    cr = np.array([r["closed_rel"] for r in ok])
    print(f"[gf-vb] {a.set}: {len(ok)} valid out of {len(res)} tried, {time.time() - t0:.0f}s, median "
          f"{np.median([r['seconds'] for r in res]):.1f}s/mesh, failures {fails}; |-H^-1 q - beta_vB|/|beta_vB| max "
          f"{cr.max():.2e}; final pose = last recorded in {sum(r['final_is_last'] for r in ok)}/{len(ok)}", flush=True)
    if a.set == "control":
        with np.load(bp.out_dir(G.VIEW, G.MODEL) / "fit_e1.npz") as z:
            pos = {(str(s), str(t)): i for i, (s, t) in enumerate(zip(z["subjects"], z["topologies"]))}
            ref = np.asarray(z["vb_beta"])[[pos[(r["subject"], "original")] for r in ok]]
        d = np.abs(np.stack([r["beta"] for r in ok]) - ref).max()
        print(f"[gf-vb] control: max |refitted beta - vb_beta of fit_e1.npz| = {d:.3e}", flush=True)


if __name__ == "__main__":
    main()
