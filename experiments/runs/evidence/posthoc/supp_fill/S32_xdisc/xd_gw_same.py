#!/usr/bin/env python3
"""Cells same and Delta of Gromov-Wasserstein in supp:tab:xdisc (POST HOC, descriptive; decision of the authors of 18/11).

    experiments/competitors/gw_percettivi/gp_run.sh .../xd_gw_same.py gw --workers 32     (CPU, GW venv)
    v3_work/unified_gt/run.sh .../xd_gw_same.py eval --workers 8                  (CPU; READS THE GT of the development views)
    (xd_gw_same.sbatch)

``gw``: GW distances of pairs of DIFFERENT identities with the SAME variant without crop (5 x 4,950 per view) with the code
of the plug-in imported unchanged, as ``gapfill/xdisc_inv_baselines/gf_inv.py``: ``gp_gw.solve_pairs`` on the
saved preparation (``gp_gw.load_prep``) in the declared configuration (``gp_gw.choice``, euclid|128|cgw2).
Check in the same step: 200 pairs ALREADY in the plug-in (different subjects and variants, ``default_rng(0)``, the rule
of gf_inv) recomputed against ``competitors_new/gw/<cfg>/<view>.npz``.
``eval``: rows, mask, seeds and 1,000 replicates of ``cd_eval.view_data`` / ``cd_eval.cost_view`` (imported
unchanged, ``cd_eval.COLS`` restricted to the two GW columns and to Stirling as a check). Before the new numbers: with the
saved matrices (without the new pairs) the different-variant cells of GW and all the cells of Stirling (same, different, delta, CI)
must coincide with ``cross_discretization/cost.csv``; the plug-in matrices in ``view_data`` = the .npz of the plug-in.
Then the new pairs in the same-variant cells (``M[a, b] = M[b, a]``, only where NaN) and ``cost_view`` again.
Outputs: ``experiments/runs/gapfill_inv/gwsame_<view>.npz`` (not versioned), here ``results_gw.json`` and ``rows.tex``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

THIS = Path(__file__).resolve().parent
REPO = THIS.parents[5]
EXPERIMENTS = REPO / "experiments"
WORK = EXPERIMENTS / "runs" / "gapfill_inv"
EV = EXPERIMENTS / "runs/evidence"
TEX = REPO / "paper/main_paper_20261118.tex"
VIEWS = ("hifi3d", "facescape", "faceverse", "faceverse_neutral")
NOCROP = ("original", "remesh", "down8k", "up60k", "noisy")   # fm_eval.NOCROP (checked in eval)
GW_FR, GW_SR = "plugin:gw/euclid_128_cgw2|fr", "plugin:gw/euclid_128_cgw2|sr"
CTRL = "plugin:stirling|mm"
N_CTRL = 200
TOL = 1e-12


def step_gw(workers: int) -> None:
    sys.path.insert(0, str(EXPERIMENTS / "competitors" / "gw_percettivi"))
    import gp_common as gc
    import gp_gw as gw
    cfg = gw.choice()["config"]
    WORK.mkdir(parents=True, exist_ok=True)
    for v in VIEWS:
        out = WORK / f"gwsame_{v}.npz"
        if out.exists():
            print(f"[xd-gw] {out.name}: already present, skipped", flush=True)
            continue
        t0 = time.time()
        P = gw.load_prep(v)
        s, t = np.asarray(P["subjects"]).astype(str), np.asarray(P["topologies"]).astype(str)
        i, j = np.triu_indices(len(s), 1)
        keep = (s[i] != s[j]) & (t[i] == t[j]) & np.isin(t[i], NOCROP)
        i, j = i[keep], j[keep]
        if set(t) - {"crop"} != set(NOCROP):
            raise SystemExit(f"{v}: variants of the preparation {sorted(set(t))}")
        ci, cj = gc.pairs(gw.items_of(P))                    # check: the rule of gf_inv.pair_sets
        ok = (t[ci] != "crop") & (t[cj] != "crop") & (t[ci] != t[cj])
        sel = np.sort(np.random.default_rng(0).choice(np.flatnonzero(ok), N_CTRL, replace=False))
        ci, cj = ci[sel], cj[sel]
        D, S = gw.solve_pairs(P, np.concatenate([i, ci]), np.concatenate([j, cj]), [cfg], workers)
        D, S = D[:, 0], S[:, 0]                               # (pairs, mode fr / sr)
        with np.load(gc.out_npz("gw", gw.tag(cfg), v)) as z:
            if [str(x) for x in z["subjects"]] != list(s) or [str(x) for x in z["topologies"]] != list(t):
                raise SystemExit(f"{v}: meshes of the plug-in different from the preparation")
            ref = np.stack([np.asarray(z["D_fr"])[ci, cj], np.asarray(z["D_sr"])[ci, cj]], 1)
            if np.isfinite(np.asarray(z["D_fr"])[i, j]).any():
                raise SystemExit(f"{v}: same-variant pairs already in the plug-in")
        n = len(i)
        err = np.abs(D[n:] - ref)
        np.savez(out, subject_a=s[i], subject_b=s[j], topology=t[i], d_fr=D[:n, 0], d_sr=D[:n, 1], seconds=S[:n],
                 ctrl_i=ci, ctrl_j=cj, ctrl_d=D[n:], ctrl_ref=ref, config=cfg, wall_s=time.time() - t0, workers=workers)
        print(f"[xd-gw] {v}: {n} same-variant pairs, NaN {int(np.isnan(D[:n]).sum())}, {time.time() - t0:.0f}s wall clock, "
              f"{np.nansum(S) / 3600:.2f} core-hours of solution; check {N_CTRL} pairs of the plug-in: max difference "
              f"{np.nanmax(err):.2e}", flush=True)


def step_eval(workers: int, repro_only: bool = False) -> None:
    import pandas as pd
    sys.path.insert(0, str(EXPERIMENTS / "cross_discretization"))
    import cd_eval as cd
    if tuple(cd.NOCROP) != NOCROP:
        raise SystemExit(f"variants without crop {cd.NOCROP}")
    old = pd.read_csv(cd.OUT / "cost.csv")
    old = old[old["lettura"] == "pooled"]
    pdirs = cd.setup()
    cd.COLS = [GW_FR, GW_SR, CTRL]          # cost_view and view_data read the global: only the columns in use
    res, ctrl = {}, {}

    def pick(C: list, v: str, g: str, c: str) -> dict:
        return next(r for r in C if r["dominio"] == v and r["gt"] == g and r["colonna"] == c and r["lettura"] == "pooled")

    def dev(r: dict, o: pd.Series, keys: tuple) -> float:
        return max(abs(r[k] - o[k]) if np.isfinite(o[k]) else (0.0 if not np.isfinite(r[k]) else np.inf) for k in keys)

    for v in VIEWS:
        t0 = time.time()
        X = cd.view_data(v, pdirs)
        cv = {}
        # the plug-in matrices in view_data = the .npz of the plug-in (same keys)
        with np.load(EV / "competitors_new/gw/euclid_128_cgw2" / f"{v}.npz") as z:
            kz = [(str(a), str(b)) for a, b in zip(z["subjects"], z["topologies"])]
            pz = np.asarray([X["idx"].pos[k] for k in kz])
            for c, f in ((GW_FR, "D_fr"), (GW_SR, "D_sr")):
                A, B = X["D"][c][np.ix_(pz, pz)], np.asarray(z[f], np.float64)
                same_nan = np.isnan(A) == np.isnan(B)
                cv[f"{c} view_data = npz"] = float(np.nanmax(np.abs(A - B))) if same_nan.all() else np.inf
        C0, _ = cd.cost_view(v, X, workers)
        o = old[old["dominio"] == v].set_index(["gt", "colonna"])
        full = ("different", "different_lo", "different_hi", "stessa", "stessa_lo", "stessa_hi", "delta", "delta_lo", "delta_hi")
        for g, c in (("fr", GW_FR), ("sr", GW_SR)):
            cv[f"{c} {g} different (saved)"] = dev(pick(C0, v, g, c), o.loc[(g, c)], full[:3])
        for g in ("fr", "sr"):
            cv[f"{CTRL} {g} tutte"] = dev(pick(C0, v, g, CTRL), o.loc[(g, CTRL)], full)
        if repro_only:
            ctrl[v] = cv
            print(f"[xd-gw] {v}: reproduction only, {time.time() - t0:.0f}s; {json.dumps(cv, default=float)}; GW different "
                  f"fr {pick(C0, v, 'fr', GW_FR)['different']:.3f} sr {pick(C0, v, 'sr', GW_SR)['different']:.3f}", flush=True)
            continue
        # new pairs in the same-variant cells
        with np.load(WORK / f"gwsame_{v}.npz") as z:
            a = np.asarray([X["idx"].pos[(str(x), str(y))] for x, y in zip(z["subject_a"], z["topology"])])
            b = np.asarray([X["idx"].pos[(str(x), str(y))] for x, y in zip(z["subject_b"], z["topology"])])
            new = {GW_FR: np.asarray(z["d_fr"], np.float64), GW_SR: np.asarray(z["d_sr"], np.float64)}
            e = np.abs(z["ctrl_d"] - z["ctrl_ref"])
            cv["solver check 200 pairs max_abs"] = float(np.nanmax(e))
            cv["new nan"] = int(sum(np.isnan(x).sum() for x in new.values()))
        for c, d in new.items():
            M = X["D"][c]
            if np.isfinite(M[a, b]).any() or np.isfinite(M[b, a]).any():
                raise SystemExit(f"{v} {c}: same-variant cells already filled")
            M[a, b] = M[b, a] = d
        rows = X["rows"]
        ia = np.asarray([X["idx"].pos[k] for k in zip(rows["subject_a"].astype(str), rows["topology_a"].astype(str))])
        ib = np.asarray([X["idx"].pos[k] for k in zip(rows["subject_b"].astype(str), rows["topology_b"].astype(str))])
        X["cols"] = {c: X["D"][c][ia, ib] for c in cd.COLS}
        same = (X["ta"] == X["tb"]) & X["mask"]
        cv["same-variant rows in the mask / finite GW fr"] = [int(same.sum()), int(np.isfinite(X["cols"][GW_FR][same]).sum())]
        C1, info = cd.cost_view(v, X, workers)
        for g in ("fr", "sr"):
            cv[f"{CTRL} {g} after the filling"] = dev(pick(C1, v, g, CTRL), o.loc[(g, CTRL)], full)
        for g, c in (("fr", GW_FR), ("sr", GW_SR)):
            cv[f"{c} {g} different after the filling"] = dev(pick(C1, v, g, c), o.loc[(g, c)], full[:3])
        res[v] = {g: {k: float(pick(C1, v, g, c)[k]) for k in full + ("n_different", "n_stessa")}
                  for g, c in (("fr", GW_FR), ("sr", GW_SR))}
        res[v]["seme"] = int(X["seed"])
        ctrl[v] = cv
        print(f"[xd-gw] {v}: {time.time() - t0:.0f}s; checks {json.dumps(cv, default=float)}; "
              f"fr {res[v]['fr']['stessa']:.3f}/{res[v]['fr']['different']:.3f}, sr {res[v]['sr']['stessa']:.3f}/"
              f"{res[v]['sr']['different']:.3f}", flush=True)
    worst = max(x for cv in ctrl.values() for k, x in cv.items() if isinstance(x, float) and "solver" not in k)
    if repro_only:
        (THIS / "results_gw_repro.json").write_text(json.dumps({"controlli": ctrl, "max_abs": worst}, indent=1, default=float) + "\n")
        print(f"[xd-gw] reproduction {'PASSED' if worst <= TOL else 'NOT passed'}: max {worst:.2e}", flush=True)
        if worst > TOL:
            raise SystemExit(1)
        return
    out = {"label": "POST HOC / descriptive", "celle": res, "controlli": ctrl, "reproduction_max_abs": worst,
           "reproduction_superata": bool(worst <= TOL)}
    (THIS / "results_gw.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    if worst > TOL:
        raise SystemExit(f"[xd-gw] reproduction NOT passed (max {worst:.2e}): no row written")
    # rows (a) and (b): same printed row with same and Delta instead of "--", printed diff. = recomputed
    lines = TEX.read_text().splitlines()
    st = next(k for k, x in enumerate(lines) if "\\label{supp:tab:xdisc}" in x)
    hits = [x for x in lines[st:st + 90] if x.startswith("Gromov--Wasserstein & ")][:2]
    sgn = lambda x: f"{x:+.3f}".replace("-", "$-$")  # noqa: E731
    L = []
    for line, g in zip(hits, ("fr", "sr")):
        body, tail = line.split("\\\\", 1)
        old_c = [c.strip() for c in body.split(" & ")[1:]]
        cells = []
        for k, v in enumerate(VIEWS):
            r = res[v][g]
            if old_c[3 * k: 3 * k + 3] != ["--", f"{r['different']:.3f}", "--"]:
                raise SystemExit(f"{g} {v}: printed cells {old_c[3 * k: 3 * k + 3]}, recomputed different {r['different']:.3f}")
            cells += [f"{r['stessa']:.3f}", f"{r['different']:.3f}",
                      f"\\ci{{{sgn(r['delta'])}}}{{{sgn(r['delta_lo'])}}}{{{sgn(r['delta_hi'])}}}"]
        L.append("Gromov--Wasserstein & " + " & ".join(cells) + " \\\\" + tail)
    (THIS / "rows.tex").write_text("\n".join(L) + "\n")
    print("[xd-gw] rows.tex:\n" + "\n".join(L), flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("step", choices=("gw", "eval"))
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--repro-only", action="store_true", help="eval: only the check on the saved distances")
    a = p.parse_args()
    step_gw(a.workers) if a.step == "gw" else step_eval(a.workers, a.repro_only)


if __name__ == "__main__":
    main()
