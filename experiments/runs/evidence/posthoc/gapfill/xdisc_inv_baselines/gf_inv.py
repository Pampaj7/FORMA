#!/usr/bin/env python3
"""Invariance (supp:tab:xdisc_inv) of Gromov-Wasserstein, REALY and pairwise ULRSSM (POST HOC / descriptive).

    experiments/competitors/gw_percettivi/gp_run.sh .../gf_inv.py gw --workers 32               (CPU, venv of GW)
    v3_work/unified_gt/run.sh .../gf_inv.py realy --workers 64                          (CPU, venv of the unified GT)
    experiments/run.sh .../gf_inv.py ulr --ckpt <pth> --cache /tmp/<job> --workers 16           (GPU, venv of the repository)
    v3_work/unified_gt/run.sh .../gf_inv.py eval                                         (CPU; does not use the GT)
    (gf_inv.sbatch)

Missing: the SAME-identity distances between two variants without crop (100 subjects x 10 pairs of variants = 1,000
pairs per view): the plug-ins have only different subjects. They are computed here with the code of the plug-ins imported
unchanged:
  * ``gw``: ``gp_gw.solve_pairs`` on the saved preparation (``gp_gw.load_prep``) in the declared configuration
    (``gp_gw.choice``, euclid|128|cgw2);
  * ``realy``: ``pr_run.load`` (now-opt 0, as the parts of the plug-in) and ``pr_run.one_pair`` in both directions, mean;
  * ``ulr``: ``ulr_eval.prepare`` / ``ulr_eval.on_gpu`` (only the meshes without crop) and ``ulr_common.pair_rms`` with the
    selected checkpoint (faces_xyz).
Reproduction check, before the new numbers: 200 pairs ALREADY in the plug-in (different subjects, variants without crop,
``default_rng(0)``) recomputed and compared with ``competitors_new/<method>/<view>.npz``.
``eval``: rows and matrices of ``cd_eval.view_data`` (imported unchanged), the new pairs in the same-identity
cells of the FR column of the table, AUC and median ratio with ``cd_eval.invariance``; check: the columns
already in ``cross_discretization/invariance.csv`` recomputed. REALY: check on 50 pairs of the plug-in (cost).

Outputs: ``experiments/runs/gapfill_inv/<method>_<view>.npz`` (not included), here ``results.json`` and ``rows.tex``.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[5]
EXPERIMENTS = REPO / "experiments"
WORK = EXPERIMENTS / "runs" / "gapfill_inv"
EV = EXPERIMENTS / "runs/evidence"
VIEWS = ("hifi3d", "facescape", "faceverse", "faceverse_neutral")
CROP = "crop"
N_CTRL = 200
COL = {"gw": "plugin:gw/euclid_128_cgw2|fr", "ulr": "plugin:ulrssm/faces_xyz|pair_fr", "realy": "plugin:realy|mm"}
DRAFT = Path("<local-path>")
LABEL = {"gw": "Gromov--Wasserstein", "ulr": "ULRSSM, pairwise map", "realy": "REALY$^\\S$"}


def pair_sets(s: np.ndarray, t: np.ndarray, diff_pairs) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(i, j) of the same identity (different variants without crop) and check (i, j) among the pairs of the plug-in."""
    i, j = np.triu_indices(len(s), 1)
    keep = (s[i] == s[j]) & (t[i] != t[j]) & (t[i] != CROP) & (t[j] != CROP)
    ci, cj = diff_pairs
    ok = (t[ci] != CROP) & (t[cj] != CROP) & (t[ci] != t[cj])
    sel = np.sort(np.random.default_rng(0).choice(np.flatnonzero(ok), N_CTRL, replace=False))
    return i[keep], j[keep], ci[sel], cj[sel]


def save(name: str, s, t, i, j, d, ci, cj, dc, ref, extra: dict) -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    np.savez(WORK / f"{name}.npz", subject=s[i], topology_a=t[i], topology_b=t[j], d_fr=d[:, 0], d_sr=d[:, 1],
             ctrl_i=ci, ctrl_j=cj, ctrl_d=dc, ctrl_ref=ref, **extra)
    err = np.abs(dc - ref)
    print(f"[gf-inv] {name}: {len(i)} same-identity pairs, NaN {int(np.isnan(d).sum())}; check on "
          f"{len(ci)} pairs of the plug-in: max difference fr {np.nanmax(err[:, 0]):.2e} sr {np.nanmax(err[:, 1]):.2e} "
          f"(max relative {np.nanmax(err / np.abs(ref)):.2e})", flush=True)


def step_gw(workers: int) -> None:
    sys.path.insert(0, str(EXPERIMENTS / "competitors" / "gw_percettivi"))
    import gp_common as gc
    import gp_gw as gw
    cfg = gw.choice()["config"]
    for v in VIEWS:
        t0 = time.time()
        P = gw.load_prep(v)
        s, t = np.asarray(P["subjects"]).astype(str), np.asarray(P["topologies"]).astype(str)
        i, j, ci, cj = pair_sets(s, t, gc.pairs(gw.items_of(P)))
        D, _ = gw.solve_pairs(P, np.concatenate([i, ci]), np.concatenate([j, cj]), [cfg], workers)
        D = D[:, 0]                                                                  # (pairs, mode fr / sr)
        with np.load(gc.out_npz("gw", gw.tag(cfg), v)) as z:
            if [str(x) for x in z["subjects"]] != list(s) or [str(x) for x in z["topologies"]] != list(t):
                raise SystemExit(f"{v}: meshes of the plug-in different from the preparation")
            ref = np.stack([np.asarray(z["D_fr"])[ci, cj], np.asarray(z["D_sr"])[ci, cj]], 1)
        save(f"gw_{v}", s, t, i, j, D[:len(i)], ci, cj, D[len(i):], ref, {"config": cfg, "seconds": time.time() - t0})


def step_ulr(ckpt: str, cache: str, workers: int, views: tuple = VIEWS) -> None:
    import torch
    sys.path.insert(0, str(EXPERIMENTS / "competitors" / "ulrssm"))
    import ulr_common as U
    import ulr_eval as ue
    device = torch.device("cuda")
    os.makedirs(cache, exist_ok=True)
    net, input_type = U.load_net(Path(ckpt), device, cache)
    for v in views:
        if (WORK / f"ulr_{v}.npz").exists():
            print(f"[gf-inv] ulr_{v}: already present, skipping", flush=True)
            continue
        t0 = time.time()
        V = U.view(v)
        s = np.asarray([x for x, _, _ in V["items"]])
        t = np.asarray([y for _, y, _ in V["items"]])
        i, j, ci, cj = pair_sets(s, t, U.pairs(V["items"]))
        keep = np.flatnonzero(t != CROP)
        ok, failed = ue.prepare({**V, "items": [V["items"][k] for k in keep]}, cache, workers)   # same cache as the network (load_net)
        R = {int(keep[k]): r for k, r in ok.items()}                 # prepared (CPU); on the GPU only those in use
        A, B = np.concatenate([i, ci]), np.concatenate([j, cj])
        last = {int(k): q for q, k in enumerate(np.ravel(np.stack([A, B], 1)))}       # last position in (a0, b0, a1, ...)
        G, D = {}, np.full((len(A), 2), np.nan)
        for q, (a, b) in enumerate(zip(A, B)):
            if a in R and b in R:
                for k in (a, b):
                    if k not in G:
                        G[k] = ue.on_gpu(net, R[k], cache, V["cs_ref"], device)
                D[q] = U.pair_rms(G[a], G[b])[:2]
            for k in (a, b):                                         # GPU memory: freed after the last use
                if last[int(k)] <= 2 * q + 1:
                    G.pop(k, None)
        with np.load(U.OUT / "faces_xyz" / f"{v}.npz") as z:
            if [str(x) for x in z["subjects"]] != list(s) or [str(x) for x in z["topologies"]] != list(t):
                raise SystemExit(f"{v}: meshes of the plug-in different from the view")
            ref = np.stack([np.asarray(z["D_pair_fr"])[ci, cj], np.asarray(z["D_pair_sr"])[ci, cj]], 1)
        save(f"ulr_{v}", s, t, i, j, D[:len(i)], ci, cj, D[len(i):], ref,
             {"ckpt": ckpt, "input_type": input_type, "failed": np.asarray([str(x) for x in failed.values()]),
              "gpu": torch.cuda.get_device_name(0), "seconds": time.time() - t0})
        del G
        torch.cuda.empty_cache()
        shutil.rmtree(cache, ignore_errors=True)           # operators of the view (they count against --mem)
        os.makedirs(cache, exist_ok=True)




N_CTRL_REALY = 50          # REALY costs ~3-6 s per registration: 50 pairs of the plug-in (100 registrations) per view
_RS: dict = {}


def _realy_task(task):
    """e(A, B) of REALY for the B of the task (``pr_run.one_pair``: surface of A built once)."""
    a, bs = task
    pr, D = _RS["pr"], _RS["D"]
    V, F = D["mesh"][a]
    surf = pr.pm.Surf(V, F)
    return [(a, b, pr.one_pair(surf, a, b, ("realy",), D)["realy"]) for b in bs]


def step_realy(workers: int) -> None:
    """Same chain as the REALY plug-in (``pr_run.load`` with ``--now-opt 0``, ``pr_run.one_pair``, imported unchanged):
    e(a, b) in both directions, distance = mean of the two directions (``pr_run.merge``)."""
    import multiprocessing as mp
    sys.path.insert(0, str(EXPERIMENTS / "competitors" / "protocols"))
    import pr_run as pr
    for v in VIEWS:
        t0 = time.time()
        D = pr.load(v, None, 0)
        s = np.asarray([x for x, _, _ in D["items"]])
        t = np.asarray([y for _, y, _ in D["items"]])
        i, j, ci, cj = pair_sets(s, t, pr.pc.pairs(D["items"]))
        ci, cj = ci[::4][:N_CTRL_REALY], cj[::4][:N_CTRL_REALY]
        need = {}
        for a, b in zip(np.r_[i, ci], np.r_[j, cj]):
            need.setdefault(int(a), []).append(int(b))
            need.setdefault(int(b), []).append(int(a))
        _RS.update(pr=pr, D=D)
        with mp.get_context("fork").Pool(workers) as pool:
            E = {(a, b): e for r in pool.imap_unordered(_realy_task, sorted(need.items()), chunksize=1) for a, b, e in r}
        d = np.asarray([(E[a, b] + E[b, a]) / 2 for a, b in zip(np.r_[i, ci], np.r_[j, cj])])
        with np.load(EV / "competitors_new/realy" / f"{v}.npz") as z:
            if [str(x) for x in z["subjects"]] != list(s) or [str(x) for x in z["topologies"]] != list(t):
                raise SystemExit(f"{v}: meshes of the plug-in different from the view")
            ref = np.asarray(z["D_mm"])[ci, cj]
        dd = np.stack([d, d], 1)                                      # a single reading (mm) for FR and SR
        save(f"realy_{v}", s, t, i, j, dd[:len(i)], ci, cj, dd[len(i):], np.stack([ref, ref], 1),
             {"seconds": time.time() - t0, "workers": workers})


def summary(rows: list, v: str, col: str) -> tuple[float, float]:
    q = [r for r in rows if r["dominio"] == v and r["colonna"] == col and np.isfinite(r["auc"])]
    if len(q) != 10:
        raise SystemExit(f"{v} {col}: {len(q)} pairs of variants")
    return min(r["auc"] for r in q), float(np.median([r["rapporto_median"] for r in q]))


def step_eval() -> None:
    import pandas as pd
    sys.path.insert(0, str(EXPERIMENTS / "cross_discretization"))
    import cd_eval as cd
    old = pd.read_csv(EV / "cross_discretization/invariance.csv")
    pdirs = cd.setup()
    I, ctrl = [], {}
    for v in VIEWS:
        X = cd.view_data(v, pdirs)
        D, idx = X["D"], X["idx"]
        # check: the columns already in invariance.csv (same view) recomputed
        have = [c for c in cd.COLS if c in set(old.loc[old["dominio"] == v, "colonna"])]
        R = pd.DataFrame(cd.invariance(v, D, idx, have)).merge(old[old["dominio"] == v], on=["dominio", "colonna", "coppia"],
                                                                suffixes=("", "_old"))
        diff = np.nanmax(np.abs(np.r_[R["auc"] - R["auc_old"], R["rapporto_median"] - R["rapporto_median_old"]]))
        ctrl[v] = {"repro_n": int(len(R)), "repro_max_abs": float(diff),
                   "repro_icp_mm": summary(R.to_dict("records"), v, "mm_rigid_icp_chamfer")}
        for m, col in COL.items():
            with np.load(WORK / f"{m}_{v}.npz") as z:
                a = [idx.pos[(str(x), str(y))] for x, y in zip(z["subject"], z["topology_a"])]
                b = [idx.pos[(str(x), str(y))] for x, y in zip(z["subject"], z["topology_b"])]
                d = np.asarray(z["d_fr"], np.float64)
                e = np.abs(z["ctrl_d"] - z["ctrl_ref"])[:, 0]
                cerr = {"max_abs": float(np.nanmax(e)), "med_rel": float(np.nanmedian(e / np.abs(z["ctrl_ref"][:, 0]))),
                        "max_rel": float(np.nanmax(e / np.abs(z["ctrl_ref"][:, 0])))}
            M = D[col].copy()
            if np.isfinite(M[a, b]).any():
                raise SystemExit(f"{v} {col}: same-identity cells already filled")
            M[a, b] = M[b, a] = d
            r = cd.invariance(v, {col: M}, idx, [col])
            I += r
            ctrl[v][m] = {"n_same": int(len(d)), "nan_same": int(np.isnan(d).sum()), "ctrl_pairs_fr": cerr,
                          "auc_min, rapporto_median (mediana)": summary(r, v, col)}
        print(f"[gf-inv] {v}: {ctrl[v]}", flush=True)
    res = {"invariance": I, "controls": ctrl}
    (HERE / "results.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    # rows of the draft: the cells "--" of GW and pairwise ULRSSM (min AUC, median ratio per domain)
    lines = DRAFT.read_text().splitlines()
    st = next(k for k, x in enumerate(lines) if "\\label{supp:tab:xdisc_inv}" in x)
    out = []
    for m in ("realy", "ulr", "gw"):
        k = next(k for k in range(st, len(lines)) if lines[k].startswith(LABEL[m] + " & "))
        cells = [LABEL[m]] + [f"{x:.3f}" for v in VIEWS for x in summary(I, v, COL[m])]
        if [c.strip() for c in lines[k].rstrip().removesuffix("\\\\").split(" & ")[1:]] != ["--"] * 8:
            raise SystemExit(f"row {k + 1}: cells not empty")
        out.append(" & ".join(cells) + " \\\\")
        res.setdefault("draft_rows", {})[LABEL[m]] = k + 1
    (HERE / "rows.tex").write_text("\n".join(out) + "\n")
    (HERE / "results.json").write_text(json.dumps(res, indent=1, default=float) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("step", choices=("gw", "ulr", "realy", "eval"))
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--ckpt", default="experiments/runs/competitors_ulrssm/faces_xyz/final.pth")
    p.add_argument("--cache", default="")
    p.add_argument("--views", default=",".join(VIEWS), help="only ulr: views to compute")
    a = p.parse_args()
    if a.step == "gw":
        step_gw(a.workers)
    elif a.step == "realy":
        step_realy(a.workers)
    elif a.step == "ulr":
        step_ulr(a.ckpt, a.cache, a.workers, tuple(a.views.split(",")))
    else:
        step_eval()


if __name__ == "__main__":
    main()
