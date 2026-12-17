#!/usr/bin/env python3
"""Gromov-Wasserstein between meshes without correspondence nor alignment (POT, MIT): FR in mm, SR at centroid size.

    gp_run.sh experiments/competitors/gw_percettivi/gp_gw.py cost --workers 1                  (times per configuration)
    gp_run.sh experiments/competitors/gw_percettivi/gp_gw.py prep --view pilot_hifi3d --workers 64
    gp_run.sh experiments/competitors/gw_percettivi/gp_gw.py pilot --workers 64                 (pilot distances)
    v3_work/unified_gt/run.sh experiments/competitors/gw_percettivi/gp_eval.py pilot-gw         (choice: GT of the NOT evaluated subjects)
    gp_run.sh experiments/competitors/gw_percettivi/gp_gw.py prep --view hifi3d --workers 64
    gp_run.sh experiments/competitors/gw_percettivi/gp_gw.py run --view hifi3d --shard 0 --nshards 2 --workers 64
    gp_run.sh experiments/competitors/gw_percettivi/gp_gw.py merge --view hifi3d
    (gp.sbatch; a new domain: ``--view <name> --spec <json>``, see gp_common.py)

Measure of a mesh (``prep``): the largest connected component (by area; the removed area fraction is recorded),
in mm in the canonical frame (``gp_common.mm_mesh``), subsampled UNIFORMLY BY AREA with farthest point sampling on the
vertices (start: the vertex nearest to the weighted barycentre; the first n of an FPS are an FPS of n, so a single
sampling serves every n of the grid), weights = area of the Voronoi cell of each sample (sum of the barycentric
areas of the vertices nearest to that sample), normalized to 1: the measure is the area of the surface pushed
onto the samples, so the vertex density (remesh, down8k, up60k) does not enter. Intra-mesh matrices: ``euclid``
(Euclidean distances between the samples) or ``geo`` (heat-method geodesics, ``potpourri3d``, from the whole mesh,
symmetrized). Mode ``fr``: mm; mode ``sr``: x CS_ref / CS_i (robust centroid size, ``gp_common.size_of``). The
matrices are divided by L_d before the solver (scale of the epsilon) and the result goes back to mm:
d = 0.5 sqrt(GW_2^2) L_d, GW_2^2 = min_T sum (C1_ik - C2_jl)^2 T_ij T_kl (square loss of POT).

Solvers (``CONFIGS``): ``cg`` = ``ot.gromov.gromov_wasserstein`` (conditional gradient with exact EMD: the "exact"
GW, local minimum from the product coupling p q^T); ``cgw2`` = the same CG from G0 = ``ot.emd(p, q,
ot.dist(X_a, X_b))``, the W2 coupling between the samples in the canonical frame without alignment (the canonical pose that
all the other methods use; added after the internal review: from the product the CG stops in minima higher by more than 10%
in 19-44% of the pilot pairs); ``cgmin`` = the minimum of the two per pair and per mode (same functional, the lowest
local minimum found; cost = sum); ``ent<eps>`` = ``ot.gromov.entropic_gromov_wasserstein``
(PGD, POT's Sinkhorn with its defaults), value = GW loss of the entropic plan, without the entropy term. The
configuration (n, solver, matrix) is chosen on the pilot (``gp_eval.py pilot-gw``: 12 NOT evaluated subjects per
view, ``PILOT_TOPO_PAIRS`` ordered topology pairs per subject pair, their GT, never that of the evaluated ones)
among those with the median seconds per solve within ``BUDGET_S`` (rule fixed BEFORE the scores: the 1.19
million solves of the evaluation, 148,500 pairs x 4 views + 105 of FaMoS x 2 modes, must fit in ~330 core-hours),
and is read from ``gw/pilot_choice.json``. Intermediates (measures, pilot distances, parts) in ``experiments/runs/gw_percettivi/``,
outside ``competitors_new/`` (whose subfolders with ``<view>.npz`` are plug-ins of ``fm_eval.py``). Grid fixed by the times measured before the pilot (jobs <job>, <job>, one
thread, pilot pairs of HIFI3D): CG at n = 512 from 3 to 6 s per solve, entropic from 2 to 18 s, CG at n = 256 from 0.2
to 0.7 s: n = 512 is out of budget and does not enter; the entropic one enters the pilot as a descriptive comparison (out of budget
even at n = 128). Invariance: GW is invariant to isometries, hence
also to REFLECTION (a face and its mirror image have distance 0): declared ambiguity, not corrected. On the crop GW
compares different subsets of the surface (expected limitation, not an error).
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

import gp_common as gc  # noqa: E402

GW = gc.OUT / "gw"
WORK = gc.WORK                                        # intermediates (prep, pilot, parts): outside the plug-in folders
N_GRID = (128, 256)                                   # subsampling points (pilot)
N_MAX = max(N_GRID)
# cg: CG from p q^T; cgw2: CG from G0 = W2 coupling in the canonical frame; cgmin: the minimum of the two (same functional);
# ent<eps>: entropic, epsilon on the matrices / L_d
SOLVERS = ("cg", "cgw2", "cgmin", "ent0.005")
COMPOSITE = {"cgmin": ("cg", "cgw2")}                 # composite solvers: minimum per pair and per mode, seconds summed
METRICS = ("euclid", "geo")
CONFIGS = [f"{m}|{n}|{s}" for m in METRICS for n in N_GRID for s in SOLVERS]
CG_ITERS, CG_TOL = 200, 1e-7                          # outer iterations and relative tolerance of the CG
ENT_ITERS, ENT_TOL = 200, 1e-7                        # PGD iterations and tolerance of the entropic solver
TIE = 0.01                                            # pilot: within 0.01 of the best the cheapest wins
BUDGET_S = 1.0                                        # pilot: allowed median seconds per solve (one thread)
PILOT_TOPO_PAIRS = 6                                  # ordered topology pairs per subject pair (rng 0)
COST_PAIRS = 12
_C: dict = {}


# ------------------------------------------------------------------------------------------ measure

def largest_component(F: np.ndarray, w: np.ndarray, n: int) -> tuple[np.ndarray, float]:
    """Vertices of the largest connected component by area and the removed area fraction."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    A = sp.coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(n, n))
    k, lab = connected_components(A, directed=False)
    if k == 1:
        return np.arange(n), 0.0
    area = np.bincount(lab, weights=w, minlength=k)
    best = int(area.argmax())
    return np.flatnonzero(lab == best), float(1.0 - area[best] / area.sum())


def fps(X: np.ndarray, n: int, start: int) -> np.ndarray:
    """Farthest point sampling (indices in order of choice)."""
    idx = np.empty(min(n, len(X)), dtype=np.int64)
    idx[0] = start
    d = ((X - X[start]) ** 2).sum(1)
    for k in range(1, len(idx)):
        idx[k] = int(d.argmax())
        d = np.minimum(d, ((X - X[idx[k]]) ** 2).sum(1))
    return idx


def voronoi_weights(X: np.ndarray, w: np.ndarray, samples: np.ndarray) -> np.ndarray:
    from scipy.spatial import cKDTree
    _, a = cKDTree(X[samples]).query(X)
    p = np.bincount(a, weights=w, minlength=len(samples))
    return p / p.sum()


def _prep(task):
    """Samples, weights for every n, size, geodesics between the samples (if ``geo``) of a mesh, with the times."""
    k, path, geo = task
    v = _C["view"]
    out = {"k": k, "fail": "", "t": np.full(3, np.nan)}
    try:
        t0 = time.perf_counter()
        V, F, w = gc.mm_mesh(v, path)
        cs, src = gc.size_of(v, path, V, F)
        keep, dropped = largest_component(F, w, len(V))
        if len(keep) < len(V):
            remap = -np.ones(len(V), dtype=np.int64)
            remap[keep] = np.arange(len(keep))
            F = remap[F]
            F = F[(F >= 0).all(1)]
            V, w = V[keep], w[keep]
        t1 = time.perf_counter()
        c = (w @ V) / w.sum()
        S = fps(V, N_MAX, int(((V - c) ** 2).sum(1).argmin()))
        P = {n: voronoi_weights(V, w, S[:n]) for n in N_GRID if n <= len(S)}
        t2 = time.perf_counter()
        G = None
        if geo:
            import potpourri3d as pp3d
            solver = pp3d.MeshHeatMethodDistanceSolver(np.ascontiguousarray(V), np.ascontiguousarray(F))
            G = np.stack([solver.compute_distance(int(s))[S] for s in S])
            G = 0.5 * (G + G.T)
            np.fill_diagonal(G, 0.0)
            if not np.isfinite(G).all():
                raise ValueError("non-finite geodesics")
        out.update(X=V[S].astype(np.float32), P=P, cs=cs, cs_src=src, dropped=dropped, n_vertices=len(V),
                   G=None if G is None else G.astype(np.float32))
        out["t"] = np.array([t1 - t0, t2 - t1, time.perf_counter() - t2])
    except Exception as exc:  # noqa: BLE001  (the mesh stays NaN, counted)
        out["fail"] = f"{type(exc).__name__}: {exc}"
    return out


def prep_path(vname: str) -> Path:
    return WORK / "prep" / f"{vname}.npz"


def run_prep(vname: str, spec: Path | None, workers: int, geo: bool) -> None:
    out = prep_path(vname)
    if out.exists():
        print(f"[gp-gw] {out}: already present, skipping", flush=True)
        return
    v = gc.pilot_view(vname.removeprefix("pilot_")) if vname.startswith("pilot_") else gc.view(vname, spec)
    _C["view"] = v
    t0 = time.time()
    with mp.get_context("fork").Pool(workers) as pool:
        res = pool.map(_prep, [(k, p, geo) for k, (_, _, p) in enumerate(v["items"])], chunksize=1)
    n = len(res)
    fails = [f"{v['items'][r['k']][0]}|{v['items'][r['k']][1]}|{r['fail']}" for r in res if r["fail"]]
    X = np.full((n, N_MAX, 3), np.nan, np.float32)
    arr = {f"p{m}": np.full((n, m), np.nan) for m in N_GRID}
    G = np.full((n, N_MAX, N_MAX), np.nan, np.float32) if geo else None
    cs, dropped, nv = np.full(n, np.nan), np.full(n, np.nan), np.zeros(n, np.int64)
    for r in res:
        if r["fail"]:
            continue
        k = r["k"]
        m = len(r["X"])
        X[k, :m] = r["X"]
        for q, p in r["P"].items():
            arr[f"p{q}"][k] = p
        cs[k], dropped[k], nv[k] = r["cs"], r["dropped"], r["n_vertices"]
        if geo:
            G[k, :m, :m] = r["G"]
    t = np.stack([r["t"] for r in res])
    extra = {"G": G} if geo else {}
    gc.blmm.atomic_savez(out, X=X, cs=cs, dropped=dropped, n_vertices=nv, t_stage=t,
                         stages=np.asarray(["lettura+taglia", "fps+pesi", "geodetiche"]),
                         subjects=np.asarray([x for x, _, _ in v["items"]]),
                         topologies=np.asarray([y for _, y, _ in v["items"]]),
                         cs_src=np.asarray([r.get("cs_src", "") for r in res]), failed=np.asarray(fails, dtype="U300"),
                         L=v["L"], cs_ref=v["cs_ref"], **arr, **extra)
    print(f"[gp-gw] prep {vname}: {n} meshes in {time.time() - t0:.0f}s, failed {len(fails)} {fails[:3]}; median s/mesh "
          f"read+size {np.nanmedian(t[:, 0]):.2f}, fps {np.nanmedian(t[:, 1]):.2f}, geodesics "
          f"{np.nanmedian(t[:, 2]) if geo else float('nan'):.2f}; max area removed {np.nanmax(dropped):.2e}; "
          f"size {dict(zip(*np.unique([r.get('cs_src', '') for r in res], return_counts=True)))}", flush=True)


def load_prep(vname: str) -> dict:
    with np.load(prep_path(vname)) as z:
        return {k: np.asarray(z[k]) for k in z.files}


# --------------------------------------------------------------------------------------------- GW

def matrix(P: dict, k: int, metric: str, n: int, mode: str) -> np.ndarray:
    """Intra-mesh matrix (n, n) / L_d in the mode (``sr``: x CS_ref / CS_k)."""
    if metric == "geo":
        C = P["G"][k, :n, :n].astype(np.float64)
    else:
        X = P["X"][k, :n].astype(np.float64)
        C = np.sqrt(np.clip(((X[:, None] - X[None]) ** 2).sum(-1), 0.0, None))
    f = 1.0 / float(P["L"])
    if mode == "sr":
        f *= float(P["cs_ref"]) / float(P["cs"][k])
    return C * f


def components(cfg: str) -> list[str]:
    """Configurations to actually solve for ``cfg`` (the composites are derived from their components)."""
    metric, n, solver = cfg.split("|")
    return [f"{metric}|{n}|{x}" for x in COMPOSITE.get(solver, (solver,))]


def tag(cfg: str) -> str:
    return cfg.replace("|", "_")


def points(P: dict, k: int, n: int, mode: str) -> np.ndarray:
    """Samples (n, 3) in mm in the canonical frame / L_d, x CS_ref / CS_k in ``sr`` (the scale of ``matrix``)."""
    f = 1.0 / float(P["L"])
    if mode == "sr":
        f *= float(P["cs_ref"]) / float(P["cs"][k])
    return P["X"][k, :n].astype(np.float64) * f


def gw_value(C1: np.ndarray, C2: np.ndarray, p: np.ndarray, q: np.ndarray, solver: str,
             X1: np.ndarray | None = None, X2: np.ndarray | None = None) -> float:
    """GW_2^2 (square loss) between (C1, p) and (C2, q) with the solver; ``cgw2`` starts from G0 = ``ot.emd`` with cost
    ``ot.dist(X1, X2)`` (squared Euclidean between the samples in the canonical frame: the W2 coupling without alignment,
    the canonical pose that all the other methods use). The value stays a GW (same functional, local minimum from a
    different start)."""
    import ot
    if solver in ("cg", "cgw2"):
        G0 = ot.emd(p, q, ot.dist(X1, X2)) if solver == "cgw2" else None
        _, log = ot.gromov.gromov_wasserstein(C1, C2, p, q, "square_loss", log=True, max_iter=CG_ITERS,
                                              tol_rel=CG_TOL, tol_abs=0.0, G0=G0)
    else:
        _, log = ot.gromov.entropic_gromov_wasserstein(C1, C2, p, q, "square_loss", epsilon=float(solver[3:]),
                                                       max_iter=ENT_ITERS, tol=ENT_TOL, log=True)
    return float(log["gw_dist"])


def _pairs(task):
    """GW distances (fr, sr) and seconds for the pairs of the block, in the configurations ``_C["configs"]``."""
    i, j = task
    P, configs = _C["prep"], _C["configs"]
    L = float(P["L"])
    out = np.full((len(i), len(configs), 2), np.nan)
    sec = np.full((len(i), len(configs), 2), np.nan)
    for r, (a, b) in enumerate(zip(i, j)):
        for c, cfg in enumerate(configs):
            metric, n, solver = cfg.split("|")
            n = int(n)
            pa, pb = P[f"p{n}"][a], P[f"p{n}"][b]
            if not (np.isfinite(pa).all() and np.isfinite(pb).all()):
                continue
            for m, mode in enumerate(gc.MODES):
                t0 = time.perf_counter()
                try:
                    g = gw_value(matrix(P, a, metric, n, mode), matrix(P, b, metric, n, mode), pa, pb, solver,
                                 points(P, a, n, mode), points(P, b, n, mode))
                    out[r, c, m] = 0.5 * np.sqrt(max(g, 0.0)) * L
                except Exception:  # noqa: BLE001  (the pair stays NaN, counted)
                    pass
                sec[r, c, m] = time.perf_counter() - t0
    return out, sec


def solve_pairs(P: dict, i: np.ndarray, j: np.ndarray, configs: list, workers: int, block: int = 16):
    if any(c not in components(c) for c in configs):
        raise SystemExit(f"composite configurations not directly solvable: {configs}")
    _C.update(prep=P, configs=configs)
    blocks = [(i[s:s + block], j[s:s + block]) for s in range(0, len(i), block)]
    with mp.get_context("fork").Pool(workers) as pool:
        res = pool.map(_pairs, blocks, chunksize=1)
    return np.concatenate([r[0] for r in res]), np.concatenate([r[1] for r in res])


def items_of(P: dict) -> list:
    return [(str(s), str(t), None) for s, t in zip(P["subjects"], P["topologies"])]


# ------------------------------------------------------------------------------------------ steps

def run_cost(workers: int) -> None:
    """Times per pair of every configuration on the first ``COST_PAIRS`` pairs of the HIFI3D pilot (one thread)."""
    P = load_prep("pilot_hifi3d")
    i, j = gc.pairs(items_of(P))
    sel = np.random.default_rng(0).choice(len(i), COST_PAIRS, replace=False)
    configs = [c for c in CONFIGS if components(c) == [c]]
    D, S = solve_pairs(P, i[sel], j[sel], configs, workers, block=1)
    res = {cfg: {"s_per_solve_median": float(np.nanmedian(S[:, c])), "s_per_solve_max": float(np.nanmax(S[:, c])),
                 "nan": int(np.isnan(D[:, c]).sum())} for c, cfg in enumerate(configs)}
    res["prep_s_per_mesh_median"] = {k: float(v) for k, v in zip(P["stages"], np.nanmedian(P["t_stage"], axis=0))}
    res.update(n_pairs=COST_PAIRS, workers=workers, **gc.stamp())
    gc.atomic_json(GW / "cost_configs.json", res)
    for cfg in configs:
        print(f"[gp-gw] cost {cfg}: {res[cfg]['s_per_solve_median']:.3f} s per solve (max "
              f"{res[cfg]['s_per_solve_max']:.3f}), NaN {res[cfg]['nan']}", flush=True)


def pilot_pairs(items: list) -> tuple[np.ndarray, np.ndarray]:
    """``PILOT_TOPO_PAIRS`` random pairs of ``gp_common.pairs`` (``rng(0)``) for every subject pair."""
    i, j = gc.pairs(items)
    s = np.asarray([x for x, _, _ in items])
    rng = np.random.default_rng(0)
    keep = []
    for key in sorted(set(zip(s[i], s[j]))):
        rows = np.flatnonzero((s[i] == key[0]) & (s[j] == key[1]))
        keep += sorted(rng.choice(rows, min(PILOT_TOPO_PAIRS, len(rows)), replace=False).tolist())
    keep = np.asarray(keep)
    return i[keep], j[keep]


def run_pilot(workers: int, configs: list, name: str) -> None:
    """Pilot distances (``pilot_pairs`` on the 12 NOT evaluated subjects) in the configurations ``configs`` (not
    composite); output ``WORK/pilot/<view>[__<name>].npz`` (``gp_eval.py pilot-gw`` merges the files of the view)."""
    for view in gc.PILOT_VIEWS:
        out = WORK / "pilot" / (f"{view}__{name}.npz" if name else f"{view}.npz")
        if out.exists():
            print(f"[gp-gw] {out}: already present, skipping", flush=True)
            continue
        t0 = time.time()
        P = load_prep(f"pilot_{view}")
        i, j = pilot_pairs(items_of(P))
        D, S = solve_pairs(P, i, j, configs, workers, block=2)
        gc.blmm.atomic_savez(out, pair_i=i, pair_j=j, D=D, seconds=S, configs=np.asarray(configs),
                             subjects=P["subjects"], topologies=P["topologies"], modes=np.asarray(gc.MODES))
        print(f"[gp-gw] pilot {view}: {len(i)} pairs x {len(configs)} configurations in {time.time() - t0:.0f}s, "
              f"NaN {int(np.isnan(D).sum())}", flush=True)


def choice() -> dict:
    return json.loads((GW / "pilot_choice.json").read_text())


def run_view(vname: str, cfg: str, shard: int, nshards: int, workers: int) -> None:
    """Part ``shard`` of ``nshards`` of the pairs of ``gp_common.pairs`` in the configuration ``cfg`` (not composite)."""
    out = WORK / "parts" / f"{vname}__{tag(cfg)}_{shard}of{nshards}.npz"
    if out.exists():
        print(f"[gp-gw] {out}: already present, skipping", flush=True)
        return
    t0 = time.time()
    P = load_prep(vname)
    i, j = gc.pairs(items_of(P))
    i, j = i[shard::nshards], j[shard::nshards]
    D, S = solve_pairs(P, i, j, [cfg], workers)
    gc.blmm.atomic_savez(out, pair_i=i, pair_j=j, D=D[:, 0], seconds=S[:, 0], config=cfg, **gc.stamp())
    print(f"[gp-gw] {vname} {cfg} part {shard}/{nshards}: {len(i)} pairs in {time.time() - t0:.0f}s ({workers} "
          f"processes), median s per solve {np.nanmedian(S):.3f}, NaN {int(np.isnan(D).sum())}", flush=True)


def merged(vname: str, cfg: str, n: int, n_pairs: int) -> tuple[dict, np.ndarray]:
    """Matrices (fr, sr) and seconds per pair of ``cfg`` from the parts of its components (composite: minimum)."""
    D, secs = None, None
    for c in components(cfg):
        parts = sorted((WORK / "parts").glob(f"{vname}__{tag(c)}_*of*.npz"))
        Dc = {m: np.full((n, n), np.nan) for m in gc.MODES}
        Sc = np.full((n, n, 2), np.nan)
        seen = 0
        for p in parts:
            with np.load(p) as z:
                i, j, d, sec = (np.asarray(z[k]) for k in ("pair_i", "pair_j", "D", "seconds"))
                if str(z["config"]) != c:
                    raise SystemExit(f"{p}: configuration {z['config']}, expected {c}")
            for m, mode in enumerate(gc.MODES):
                Dc[mode][i, j] = Dc[mode][j, i] = d[:, m]
            Sc[i, j] = sec
            seen += len(i)
        if seen != n_pairs:
            raise SystemExit(f"{vname} {c}: {len(parts)} parts, {seen} pairs out of {n_pairs}")
        D = Dc if D is None else {m: np.fmin(D[m], Dc[m]) for m in gc.MODES}
        secs = Sc if secs is None else secs + Sc
    return D, secs


def run_merge(vname: str, spec: Path | None, cfg: str) -> None:
    ch = choice()
    P = load_prep(vname)
    v = gc.pilot_view(vname.removeprefix("pilot_")) if vname.startswith("pilot_") else gc.view(vname, spec)
    if [(s, t) for s, t, _ in v["items"]] != [(str(s), str(t)) for s, t in zip(P["subjects"], P["topologies"])]:
        raise SystemExit(f"{vname}: meshes of the preparation different from the view")
    n = len(v["items"])
    i, j = gc.pairs(v["items"])
    D, S = merged(vname, cfg, n, len(i))
    for mode in gc.MODES:
        np.fill_diagonal(D[mode], 0.0)
    S = S[i, j]
    info = {"method": "gw", "config": cfg, "components": components(cfg), "declared": cfg == ch["config"],
            "pilot_choice": ch, "n_meshes": n, "n_pairs": int(len(i)),
            "n_pairs_nan": {m: int(np.isnan(D[m][i, j]).sum()) for m in gc.MODES},
            "failed_meshes": [str(x) for x in P["failed"]],
            "s_per_solve": {m: {"median": float(np.nanmedian(S[:, k])), "p95": float(np.nanpercentile(S[:, k], 95)),
                                "total_h": float(np.nansum(S[:, k]) / 3600)} for k, m in enumerate(gc.MODES)},
            "prep_s_per_mesh_median": {str(k): float(x) for k, x in zip(P["stages"], np.nanmedian(P["t_stage"], 0))},
            "area_dropped_max": float(np.nanmax(P["dropped"])),
            "cs_source": {str(k): int(c) for k, c in zip(*np.unique(P["cs_src"], return_counts=True))},
            "units": "mm (FR) and mm at the reference size CS_ref (SR): 0.5 sqrt(GW_2^2)", **gc.stamp()}
    gc.write_view("gw", tag(cfg), v, D, {"cs": P["cs"]}, info)
    print(f"[gp-gw] {vname} {cfg}: {len(i)} pairs merged, NaN {info['n_pairs_nan']}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("step", choices=("prep", "cost", "pilot", "run", "merge"))
    p.add_argument("--view")
    p.add_argument("--spec", type=Path, help="new view (gp_common.view)")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--nshards", type=int, default=1)
    p.add_argument("--configs", default=",".join(c for c in CONFIGS if components(c) == [c]),
                   help="pilot: non-composite configurations (default: the whole grid)")
    p.add_argument("--name", default="", help="pilot: suffix of the pilot file (added configurations)")
    p.add_argument("--config", default="", help="run / merge: configuration (default: the pilot choice; run: "
                                                "its components one after the other; merge: it and its components)")
    p.add_argument("--geo", choices=("auto", "yes", "no"), default="auto",
                   help="prep: geodesics (auto: always in the pilot, elsewhere if the choice is geo)")
    a = p.parse_args()
    if a.step == "prep":
        geo = a.geo == "yes" or (a.geo == "auto" and (a.view.startswith("pilot_") or
                                                      choice()["config"].startswith("geo")))
        run_prep(a.view, a.spec, a.workers, geo)
    elif a.step == "cost":
        run_cost(a.workers)
    elif a.step == "pilot":
        run_pilot(a.workers, a.configs.split(","), a.name)
    elif a.step == "run":
        for c in components(a.config or choice()["config"]):
            run_view(a.view, c, a.shard, a.nshards, a.workers)
    else:
        cfg = a.config or choice()["config"]
        for c in dict.fromkeys(components(cfg) + [cfg]):
            run_merge(a.view, a.spec, c)


if __name__ == "__main__":
    main()
