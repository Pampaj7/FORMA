#!/usr/bin/env python3
"""Robustness to hyperparameters: the methods with pairwise alignment (ICP + Chamfer in mm, pairwise NICP in mm, NoW
metrical with the detector) on grids of reasonable configurations, each with a source, against the seed variability
of ours (factorized s1234 / s2345, d_F uncalibrated and cal.). Rules in
``experiments/runs/evidence/robustness_hyperparameters/RULES.md`` (committed before the numbers).

    experiments/outlineB/run_o3d.sh      experiments/robustness_hyperparameters/ri.py run --view hifi3d --method icp --workers 64
    experiments/outlineB/run_o3d.sh      experiments/robustness_hyperparameters/ri.py run --view hifi3d --method nicp --workers 64
    v3_work/unified_gt/run.sh    experiments/robustness_hyperparameters/ri.py run --view hifi3d --method now --workers 64
    v3_work/unified_gt/run.sh    experiments/robustness_hyperparameters/ri.py merge --view hifi3d --method now
    v3_work/unified_gt/run.sh    experiments/robustness_hyperparameters/ri.py check-now-node --view hifi3d --workers 12  (EPYC 7302)
    experiments/outlineB/run_o3d.sh      experiments/robustness_hyperparameters/ri.py check-nicp-node --view hifi3d --workers 16 (matrix nodes)
    v3_work/unified_gt/run.sh    experiments/robustness_hyperparameters/ri.py check --view hifi3d          (no GT)
    v3_work/unified_gt/run.sh    experiments/robustness_hyperparameters/ri.py eval --workers 64           (READS THE test GT)
    (ri.sbatch; ``--limit N``: timing pilot on N pairs / meshes A, outputs in ``<WORK>/pilot``, never evaluated)

The implementations are those of the matrix, imported; here only the parameters change (``GRID``):

- ICP (``blmm.pair_metrics`` step ``fast``, mode ``mm``): samples of 4096 points with the seeds of the pair,
  point-to-point ``registration_icp`` of Open3D, reading = mean of the distances from the sample of aligned X to the nearest
  point of the sample of Y (``rigid_icp_chamfer``), x L_d in mm. Knobs: iterations (``ICPConvergenceCriteria``),
  correspondence threshold (mm / L_d in working coordinates), initialization (center = ``blmm.center_prealign``;
  identity in the canonical frame = working coordinates + center offset; rigid on the 7 detected NoW landmarks, Kabsch
  without scale or reflection), robust rejection (at each iteration the Open3D threshold = 0.9 quantile of the
  nearest-neighbour distances, or 2.5 sigma with sigma = RMS of the distances; one Open3D iteration at a time, stop when the RMS
  of all distances changes by less than 1e-6 working units or after 30 iterations).
- Pairwise NICP (``blmm.pair_metrics`` step ``nicp``): samples and rigid ICP of the matrix (``blmm.icp`` mode
  ``mm``), then ``nicp``: the loop of ``facebench.nonrigid_icp_align`` (same private helpers imported: Delaunay
  on the xy plane, incidence, ``_spsolve_system`` system, weights = distance < max(2 x mean, 1)) with the stiffness
  schedule as a parameter: per stage (alpha, threshold), per-stage stop when ||X - X_prev||_F <= threshold (``fro``)
  or when ||X - X_prev||_F / sqrt(number of elements) < threshold (``rms``, menpo3d; ``dowhile``: check after
  the iteration, at least one per stage, as menpo3d; without it, check at the top as facebench and REALY, which with the
  gap of the previous stage can skip a stage), cap of iterations per stage,
  landmark term (rows ``beta D_L``, ``beta U_L`` as menpo3d), menpo3d normalization (center of the
  source, scale 1 / diagonal of the source bounding box; the deformed mesh returns to working coordinates). The
  default schedule reproduces ``nonrigid_icp_align`` (alpha = 50 e^(-0.5 d), threshold = 1 x 0.5^d x 6, d = 0, 1, 2).
  Reading = mean P2Tri (``fb.p2tri_distance`` on the Chamfer correspondence), x L_d.
- NoW metrical (``pr_metrics``: ``procrustes``, ``now_icp``, ``scan_to_mesh``; ``pr_run.one_pair`` for the
  matrix configuration): detector landmarks (``pr_noise`` condition ``det`` on the synthetic views; patches
  of ``external_famos_id`` on FaMoS), mean of the two directions. Knobs: crop radius (factor of ``pm.crop`` on the 7
  NoW landmarks, which remain those of the crop), ICP iterations (``e_3`` of the dogleg; 0 = no ICP, only the
  Procrustes), subset of the Procrustes landmarks (7 NoW, 5 of ArcFace/insightface: eye centers = mean
  of iBUG 36-41 and 42-47, nose tip 30, mouth corners 48, 54; 51 inner iBUG 17-67; 68). The
  dogleg parameters go through a wrapper of ``pm.dogleg`` (``now_icp`` calls it by name): without parameters it is the original.

Views: HIFI3D and FaceScape dev, rows WITHOUT crop of the landmark-noise subsample (``pr_noise.subsample``: 8% of the
unordered pairs, seed 20261013 and view name; those without crop remain), X = mesh of the subject with the lower
index and seed = index of the subject pair in ``np.triu_indices`` (the rule of ``blmm_pairs``); FaMoS: the 150
patches and the 11,175 pairs of ``external_famos_id`` (X = lower index, seed ``blmm.mesh_seed`` of the names). Parts by
blocks of pairs (ICP, NICP: ``c<k>.npz``) or by mesh A (NoW: ``A<k>.npz``) in ``<WORK>/parts``; a restart skips
the saved ones. ``merge``: ``<WORK>/dist/<view>/<method>.npz`` (``i``, ``j``, ``D_<config>``) and
``<EVID>/controls/run_<view>_<method>.json``. ``check``: the default configuration against the matrix (synthetic:
``mm_rigid_icp_chamfer``, ``mm_nicp_p2tri``, plug-in ``now_metrical/lmk_det``) or against ``external_famos_id`` (ICP mm and
NoW metrical), tolerances in ``TOL``; ``eval`` refuses to start if a check does not pass.

``eval``: synthetic = Spearman with GT FR on the rows of the subsample without crop with all columns finite (ONE
mask per view, for all configurations and methods), 1000 subject-level replicates with the seed of T1
(``pr_eval.t1_seed``, ``bp_paired_e3.replicas``); FaMoS = rank-1 and mAP (``ei.retrieval``, queries resampled per
subject with ``famos_eval.bootstrap_counts(15, 1000, 1234)``, non-finite distance = +inf). Measures (``measures``):
range and standard deviation (ddof 1) across configurations with per-replicate CI; best - worst (chosen on the point)
and default against both, paired deltas; gap between the seeds |s1234 - s2345| per reading; range of the method -
gap between the seeds (per replicate); inversions between pairs of methods over all combinations of configurations (on the point
and with the CI of the delta excluding 0); rankings of the four methods over all combinations. 95% percentile CI.
Outputs in ``experiments/runs/evidence/robustness_hyperparameters/``: ``spearman.csv``, ``famos.csv``, ``spread.csv``,
``confronto_seeds.csv``, ``inversions.csv``, ``rankings.csv``, ``controls.json``, ``results.md`` (generated; the
text after ``MARK`` is preserved).
"""

from __future__ import annotations

import argparse
import itertools
import json
import multiprocessing as mp
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

THIS = Path(__file__).resolve().parent
EXPERIMENTS = THIS.parent
REPO = EXPERIMENTS.parent
PROT = EXPERIMENTS / "competitors" / "protocols"
for _p in (PROT, EXPERIMENTS / "external_famos_id", EXPERIMENTS / "famos", EXPERIMENTS / "baselines_mm", EXPERIMENTS / "baselines_param"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import pr_common as pc  # noqa: E402

blmm = pc.blmm
VIEWS = ("hifi3d", "facescape", "famos")
SYNTH = VIEWS[:2]
METHODS = ("icp", "nicp", "now")
WORK = EXPERIMENTS / "runs" / "robustness_hyperparameters"              # parts and distances (npz outside git)
EVID = EXPERIMENTS / "runs" / "evidence" / "robustness_hyperparameters"
N_BOOT = 1000
CHUNK = 32                                                    # pairs per part (ICP, NICP)
TOL = {"icp_mm": 1e-6, "nicp_mm": 1e-4, "now_mm": 1e-4}       # as external_famos_id; NICP: RULES.md, amendment 2
MARK = "<!-- da qui in giu': scritto a mano, conservato da ri.py results -->"
LMK7 = list(pc.LMK7)
_ST: dict = {}

# ------------------------------------------------------------------------------------------ grids
# method -> configuration -> (parameters, knob, source). "default" = the matrix configuration.
_A0 = [50.0 * np.exp(-0.5 * d) for d in range(3)]                       # facebench nonrigid_icp_align
MENPO_ALPHA = [50, 20, 5, 2, 0.8, 0.5, 0.35, 0.2]
GRID = {
    "icp": {
        "default": ({}, "-", "matrix: blmm.icp mode mm (center, point-to-point registration_icp, threshold 1000 = infinite, "
                             "default Open3D criteria: 30 iterations, 1e-6, 1e-6)"),
        "it10": ({"max_iter": 10}, "iterations", "PCL, Registration: max_iterations_ = 10 (default)"),
        "it2000": ({"max_iter": 2000}, "iterations",
                   "Open3D 0.18 ICP tutorial: ICPConvergenceCriteria(max_iteration=2000)"),
        "thr20": ({"thr_mm": 20.0}, "soglia", "Open3D 0.18 ICP tutorial: threshold = 0.02 (m)"),
        "thr10": ({"thr_mm": 10.0}, "soglia",
                  "Open3D 0.18 colored ICP tutorial: voxel_radius = [0.04, 0.02, 0.01] (m), the last one"),
        "init_id": ({"init": "identity"}, "initialization",
                    "Open3D registration_icp: init = identity (default), canonical frame without centering"),
        "init_lmk": ({"init": "landmark"}, "initialization",
                     "rigid on the 7 detected NoW landmarks (Procrustes without scale, as the start of NoW metrical; "
                     "facebench icp_align prealign='landmark')"),
        "rej_pulli": ({"reject": "q90"}, "rejection",
                      "Pulli 1999 in Rusinkiewicz and Levoy 2001: discards the worst 10% of the pairs"),
        "rej_masuda": ({"reject": "sigma2.5"}, "rejection",
                       "Masuda 1996 in Rusinkiewicz and Levoy 2001: discards beyond 2.5 sigma"),
    },
    "nicp": {
        "default": ({"alpha": _A0, "eps": [1 * (0.5 ** d) * 6 for d in range(3)], "crit": "fro"}, "-",
                    "matrix: facebench nonrigid_icp_align (alpha 50 e^(-0.5 d), threshold 6 x 0.5^d, 3 stages, gamma 1)"),
        "eps_realy": ({"alpha": _A0, "eps": [1.0 * 0.5 ** d for d in range(3)], "crit": "fro"}, "iterations",
                      "REALY utils/NICP.py nICP_without_keypoints with eval.py epsilon = 1.0 (threshold 0.5^d, without x 6)"),
        "cap10": ({"alpha": _A0, "eps": [1 * (0.5 ** d) * 6 for d in range(3)], "crit": "fro", "cap": 10},
                  "iterations", "trimesh 5.1 nricp_amberg: max_iter = 10 per step (default)"),
        "menpo3d": ({"alpha": MENPO_ALPHA, "eps": [1e-3] * 8, "crit": "rms", "norm": "menpo", "dowhile": True},
                    "stiffness",
                    "menpo3d non_rigid_icp: stiffness_weights = [50, 20, 5, 2, 0.8, 0.5, 0.35, 0.2], eps = 1e-3 "
                    "(default; 'empirically found to perform well for well rigidly aligned facial meshes')"),
        "menpo3d_lmk": ({"alpha": MENPO_ALPHA, "eps": [1e-3] * 8, "crit": "rms", "norm": "menpo", "dowhile": True,
                         "beta": [5, 2, 0.5, 0, 0, 0, 0, 0]}, "landmark",
                        "menpo3d non_rigid_icp with landmarks: landmark_weights = [5, 2, 0.5, 0, 0, 0, 0, 0] (default), "
                        "7 detected NoW landmarks"),
    },
    "now": {
        "default": ({}, "-", "matrix: plug-in now_metrical/lmk_det (7 NoW landmarks, radius 1.4, dogleg delta_0 0.1, "
                             "e_3 1e-4, maxiter 200)"),
        "r12": ({"radius": 1.2}, "radius", "Stirling/ESRC, fg2018-competition compute_vertices_to_mesh_distances.py:46 "
                                           "(radius 1.2)"),
        "icp0": ({"icp": False}, "iterations", "Stirling/ESRC (fg2018): Procrustes only, no ICP"),
        "e3_0": ({"dogleg": {"e_3": 0.0}}, "iterations",
                 "chumpy minimize_dogleg: e_3 = 0 (default; up to maxiter = 200 or e_1 / e_2)"),
        "lmk5": ({"lmk": "5"}, "landmark", "5 points of ArcFace / insightface (eye centers, nose tip, mouth "
                                           "corners), from the 68 detected"),
        "lmk51": ({"lmk": "51"}, "landmark", "51 inner iBUG (300-W, without the contour: 17-67)"),
        "lmk68": ({"lmk": "68"}, "landmark", "68 iBUG (Sagonas et al.)"),
    },
}
LABEL = {"icp": "ICP + Chamfer in mm", "nicp": "NICP per pair in mm", "now": "NoW metrical (detector)"}
SEEDS = ("s1234", "s2345")
READ = {"form": "d_F uncalibrated", "form_cal": "d_F cal."}
OURS = {f"nostro_{r}": (f"nostro, {READ[r]}", [(s, f"factorized_{s}|{r}") for s in SEEDS]) for r in READ}


def col(m: str, c: str) -> str:
    return f"{m}@{c}"


# ------------------------------------------------------------------------------------------ data

def pair_seeds(subjects: list, items: list, i: np.ndarray, j: np.ndarray) -> np.ndarray:
    """Seed of the pair = index of (subject of i, subject of j) in ``np.triu_indices`` (``blmm_pairs.topo_view``)."""
    n = len(subjects)
    s2k = {s: k for k, s in enumerate(subjects)}
    Q = -np.ones((n, n), np.int64)
    iu, ju = np.triu_indices(n, 1)
    Q[iu, ju] = np.arange(len(iu))
    si = np.asarray([s2k[items[a][0]] for a in i])
    sj = np.asarray([s2k[items[b][0]] for b in j])
    if (si >= sj).any():
        raise SystemExit("pairs with the subject of X not lower than that of Y")
    return Q[si, sj]


def view_data(vname: str) -> dict:
    """Elements (subject, topology, path), pairs (i, j) with i < j, seeds, 68 detected landmarks in mm, name of the
    view for ``blmm`` and view of ``pr_common``."""
    if vname == "famos":
        import ei
        it = ei.items("eval")
        i, j = ei.pairs(len(it))
        names = [p.stem for _, _, p in it]
        seeds = np.asarray([blmm.mesh_seed(names[a], names[b]) for a, b in zip(i, j)])
        with np.load(ei.DATA / "eval" / "lmk.npz") as z:
            if list(z["names"].astype(str)) != names:
                raise SystemExit("famos: landmarks with different patches")
            L68 = np.asarray(z["L68"], np.float64)
        return {"items": it, "i": i, "j": j, "seed": seeds, "L68": L68, "bview": ei.inject_view("eval"),
                "pview": pc.view(ei.VNAME["eval"], ei.spec_path("eval"))}
    import pr_noise as prn
    pv = pc.view(vname)
    it = pv["items"]
    i, j = prn.subsample(vname, it)
    topo = np.asarray([t for _, t, _ in it])
    keep = (topo[i] != "crop") & (topo[j] != "crop")
    i, j = i[keep], j[keep]
    with np.load(prn.prep_path(vname, "det"), allow_pickle=True) as z:
        if list(zip(z["subjects"].astype(str), z["topologies"].astype(str))) != [(s, t) for s, t, _ in it]:
            raise SystemExit(f"{vname}: detector landmarks with meshes differing from the view")
        L68 = np.asarray(z["L68"], np.float64)
    return {"items": it, "i": i, "j": j, "seed": pair_seeds(blmm.subjects(vname), it, i, j), "L68": L68,
            "bview": vname, "pview": pv}


def lmk_work(L: np.ndarray, off: np.ndarray, unit: float) -> np.ndarray:
    """Landmarks in mm -> working coordinates of the mm mode: (L - center) / L_d = L / L_d - offset."""
    return L / unit - off


# ------------------------------------------------------------------------------------------ ICP

def kabsch(A: np.ndarray, B: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Least-squares rigid (R, t) with B ~ A @ R.T + t, without reflection."""
    ma, mb = A.mean(0), B.mean(0)
    U, _, Vt = np.linalg.svd((A - ma).T @ (B - mb))
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    R = (U @ D @ Vt).T
    return R, mb - ma @ R.T


def _pcd(P: np.ndarray):
    import open3d as o3d
    c = o3d.geometry.PointCloud()
    c.points = o3d.utility.Vector3dVector(P)
    return c


def rigid(Xs: np.ndarray, Ys: np.ndarray, p: dict, unit: float, off: tuple, lmk: tuple) -> tuple[np.ndarray, np.ndarray, int]:
    """Aligned X, Y in the same frame, iterations (rigid ICP of configuration ``p``; ``{}`` = ``blmm.icp``)."""
    import open3d as o3d
    reg = o3d.pipelines.registration
    init = p.get("init", "centroid")
    if init == "centroid":
        src, tgt = blmm.center_prealign(Xs, Ys), Ys
    elif init == "identity":
        src, tgt = Xs + off[0], Ys + off[1]
    else:
        R, t = kabsch(*lmk)
        src, tgt = Xs @ R.T + t, Ys
    thr = p["thr_mm"] / unit if "thr_mm" in p else 1000.0
    s, g = _pcd(src), _pcd(tgt)
    est = reg.TransformationEstimationPointToPoint()
    if "reject" not in p:
        kw = {"criteria": reg.ICPConvergenceCriteria(max_iteration=p["max_iter"])} if "max_iter" in p else {}
        res = reg.registration_icp(s, g, thr, estimation_method=est, **kw)
        s.transform(res.transformation)
        return np.asarray(s.points), tgt, -1
    from scipy.spatial import cKDTree
    tree = cKDTree(tgt)
    prev, it = None, 0
    for it in range(1, 31):
        d = tree.query(np.asarray(s.points))[0]
        thr = float(np.quantile(d, 0.9)) if p["reject"] == "q90" else 2.5 * float(np.sqrt((d ** 2).mean()))
        res = reg.registration_icp(s, g, thr, estimation_method=est, criteria=reg.ICPConvergenceCriteria(max_iteration=1))
        s.transform(res.transformation)
        rmse = float(np.sqrt((tree.query(np.asarray(s.points))[0] ** 2).mean()))
        if prev is not None and abs(prev - rmse) < 1e-6:
            break
        prev = rmse
    return np.asarray(s.points), tgt, it


def chamfer_read(Xa: np.ndarray, Y: np.ndarray) -> float:
    import facebench as fb
    return float(np.mean(fb.p2p_distance(Xa, Y, fb.chamfer_correspondence(Xa, Y))))


# ------------------------------------------------------------------------------------------ NICP

def nicp(source_points: np.ndarray, target_points: np.ndarray, p: dict, lmk=None) -> tuple[np.ndarray, list]:
    """The loop of ``facebench.nonrigid_icp_align`` with the schedule ``p`` (alpha, eps, crit, cap, beta, norm) and, with
    ``beta``, the landmark term ``lmk`` = (indices into the source points, positions on the target). Returns the
    deformed source and the iterations per stage."""
    import scipy
    from scipy.sparse import csc_matrix
    from scipy.spatial import Delaunay
    from facebench.nonrigid_aligners import nonrigid_icp as fnr
    c, s = np.zeros(3), 1.0
    if p.get("norm") == "menpo":                         # menpo3d: source center, bounding-box diagonal = 1
        c = source_points.mean(0)
        s = 1.0 / float(np.sqrt((np.ptp(source_points, axis=0) ** 2).sum()))
    src_pts, tgt_pts = (source_points - c) * s, (target_points - c) * s
    source_tri = Delaunay(src_pts[:, :2]).simplices.T
    source, target = src_pts.T, tgt_pts.T
    G = np.diag([1.0, 1.0, 1.0, p.get("gamma", 1.0)]).astype(np.float32)
    M = fnr._triangles_to_edge_vertex_adjacent_matrix(source_tri)
    A1 = scipy.sparse.kron(M, G)
    B1 = csc_matrix((A1.shape[0], 3), dtype=np.float32)
    cur_src = source
    cur_X = np.zeros((source.shape[1] * 4, 3))
    X = np.ones_like(cur_X)
    beta = p.get("beta")
    if beta is not None:
        kidx, U_L = lmk[0], (lmk[1] - c) * s
    iters = []

    def delta(X, cur_X):
        d = np.linalg.norm(X - cur_X)
        return d / np.sqrt(X.size) if p["crit"] == "rms" else d

    dw = p.get("dowhile", False)
    for st, (cur_alpha, eps) in enumerate(zip(p["alpha"], p["eps"])):
        k = 0
        while True:
            if not dw and delta(X, cur_X) <= eps:      # facebench, REALY: check at the top (gap of the previous stage)
                break
            if p.get("cap") and k >= p["cap"]:
                break
            cur_X = X.copy()
            nn_indices, nn_distances = fnr._find_nearest_neighbors(cur_src, target)
            cur_nn_dst = target[:, nn_indices]
            D = fnr._sparse_matrix_from_vertices(cur_src)
            weights = (nn_distances < max(np.mean(nn_distances) * 2, 1)).astype(np.float32)
            A2 = D.multiply(weights[:, np.newaxis])
            B2 = csc_matrix(np.multiply(cur_nn_dst.T, weights[:, np.newaxis]))
            As, Bs = [A1.multiply(cur_alpha), A2], [B1, B2]
            if beta is not None and beta[st] > 0:
                As.append(D[kidx] * beta[st])
                Bs.append(csc_matrix(U_L * beta[st]))
            A = scipy.sparse.vstack(As)
            B = scipy.sparse.vstack(Bs)
            X = fnr._spsolve_system(A, B)
            cur_src = (D @ X).T
            k += 1
            if dw and delta(X, cur_X) < eps:           # menpo3d: at least one iteration per stage, check after
                break
        iters.append(k)
    return cur_src.T / s + c, iters


# ------------------------------------------------------------------------------------------ NoW

SUBSETS = {"7": LMK7, "51": list(range(17, 68)), "68": list(range(68))}


def lmk_subset(L68: np.ndarray, name: str) -> np.ndarray:
    if name == "5":                                      # ArcFace / insightface: eyes, nose, mouth corners
        return np.stack([L68[36:42].mean(0), L68[42:48].mean(0), L68[30], L68[48], L68[54]])
    return L68[SUBSETS[name]]


def _dogleg(fun, jac, x0, **kw):
    """``pm.dogleg`` with the parameters of the current configuration (``_ST['dogleg']``); empty = the original."""
    kw.update(_ST.get("dogleg") or {})
    return _ST["dogleg_orig"](fun, jac, x0, **kw)


def now_cfg(surf, LA68: np.ndarray, LB68: np.ndarray, B_crop: np.ndarray, p: dict) -> tuple[float, int]:
    """e(A, B) of NoW metrical (``pm.now_pair`` with ``metrical=True``) in configuration ``p``."""
    import pr_metrics as pm
    sub = p.get("lmk", "7")
    tf = pm.procrustes(lmk_subset(LB68, sub), lmk_subset(LA68, sub), scaling=True)
    T, c = tf["rotation"], tf["translation"]
    if p.get("icp", True):
        _ST["dogleg"] = p.get("dogleg")
        (sig, Q, tau), info = pm.now_icp(surf, B_crop, 1.0, T, c, with_scale=False)
        _ST["dogleg"] = None
        it = int(info["iterations"])
    else:
        sig, Q, tau, it = 1.0, T, c, 0
    return float(pm.scan_to_mesh(surf, B_crop, sig, Q, tau).mean()), it


# ------------------------------------------------------------------------------------------ run

def _pair_task(k: int) -> int:
    """A part of pairs (ICP or NICP): all configurations of the method."""
    import run_facebench_remesh as rfr
    out_p = _ST["ckdir"] / f"c{k}.npz"
    if out_p.exists():
        return k
    t0 = time.perf_counter()
    V, m, cfgs = _ST["V"], _ST["method"], GRID[_ST["method"]]
    pos = _ST["todo_pos"][k]
    vals = {c: np.full(len(pos), np.nan) for c in cfgs}
    secs = {c: np.zeros(len(pos)) for c in cfgs}
    its = {c: np.full((len(pos), 8), -1, np.int64) for c in cfgs}
    errs = {c: [""] * len(pos) for c in cfgs}
    for q, r in enumerate(pos):
        a, b, seed = int(V["i"][r]), int(V["j"][r]), int(V["seed"][r])
        (X, ox), (Y, oy) = V["coords"][a], V["coords"][b]
        Xs, Ys = rfr.sample_pts(X, blmm.N_POINTS, seed), rfr.sample_pts(Y, blmm.N_POINTS, seed + 1)
        lx, ly = (lmk_work(V["L68"][x][LMK7], o, V["unit"]) for x, o in ((a, ox), (b, oy)))
        if m == "nicp":
            t0r = time.perf_counter()
            try:
                X_rig = blmm.icp(Xs, Ys, "mm")
                # landmarks of X = the nearest sample point (as REALY), positions = landmarks of Y
                lmk = (np.argmin(((Xs[:, None] - lx[None]) ** 2).sum(-1), axis=0), ly)
            except Exception as exc:  # noqa: BLE001  (the matrix ICP failed: NaN for all)
                X_rig, lmk = None, None
                for c in cfgs:
                    errs[c][q] = f"{type(exc).__name__}: {exc}"
            t_rig = time.perf_counter() - t0r
        for c, (p, _, _) in cfgs.items():
            t1 = time.perf_counter()
            try:
                if m == "icp":
                    Xa, Yt, it = rigid(Xs, Ys, p, V["unit"], (ox, oy), (lx, ly))
                    vals[c][q] = chamfer_read(Xa, Yt) * V["unit"]
                    its[c][q, 0] = it
                elif X_rig is not None:
                    import facebench as fb
                    Xn, it = nicp(X_rig, Ys, p, lmk)
                    corr = fb.chamfer_correspondence(Xn, Ys)
                    vals[c][q] = float(np.mean(fb.p2tri_distance(Xn, Ys, corr))) * V["unit"]
                    its[c][q, :len(it)] = it
            except Exception as exc:  # noqa: BLE001  (as blmm.pair_metrics: the pair stays NaN)
                vals[c][q] = np.nan
                errs[c][q] = f"{type(exc).__name__}: {exc}"
            secs[c][q] = time.perf_counter() - t1 + (t_rig if m == "nicp" else 0.0)
    blmm.atomic_savez(out_p, pos=np.asarray(pos), task_s=time.perf_counter() - t0, job=pc.stamp()["job"],
                      **{f"val:{c}": vals[c] for c in cfgs}, **{f"sec:{c}": secs[c] for c in cfgs},
                      **{f"it:{c}": its[c] for c in cfgs}, **{f"err:{c}": np.asarray(errs[c]) for c in cfgs})
    return k


def _now_task(a: int) -> int:
    """A NoW mesh A: e(A, B) for each partner B, all configurations."""
    import pr_metrics as pm
    out_p = _ST["ckdir"] / f"A{a}.npz"
    if out_p.exists():
        return a
    t0 = time.perf_counter()
    V, cfgs = _ST["V"], GRID["now"]
    bs = _ST["partners"][a]
    Va, Fa = V["mesh"][a]
    surf = pm.Surf(Va, Fa)
    vals = {c: np.full(len(bs), np.nan) for c in cfgs}
    secs = {c: np.zeros(len(bs)) for c in cfgs}
    its = {c: np.full(len(bs), -1, np.int64) for c in cfgs}
    errs = {c: [""] * len(bs) for c in cfgs}
    for q, b in enumerate(bs):
        for c, (p, _, _) in cfgs.items():
            t1 = time.perf_counter()
            try:
                vals[c][q], its[c][q] = now_cfg(surf, V["L68"][a], V["L68"][b], V["crop"][p.get("radius", 1.4)][b], p)
            except Exception as exc:  # noqa: BLE001  (pr_run.one_pair: the pair stays NaN)
                errs[c][q] = f"{type(exc).__name__}: {exc}"
            secs[c][q] = time.perf_counter() - t1
    blmm.atomic_savez(out_p, a=a, b=np.asarray(bs), task_s=time.perf_counter() - t0, job=pc.stamp()["job"],
                      **{f"val:{c}": vals[c] for c in cfgs}, **{f"sec:{c}": secs[c] for c in cfgs},
                      **{f"it:{c}": its[c] for c in cfgs}, **{f"err:{c}": np.asarray(errs[c]) for c in cfgs})
    return a


def ckdir_of(vname: str, method: str, limit: int) -> Path:
    return WORK / ("pilot" if limit else "parts") / vname / method


def partners_of(i: np.ndarray, j: np.ndarray, n: int) -> list:
    out = [[] for _ in range(n)]
    for a, b in zip(i, j):
        out[a].append(b)
        out[b].append(a)
    return [np.asarray(sorted(x), np.int64) for x in out]


def run(vname: str, method: str, workers: int, limit: int, reverse: bool = False) -> None:
    t0 = time.time()
    V = view_data(vname)
    ck = ckdir_of(vname, method, limit)
    ck.mkdir(parents=True, exist_ok=True)
    _ST.update(V=V, method=method, ckdir=ck)
    if method == "now":
        import pr_metrics as pm
        import pr_run as prr
        _ST["dogleg_orig"] = pm.dogleg
        pm.dogleg = _dogleg                               # now_icp calls dogleg by name in the module
        V["mesh"] = [pc.mm_mesh(V["pview"], p)[:2] for _, _, p in V["items"]]
        radii = sorted({p.get("radius", prr.NOW_R) for p, _, _ in GRID["now"].values()})
        V["crop"] = {r: [pm.crop(Vm, V["L68"][k][LMK7], r) for k, (Vm, _) in enumerate(V["mesh"])] for r in radii}
        P = partners_of(V["i"], V["j"], len(V["items"]))
        _ST["partners"] = P
        todo = [a for a in range(len(P)) if len(P[a])]
        if limit:
            todo = todo[:limit]
        fn = _now_task
    else:
        prm = blmm.params()
        V["unit"] = blmm.unit(V["bview"], "mm", prm)
        V["coords"] = [blmm.work_coords(V["bview"], "mm", p, prm) for _, _, p in V["items"]]
        npairs = min(limit, len(V["i"])) if limit else len(V["i"])
        _ST["todo_pos"] = [list(range(s, min(s + CHUNK, npairs))) for s in range(0, npairs, CHUNK)]
        todo = list(range(len(_ST["todo_pos"])))
        fn = _pair_task
    if reverse:                                          # backup job: from the last parts (pr_noise --reverse)
        todo = todo[::-1]
    print(f"[ri] run {vname} {method}: {len(V['i'])} pairs, {len(todo)} parts, configurations {list(GRID[method])}, "
          f"{time.time() - t0:.0f}s of loading", flush=True)
    tl = time.time()
    with mp.get_context("fork").Pool(workers) as pool:
        for k, _ in enumerate(pool.imap_unordered(fn, todo, chunksize=1)):
            if (k + 1) % max(1, len(todo) // 10) == 0:
                print(f"[ri] run {vname} {method}: {k + 1}/{len(todo)} parts, {time.time() - tl:.0f}s", flush=True)
    if limit:
        pilot_report(vname, method, ck)
    print(f"[ri] run {vname} {method}: done in {time.time() - t0:.0f}s", flush=True)


def pilot_report(vname: str, method: str, ck: Path) -> None:
    """Timings and iterations of the pilot (no GT, no distance reported)."""
    rows = {c: {"sec": [], "it": [], "nan": 0} for c in GRID[method]}
    for f in sorted(ck.glob("*.npz")):
        with np.load(f) as z:
            for c in GRID[method]:
                rows[c]["sec"] += list(z[f"sec:{c}"])
                rows[c]["it"] += [x.tolist() if np.ndim(x) else int(x) for x in z[f"it:{c}"]]
                rows[c]["nan"] += int(np.isnan(z[f"val:{c}"]).sum())
    out = {c: {"n": len(r["sec"]), "s_median": float(np.median(r["sec"])), "s_mean": float(np.mean(r["sec"])),
               "nan": r["nan"], "it_median": np.median(np.asarray(r["it"]), axis=0).tolist()} for c, r in rows.items()}
    print(f"[ri] pilot {vname} {method}: {json.dumps(out)}", flush=True)


# ------------------------------------------------------------------------------------------ merge

def dist_path(vname: str, method: str) -> Path:
    return WORK / "dist" / vname / f"{method}.npz"


def merge(vname: str, method: str) -> None:
    V = view_data(vname)
    i, j = V["i"], V["j"]
    ck = ckdir_of(vname, method, 0)
    cfgs = list(GRID[method])
    D = {c: np.full(len(i), np.nan) for c in cfgs}
    S = {c: np.full(len(i), np.nan) for c in cfgs}
    IT = {c: [] for c in cfgs}
    errs = {c: [] for c in cfgs}
    core_s, jobs = 0.0, set()
    if method == "now":
        P = partners_of(i, j, len(V["items"]))
        E = {c: {} for c in cfgs}
        Es = {c: {} for c in cfgs}
        need = [a for a in range(len(P)) if len(P[a])]
        miss = [a for a in need if not (ck / f"A{a}.npz").exists()]
        if miss:
            raise SystemExit(f"{vname} now: {len(miss)} meshes A missing (e.g. {miss[:5]})")
        for a in need:
            with np.load(ck / f"A{a}.npz") as z:
                if not np.array_equal(np.sort(z["b"]), P[a]):
                    raise SystemExit(f"{vname} now A{a}: partners differ from the subsample")
                for c in cfgs:
                    for b, x, s in zip(z["b"], z[f"val:{c}"], z[f"sec:{c}"]):
                        E[c][(a, int(b))], Es[c][(a, int(b))] = float(x), float(s)
                    IT[c] += list(z[f"it:{c}"])
                    e = z[f"err:{c}"]
                    errs[c] += [str(x) for x in e[e != ""]]
                core_s += float(z["task_s"])
                jobs.add(str(z["job"]))
        for c in cfgs:
            D[c] = np.asarray([(E[c][(a, b)] + E[c][(b, a)]) / 2 for a, b in zip(i, j)])
            S[c] = np.asarray([Es[c][(a, b)] + Es[c][(b, a)] for a, b in zip(i, j)])
    else:
        nch = (len(i) + CHUNK - 1) // CHUNK
        miss = [k for k in range(nch) if not (ck / f"c{k}.npz").exists()]
        if miss:
            raise SystemExit(f"{vname} {method}: {len(miss)} parts missing (e.g. {miss[:5]})")
        for k in range(nch):
            with np.load(ck / f"c{k}.npz") as z:
                pos = z["pos"]
                if not np.array_equal(pos, np.arange(k * CHUNK, min((k + 1) * CHUNK, len(i)))):
                    raise SystemExit(f"{vname} {method} c{k}: pairs differ from the part")
                for c in cfgs:
                    D[c][pos], S[c][pos] = z[f"val:{c}"], z[f"sec:{c}"]
                    IT[c] += [x for x in z[f"it:{c}"]]
                    e = z[f"err:{c}"]
                    errs[c] += [str(x) for x in e[e != ""]]
                core_s += float(z["task_s"])
                jobs.add(str(z["job"]))
    blmm.atomic_savez(dist_path(vname, method), i=i, j=j, names=np.asarray([f"{s}|{t}" for s, t, _ in V["items"]]),
                      **{f"D_{c}": D[c] for c in cfgs})
    info = {"view": vname, "method": method, "pairs": int(len(i)), "core_hours": core_s / 3600, "jobs": sorted(jobs),
            "configs": {}}
    for c in cfgs:
        it = np.asarray(IT[c])
        if it.ndim == 2:
            it = it[:, (it >= 0).any(0)]
        info["configs"][c] = {"nan": int(np.isnan(D[c]).sum()), "errors": len(errs[c]),
                              "error_examples": sorted(set(errs[c]))[:5], "median_mm": float(np.nanmedian(D[c])),
                              "seconds_per_pair_median": float(np.nanmedian(S[c])),
                              "iterations_median": np.median(it, axis=0).tolist() if it.size else None,
                              "iterations_max": np.max(it, axis=0).tolist() if it.size else None}
    info.update(pc.stamp())
    pc.atomic_json(EVID / "controls" / f"run_{vname}_{method}.json", info)
    print(f"[ri] merge {vname} {method}: {len(i)} pairs, NaN per configuration "
          f"{ {c: x['nan'] for c, x in info['configs'].items()} }, {info['core_hours']:.1f} core-hours", flush=True)


def load_dist(vname: str, method: str, V: dict) -> dict:
    with np.load(dist_path(vname, method)) as z:
        if not (np.array_equal(z["i"], V["i"]) and np.array_equal(z["j"], V["j"])):
            raise SystemExit(f"{vname} {method}: pairs differ from the view")
        return {c: np.asarray(z[f"D_{c}"], np.float64) for c in GRID[method]}


# ------------------------------------------------------------------------------------------ check

def maxdiff(x, y) -> dict:
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    ok = np.isfinite(x) & np.isfinite(y)
    d = np.abs(x[ok] - y[ok])
    return {"n": int(ok.sum()), "nan_new": int((~np.isfinite(x)).sum()), "nan_ref": int((~np.isfinite(y)).sum()),
            "nan_same_pairs": bool(np.array_equal(~np.isfinite(x), ~np.isfinite(y))),
            "max_abs": float(d.max()) if len(d) else None, "median_abs": float(np.median(d)) if len(d) else None,
            "equal": int((d == 0).sum())}


def _now_default_task(a: int) -> tuple:
    import pr_metrics as pm
    V = _ST["V"]
    Va, Fa = V["mesh"][a]
    surf = pm.Surf(Va, Fa)
    return a, [now_cfg(surf, V["L68"][a], V["L68"][b], V["crop"][b], {})[0] for b in _ST["partners"][a]]


def now_matrix_ref(vname: str, V: dict) -> np.ndarray:
    """Plug-in ``now_metrical/lmk_det`` of the matrix on the pairs of the view."""
    import bp_paired as bpp
    import pr_eval as pe
    idx = bpp.be.zes.Index(blmm.subjects(vname))
    pi = np.asarray([idx.pos[(s, t)] for s, t, _ in V["items"]])
    return pe.plugin_matrix("now_metrical/lmk_det", vname, list(idx.keys))[pi[V["i"]], pi[V["j"]]]


def check_now_node(vname: str, workers: int) -> None:
    """Default NoW metrical recomputed on THIS node for all pairs of the view (mean of the two directions) against the
    matrix plug-in: the check of the code on the matrix CPU (AMD EPYC 7302: <host>, <host>; RULES.md,
    amendment 3).
    The values do not enter the evaluation. No GT."""
    import pr_metrics as pm
    import pr_run as prr
    t0 = time.time()
    V = view_data(vname)
    _ST["dogleg_orig"] = pm.dogleg
    pm.dogleg = _dogleg
    V["mesh"] = [pc.mm_mesh(V["pview"], p)[:2] for _, _, p in V["items"]]
    V["crop"] = [pm.crop(Vm, V["L68"][k][LMK7], prr.NOW_R) for k, (Vm, _) in enumerate(V["mesh"])]
    P = partners_of(V["i"], V["j"], len(V["items"]))
    _ST.update(V=V, partners=P)
    E = {}
    with mp.get_context("fork").Pool(workers) as pool:
        for a, vals in pool.imap_unordered(_now_default_task, [a for a in range(len(P)) if len(P[a])]):
            E.update({(a, int(b)): x for b, x in zip(P[a], vals)})
    here = np.asarray([(E[(a, b)] + E[(b, a)]) / 2 for a, b in zip(V["i"], V["j"])])
    ref = now_matrix_ref(vname, V)
    grid = load_dist(vname, "now", V)["default"]
    out = {"view": vname, "here_vs_matrix": maxdiff(here, ref), "grid_vs_matrix": maxdiff(grid, ref),
           "grid_vs_matrix_over_tol": int((np.abs(grid - ref) > TOL["now_mm"]).sum()), "tol": TOL["now_mm"],
           "grid_host": json.loads((EVID / "controls" / f"run_{vname}_now.json").read_text())["host"],
           "seconds": time.time() - t0, **pc.stamp()}
    out["ok"] = bool(out["here_vs_matrix"]["max_abs"] <= TOL["now_mm"] and out["here_vs_matrix"]["nan_same_pairs"])
    pc.atomic_json(EVID / "controls" / f"check_now_node_{vname}.json", out)
    print(f"[ri] check-now-node {vname}: {json.dumps(out)}", flush=True)


# Pairwise NICP in mm of the matrix, HIFI3D: the node that computed each ordered pair of topologies without crop
# (claims per topology pair; logs experiments/logs/forma-blmm-n-hifi3d-mm-10660{39..44}.out and forma-blmm-multi-10661{79,80}.out)
_NC = ("original", "remesh", "down8k", "up60k", "noisy")
MATRIX_NICP_HOST = {"hifi3d": {**{f"{a}>{b}": "<host>" for a in ("down8k", "original", "up60k") for b in _NC if b != a},
                               "noisy>down8k": "<host>", "remesh>down8k": "<host>",
                               "noisy>original": "<host>", "remesh>noisy": "<host>",
                               "noisy>remesh": "<host>", "remesh>original": "<host>",
                               "noisy>up60k": "<host>", "remesh>up60k": "<host>"}}


def nicp_hosts(vname: str, V: dict) -> np.ndarray:
    """Matrix node for each pair of the view (``MATRIX_NICP_HOST``)."""
    H = MATRIX_NICP_HOST[vname]
    return np.asarray([H[f"{V['items'][a][1]}>{V['items'][b][1]}"] for a, b in zip(V["i"], V["j"])])


def _nicp_default_task(r: int) -> float:
    import facebench as fb
    import run_facebench_remesh as rfr
    V = _ST["V"]
    a, b, seed = int(V["i"][r]), int(V["j"][r]), int(V["seed"][r])
    Xs = rfr.sample_pts(V["coords"][a][0], blmm.N_POINTS, seed)
    Ys = rfr.sample_pts(V["coords"][b][0], blmm.N_POINTS, seed + 1)
    try:
        Xn, _ = nicp(blmm.icp(Xs, Ys, "mm"), Ys, GRID["nicp"]["default"][0])
        return float(np.mean(fb.p2tri_distance(Xn, Ys, fb.chamfer_correspondence(Xn, Ys)))) * V["unit"]
    except Exception:  # noqa: BLE001  (as blmm.pair_metrics: NaN)
        return np.nan


def check_nicp_node(vname: str, workers: int) -> None:
    """Default NICP recomputed on THIS node for the pairs that the matrix computed on this node
    (``MATRIX_NICP_HOST``) against ``mm_nicp_p2tri``: the check of the code on the matrix CPU (RULES.md,
    amendment 4). The values do not enter the evaluation. No GT."""
    import bp_paired as bpp
    t0 = time.time()
    host = os.uname().nodename.split(".")[0]
    V = view_data(vname)
    prm = blmm.params()
    V["unit"] = blmm.unit(V["bview"], "mm", prm)
    V["coords"] = [blmm.work_coords(V["bview"], "mm", p, prm) for _, _, p in V["items"]]
    sel = np.flatnonzero(nicp_hosts(vname, V) == host)
    if not len(sel):
        raise SystemExit(f"{vname}: no matrix pair computed on {host}")
    _ST["V"] = V
    with mp.get_context("fork").Pool(workers) as pool:
        here = np.asarray(pool.map(_nicp_default_task, sel.tolist(), chunksize=4))
    idx = bpp.be.zes.Index(blmm.subjects(vname))
    pi = np.asarray([idx.pos[(s, t)] for s, t, _ in V["items"]])
    ref = bpp.be.zes.facebench_distances(blmm.view_root(vname) / "mm", "nicp_p2tri", idx)[pi[V["i"][sel]], pi[V["j"][sel]]]
    grid = load_dist(vname, "nicp", V)["default"][sel]
    out = {"view": vname, "matrix_host": host, "pairs": int(len(sel)), "here_vs_matrix": maxdiff(here, ref),
           "grid_vs_matrix": maxdiff(grid, ref), "tol": TOL["nicp_mm"], "seconds": time.time() - t0, **pc.stamp()}
    out["ok"] = bool(out["here_vs_matrix"]["max_abs"] <= TOL["nicp_mm"] and out["here_vs_matrix"]["nan_same_pairs"])
    pc.atomic_json(EVID / "controls" / f"check_nicp_node_{vname}_{host}.json", out)
    print(f"[ri] check-nicp-node {vname} {host}: {json.dumps(out)}", flush=True)


def check(vname: str) -> None:
    """Default against the matrix (synthetic) or against external_famos_id (FaMoS). No GT. NoW on the synthetic ones: the
    check is ``check_now_node`` on the matrix node type (the grid default is reported)."""
    V = view_data(vname)
    i, j = V["i"], V["j"]
    out = {"view": vname, "pairs": int(len(i)), "checks": {}}
    if vname == "famos":
        import ei
        for m, src, key, tol in (("icp", "icp", "D_mm", "icp_mm"), ("now", "now_metrical", "D_mm", "now_mm")):
            with np.load(ei.dist_path("eval", src)) as z:
                if not (np.array_equal(z["i"], i) and np.array_equal(z["j"], j)):
                    raise SystemExit(f"famos {src}: different pairs")
                ref = np.asarray(z[key], np.float64)
            out["checks"][m] = {**maxdiff(load_dist(vname, m, V)["default"], ref), "ref": f"external_famos_id {src}",
                                "tol": TOL[tol]}
        out["checks"]["nicp"] = {"ref": "none (pairwise NICP is not among the methods of external_famos_id)"}
    else:
        import bp_paired as bpp
        idx = bpp.be.zes.Index(blmm.subjects(vname))
        pi = np.asarray([idx.pos[(s, t)] for s, t, _ in V["items"]])
        root = blmm.view_root(vname) / "mm"
        refs = {"icp": (bpp.be.zes.facebench_distances(root, "rigid_icp_chamfer", idx), "icp_mm", "mm_rigid_icp_chamfer"),
                "nicp": (bpp.be.zes.facebench_distances(root, "nicp_p2tri", idx), "nicp_mm", "mm_nicp_p2tri")}
        for m, (M, tol, name) in refs.items():
            out["checks"][m] = {**maxdiff(load_dist(vname, m, V)["default"], M[pi[i], pi[j]]), "ref": name,
                                "tol": TOL[tol]}
        c = out["checks"]["nicp"]
        if vname in MATRIX_NICP_HOST and not (c["max_abs"] <= c["tol"] and c["nan_same_pairs"]):
            # grid out of tolerance: every matrix node with pairs out of tolerance must have its own check
            g, ref = load_dist(vname, "nicp", V)["default"], refs["nicp"][0][pi[i], pi[j]]
            H = nicp_hosts(vname, V)
            c["by_matrix_host"] = {}
            for h in sorted(set(H)):
                k = H == h
                dh = maxdiff(g[k], ref[k])
                need = bool(dh["max_abs"] is not None and dh["max_abs"] > c["tol"])
                p = EVID / "controls" / f"check_nicp_node_{vname}_{h}.json"
                node = json.loads(p.read_text()) if p.exists() else None
                ok = (not need) or bool(node and node["ok"] and node["pairs"] == int(k.sum()))
                c["by_matrix_host"][h] = {"grid_vs_matrix": dh, "node_check_needed": need, "ok": ok,
                                          "node_check": node["here_vs_matrix"] if node else None}
            c["ok"] = bool(c["nan_same_pairs"] and all(x["ok"] for x in c["by_matrix_host"].values()))
        p = EVID / "controls" / f"check_now_node_{vname}.json"
        node = json.loads(p.read_text()) if p.exists() else {"ok": False, "here_vs_matrix": None}
        out["checks"]["now"] = {"ref": "plugin now_metrical/lmk_det", "tol": TOL["now_mm"], "ok": bool(node["ok"]),
                                "default_on_matrix_node": node["here_vs_matrix"], "node": node.get("host"),
                                "grid_vs_matrix": maxdiff(load_dist(vname, "now", V)["default"], now_matrix_ref(vname, V))}
    for c in out["checks"].values():
        if "tol" in c and "ok" not in c:
            c["ok"] = bool(c["max_abs"] is not None and c["max_abs"] <= c["tol"] and c["nan_same_pairs"])
    out["ok"] = all(c.get("ok", True) for c in out["checks"].values())
    out.update(pc.stamp())
    pc.atomic_json(EVID / "controls" / f"check_{vname}.json", out)
    print(f"[ri] check {vname}: {json.dumps(out['checks'])}", flush=True)


# ------------------------------------------------------------------------------------------ eval

def ci(x: np.ndarray) -> tuple[float, float]:
    b = x[1:][np.isfinite(x[1:])]
    return tuple(float(v) for v in np.percentile(b, [2.5, 97.5])) if len(b) else (np.nan, np.nan)


def groups_of() -> dict:
    """{method: (label, [(configuration, column)])}: the three competitors and ours per reading."""
    G = {m: (LABEL[m], [(c, col(m, c)) for c in GRID[m]]) for m in METHODS}
    G.update(OURS)
    return G


def synth_view(vname: str, workers: int) -> tuple[dict, dict]:
    """{column: Spearman with GT FR (1 + replicates)}, checks."""
    import bp_paired as bpp
    import bp_paired_e2 as bpe2
    import bp_paired_e3 as bpe3
    import pr_eval as pe
    fp = bpp.fp
    V = view_data(vname)
    df, idx, _ = bpe2.all_cross_rows(vname)
    seed = pe.t1_seed(vname)
    keys = list(idx.keys)
    n = len(keys)
    pi = np.asarray([idx.pos[(s, t)] for s, t, _ in V["items"]])
    a, b = pi[V["i"]], pi[V["j"]]
    D = {}
    for m in METHODS:
        for c, x in load_dist(vname, m, V).items():
            M = np.full((n, n), np.nan)
            M[a, b] = M[b, a] = x
            D[col(m, c)] = M
    arms = fp.model_columns(vname, idx)
    D.update({c: arms[c] for _, cs in OURS.values() for _, c in cs})
    S = np.zeros((n, n))
    S[a, b] = S[b, a] = 1.0
    D["_sub"] = S
    df = bpe3.be.add_columns(df, D, idx)
    cols = [c for c in D if c != "_sub"]
    X = {m: df[m].to_numpy(np.float64) for m in cols + ["oracle_size"]}
    X.update({f"gt_{g}": df[f"gt_{g}"].to_numpy(np.float64) for g in ("fr", "sr")})
    ta, tb = df["topology_a"].to_numpy(str), df["topology_b"].to_numpy(str)
    sub = (df["_sub"].to_numpy() > 0) & (ta != tb) & (ta != "crop") & (tb != "crop")
    subjects = np.array(sorted(set(df["subject_a"]) | set(df["subject_b"])))
    s2i = {s: k for k, s in enumerate(subjects)}
    sa, sb = df["subject_a"].map(s2i).to_numpy(), df["subject_b"].map(s2i).to_numpy()
    rng = np.random.default_rng(seed)
    counts = [np.ones(len(subjects), dtype=np.int64)] + \
        [np.bincount(rng.integers(0, len(subjects), len(subjects)), minlength=len(subjects)) for _ in range(N_BOOT)]
    mask = sub & (sa != sb) & np.all([np.isfinite(v) for v in X.values()], axis=0)
    R = bpe3.replicas(X, sa, sb, mask, cols, counts, workers)
    out = {c: np.asarray(R[("fr", "rho", c)], np.float64) for c in cols}
    info = {"seed": seed, "rows_subsample_nocrop": int(sub.sum()), "rows_mask": int(mask.sum()),
            "pairs_subsample_nocrop": int(len(V["i"])), "subjects": int(len(subjects)),
            "rows_nan_in_subsample_by_column": {c: int((~np.isfinite(X[c]) & sub).sum()) for c in cols}}
    print(f"[ri] eval {vname}: {int(mask.sum())}/{int(sub.sum())} rows, seed {seed}", flush=True)
    return out, info


def famos_view() -> tuple[dict, dict]:
    """{(metric, column): rank-1 / mAP (1 + replicates)}, checks. Rules of ``ei.evaluate``."""
    import ei
    import famos_eval as fe
    V = view_data("famos")
    it = V["items"]
    iu, ju = V["i"], V["j"]
    cols = {}
    for m in METHODS:
        cols.update({col(m, c): x for c, x in load_dist("famos", m, V).items()})
    for _, cs in OURS.values():
        for s, c in cs:
            m, r = c.split("|")
            with np.load(ei.dist_path("eval", m)) as z:
                if not (np.array_equal(z["i"], iu) and np.array_equal(z["j"], ju)):
                    raise SystemExit(f"famos {m}: different pairs")
                cols[c] = np.asarray(z[f"D_{r}"], np.float64)
    subj_names = sorted({x for x, _, _ in it})
    subj = np.asarray([subj_names.index(x) for x, _, _ in it])
    n, ns = len(it), len(subj_names)
    counts = np.concatenate([np.ones((1, ns), np.int64), fe.bootstrap_counts(ns, N_BOOT, ei.BOOT_SEED)])
    wq = counts[:, subj].astype(np.float64)
    out, failed = {}, {}
    for c, x in cols.items():
        failed[c] = int((~np.isfinite(x)).sum())
        Dm = np.zeros((n, n))
        Dm[iu, ju] = Dm[ju, iu] = np.where(np.isfinite(x), x, np.inf)
        r1, ap = ei.retrieval(Dm, subj)
        out[("rank1", c)] = (wq @ r1) / wq.sum(1)
        out[("mAP", c)] = (wq @ ap) / wq.sum(1)
    info = {"seed": ei.BOOT_SEED, "scans": n, "subjects": ns, "pairs": int(len(iu)), "non_finite_by_column": failed}
    print(f"[ri] eval famos: {n} scans, {len(iu)} pairs", flush=True)
    return out, info


def measures(R: dict, dom: str, mis: str) -> tuple[list, list, list, list]:
    """Rows of spread.csv, confronto_seeds.csv, inversions.csv, rankings.csv from {column: (1 + replicates)}."""
    G = groups_of()
    SP, CS, INV, CL = [], [], [], []
    base = {"dominio": dom, "misura": mis}

    def stat(x):
        lo, hi = ci(x)
        return float(x[0]), lo, hi

    rng_of = {}
    all4 = [(f"{s} {READ[r]}", c) for r in READ for s, c in G[f"nostro_{r}"][1]]
    for m, (lab, cs) in list(G.items()) + [("nostro_4", ("nostro, 4 readings (2 seeds x cal./uncalibrated)", all4))]:
        A = np.stack([R[c] for _, c in cs])                  # (configurations, 1 + replicates)
        rg = A.max(0) - A.min(0)
        sd = A.std(0, ddof=1)
        rng_of[m] = rg
        best, worst = int(np.argmax(A[:, 0])), int(np.argmin(A[:, 0]))
        names = [c for c, _ in cs]
        row = {**base, "metodo": m, "label": lab, "n_config": len(cs)}
        row.update(zip(("range", "range_ic_lo", "range_ic_hi"), stat(rg)))
        row.update(zip(("sd", "sd_ic_lo", "sd_ic_hi"), stat(sd)))
        row.update({"best": names[best], "worst": names[worst], "val_best": float(A[best, 0]),
                    "val_worst": float(A[worst, 0])})
        row.update(zip(("best_meno_worst", "mp_ic_lo", "mp_ic_hi"), stat(A[best] - A[worst])))
        if "default" in names:
            d = names.index("default")
            row["val_default"] = float(A[d, 0])
            row.update(zip(("best_meno_default", "md_ic_lo", "md_ic_hi"), stat(A[best] - A[d])))
            row.update(zip(("default_meno_worst", "dp_ic_lo", "dp_ic_hi"), stat(A[d] - A[worst])))
        SP.append(row)
    for r in READ:
        cs = G[f"nostro_{r}"][1]
        seed_gap = np.abs(R[cs[0][1]] - R[cs[1][1]])
        for m in METHODS:
            d = rng_of[m] - seed_gap
            lo, hi = ci(d)
            verdict = "less stable than the seed" if lo > 0 else "more stable than the seed" if hi < 0 else "not distinguishable"
            CS.append({**base, "metodo": m, "lettura_our": READ[r], "range_metodo": float(rng_of[m][0]),
                       "scarto_seeds": float(seed_gap[0]), "scarto_seeds_ic_lo": ci(seed_gap)[0],
                       "scarto_seeds_ic_hi": ci(seed_gap)[1], "s1234_meno_s2345": float(R[cs[0][1]][0] - R[cs[1][1]][0]),
                       "differenza": float(d[0]), "ic_lo": lo, "ic_hi": hi,
                       "p_le0": float((d[1:] <= 0).mean()), "lettura": verdict})
    order = list(METHODS) + [f"nostro_{r}" for r in READ]
    for ma, mb in itertools.combinations(order, 2):
        if ma.startswith("nostro") and mb.startswith("nostro"):
            continue
        n_pos = n_neg = s_pos = s_neg = 0
        deltas = []
        for (ca, xa), (cb, xb) in itertools.product(G[ma][1], G[mb][1]):
            d = R[xa] - R[xb]
            lo, hi = ci(d)
            deltas.append(d[0])
            n_pos += d[0] > 0
            n_neg += d[0] < 0
            s_pos += lo > 0
            s_neg += hi < 0
        INV.append({**base, "metodo_a": ma, "metodo_b": mb, "combinations": len(deltas), "a_better": int(n_pos),
                    "b_better": int(n_neg), "a_better_ic": int(s_pos), "b_better_ic": int(s_neg),
                    "inversion_point": bool(n_pos and n_neg), "inversione_ic": bool(s_pos and s_neg),
                    "delta_min": float(min(deltas)), "delta_max": float(max(deltas))})
    for r in READ:
        ms = list(METHODS) + [f"nostro_{r}"]
        cnt = Counter()
        combos = list(itertools.product(*[G[m][1] for m in ms]))
        dflt = None
        for combo in combos:
            v = {m: R[c][0] for m, (_, c) in zip(ms, combo)}
            key = " > ".join(sorted(ms, key=lambda m: -v[m]))
            cnt[key] += 1
            if all(cf == "default" for m, (cf, _) in zip(ms[:3], combo[:3])) and combo[3][0] == "s1234":
                dflt = key
        for key, k in cnt.most_common():
            CL.append({**base, "lettura_our": READ[r], "ranking": key, "combinations": int(k),
                       "fraction": k / len(combos), "default_s1234": key == dflt, "rankings_distinte": len(cnt)})
    return SP, CS, INV, CL


def evaluate(workers: int) -> None:
    import pandas as pd
    t0 = time.time()
    for v in VIEWS:
        p = EVID / "controls" / f"check_{v}.json"
        if not p.exists() or not json.loads(p.read_text())["ok"]:
            raise SystemExit(f"{v}: reproduction check missing or not passed ({p})")
    S, F, SP, CS, INV, CL, info = [], [], [], [], [], [], {}
    G = groups_of()
    for v in SYNTH:
        R, info[v] = synth_view(v, workers)
        for m, (lab, cs) in G.items():
            for c, x in cs:
                lo, hi = ci(R[x])
                S.append({"dominio": v, "gt": "fr", "metodo": m, "label": lab, "config": c, "colonna": x,
                          "rho": float(R[x][0]), "ic_lo": lo, "ic_hi": hi, "n_righe": info[v]["rows_mask"],
                          "seme": info[v]["seed"], "knob": GRID[m][c][1] if m in GRID else "seme",
                          "fonte": GRID[m][c][2] if m in GRID else "-"})
        for out, new in zip((SP, CS, INV, CL), measures(R, v, "rho_fr")):
            out += new
    Rf, info["famos"] = famos_view()
    for met in ("rank1", "mAP"):
        Rm = {c: x for (mm, c), x in Rf.items() if mm == met}
        for m, (lab, cs) in G.items():
            for c, x in cs:
                lo, hi = ci(Rm[x])
                F.append({"dominio": "famos", "metrica": met, "metodo": m, "label": lab, "config": c, "colonna": x,
                          "valore": float(Rm[x][0]), "ic_lo": lo, "ic_hi": hi, "seme": info["famos"]["seed"]})
        for out, new in zip((SP, CS, INV, CL), measures(Rm, "famos", met)):
            out += new
    EVID.mkdir(parents=True, exist_ok=True)
    for name, rows in (("spearman", S), ("famos", F), ("spread", SP), ("confronto_seeds", CS), ("inversions", INV),
                       ("rankings", CL)):
        pd.DataFrame(rows).to_csv(EVID / f"{name}.csv", index=False)
    pc.atomic_json(EVID / "controls.json", {**info, "n_boot": N_BOOT, "wall_s": time.time() - t0,
                                            "grid": {m: {c: {"params": p, "knob": k, "fonte": f}
                                                         for c, (p, k, f) in g.items()} for m, g in GRID.items()},
                                            **pc.stamp()})
    results()


# ------------------------------------------------------------------------------------------ results

def f3(r, lo, hi, sign=False) -> str:
    f = "{:+.3f}" if sign else "{:.3f}"
    return f"{f.format(r)} [{f.format(lo)}, {f.format(hi)}]"


def results() -> None:
    import pandas as pd
    S = pd.read_csv(EVID / "spearman.csv")
    F = pd.read_csv(EVID / "famos.csv")
    SP = pd.read_csv(EVID / "spread.csv")
    CS = pd.read_csv(EVID / "confronto_seeds.csv")
    INV = pd.read_csv(EVID / "inversions.csv")
    CL = pd.read_csv(EVID / "rankings.csv")
    ctrl = json.loads((EVID / "controls.json").read_text())
    G = groups_of()
    L = ["# Robustness to hyperparameters: pairwise alignment against the seed variability of ours", "",
         "Generated by `experiments/robustness_hyperparameters/ri.py` (rules in `RULES.md`, committed before the numbers; "
         "definitions in the docstring). DESCRIPTIVE reading. HIFI3D and FaceScape: Spearman with GT FR on the rows without "
         "crop of the landmark-noise subsample (8%, seed 20261013), one mask per view; FaMoS: rank-1 and mAP "
         f"on the 150 scans of `external_famos_id`. {N_BOOT} subject-level replicates, 95% percentile CI.", "",
         "## Grids", "", "| method | configuration | knob | source |", "|---|---|---|---|"]
    for m, g in GRID.items():
        for c, (_, k, f) in g.items():
            L.append(f"| {LABEL[m]} | {c} | {k} | {f} |")
    L += ["", "Rows: " + "; ".join(f"{v} {ctrl[v]['rows_mask']} / {ctrl[v]['rows_subsample_nocrop']} of the subsample "
                                    "without crop" for v in SYNTH) + "; FaMoS "
          f"{ctrl['famos']['scans']} scans, {ctrl['famos']['pairs']} pairs.", ""]
    for dom, mis, X, vc in [(v, "rho_fr", S[S["dominio"] == v], "rho") for v in SYNTH] + \
            [("famos", met, F[F["metrica"] == met], "valore") for met in ("rank1", "mAP")]:
        L += [f"## {dom}, {mis}", "", "| method | configuration | value [CI] |", "|---|---|---|"]
        for _, r in X.iterrows():
            L.append(f"| {r['label']} | {r['config']} | {f3(r[vc], r['ic_lo'], r['ic_hi'])} |")
        Y = SP[(SP["dominio"] == dom) & (SP["misura"] == mis)]
        L += ["", "Spread across configurations (best and worst chosen on the point: post hoc):", "",
              "| method | n | range [CI] | SD [CI] | best - worst [CI] | default - worst [CI] | "
              "best / worst |", "|---|---|---|---|---|---|---|"]
        for _, r in Y.iterrows():
            dp = f3(r["default_meno_worst"], r["dp_ic_lo"], r["dp_ic_hi"], True) \
                if pd.notna(r.get("default_meno_worst")) else "-"
            L.append(f"| {r['label']} | {r['n_config']} | {f3(r['range'], r['range_ic_lo'], r['range_ic_hi'])} | "
                     f"{f3(r['sd'], r['sd_ic_lo'], r['sd_ic_hi'])} | "
                     f"{f3(r['best_meno_worst'], r['mp_ic_lo'], r['mp_ic_hi'], True)} | {dp} | "
                     f"{r['best']} / {r['worst']} |")
        Y = CS[(CS["dominio"] == dom) & (CS["misura"] == mis)]
        L += ["", "Range of the method - gap between our seeds (same replicates):", "",
              "| method | our reading | gap between the seeds [CI] | range - gap [CI] | reading |",
              "|---|---|---|---|---|"]
        for _, r in Y.iterrows():
            L.append(f"| {LABEL[r['metodo']]} | {r['lettura_our']} | "
                     f"{f3(r['scarto_seeds'], r['scarto_seeds_ic_lo'], r['scarto_seeds_ic_hi'])} | "
                     f"{f3(r['differenza'], r['ic_lo'], r['ic_hi'], True)} | {r['lettura']} |")
        Y = INV[(INV["dominio"] == dom) & (INV["misura"] == mis)]
        L += ["", "Inversions (all combinations of configurations; CI = paired delta with CI excluding 0):", "",
              "| a | b | combinations | a better | b better | a better (CI) | b better (CI) | delta min / max |",
              "|---|---|---|---|---|---|---|---|"]
        for _, r in Y.iterrows():
            L.append(f"| {G[r['metodo_a']][0]} | {G[r['metodo_b']][0]} | {r['combinations']} | {r['a_better']} | "
                     f"{r['b_better']} | {r['a_better_ic']} | {r['b_better_ic']} | "
                     f"{r['delta_min']:+.3f} / {r['delta_max']:+.3f} |")
        Y = CL[(CL["dominio"] == dom) & (CL["misura"] == mis)]
        L += ["", "Rankings of the four methods (on the point, all combinations; * = default configurations and "
                  "s1234):", ""]
        for r_ in READ.values():
            Z = Y[Y["lettura_our"] == r_]
            if Z.empty:
                continue
            L.append(f"- ours {r_}: {int(Z['rankings_distinte'].iloc[0])} distinct rankings; " + "; ".join(
                f"{r['ranking']}{' *' if r['default_s1234'] else ''} ({r['fraction']:.0%})"
                for _, r in Z.head(4).iterrows()))
        L.append("")
    p = EVID / "results.md"
    tail = p.read_text().split(MARK, 1)[1] if p.exists() and MARK in p.read_text() else "\n"
    p.write_text("\n".join(L) + "\n" + MARK + tail)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("step", choices=("run", "merge", "check", "check-now-node", "check-nicp-node", "eval", "results"))
    p.add_argument("--view", default="", choices=("",) + VIEWS)
    p.add_argument("--method", default="", choices=("",) + METHODS)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--limit", type=int, default=0, help="run: timing pilot on N pairs / meshes A (<WORK>/pilot)")
    p.add_argument("--reverse", action="store_true", help="run: from the last parts (backup job)")
    a = p.parse_args()
    if a.step == "run":
        run(a.view, a.method, a.workers, a.limit, a.reverse)
    elif a.step == "merge":
        merge(a.view, a.method)
    elif a.step == "check":
        check(a.view)
    elif a.step == "check-now-node":
        check_now_node(a.view, a.workers)
    elif a.step == "check-nicp-node":
        check_nicp_node(a.view, a.workers)
    elif a.step == "eval":
        evaluate(a.workers)
    else:
        results()


if __name__ == "__main__":
    main()
