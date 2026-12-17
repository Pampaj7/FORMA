"""Parametric competitors (fit of a 3DMM and identity distance) and varifold distance in mm: library.

Protocol: ``experiments/runs/evidence/baselines_param/PROTOCOL.md`` (written before the numbers). Infrastructure of
``experiments/baselines_mm`` imported, not copied: views, mm in the canonical frame (``blmm.to_mm``), working unit L_d
(``blmm.params``), per-mesh seeds (``blmm.mesh_seed``), enrolment by similarity ICP + faceBench NICP
(``ir_simicp.similarity_icp``, ``facebench.nonrigid_icp_align``, like ``blmm.enroll``), ``view_root``.

Models (``v3_work/mm/loaders.py``, face region, identity bases at +1 sigma: the prior is N(0, 1)):
  - ``gnm``: GNM Head v3.0 (Apache-2.0), hockey_mask, 170 identities, expression pool of 350 (lower part of the
    face and eyes). It is among the training generators (C3F: BFM, GNM, ICT): SEEN PRIOR.
  - ``flame2023``: FLAME 2023 Open (CC BY 4.0), face mask, 300 identities, 100 expressions, plus the jaw
    pitch (LBS with joint 2, pose correctives, joint regressed from the shape). NOT seen prior.

Per (view, model):
  1. region (``region``): the vertices of the model region that fall INSIDE the surface of the domain. For each
     reference mesh (view with 6 topologies: the vertex-by-vertex mean of the originals of the 100 NOT
     evaluated template subjects, ``blmm.template_subjects``; FaMoS: the 15 gallery scans) the model mean,
     in the canonical frame (``frames.json``), is brought onto the reference with barycentres + rigid ICP (infinite threshold,
     then 10 mm); a vertex votes yes if the nearest vertex of the reference is closer than ``REGION_DIST_MM`` and
     is neither on the border nor one ring from the border. The vertices with vote >= ``REGION_VOTE`` are kept, then the triangles
     with all three vertices kept and the largest connected component.
  2. enrolment (``enroll_model``): template = mean of the model on the region (at most 4096 vertices ``rng(0)``,
     like ``blmm.build_template``), in the working units of the ``mm`` mode (centred, / L_d); 4096 points of the mesh
     with seed ``blmm.mesh_seed``; similarity ICP + NICP of the template onto the mesh; output x L_d = the vertices of the
     template registered onto the mesh, in mm.
  3. regression (``fit_points``): MAP with isotropic noise ``SIGMA_NOISE_MM`` and prior N(0, 1) on identity and
     expression (expression free also on the neutral views), alternated with the rigid alignment (Umeyama without scale):
     min sum_v ||R x_v(c, theta) + t - y_v||^2 + SIGMA^2 ||c||^2. No per-mesh scale: the size stays
     in the identity. FLAME: theta (pitch, rad) in ``JAW_BOUNDS`` by scalar search with c solved in closed form.
  4. failure: exception, non-finite values or final RMS > ``FAIL_RMS_MM`` -> NaN coefficients (rows excluded).

Distances: ``coef`` = ||beta_i - beta_j|| (Euclidean on the coefficients at +1 sigma, i.e. scaled by eigenvalue);
``fr`` / ``sr`` = on the reconstructed identity meshes mu + B beta (expression and jaw at zero) on the region, in
mm, area weights of mu: weighted least-squares rigid alignment towards mu, sqrt(sum_v w_v ||a_i - a_j||^2 / sum w) (FR);
SR = the same after scaling to the centroid size of mu around the barycentre (like ``cgt.Canon.shape_S``).

Varifold (``varifold_measure``): the kernel of ``v2_work/phase0/measure_distances.py`` in the blockwise version of
``experiments/baselines/geometric_kernel.py`` (Gaussian on the centroids x (n_i . n_j)^2, sum over ``VARIFOLD_SIGMAS_MM``),
measure in mm (``blmm.to_mm``) centred on the area-weighted barycentre, no per-mesh rotation nor scale, areas
divided by the total area (unit mass), quantized on a grid of side ``VARIFOLD_CELL_MM``
(``geometric_matrix.quantize_measure``, deterministic).

New domain (e.g. Ava-256): ``register_spec(<json>)`` (``--spec`` of bp_fit.py, bp_fit_e1.py, bp_e2.py crop), see
``blmm.register_spec``; no other modification: region, enrolment, regression and variants are those above.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
EXPERIMENTS_DIR = THIS_DIR.parent
REPO_ROOT = EXPERIMENTS_DIR.parent
for _p in (EXPERIMENTS_DIR / "baselines_mm", REPO_ROOT, REPO_ROOT / "v2_work" / "genflame", REPO_ROOT / "v2_work" / "genict"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import blmm  # noqa: E402  (puts faceBench, zs3dmm, indomain on sys.path)

OUT_ROOT = EXPERIMENTS_DIR / "runs" / "evidence" / "baselines_param"
VIEWS = ("hifi3d", "facescape", "faceverse", "faceverse_neutral", "famos")
TOPOLOGIES = ("original", "remesh", "noisy", "down8k", "up60k")   # without crop: the rows of fact_paired
# name -> (loader of v3_work/mm, entry of frames.json, prior seen in training, articulated jaw)
MODELS = {"gnm": ("gnm", "gnm", True, False), "flame2023": ("flame2023", "flame", False, True)}
N_POINTS = blmm.N_POINTS                 # 4096: template and sample of the mesh, like blmm
SIGMA_NOISE_MM = 1.0                     # regression noise: lambda = SIGMA^2 with the prior N(0, 1)
FIT_ITERS, FIT_TOL_MM = 30, 1e-4         # alternation rigid / coefficients, stop on the variation of the RMS
JAW_BOUNDS = (-0.1, 0.6)                 # FLAME jaw pitch (rad), joint 2, native x axis
FAIL_RMS_MM = 5.0                        # final RMS beyond which the fit has failed
REGION_DIST_MM, REGION_VOTE = 10.0, 0.5
VARIFOLD_SIGMAS_MM = (10.0, 20.0, 40.0)
VARIFOLD_CELL_MM = 2.5                   # a quarter of the smallest sigma (geometric_matrix.calibrate_cell)
FLAME_JAW = 2                            # index of the joint in the FLAME kintree (root, neck, jaw, eyes)
# amendment 1 (PROTOCOL_amendment_1.md, POST HOC): variants A (``va``) and B (``vb``), surface error
NEUTRAL_VIEWS = ("hifi3d", "facescape", "faceverse_neutral", "famos")   # A: no expression, jaw at 0
VARIANTS = ("va", "vb")
LOOP_INNER = 5                           # inner rounds (rigid / coefficients) per outer iteration of B
LOOP_MIN_KEPT = 0.25                     # minimum fraction of correspondences kept per direction (B)
LOOP_GRID = {"sigma": (0.5, 1.0, 2.0), "tau": (2.0, 5.0, 10.0), "iters": (5, 10)}   # pilot (sect. 2)
PILOT_VIEWS, PILOT_SUBJECTS = ("hifi3d", "facescape", "faceverse", "faceverse_neutral"), 10
# {sigma, tau, iters} of B frozen by the pilot (jobs <job>, <job>; sect. 8 of the amendment, before the evaluated views)
LOOP = {"gnm": {"sigma": 2.0, "tau": 10.0, "iters": 5}, "flame2023": {"sigma": 2.0, "tau": 5.0, "iters": 5}}
# amendment 2 (PROTOCOL_amendment_2.md, POST HOC): crop, composition shape B + size B, sensitivity to sigma
CROP_VIEWS = ("hifi3d", "facescape", "faceverse", "faceverse_neutral")   # views with the crop topology (not FaMoS)
SENS_GRID = {"sigma": (4.0, 8.0), "tau": LOOP_GRID["tau"], "iters": LOOP_GRID["iters"]}   # pilot of sect. 4


# ------------------------------------------------------------------------------------------ models

def load_model(name: str) -> dict:
    """The model ``name`` in mm, native frame: ``mu`` (n, 3), ``B`` (n, 3, k), ``E`` (n, 3, e) (only the pool),
    ``F``, ``k_id``, ``expr_scale`` (declared sigma of the expression coefficients, ``loaders.EXPR_SCALE``: used
    only by amendment 1); FLAME also ``jaw`` (weights, correctives, joint linear in the coefficients)."""
    from v3_work.mm import loaders
    loader, _, seen, jaw = MODELS[name]
    m = loaders.LOADERS[loader](loader)
    u = float(m.frame.mm_per_unit)
    pool = np.asarray(m.expr.pool, dtype=np.int64)
    out = {"name": name, "mu": m.mean * u, "B": m.id_basis * u, "E": m.expr.basis[:, :, pool] * u,
           "F": np.asarray(m.faces, dtype=np.int64), "k_id": int(m.id_basis.shape[2]), "seen": seen,
           "file": str(loaders.model_path(loader)), "region": m.region, "expr_scale": float(m.expr.scale)}
    if jaw:
        out["jaw"] = flame_jaw(loaders.model_path(loader), np.asarray(m.region_vertices), u, out)
    return out


def flame_jaw(path: Path, used: np.ndarray, u: float, m: dict) -> dict:
    """FLAME jaw data on the region: skinning weight of joint 2, pose correctives of the 9 values of
    (R_jaw - I) (positions 9..17 of the pose vector: joints 1..4), joint = j0 + Jc c (J_regressor on the whole head,
    linear in [identity, expression])."""
    import scipy.sparse as sp
    from flame_model import _dechumpy, _Unpickler
    with open(path, "rb") as fh:
        raw = _Unpickler(fh, encoding="latin1").load()
    vt = _dechumpy(raw["v_template"]).astype(np.float64) * u
    sd = _dechumpy(raw["shapedirs"]).astype(np.float64) * u
    if np.abs(vt[used] - m["mu"]).max() > 1e-6 or np.abs(sd[used, :, :m["k_id"]] - m["B"]).max() > 1e-6:
        raise ValueError(f"{path.name}: mean or bases different from those of the loader")
    Jr = raw["J_regressor"]
    Jr = Jr.toarray() if sp.issparse(Jr) else np.asarray(_dechumpy(Jr), dtype=np.float64)
    kin = _dechumpy(raw["kintree_table"])
    if int(kin[0, FLAME_JAW]) != 1:
        raise ValueError(f"unexpected kintree: {kin.tolist()}")
    r = Jr[FLAME_JAW]
    C_full = np.concatenate([sd[:, :, :m["k_id"]], sd[:, :, 300:400]], axis=2)       # (5023, 3, 400)
    pd = _dechumpy(raw["posedirs"]).astype(np.float64)[used] * u                     # (n, 3, 36)
    return {"w": _dechumpy(raw["weights"]).astype(np.float64)[used, FLAME_JAW], "P": pd[:, :, 9:18],
            "j0": r @ vt, "Jc": np.einsum("v,vdk->dk", r, C_full)}


def rot_x(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def place_canonical(name: str, X: np.ndarray) -> np.ndarray:
    """Points of the model (mm, native frame) in the canonical frame of E12: R_d x + t_d (u_d already applied)."""
    f = json.loads(blmm.FRAMES_JSON.read_text())["domains"][MODELS[name][1]]
    return X @ np.asarray(f["R"]).T + np.asarray(f["t"])


# ------------------------------------------------------------------------------------------ region

def boundary_ring(F: np.ndarray, n: int) -> np.ndarray:
    """Border vertices (edges with a single triangle) and their first ring."""
    E = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    e, c = np.unique(E, axis=0, return_counts=True)
    b = np.zeros(n, dtype=bool)
    b[e[c == 1].ravel()] = True
    ring = b.copy()
    hit = b[E[:, 0]] | b[E[:, 1]]
    ring[E[hit].ravel()] = True
    return ring


def rigid_icp(source: np.ndarray, target: np.ndarray, threshold: float, init: np.ndarray) -> np.ndarray:
    """4x4 transformation of the open3d point-to-point rigid ICP (without scale)."""
    import open3d as o3d
    src = o3d.geometry.PointCloud()
    src.points = o3d.utility.Vector3dVector(source)
    tgt = o3d.geometry.PointCloud()
    tgt.points = o3d.utility.Vector3dVector(target)
    return np.asarray(o3d.pipelines.registration.registration_icp(
        src, tgt, threshold, init, o3d.pipelines.registration.TransformationEstimationPointToPoint()).transformation)


def references(view: str) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Reference meshes of the region, in mm in the canonical frame: (name, V, F)."""
    if view == "famos":
        rows = [r for r in blmm.famos_manifest() if r["kind"] == "scan" and r["role"] == "gallery"]
        out = []
        for r in rows:
            V, F = blmm.load_raw(blmm.VIEWS["famos"]["dir"] / f"{r['name']}.npz")
            out.append((r["name"], blmm.to_mm("famos", V, r["name"]), F))
        return out
    Vs, F = [], None
    for s in blmm.template_subjects(view):
        V, F = blmm.load_raw(blmm.mesh_path(view, s, "original", template=True))
        Vs.append(blmm.to_mm(view, V))
    return [(f"mean of {len(Vs)} template originals", np.mean(np.stack(Vs), axis=0), F)]


def region(view: str, m: dict, refs: list | None = None) -> dict:
    """Vertices of the model region inside the domain (indices in the model region), votes, diagnostics.
    ``refs``: references (name, V, F) in mm in the canonical frame, if not those of ``references(view)`` (amendment 2:
    the synthetic held-out originals)."""
    import mesh_ops as mo
    from scipy.spatial import cKDTree
    M = place_canonical(m["name"], m["mu"])
    refs = references(view) if refs is None else refs
    votes = np.zeros(len(M))
    diag = []
    for name, V, F in refs:
        T = np.eye(4)
        T[:3, 3] = V.mean(0) - M.mean(0)
        T = rigid_icp(M, V, 1000.0, T)
        T = rigid_icp(M, V, REGION_DIST_MM, T)
        A = M @ T[:3, :3].T + T[:3, 3]
        d, i = cKDTree(V).query(A)
        ok = (d < REGION_DIST_MM) & ~boundary_ring(F, len(V))[i]
        votes += ok
        diag.append({"reference": name, "kept": float(ok.mean()), "median_mm": float(np.median(d[ok]))})
    keep = votes >= REGION_VOTE * len(refs)
    Fk = mo.largest_component(m["F"][keep[m["F"]].all(axis=1)])
    used = np.unique(Fk)
    return {"vertices": used, "votes": votes, "n_refs": len(refs), "diag": diag}


# --------------------------------------------------------------------------------------- enrolment

def compact_faces(F: np.ndarray, used: np.ndarray, n: int) -> np.ndarray:
    remap = -np.ones(n, dtype=np.int64)
    remap[used] = np.arange(len(used))
    Fr = remap[F]
    return Fr[(Fr >= 0).all(axis=1)]


def context(view: str, name: str, reg_vertices: np.ndarray, prm: dict | None = None) -> dict:
    """Everything needed for the fit of a (view, model): working template, bases on the vertices of the sample and
    of the region, area weights of mu, jaw."""
    m = load_model(name)
    prm = prm or blmm.params()
    L = float(prm["domains"][blmm.VIEWS[view]["domain"]]["L"])
    used = np.asarray(reg_vertices, dtype=np.int64)
    sub = np.arange(len(used)) if len(used) <= N_POINTS else \
        np.sort(np.random.default_rng(0).choice(len(used), N_POINTS, replace=False))
    vs = used[sub]                                   # vertices of the model of the template
    C = np.concatenate([m["B"], m["E"]], axis=2)     # (n, 3, K): [identity, expression]
    T = m["mu"][vs]
    ctx = {"view": view, "model": name, "L": L, "used": used, "sub": sub, "k_id": m["k_id"],
           "T_work": (T - T.mean(0)) / L, "mu_s": m["mu"][vs], "C_s": C[vs], "mu_r": m["mu"][used],
           "B_r": m["B"][used], "F_r": compact_faces(m["F"], used, len(m["mu"])), "file": m["file"]}
    ctx["w_r"] = blmm.vertex_areas(ctx["mu_r"], ctx["F_r"])
    Cs = ctx["C_s"].reshape(-1, C.shape[2])
    ctx["CtC"] = Cs.T @ Cs
    # amendment 1: full basis on the region, border of the region, declared sigma of the expression
    ctx.update(C_r=C[used], expr_scale=m["expr_scale"], bnd_r=boundary_vertices(ctx["F_r"], len(used)))
    if "jaw" in m:
        j = m["jaw"]
        ctx["jaw"] = {"w": j["w"][vs], "P": j["P"][vs], "j0": j["j0"], "Jc": j["Jc"]}
        ctx["jaw_r"] = {"w": j["w"][used], "P": j["P"][used], "j0": j["j0"], "Jc": j["Jc"]}
    return ctx


def enroll_model(X: np.ndarray, seed: int, ctx: dict) -> tuple[np.ndarray, float]:
    """(template vertices registered onto the mesh, mm; mean distance from the sample of the mesh, mm)."""
    import facebench as fb
    import ir_simicp
    import run_facebench_remesh as rfr
    from scipy.spatial import cKDTree
    Xs = rfr.sample_pts(X, N_POINTS, seed)
    T_nicp = np.asarray(fb.nonrigid_icp_align(ir_simicp.similarity_icp(ctx["T_work"], Xs), Xs), dtype=np.float64)
    return T_nicp * ctx["L"], float(cKDTree(Xs).query(T_nicp)[0].mean() * ctx["L"])


# --------------------------------------------------------------------------------------- regression

def rigid_fit(X: np.ndarray, Y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(R, t) with R x + t ~ y in least squares (Umeyama without scale)."""
    mx, my = X.mean(0), Y.mean(0)
    U, _, Vt = np.linalg.svd((Y - my).T @ (X - mx))
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    return R, my - R @ mx


def jaw_system(ctx: dict, theta: float) -> tuple[np.ndarray, np.ndarray]:
    """(A (3m, K), b (3m,)) with x(c) = A c + b: LBS of the jaw joint only rotated by ``theta``,
    x_v = (I + w_v Q)(mu_v + C_v c + P_v q) - w_v Q (j0 + Jc c), Q = R - I, q = Q as a row."""
    j = ctx["jaw"]
    Q = rot_x(theta) - np.eye(3)
    p = j["P"] @ Q.ravel()                                                   # (m, 3)
    C = ctx["C_s"]
    WQ = j["w"][:, None, None] * Q[None]                                     # (m, 3, 3)
    A = C + np.einsum("vab,vbk->vak", WQ, C) - np.einsum("vab,bk->vak", WQ, j["Jc"])
    base = ctx["mu_s"] + p
    b = base + np.einsum("vab,vb->va", WQ, base) - WQ @ j["j0"]
    return A.reshape(-1, C.shape[2]), b.ravel()


def solve_coef(A: np.ndarray, b: np.ndarray, y: np.ndarray, AtA: np.ndarray | None = None) -> tuple[np.ndarray, float]:
    """MAP: argmin ||A c + b - y||^2 + SIGMA^2 ||c||^2, and the value of the objective."""
    AtA = A.T @ A if AtA is None else AtA
    c = np.linalg.solve(AtA + SIGMA_NOISE_MM ** 2 * np.eye(len(AtA)), A.T @ (y - b))
    r = A @ c + b - y
    return c, float(r @ r + SIGMA_NOISE_MM ** 2 * c @ c)


def fit_points(Y: np.ndarray, ctx: dict) -> dict:
    """Alternating regression (rigid, coefficients, jaw) of the registered vertices ``Y`` (m, 3) in mm."""
    from scipy.optimize import minimize_scalar
    K = ctx["C_s"].shape[2]
    A0, b0 = ctx["C_s"].reshape(-1, K), ctx["mu_s"].ravel()
    c, theta, prev = np.zeros(K), 0.0, np.inf
    X = ctx["mu_s"]
    for it in range(1, FIT_ITERS + 1):
        R, t = rigid_fit(X, Y)
        y = ((Y - t) @ R).ravel()                                            # Y in the frame of the model
        if "jaw" in ctx:
            def obj(th):
                return solve_coef(*jaw_system(ctx, th), y)[1]
            theta = float(minimize_scalar(obj, bounds=JAW_BOUNDS, method="bounded", options={"xatol": 1e-4}).x)
            A, b = jaw_system(ctx, theta)
            c, _ = solve_coef(A, b, y)
        else:
            A, b = A0, b0
            c, _ = solve_coef(A, b, y, ctx["CtC"])
        X = (A @ c + b).reshape(-1, 3)
        rms = float(np.sqrt((((X @ R.T + t) - Y) ** 2).sum(1).mean()))
        if abs(prev - rms) < FIT_TOL_MM:
            break
        prev = rms
    R, t = rigid_fit(X, Y)
    rms = float(np.sqrt((((X @ R.T + t) - Y) ** 2).sum(1).mean()))
    return {"beta": c[:ctx["k_id"]], "psi": c[ctx["k_id"]:], "theta": theta, "R": R, "t": t, "rms": rms,
            "iters": it}


# ------------------------------------------------------------------------------------------ distances

def identity_meshes(beta: np.ndarray, ctx: dict) -> np.ndarray:
    """(n, nr, 3) identity meshes mu + B beta on the region, mm (NaN rows stay NaN)."""
    return ctx["mu_r"][None] + np.einsum("vdk,nk->nvd", ctx["B_r"], beta)


def weighted_rigid_to(X: np.ndarray, Y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """X (n, v, 3) brought onto Y (v, 3) with the weighted rigid alignment (``cgt.rigid_fit``, weights w)."""
    wn = w / w.sum()
    my = wn @ Y
    out = np.full_like(X, np.nan)
    for k, x in enumerate(X):
        if not np.isfinite(x).all():
            continue
        mx = wn @ x
        U, _, Vt = np.linalg.svd((wn[:, None] * (Y - my)).T @ (x - mx))
        D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
        out[k] = (x - mx) @ (U @ D @ Vt).T + my
    return out


def mesh_distances(beta: np.ndarray, ctx: dict) -> dict:
    """{coef, fr, sr}: matrices (n, n) between the meshes of the coefficients ``beta`` (n, k); NaN where the fit failed."""
    w = ctx["w_r"]
    a = weighted_rigid_to(identity_meshes(beta, ctx), ctx["mu_r"], w)
    m = (w / w.sum()) @ ctx["mu_r"]

    def cs(X):
        return np.sqrt(np.einsum("v,nv->n", w / w.sum(), ((X - m) ** 2).sum(-1)))

    s = m + (a - m) * (cs(ctx["mu_r"][None])[0] / cs(a))[:, None, None]

    def euclid(X):
        S = (np.sqrt(w)[None, :, None] * X).reshape(len(X), -1)
        G = (S ** 2).sum(1)[:, None] + (S ** 2).sum(1)[None, :] - 2.0 * S @ S.T
        D = np.sqrt(np.clip(G, 0.0, None) / w.sum())
        np.fill_diagonal(D, 0.0)
        return 0.5 * (D + D.T)

    b = np.asarray(beta, dtype=np.float64)
    Gb = (b ** 2).sum(1)[:, None] + (b ** 2).sum(1)[None, :] - 2.0 * b @ b.T
    coef = np.sqrt(np.clip(Gb, 0.0, None))
    np.fill_diagonal(coef, 0.0)
    return {"coef": 0.5 * (coef + coef.T), "fr": euclid(a), "sr": euclid(s)}


def identity_sizes(beta: np.ndarray, ctx: dict) -> np.ndarray:
    """(n,) centroid size (mm) of the identity meshes mu + B beta on the region, area weights of mu around the
    weighted barycentre: the S by which SR scales every mesh in ``mesh_distances`` (NaN where the fit failed)."""
    wn = ctx["w_r"] / ctx["w_r"].sum()
    X = identity_meshes(np.atleast_2d(beta), ctx)
    c = np.einsum("v,nvd->nd", wn, X)
    return np.sqrt(np.einsum("v,nv->n", wn, ((X - c[:, None]) ** 2).sum(-1)))


def composition(S: np.ndarray, D_sr: np.ndarray, ctx: dict, k: float) -> np.ndarray:
    """Amendment 2, sect. 2: d_F = sqrt((S_i - S_j)^2 + S_i S_j (k d_P)^2), d_P = SR / S(mu) (dimensionless)."""
    dP = D_sr / identity_sizes(np.zeros((1, ctx["B_r"].shape[2])), ctx)[0]
    return np.sqrt((S[:, None] - S[None, :]) ** 2 + S[:, None] * S[None, :] * (k * dP) ** 2)


# --------------------------------------------------------------------- amendment 1 (post hoc)

def boundary_vertices(F: np.ndarray, n: int) -> np.ndarray:
    """Mask of the border vertices (edges with a single triangle)."""
    E = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    e, c = np.unique(E, axis=0, return_counts=True)
    b = np.zeros(n, dtype=bool)
    b[e[c == 1].ravel()] = True
    return b


def n_coef(ctx: dict, free_expr: bool) -> int:
    """Solved coefficients: identity only (A on the neutral views) or [identity, expression]."""
    return ctx["C_r"].shape[2] if free_expr else ctx["k_id"]


def region_system(ctx: dict, theta: float, k: int, idx: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(A (n, 3, k), b (n, 3)) with x = A c + b on the vertices ``idx`` of the region (all if None), first k
    coefficients; FLAME: the jaw LBS of ``jaw_system`` at ``theta`` (theta = 0: A = C, b = mu)."""
    sel = slice(None) if idx is None else idx
    C, mu = ctx["C_r"][sel, :, :k], ctx["mu_r"][sel]
    if "jaw_r" not in ctx or theta == 0.0:
        return C, mu
    j = ctx["jaw_r"]
    Q = rot_x(theta) - np.eye(3)
    WQ = j["w"][sel][:, None, None] * Q[None]
    A = C + np.einsum("vab,vbk->vak", WQ, C) - np.einsum("vab,bk->vak", WQ, j["Jc"][:, :k])
    base = mu + j["P"][sel] @ Q.ravel()
    return A, base + np.einsum("vab,vb->va", WQ, base) - WQ @ j["j0"]


def prior_diag(ctx: dict, k: int, sigma: float) -> np.ndarray:
    """sigma^2 (||beta||^2 + ||psi / s||^2): s = declared sigma of the expression (``loaders.EXPR_SCALE``)."""
    return sigma ** 2 * np.r_[np.ones(ctx["k_id"]), np.full(k - ctx["k_id"], ctx["expr_scale"] ** -2.0)]


def weighted_rigid(X: np.ndarray, Y: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(R, t) with R x + t ~ y in weighted least squares (Umeyama without scale; w = 1 gives ``rigid_fit``)."""
    wn = w / w.sum()
    mx, my = wn @ X, wn @ Y
    U, _, Vt = np.linalg.svd((wn[:, None] * (Y - my)).T @ (X - mx))
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    return R, my - R @ mx


def fit_corr(S, Y: np.ndarray, w: np.ndarray, ctx: dict, k: int, sigma: float, jaw_free: bool,
             c0: np.ndarray | None = None, theta0: float = 0.0, iters: int = FIT_ITERS) -> dict:
    """Alternating regression (weighted rigid, MAP coefficients, jaw if ``jaw_free``) on the correspondences
    S x(c) ~ Y: S (m, n_r) sparse (one-hot or barycentric rows on the vertices of the region), Y (m, 3) mm, weights w.
    min sum_i w_i ||R S_i x(c, theta) + t - y_i||^2 + c' diag(``prior_diag``) c; stop like ``fit_points``."""
    import scipy.sparse as sp
    from scipy.optimize import minimize_scalar
    S = sp.csr_matrix(S)
    nz = np.unique(S.indices)                        # only the touched vertices enter the system
    S = S[:, nz]
    G = (S.T @ sp.diags(w) @ S).tocsr()
    lam = prior_diag(ctx, k, sigma)
    c = np.zeros(k) if c0 is None else np.asarray(c0, dtype=np.float64)[:k].copy()
    theta = float(theta0) if jaw_free else 0.0
    cache = {}

    def system(th):
        if th not in cache:
            A, b = region_system(ctx, th, k, nz)
            GA = (G @ A.reshape(len(nz), -1)).reshape(A.shape)
            cache.clear()
            cache[th] = (A, b, A.reshape(-1, k).T @ GA.reshape(-1, k) + np.diag(lam), G @ b)
        return cache[th]

    def solve(th, y):
        A, b, H, Gb = system(th)
        cc = np.linalg.solve(H, A.reshape(-1, k).T @ (S.T @ (w[:, None] * y) - Gb).ravel())
        r = S @ (A @ cc + b) - y
        return cc, float(w @ (r * r).sum(1) + cc @ (lam * cc))

    def points(cc, th):
        A, b = system(th)[:2]
        return S @ (A @ cc + b)

    X, prev = points(c, theta), np.inf
    it = 0
    for it in range(1, iters + 1):
        R, t = weighted_rigid(X, Y, w)
        y = (Y - t) @ R                                                      # Y in the frame of the model
        if jaw_free:
            theta = float(minimize_scalar(lambda th: solve(th, y)[1], bounds=JAW_BOUNDS, method="bounded",
                                          options={"xatol": 1e-4}).x)
        c, _ = solve(theta, y)
        X = points(c, theta)
        rms = float(np.sqrt(w @ (((X @ R.T + t) - Y) ** 2).sum(1) / w.sum()))
        if abs(prev - rms) < FIT_TOL_MM:
            break
        prev = rms
    R, t = weighted_rigid(X, Y, w)
    rms = float(np.sqrt(w @ (((X @ R.T + t) - Y) ** 2).sum(1) / w.sum()))
    return {"c": c, "beta": c[:ctx["k_id"]], "psi": c[ctx["k_id"]:], "theta": theta, "R": R, "t": t, "rms": rms,
            "iters": it}


def fit_registered(Y: np.ndarray, ctx: dict, free_expr: bool, sigma: float = SIGMA_NOISE_MM) -> dict:
    """Variant A on the points registered by the NICP (row v = vertex ``sub[v]`` of the template, weight 1): ``fit_points``
    with psi = 0 and jaw at 0 if ``free_expr`` is false, with the declared expression prior otherwise."""
    import scipy.sparse as sp
    m, n = len(ctx["sub"]), len(ctx["used"])
    S = sp.csr_matrix((np.ones(m), (np.arange(m), ctx["sub"])), shape=(m, n))
    return fit_corr(S, Y, np.ones(m), ctx, n_coef(ctx, free_expr), sigma, free_expr and "jaw_r" in ctx)


class Surface:
    """Nearest point on a triangulated mesh (open3d RaycastingScene, float32): (points, triangles, (u, v)) with
    p = (1 - u - v) V[F0] + u V[F1] + v V[F2]."""

    def __init__(self, V: np.ndarray, F: np.ndarray):
        import open3d as o3d
        self.F = np.asarray(F, dtype=np.int64)
        self.scene = o3d.t.geometry.RaycastingScene()
        self.scene.add_triangles(o3d.core.Tensor(np.asarray(V, dtype=np.float32)),
                                 o3d.core.Tensor(self.F.astype(np.uint32)))

    def closest(self, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        import open3d as o3d
        a = self.scene.compute_closest_points(o3d.core.Tensor(np.asarray(Q, dtype=np.float32)))
        return (a["points"].numpy().astype(np.float64), a["primitive_ids"].numpy().astype(np.int64),
                a["primitive_uvs"].numpy().astype(np.float64))


def posed_model(c: np.ndarray, theta: float, R: np.ndarray, t: np.ndarray, ctx: dict) -> np.ndarray:
    """(n_r, 3) mesh of the model posed as fitted, on all the vertices of the region (mm, working frame)."""
    A, b = region_system(ctx, float(theta) if np.isfinite(theta) else 0.0, len(c))
    return (A @ c + b) @ R.T + t


def surface_error(Vin: np.ndarray, Fin: np.ndarray, Xs: np.ndarray, M: np.ndarray, ctx: dict,
                  surf_in: "Surface | None" = None) -> np.ndarray:
    """Sect. 3: [median, p95 of the union, median M -> input, median input -> M, fraction input -> M
    kept] in mm. M -> input: all the vertices of the region; input -> M: the points ``Xs`` whose nearest
    point on M does not fall on a triangle touching the border of the region."""
    surf_in = surf_in or Surface(Vin, Fin)
    d1 = np.linalg.norm(surf_in.closest(M)[0] - M, axis=1)
    p, tri, _ = Surface(M, ctx["F_r"]).closest(Xs)
    keep = ~ctx["bnd_r"][ctx["F_r"][tri]].any(1)
    d2 = np.linalg.norm(p - Xs, axis=1)[keep]
    u = np.concatenate([d1, d2])
    return np.array([np.median(u), np.percentile(u, 95), np.median(d1),
                     np.median(d2) if len(d2) else np.nan, keep.mean()])


def loop_correspondences(Vin_bnd: np.ndarray, surf_in: Surface, Xs: np.ndarray, M: np.ndarray, ctx: dict,
                         tau: float):
    """Correspondences of variant B: (sparse S (m, n_r), Y (m, 3), w (m,), kept fractions (2,))."""
    import scipy.sparse as sp
    sub, n, N = ctx["sub"], len(ctx["used"]), len(ctx["sub"])
    p, tri, _ = surf_in.closest(M[sub])                                       # model -> input
    k1 = (np.linalg.norm(p - M[sub], axis=1) <= tau) & ~Vin_bnd[surf_in.F[tri]].any(1)
    q, tri2, uv = Surface(M, ctx["F_r"]).closest(Xs)                          # input -> model
    k2 = (np.linalg.norm(q - Xs, axis=1) <= tau) & ~ctx["bnd_r"][ctx["F_r"][tri2]].any(1)
    n1, n2 = int(k1.sum()), int(k2.sum())
    frac = np.array([n1 / N, n2 / len(Xs)])
    if n1 == 0 or n2 == 0:
        return None, None, None, frac
    bary = np.c_[1.0 - uv[k2].sum(1), uv[k2]]
    rows = np.r_[np.arange(n1), np.repeat(n1 + np.arange(n2), 3)]
    cols = np.r_[sub[k1], ctx["F_r"][tri2[k2]].ravel()]
    vals = np.r_[np.ones(n1), bary.ravel()]
    S = sp.csr_matrix((vals, (rows, cols)), shape=(n1 + n2, n))
    w = np.r_[np.full(n1, 0.5 * N / n1), np.full(n2, 0.5 * N / n2)]
    return S, np.r_[p[k1], Xs[k2]], w, frac


def fit_loop(Vin: np.ndarray, Fin: np.ndarray, Xs: np.ndarray, f0: dict, ctx: dict, free_expr: bool,
             sigma: float, tau: float, iters: int, record: tuple = ()) -> dict:
    """Variant B: ``iters`` outer iterations (point-to-surface correspondences in both directions on the current
    model, then ``fit_corr`` with at most ``LOOP_INNER`` rounds) starting from the fit ``f0`` (variant A). ``record``:
    iterations whose state to keep (pilot). Output: the final state (+ ``kept``, ``states``)."""
    k = n_coef(ctx, free_expr)
    jaw = free_expr and "jaw_r" in ctx
    surf_in = Surface(Vin, Fin)
    bnd = boundary_vertices(np.asarray(Fin, dtype=np.int64), len(Vin))
    f = {**f0, "c": np.r_[f0["beta"], f0["psi"]][:k]}
    states = {}
    frac = np.full(2, np.nan)
    for it in range(1, iters + 1):
        M = posed_model(f["c"], f["theta"], f["R"], f["t"], ctx)
        S, Y, w, frac = loop_correspondences(bnd, surf_in, Xs, M, ctx, tau)
        if S is None:
            raise ValueError(f"no correspondence kept (fractions {frac})")
        f = fit_corr(S, Y, w, ctx, k, sigma, jaw, f["c"], f["theta"], LOOP_INNER)
        f["kept"] = frac
        if it in record:
            states[it] = {key: (v.copy() if isinstance(v, np.ndarray) else v) for key, v in f.items()}
    f["states"] = states
    return f


# ------------------------------------------------------------------------------------------ varifold

def varifold_measure(view: str, path: Path) -> dict:
    """Varifold measure of a mesh in mm: centroids (centred on the area-weighted barycentre), normals, areas / total
    area; quantized on ``VARIFOLD_CELL_MM`` (``geometric_matrix.quantize_measure``)."""
    import torch
    sys.path.insert(0, str(EXPERIMENTS_DIR / "baselines"))
    from geometric_matrix import quantize_measure
    V, F = blmm.load_raw(path)
    V = blmm.to_mm(view, V, Path(path).stem)
    t = V[F]
    cr = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    nrm = np.linalg.norm(cr, axis=1)
    ok = nrm > 0
    c, n, a = t[ok].mean(1), cr[ok] / nrm[ok, None], 0.5 * nrm[ok]
    c = c - (a[:, None] * c).sum(0) / a.sum()
    f = lambda x: torch.as_tensor(x, dtype=torch.float32)  # noqa: E731
    return quantize_measure({"centroids": f(c), "normals": f(n), "areas": f(a / a.sum()), "_cache": {}},
                            VARIFOLD_CELL_MM)


# ----------------------------------------------------------------------------------------- mesh

def meshes(view: str) -> list[tuple[str, str, Path]]:
    """(subject, topology, path) of the meshes to enrol: 100 subjects x 5 topologies without crop; FaMoS: the 15
    gallery scans (subject = view_id, topology = ``scan_gallery``)."""
    if view == "famos":
        return [(r["view_id"], "scan_gallery", blmm.VIEWS["famos"]["dir"] / f"{r['name']}.npz")
                for r in blmm.famos_manifest() if r["kind"] == "scan" and r["role"] == "gallery"]
    return [(s, t, blmm.mesh_path(view, s, t)) for s in blmm.subjects(view) for t in TOPOLOGIES]


def out_dir(view: str, name: str | None = None) -> Path:
    root = blmm.VIEWS.get(view, {}).get("bp_out", OUT_ROOT)          # view from spec: <work>/baselines_param
    return root / view / name if name else root / view


def register_spec(path) -> str:
    """New domain from spec (``blmm.register_spec``, e.g. Ava-256): the view enters ``VIEWS``, ``NEUTRAL_VIEWS``
    if the spec declares it neutral (``"neutral": true``: expression not free, like HIFI3D and FaceScape) and
    ``CROP_VIEWS`` (it has the crop); region from the mean of the template originals of the spec (``references``), outputs
    in ``<work>/baselines_param/<view>``. Returns the name of the view."""
    global VIEWS, NEUTRAL_VIEWS, CROP_VIEWS
    name = blmm.register_spec(path)
    VIEWS = tuple(dict.fromkeys(VIEWS + (name,)))
    if blmm.spec_of(name)["neutral"]:
        NEUTRAL_VIEWS = tuple(dict.fromkeys(NEUTRAL_VIEWS + (name,)))
    CROP_VIEWS = tuple(dict.fromkeys(CROP_VIEWS + (name,)))
    return name


def host() -> str:
    """Node that writes the output of a fit (Ava-256 v8: the evaluator checks the mandated node of fit B)."""
    return os.uname().nodename


def atomic_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=1) + "\n")
    os.replace(tmp, path)


def sha256(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

