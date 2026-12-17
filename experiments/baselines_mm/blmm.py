"""Geometric baselines with nuisance removal consistent with the GT (FR in mm, SR without size): library.

The published geometric baselines (Chamfer, ICP + Chamfer, per-pair NICP, NICP on template) run on meshes
maxabs-normalized one by one (``mesh_npz_utils.normalize_vertices``) and the ICP pre-aligns with the bbox, which scales the
source onto the target (``facebench/rigid_aligners/icp.py:prealign_by_bbox``): they are blind to size by
construction, while the FR GT (E12, ``datasets/CANONICAL_GT/eval/<set>_fr.npz``) preserves it. Here the same
faceBench pipeline (``run_facebench_remesh``: 4096 vertices sampled with the seeds of the pair, ``icp_align``,
``nonrigid_icp_align``, ``p2p``/``p2tri``; NICP on template of ``experiments/indomain/ir_template.py``) with ONE modification,
the normalization of the mesh, in three modes:

  - ``maxabs``: the published one (centre of the vertices, / max|coordinate|, native coordinates, ICP with the
    bbox pre-alignment that scales). It is the reproduction check: it must give back the existing matrices.
  - ``mm`` (consistent with FR): V_mm = u_d R_d V + t_d, the GT-F frame of E12 (``experiments/runs/evidence/e12/frames.json``,
    ONE transformation per domain; FaMoS: V / scale_to_mm, T7 patch already in the canonical frame). No per-mesh
    scale: the working coordinates are (V_mm - centre of the vertices) / L_d, with L_d ONE constant per domain (median
    of the max|coordinate| of the evaluated originals, mm), so NICP sees coordinates of the order of those it is
    tuned for (gamma, epsilon and the weight threshold of ``nonrigid_icp_align`` are not scale-invariant). The
    distances come out x L_d, in mm. Rigid ICP: the pre-alignment only centres (prealign_by_bbox without the scale),
    then point-to-point ``registration_icp`` without scale, threshold 1000 (infinite in both units).
    The per-mesh centring only touches the origin (Chamfer and ICP are invariant; NICP is not, and this way it has the origin
    of the published pipeline); ``chamfer_pure`` is the Chamfer on the NON-centred coordinates.
  - ``cs`` (consistent with SR): like ``mm``, but every mesh is scaled to centroid size CS_ref:
    X = (V_mm - centre) / CS_i x CS_ref / L_d. CS_i = robust centroid size: weights = barycentric areas of the
    low-pass geometry (64 Laplacian eigenfunctions, the ``smooth`` mode of ``v3_work/trainer/area_v3.py``),
    around the weighted barycentre; invariant to the tessellation and not very sensitive to noise, which inflates the areas
    of the mesh as it is. CS_ref = median of the evaluated originals of the domain. Distances in "mm at the reference
    size".

NICP on template: template = vertex-by-vertex mean of the originals of 100 NOT evaluated subjects of the pool
(``rng(1234)``, like ``experiments/competitors/comp_template.py``) in the normalization of the mode, 4096 vertices with
``rng(0)``; enrolment = similarity ICP of the template onto the mesh + NICP (like ``ir_template.enroll``), then
back to the template frame with SIMILARITY Procrustes (``maxabs``, the published one) or RIGID (``mm``,
``cs``: no scale by identity); distance = mean per-vertex L2 (``ir_template.template_distances``).

Per mesh (``mesh_scalars``): area-weighted centroid size, sqrt(area), height (extent in y in the canonical
frame, +y up), mm: the trivial NON-oracle baselines |log x_a - log x_b|.

New domain (e.g. Ava-256) without modifying the code: ``register_spec(<json>)`` (``--spec`` of blmm_scalars.py,
blmm_pairs.py, blmm_template.py and of the scripts of ``experiments/baselines_param``) adds an entry to ``VIEWS`` with subjects,
frame and template subjects declared in the spec (format of ``experiments/competitors/protocols/pr_common.py`` plus
``template``, ``ref``, ``out``; see ``register_spec``). The known views do not change.
"""

from __future__ import annotations

import csv
import json
import os
import sys
import zlib
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
EXPERIMENTS_DIR = THIS_DIR.parent
REPO_ROOT = EXPERIMENTS_DIR.parent
FB_DIR = REPO_ROOT / "faceBench" / "latentVSpipeline"
for _p in (FB_DIR, FB_DIR.parent, EXPERIMENTS_DIR / "zs3dmm", EXPERIMENTS_DIR / "indomain"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

FRAMES_JSON = EXPERIMENTS_DIR / "runs" / "evidence" / "e12" / "frames.json"
OUT_ROOT = EXPERIMENTS_DIR / "runs" / "evidence" / "baselines_mm"
PARAMS_JSON = OUT_ROOT / "params.json"
DATASETS = REPO_ROOT / "datasets"
TOPOLOGIES = ("crop", "down8k", "noisy", "original", "remesh", "up60k")
MODES = ("maxabs", "mm", "cs")
N_POINTS = 4096
SAME_SEED_OFFSET = 1_000_000          # zs_bl_same.SEED_OFFSET
N_TEMPLATE_SUBJECTS = 100             # ir_template.N_TEMPLATE_SUBJECTS
SMOOTH_K = 64                         # area_v3.CFG["k"]: eigenfunctions of the low-pass of the robust areas
# metrics per step: ``fast`` (Chamfer and ICP), ``nicp`` (per-pair NICP); ``nicp_corr`` (optional, outside the
# matrix: experiments/runs/evidence/nicp_corr/RULES.md) = ``nicp`` plus the readings of the NICP used for the correspondences
METRICS = {"fast": ("chamfer", "chamfer_pure", "rigid_icp_chamfer"), "nicp": ("nicp_p2tri",),
           "nicp_corr": ("nicp_p2tri", "nicp_corr", "nicp_corr_xy", "nicp_corr_yx", "nicp_p2tri_yx")}

# views: folder of the meshes, domain of the frame, GT set, neutral view for the template, published baselines
VIEWS = {
    "hifi3d": {"dir": DATASETS / "HIFI3D" / "eval_view" / "npz", "domain": "hifi3d", "gt": "hifi3d",
               "template_dir": DATASETS / "HIFI3D" / "eval_view" / "npz",
               "fb_root": EXPERIMENTS_DIR / "runs" / "ws_hifi3d" / "data_328f2bfc1a" / "baselines",
               "template_ref": EXPERIMENTS_DIR / "runs" / "competitors_hifi3d" / "template_hifi3d.npz"},
    "faceverse": {"dir": DATASETS / "FACEVERSE_ZS" / "expr_view" / "npz", "domain": "faceverse", "gt": "faceverse",
                  "template_dir": DATASETS / "FACEVERSE_ZS" / "eval_view" / "npz",
                  "fb_root": EXPERIMENTS_DIR / "runs" / "ws_faceverse_expr" / "data_736f96956a" / "baselines",
                  "template_ref": None},
    "facescape": {"dir": DATASETS / "DEV_FACESCAPE" / "eval_view" / "npz", "domain": "facescape", "gt": "facescape",
                  "template_dir": DATASETS / "DEV_FACESCAPE" / "eval_view" / "npz", "fb_root": None,
                  "template_ref": None},
    "facescape_expr": {"dir": DATASETS / "DEV_FACESCAPE" / "expr_view" / "npz", "domain": "facescape",
                       "gt": "facescape", "template_dir": DATASETS / "DEV_FACESCAPE" / "eval_view" / "npz",
                       "fb_root": None, "template_ref": None},
    "famos": {"dir": DATASETS / "FAMOS" / "test_view" / "npz", "domain": "famos", "gt": "famos_test",
              "template_dir": None, "fb_root": None, "template_ref": None},
    # FaceVerse neutral (experiments/runs/evidence/faceverse_neutral/PROTOCOL.md): same subjects and topologies as
    # ``faceverse``, meshes without expression; outputs outside OUT_ROOT (``out``)
    "faceverse_neutral": {"dir": DATASETS / "FACEVERSE_ZS" / "eval_view" / "npz", "domain": "faceverse",
                          "gt": "faceverse", "template_dir": DATASETS / "FACEVERSE_ZS" / "eval_view" / "npz",
                          "fb_root": None, "template_ref": None,
                          "out": EXPERIMENTS_DIR / "runs" / "evidence" / "faceverse_neutral" / "blmm"},
}
FAMOS_MANIFEST = DATASETS / "FAMOS" / "test_view" / "manifest.csv"


# ------------------------------------------------------------------------------------- subjects and meshes

def view_root(view: str) -> Path:
    """Output folder of a view: ``<OUT_ROOT>/<view>``, or ``out`` if the view declares it."""
    return VIEWS[view].get("out", OUT_ROOT / view)


def repo_path(p) -> Path:
    """Path of a spec: absolute, or relative to the repo root."""
    return Path(p) if Path(p).is_absolute() else REPO_ROOT / p


def register_spec(path) -> str:
    """Entry of ``VIEWS`` for a domain declared in a json spec; returns the name of the view. Keys used here:

        {"name", "dir", "subjects": [...], "topologies": [...], "frame": {"u", "R", "t"},
         "template": {"dir", "subjects": [...]},   NOT evaluated subjects: NICP template (all, no draw),
                                                   region of fit B (``bp.references``)
         "ref": "template" | "evaluated",          originals on which ``blmm_scalars.py`` estimates L_d and cs_ref
         "out": {"work": ...}}                     outputs in <work>/blmm (``params.json`` of the domain included)

    Domain of the frame and of the parameters = ``name``; no GT (``gt`` None). ``frame``: V_mm = u R V + t, like
    ``frames.json``."""
    s = json.loads(Path(path).read_text())
    if s.get("topologies") and sorted(s["topologies"]) != sorted(TOPOLOGIES):
        raise SystemExit(f"{path}: topologies {s['topologies']} different from {TOPOLOGIES}")
    if set(s["subjects"]) & set(s["template"]["subjects"]):
        raise SystemExit(f"{path}: template subjects among the evaluated ones")
    work = repo_path(s["out"]["work"])
    VIEWS[s["name"]] = {"dir": repo_path(s["dir"]), "domain": s["name"], "gt": None,
                        "template_dir": repo_path(s["template"]["dir"]), "fb_root": None, "template_ref": None,
                        "out": work / "blmm", "bp_out": work / "baselines_param",
                        "spec": {"path": str(path), "subjects": sorted(s["subjects"]),
                                 "template_subjects": sorted(s["template"]["subjects"]), "frame": s["frame"],
                                 "ref": s.get("ref", "evaluated"), "neutral": bool(s.get("neutral", False))}}
    return s["name"]


def spec_of(view: str) -> dict | None:
    return VIEWS.get(view, {}).get("spec")


def subjects(view: str) -> list[str]:
    """The 100 evaluated subjects (``zs_stage.select_subjects``, seed 1234), the same as all the summaries; view from
    spec: the subjects of the spec, sorted."""
    if spec_of(view):
        return list(spec_of(view)["subjects"])
    from zs_stage import select_subjects
    return select_subjects(VIEWS[view]["dir"], 1234)


def mesh_path(view: str, subject: str, topology: str, template: bool = False) -> Path:
    root = VIEWS[view]["template_dir"] if template else VIEWS[view]["dir"]
    return root / f"{subject}_GTready_{topology}.npz"


def load_raw(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path) as z:
        return np.asarray(z["V"], dtype=np.float64), np.asarray(z["F"], dtype=np.int64)


def famos_manifest() -> list[dict]:
    with open(FAMOS_MANIFEST, newline="") as fh:
        return list(csv.DictReader(fh))


_FAMOS_SCALE: dict = {}


def to_mm(view: str, V: np.ndarray, name: str | None = None) -> np.ndarray:
    """Native V -> mm in the canonical frame, ONE transformation per domain (FaMoS: the scale of the T7 patch)."""
    if spec_of(view):
        f = spec_of(view)["frame"]
        return float(f["u"]) * V @ np.asarray(f["R"], dtype=np.float64).T + np.asarray(f["t"], dtype=np.float64)
    dom = VIEWS[view]["domain"]
    if dom == "famos":
        if not _FAMOS_SCALE:
            _FAMOS_SCALE.update({r["name"]: float(r["scale_to_mm"]) for r in famos_manifest()})
        return V / _FAMOS_SCALE[name]
    f = json.loads(FRAMES_JSON.read_text())["domains"][dom]
    return f["u"] * V @ np.asarray(f["R"]).T + np.asarray(f["t"])


def vertex_areas(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Barycentric mass: one third of the area of each triangle to each vertex."""
    t = V[F]
    a = 0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
    return np.bincount(F.ravel(), weights=np.repeat(a / 3.0, 3), minlength=len(V))


def lowpass(V: np.ndarray, F: np.ndarray, k: int = SMOOTH_K) -> np.ndarray:
    """V projected on the first k Laplacian eigenfunctions (M-orthonormal): ``area_v3.lowpass`` in numpy.
    The eigenfunctions do not depend on the discretization, so the filter removes the noise in the same way on
    dense and sparse meshes. Robust Laplacian and mass (``robust_laplacian.mesh_laplacian``, like
    ``experiments/models/robust_area1_operators.py``): the up60k meshes have zero-area triangles, which the cotangent cannot handle."""
    import robust_laplacian
    import scipy.sparse as sp
    from scipy.sparse.linalg import eigsh
    L, M = robust_laplacian.mesh_laplacian(np.ascontiguousarray(V), np.ascontiguousarray(F))
    m = np.asarray(M.diagonal(), dtype=np.float64)
    m = m + 1e-8 * m.mean()
    eps = 1e-8 * float(np.median(np.abs(L.diagonal())))
    _, phi = eigsh((L + eps * sp.identity(len(V))).tocsc(), k=min(k, len(V) - 2), M=sp.diags(m), sigma=eps)
    return phi @ (phi.T @ (m[:, None] * V))


def mesh_scalars(Vmm: np.ndarray, F: np.ndarray) -> dict:
    """Size estimated from the observed mesh (mm). ``cs``: centroid size with the ROBUST areas (barycentric areas
    of the low-pass geometry, ``area_v3`` mode ``smooth``, k = 64) around the weighted barycentre; ``sqrt_area``:
    square root of the robust area; ``*_mass``: the same with the areas of the mesh as it is (the noise inflates them);
    ``height``: extent in y (canonical frame, +y up); ``maxabs``: max|coordinate| after the centre of the vertices."""
    out = {"height": float(np.ptp(Vmm[:, 1])), "maxabs": float(np.abs(Vmm - Vmm.mean(0)).max())}
    for tag, w in (("", vertex_areas(lowpass(Vmm, F), F)), ("_mass", vertex_areas(Vmm, F))):
        m = (w[:, None] * Vmm).sum(0) / w.sum()
        out[f"cs{tag}"] = float(np.sqrt((w * ((Vmm - m) ** 2).sum(1)).sum() / w.sum()))
        out[f"sqrt_area{tag}"] = float(np.sqrt(w.sum()))
    return out


def params() -> dict:
    """L_d and CS_ref per domain (``blmm_scalars.py``); the views from spec from the ``params.json`` of their folder."""
    prm = json.loads(PARAMS_JSON.read_text())
    for v in VIEWS.values():
        p = v["out"] / "params.json" if "spec" in v else None
        if p is not None and p.exists():
            prm["domains"].update(json.loads(p.read_text())["domains"])
    return prm


def params_json(view: str) -> Path:
    """Where ``blmm_scalars.py`` writes L_d and CS_ref of the view."""
    return view_root(view) / "params.json" if spec_of(view) else PARAMS_JSON


_SCAL: dict = {}


def rel(path: Path) -> str:
    """Resolved path relative to the repo root. In a worktree of the confirmatory test (Ava-256 v7,
    ``experiments/ava256/conf_worktree.sh``) ``datasets/`` and ``experiments/runs/`` are links to the main repo: the resolved path
    is taken relative to the root of the repo that contains them, so the keys are the same as in the main repo."""
    if not Path(path).is_absolute():
        return str(path)
    r = Path(path).resolve()
    for root in dict.fromkeys((REPO_ROOT, (REPO_ROOT / "datasets").resolve().parent)):
        try:
            return str(r.relative_to(root))
        except ValueError:
            pass
    raise ValueError(f"{r}: outside the repo {REPO_ROOT}")


def scalars_of(view: str) -> dict:
    """{path relative to the root -> scalars} from the cache ``<OUT_ROOT>/<view>/scalars.npz``."""
    if view not in _SCAL:
        with np.load(view_root(view) / "scalars.npz") as z:
            cols = [c for c in z.files if c != "paths"]
            _SCAL[view] = {str(p): {c: float(z[c][k]) for c in cols} for k, p in enumerate(z["paths"])}
    return _SCAL[view]


def work_coords(view: str, mode: str, path: Path, prm: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(working coordinates (n, 3), offset of the centre (3,)) of a mesh in the mode; offset = 0 except ``mm``."""
    V, F = load_raw(path)
    if mode == "maxabs":
        from mesh_npz_utils import normalize_vertices
        return normalize_vertices(V), np.zeros(3)
    prm = prm or params()
    dom = prm["domains"][VIEWS[view]["domain"]]
    Vmm = to_mm(view, V, Path(path).stem)
    c = Vmm.mean(0)
    X = (Vmm - c) / dom["L"]
    if mode == "mm":
        return X, c / dom["L"]
    if mode == "cs":
        return X * (dom["cs_ref"] / scalars_of(view)[rel(path)]["cs"]), np.zeros(3)
    raise ValueError(mode)


def unit(view: str, mode: str, prm: dict | None = None) -> float:
    """Multiplier of the working distances: 1 in maxabs, L_d (mm) in the other modes."""
    return 1.0 if mode == "maxabs" else float((prm or params())["domains"][VIEWS[view]["domain"]]["L"])


# ----------------------------------------------------------------------------------- per-pair pipeline

def center_prealign(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """``prealign_by_bbox`` without the scale: only the translation of the barycentres."""
    return source - source.mean(0) + target.mean(0)


def icp(source: np.ndarray, target: np.ndarray, mode: str) -> np.ndarray:
    """``facebench.icp_align``: in ``maxabs`` the published one (bbox, with scale), otherwise centre + rigid ICP."""
    import facebench as fb
    if mode == "maxabs":
        return fb.icp_align(source, target, prealign="bbox")[0]
    import open3d as o3d
    src = o3d.geometry.PointCloud()
    src.points = o3d.utility.Vector3dVector(center_prealign(source, target))
    tgt = o3d.geometry.PointCloud()
    tgt.points = o3d.utility.Vector3dVector(target)
    res = o3d.pipelines.registration.registration_icp(
        src, tgt, 1000.0, estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint())
    src.transform(res.transformation)
    return np.asarray(src.points)


def pair_metrics(X: tuple, Y: tuple, seed: int, mode: str, step: str) -> dict:
    """Metrics of ``METRICS[step]`` for the pair (X, Y) = (coordinates, offset), working units.

    Same steps as ``run_facebench_remesh.run_geometry_pipeline``: samples with seeds ``seed`` and ``seed + 1``,
    symmetric Chamfer, ICP of the sample of X onto that of Y and mean p2p (``rigid_p2p``), NICP on the result
    of the ICP and mean p2tri. A pair that fails stays NaN, with the error.

    ``nicp_corr``: the steps of ``nicp`` (same calls, same order: identical ``nicp_p2tri``), then the NICP as
    CORRESPONDENCE (the REALY reading, ``utils/eval.py:70-116``): ``nicp_corr_xy`` = mean ||X_rig[i] - Ys[corr[i]]||,
    the rigid NON-deformed mesh against the corresponding point; ``nicp_corr_yx`` = the same with roles swapped on the
    same samples (ICP and NICP of Ys onto Xs), ``nicp_p2tri_yx`` its residual; ``nicp_corr`` = mean of the two directions."""
    import facebench as fb
    import run_facebench_remesh as rfr
    out = {m: np.nan for m in METRICS[step]}
    err_yx = ""
    try:
        Xs = rfr.sample_pts(X[0], N_POINTS, seed)
        Ys = rfr.sample_pts(Y[0], N_POINTS, seed + 1)
        X_rig = icp(Xs, Ys, mode)
        if step == "fast":
            out["chamfer"] = rfr.symmetric_chamfer(Xs, Ys)
            if mode == "mm":
                out["chamfer_pure"] = rfr.symmetric_chamfer(Xs + X[1], Ys + Y[1])
            corr = fb.chamfer_correspondence(X_rig, Ys)
            out["rigid_icp_chamfer"] = float(np.mean(fb.p2p_distance(X_rig, Ys, corr)))
        else:
            X_nicp = fb.nonrigid_icp_align(X_rig, Ys)
            corr = fb.chamfer_correspondence(X_nicp, Ys)
            out["nicp_p2tri"] = float(np.mean(fb.p2tri_distance(X_nicp, Ys, corr)))
            if step == "nicp_corr":
                out["nicp_corr_xy"] = float(np.mean(fb.p2p_distance(X_rig, Ys, corr)))
                try:                                       # the failed reverse direction leaves only its readings NaN
                    Y_rig = icp(Ys, Xs, mode)
                    Y_nicp = fb.nonrigid_icp_align(Y_rig, Xs)
                    corr = fb.chamfer_correspondence(Y_nicp, Xs)
                    out["nicp_p2tri_yx"] = float(np.mean(fb.p2tri_distance(Y_nicp, Xs, corr)))
                    out["nicp_corr_yx"] = float(np.mean(fb.p2p_distance(Y_rig, Xs, corr)))
                    out["nicp_corr"] = 0.5 * (out["nicp_corr_xy"] + out["nicp_corr_yx"])
                except Exception as exc:  # noqa: BLE001
                    err_yx = f"yx {type(exc).__name__}: {exc}"
        out["error"] = err_yx
    except Exception as exc:  # noqa: BLE001  (like run_geometry_pipeline: the pair stays NaN)
        out = {m: np.nan for m in METRICS[step]}
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out


# ---------------------------------------------------------------------------------------- NICP on template

def template_subjects(view: str) -> list[str]:
    """100 NOT evaluated subjects of the pool of the neutral view, ``rng(1234)`` (``comp_template.build_template``); view from
    spec: all the template subjects of the spec (Ava-256: the 56 calibration subjects), no draw."""
    if spec_of(view):
        return list(spec_of(view)["template_subjects"])
    tdir = VIEWS[view]["template_dir"]
    pool = sorted({p.name.split("_GTready_")[0] for p in tdir.glob("id*_GTready_original.npz")})
    others = sorted(set(pool) - set(subjects(view)))
    return sorted(np.random.default_rng(1234).choice(others, N_TEMPLATE_SUBJECTS, replace=False).tolist())


def build_template(view: str, mode: str, prm: dict | None = None) -> tuple[np.ndarray, list[str], int]:
    """Template of the mode: mean of the not evaluated originals (normalized in the mode), 4096 vertices ``rng(0)``.
    In ``maxabs`` it is ``comp_template.build_template`` (mean of maxabs, then maxabs again); in the other modes the
    mean is only centred (no scale)."""
    from mesh_npz_utils import normalize_vertices
    chosen = template_subjects(view)
    Xs = [work_coords(view, mode, mesh_path(view, s, "original", template=True), prm)[0] for s in chosen]
    if len({x.shape for x in Xs}) != 1:
        raise SystemExit(f"{view}: originals with different numbers of vertices")
    mean = np.mean(np.stack(Xs), axis=0)
    mean = normalize_vertices(mean) if mode == "maxabs" else mean - mean.mean(0)
    idx = np.sort(np.random.default_rng(0).choice(len(mean), N_POINTS, replace=False))
    return mean[idx], chosen, len(mean)


def rigid_to(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """A brought onto B with the least-squares rigid alignment (Umeyama without scale)."""
    mu_a, mu_b = A.mean(0), B.mean(0)
    A0, B0 = A - mu_a, B - mu_b
    U, _, Vt = np.linalg.svd(A0.T @ B0)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    return A0 @ (U @ D @ Vt) + mu_b


def enroll(X: np.ndarray, seed: int, T: np.ndarray, mode: str) -> np.ndarray:
    """``ir_template.enroll`` on the coordinates of the mode; back to the template with similarity (maxabs) or rigid alignment."""
    import facebench as fb
    import ir_simicp
    import ir_template as irt
    import run_facebench_remesh as rfr
    Xs = rfr.sample_pts(X, N_POINTS, seed)
    T_nicp = np.asarray(fb.nonrigid_icp_align(ir_simicp.similarity_icp(T, Xs), Xs), dtype=np.float64)
    return irt.procrustes_to(T_nicp, T) if mode == "maxabs" else rigid_to(T_nicp, T)


def mesh_seed(subject: str, label: str) -> int:
    """``ir_template.mesh_seed``."""
    return zlib.crc32(f"{subject}|{label}".encode()) % 2_000_000_000


def atomic_savez(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)
