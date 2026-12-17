"""One loader per 3DMM, all towards ``MorphableModel`` (``model.py``).

Where a loader already exists in the repo it is imported and not rewritten: ``ict_model``
(v2_work/genict), ``flame_model`` (v2_work/genflame), ``hifi_model`` / ``fv_model`` /
``gnm_model`` (experiments/zs3dmm). New ones only for BFM 2019, BFM 3DDFA and FaceScape. The facts marked
"measured" come from ``experiments/scratch/d1_mm/probe_all.py``, ``probe2.py`` and
``inspect_bfm2019_npz.py`` (8 October) and ``selftest.py`` re-checks them.

Model             role   region                                  k id / k expr  units   frame (left, up, forward; normals)
bfm2019           train  mesh of model2019_bfm (47,439 v.)       199 / 100 pca  mm      +x +y +z; outward
bfm2019_face12    train  mesh of model2019_face12 (27,657 v.)    199 / 100 pca  mm      +x +y +z; outward
bfm2019_fullhead  train  mesh of model2019_fullHead (58,203 v.)  199 / 100 pca  mm      +x +y +z; outward
bfm3ddfa          train  crop p23470 of the REMESH data          40 / 10 pca    um      +x +y +z; INWARD
ict               train  geometry #0 "Face" of the README        100 / 53 bs    cm      +x +y +z; outward
gnm               train  hockey_mask, fan-split quads            170 / 383 pca  m       +x +y +z; outward
flame2020         train  "face" mask of FLAME_masks.pkl          300 / 100 pca  m       +x +y +z; outward
flame2023         train  same (FLAME 2023 Open)                  300 / 100 pca  m       +x +y +z; outward
facescape         dev    fv_indices_front of the toolkit v1.6    300 / 51 bs    mm      +x +y +z; outward
facescape50       dev    same, file 50_52_id_exp                 50 / 51 bs     mm      +x +y +z; outward
hifi3d            test   mask_face of the .mat                   500 / 199 pca  cm (*)  +x +y +z; outward
faceverse         test   full mesh                               150 / 52 bs    (**)    +x -y -z; outward
(*) estimated from the bbox of the patch; (**) own units, 162.6 mm per unit estimated from the outer
eye corners (90 mm).

Paths: ``FORMA_MM_<NAME>`` (e.g. ``FORMA_MM_FACESCAPE``) overrides the default. The variables of the
zero-shot domains (``FORMA_FV_NPY`` & co.) are NOT read: ``dev_facescape_env.sh`` redirects
exactly those to the FaceScape data.
"""

from __future__ import annotations

import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np

from .model import UGT_DIR, UGT_SPACE, BilinearModel, ExpressionSpace, Frame, MorphableModel

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT / "experiments" / "zs3dmm", REPO_ROOT / "v2_work" / "genict", REPO_ROOT / "v2_work" / "genflame"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import mesh_ops as mo  # noqa: E402  (genict: igl, no open3d)

HOME_DATA = Path.home() / "data"
BFM2019_DIR = REPO_ROOT / "external_data" / "bfm2019"
DEFAULT_PATHS = {
    "bfm2019": BFM2019_DIR / "model2019_bfm.npz",
    "bfm2019_face12": BFM2019_DIR / "model2019_face12.npz",
    "bfm2019_fullhead": BFM2019_DIR / "model2019_fullHead.npz",
    "bfm3ddfa": REPO_ROOT / "external" / "3DDFA_v1" / "train.configs",
    "ict": REPO_ROOT / "external" / "ICT-FaceKit" / "FaceXModel",
    "gnm": HOME_DATA / "gnm_head" / "gnm_head.npz",
    "flame2020": REPO_ROOT / "v2_work" / "genflame" / "official" / "FLAME2020" / "generic_model.pkl",
    "flame2023": REPO_ROOT / "v2_work" / "genflame" / "official" / "FLAME2023Open" / "flame2023_Open.pkl",
    "flame_masks": REPO_ROOT / "v2_work" / "genflame" / "official" / "FLAME_masks.pkl",
    "facescape": HOME_DATA / "facescape_bilinear" / "facescape_bm_v1.6_847_300_52_id.npz",
    "facescape50": HOME_DATA / "facescape_bilinear" / "facescape_bm_v1.6_847_50_52_id_exp.npz",
    "hifi3d": HOME_DATA / "hifi3d" / "files" / "AI-NEXT-Shape.mat",
    "faceverse": HOME_DATA / "faceverse" / "faceverse_simple_v2.npy",
}
ROLES = {"bfm2019": "train", "bfm2019_face12": "train", "bfm2019_fullhead": "train", "bfm3ddfa": "train",
         "ict": "train", "gnm": "train", "flame2020": "train", "flame2023": "train",
         "facescape": "dev", "facescape50": "dev", "hifi3d": "test", "faceverse": "test"}
ALIASES = {"bfm2019": ("BFM2019", "bfm2019_bfm"), "bfm2019_face12": ("BFM2019_face12",),
           "bfm2019_fullhead": ("BFM2019_fullHead", "bfm2019_fullHead"),
           # NOT "bfm": in canonical_transforms.json "bfm" is the frame of the REMESH data (y down, nose -z),
           # not that of the 3DDFA model (+y up, +z nose) on which the library builds the meshes
           "bfm3ddfa": ("bfm_3ddfa", "BFM3DDFA"), "ict": ("ICT", "ict_facekit"), "gnm": ("GNM", "gnm_head"),
           # flame2023 and facescape50 take the JSON entry of their twin: same frame, same units
           # (FLAME: m -> pure mm; FaceScape: neutral means of the two files equal within 0.001 mm)
           "flame2020": ("flame", "FLAME2020"), "flame2023": ("FLAME2023", "flame2023_open", "flame"),
           "facescape": ("facescape300", "FaceScape"), "facescape50": ("FaceScape50", "facescape"),
           "hifi3d": ("hifi", "HIFI3D"), "faceverse": ("fv", "FaceVerse")}

# Sigma of the pca expression coefficients (in units of the mode's sigma). A single rule, that of
# experiments/distill/gen_gnm_shard.py --calibrate: grid (0.25, 0.5, 0.75, 1, 1.5, 2), median over 50
# identities of the mean per-vertex displacement after maxabs, value closest to the ICT recipe
# (0.017). GNM 0.5 is that of the training data (datasets/GNM_DISTILL/shards/calibration.json);
# the others: selftest.py --calibrate (job <job>, which on GNM finds 0.5 again: median 0.0187), medians
# 0.0182 (BFM, 1.0), 0.0156 (FLAME 2020, 0.75), 0.0188 (FLAME 2023, 1.0), 0.0183 (HIFI3D, 0.5).
# BFM 2019 (job <job>, s also scales the mean deformation): 0.5 for all three variants,
# medians 0.0176 (bfm), 0.0211 (face12), 0.0175 (fullHead).
EXPR_SCALE = {"bfm2019": 0.5, "bfm2019_face12": 0.5, "bfm2019_fullhead": 0.5, "gnm": 0.5, "bfm3ddfa": 1.0,
              "flame2020": 0.75, "flame2023": 1.0, "hifi3d": 0.5}
GAZE_PREFIX = "eyeLook"
GNM_POOL_GROUPS = ("lower_face_region", "left_eye_region", "right_eye_region")   # make_zs_expr_topologies
FACESCAPE_PATCH = "fv_indices_front"
EYE_OUTER_REFERENCE_MM = 90.0

ICT_LMK68 = (1225, 1888, 1052, 367, 1719, 1722, 2199, 1447, 966, 3661, 4390, 3927, 3924, 2608, 3272, 4088, 3443,
             268, 493, 1914, 2044, 1401, 3615, 4240, 4114, 2734, 2509, 978, 4527, 4942, 4857, 1140, 2075, 1147,
             4269, 3360, 1507, 1542, 1537, 1528, 1518, 1511, 3742, 3751, 3756, 3721, 3725, 3732, 5708, 5695,
             2081, 0, 4275, 6200, 6213, 6346, 6461, 5518, 5957, 5841, 5702, 5711, 5533, 6216, 6207, 6470, 5517,
             5966)  # README of ICT-FaceKit, "Multi-PIE 68 point facial landmarks", 0-based
BFM_LMK_JSON = REPO_ROOT / "assets" / "utils" / "BFM-p23470.json"     # 51 iBUG (without jaw) on the crop p23470
FLAME_LMK_JSON = REPO_ROOT / "assets" / "utils" / "FLAME-face.json"   # 51 iBUG on the "face" region
BFM_CROP = REPO_ROOT / "assets" / "utils" / "ix_23470_relative_to_53215.txt"
BFM_REMESH_ORIGINALS = REPO_ROOT / "datasets" / "REMESH" / "npz_data_topo_500"


def model_path(name: str) -> Path:
    env = os.environ.get(f"FORMA_MM_{name.upper()}", "").strip()
    path = Path(env) if env else DEFAULT_PATHS[name]
    if not path.exists():
        raise FileNotFoundError(f"{name}: model file missing: {path} (FORMA_MM_{name.upper()})")
    return path


def _compact(F_full: np.ndarray, n_full: int) -> tuple[np.ndarray, np.ndarray]:
    """Used vertices (native order) and remapped triangles."""
    used = np.unique(F_full)
    remap = -np.ones(n_full, dtype=np.int64)
    remap[used] = np.arange(len(used))
    return used, remap[F_full].astype(np.int32)


def _rows(used: np.ndarray) -> np.ndarray:
    """Interleaved xyz rows of the ``used`` vertices."""
    return (3 * used[:, None] + np.arange(3)[None, :]).ravel()


def _pool_without_gaze(names: list[str]) -> np.ndarray:
    gaze = [n for n in names if n.startswith(GAZE_PREFIX)]
    if len(gaze) != 8:
        raise ValueError(f"expected 8 blendshapes {GAZE_PREFIX}*, found {gaze}")
    return np.asarray([i for i, n in enumerate(names) if not n.startswith(GAZE_PREFIX)])


def _lmk_in_patch(lmk_native: np.ndarray, used: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(indices in the patch, landmark number) of only the landmarks that fall in the patch."""
    remap = {int(v): i for i, v in enumerate(used)}
    keep = [(remap[int(v)], k) for k, v in enumerate(lmk_native) if int(v) in remap]
    return np.asarray([a for a, _ in keep]), np.asarray([b for _, b in keep])


# ----------------------------------------------------------------------------- BFM 2019

# Named landmarks of the file (metadata/landmarks/json) that have an iBUG 68 counterpart.
BFM2019_IBUG = {"center.chin.tip": 8, "center.nose.tip": 30, "right.eye.corner_outer": 36,
                "right.eye.corner_inner": 39, "left.eye.corner_inner": 42, "left.eye.corner_outer": 45,
                "right.lips.corner": 48, "center.lips.upper.outer": 51, "left.lips.corner": 54,
                "center.lips.lower.outer": 57, "center.lips.upper.inner": 62, "center.lips.lower.inner": 66}


def load_bfm2019(name: str = "bfm2019") -> MorphableModel:
    """Basel Face Model 2019 (Statismo HDF5), read from the npz of ``bfm2019_convert.py``.

    Three files, same parametrization: ``model2019_bfm`` (main one, the mask of the original BFM
    with ears: 47,439 vertices, 94,464 triangles), ``model2019_face12`` (face only: 27,657 /
    55,040) and ``model2019_fullHead`` (whole head: 58,203 / 116,160), for the variation of
    support. Measured (experiments/scratch/d1_mm/inspect_bfm2019_npz.py): ``pcaBasis`` orthonormal
    (off-diagonal gram < 1e-9), hence the basis at +1 sigma = ``pcaBasis * sqrt(pcaVariance)``;
    199 identity modes, 100 expression modes; mm; +x the subject's left (the ``right.*`` landmarks
    lie at -x), +y up, +z nose; outward normals (91% of the triangles). The region is the mesh
    of the file as it is.

    Expression: the expression model has a NON-zero mean (mean deformation of the
    training expressions, up to 16.7 mm), while the neutral is ``shape/model/mean`` without
    deformation. The mean enters as coefficient 0 of the basis, fixed at ``s`` in every sampled
    expression (``ExpressionSpace.fixed``), and the 100 modes follow N(0, s^2) in units of sigma: ``s``
    scales the whole prior N(mean, Sigma) towards the neutral, i.e. it is the expression intensity
    (the mean alone already moves 0.022-0.029 after maxabs, beyond the 0.017 of the calibration). This way
    ``mesh(z)`` stays the neutral and ``mesh`` stays linear in the coefficients.
    Landmarks: the ``metadata/landmarks/json`` (coordinates) carried to the nearest vertex of the
    mean; ``landmark_ids`` = iBUG number where it exists (``BFM2019_IBUG``), -1 elsewhere.
    """
    path = model_path(name)
    if path.suffix != ".npz":
        raise ValueError(f"{name}: the npz of bfm2019_convert.py is needed, not {path.name}")
    with np.load(path) as z:
        mean = z["shape__model__mean"].astype(np.float64).reshape(-1, 3)
        F = z["shape__representer__cells"].T.astype(np.int64)
        B = z["shape__model__pcaBasis"].astype(np.float64)
        sig = np.sqrt(z["shape__model__pcaVariance"].astype(np.float64))
        E = z["expression__model__pcaBasis"].astype(np.float64)
        sig_e = np.sqrt(z["expression__model__pcaVariance"].astype(np.float64))
        e_mean = z["expression__model__mean"].astype(np.float64).reshape(-1, 1)
        if not np.array_equal(z["expression__representer__cells"], z["shape__representer__cells"]):
            raise ValueError(f"{path.name}: triangles differ between shape and expression")
        lm = json.loads(str(z["metadata__landmarks__json"].ravel()[0]))
    n = len(mean)
    norms = np.linalg.norm(B, axis=0)
    if not np.allclose(norms, 1.0, atol=1e-3):
        raise ValueError(f"{path.name}: pcaBasis not orthonormal (norms {norms[:3]})")
    id_basis = (B * sig).reshape(n, 3, -1)
    ex_basis = np.concatenate([e_mean, E * sig_e], axis=1).reshape(n, 3, -1)
    names = [l["id"] for l in lm]
    P = np.asarray([l["coordinates"] for l in lm], dtype=np.float64)
    from scipy.spatial import cKDTree
    dist, idx = cKDTree(mean).query(P)
    return MorphableModel(
        name=name, role=ROLES[name], faces=F, mean=mean, id_basis=id_basis, id_sigma=sig,
        expr=ExpressionSpace("pca", ["mean_expression"] + [f"exp{i:03d}" for i in range(E.shape[1])],
                             np.arange(1, E.shape[1] + 1), basis=ex_basis, scale=EXPR_SCALE[name],
                             fixed={0: 1.0}, note="coefficient 0 = mean deformation, fixed at s"),
        frame=Frame("+x", "+y", "+z", "outward", "mm", 1.0, "measured: named landmarks on the mean"),
        landmarks=idx, landmark_ids=np.asarray([BFM2019_IBUG.get(nm, -1) for nm in names]),
        landmark_scheme="bfm2019", landmark_names=names, region=f"mesh of {path.stem}.h5",
        region_vertices=np.arange(n),
        info={"file": str(path), "n_verts": n, "n_faces": int(len(F)), "n_id": int(id_basis.shape[2]),
              "n_expr_pca": int(E.shape[1]), "landmark_snap_mm": {"median": float(np.median(dist)),
                                                                  "max": float(dist.max())}},
        aliases=ALIASES[name])


# ----------------------------------------------------------------------------- BFM 3DDFA

def load_bfm3ddfa(name: str = "bfm3ddfa") -> MorphableModel:
    """BFM of 3DDFA v1 (``train.configs``): mean ``u_shp + u_exp``, 40 modes ``w_shp_sim``, 10 ``w_exp_sim``.

    Measured: interleaved xyz; ``w_shp_sim`` orthonormal (norms 0.993-1.000, off-diagonal gram
    < 0.01), hence sigma = ``param_std[12:52]`` of ``param_whitening.pkl`` (deviation
    of the coefficients estimated by 3DDFA on 300W-LP: the empirical prior; their mean, 0.5 sigma on the
    first mode, is a bias of the fits and is not used). ``w_exp_sim`` is not orthonormal (norms ~2e5) and
    ``param_std[52:62]`` is ~0.15-1.5: expression basis = ``w_exp_sim`` x that sigma.
    Units micrometres (outer eye corners at 86 mm). Region: the crop p23470
    (``assets/utils/ix_23470_relative_to_53215.txt``) of the REMESH data, with the triangles of their
    ``original``: they contain all the 46,326 triangles of ``visualize/tri.mat`` restricted to the crop,
    same orientation, plus 114 that close the mouth slit. Without the REMESH data those of
    ``tri.mat`` are used. INWARD orientation (3% of the triangles outward), like the BFM training data.
    """
    import scipy.io
    cfg = model_path(name)
    u = (np.load(cfg / "u_shp.npy") + np.load(cfg / "u_exp.npy")).astype(np.float64).ravel()
    W_id = np.load(cfg / "w_shp_sim.npy").astype(np.float64)
    W_ex = np.load(cfg / "w_exp_sim.npy").astype(np.float64)
    with open(cfg / "param_whitening.pkl", "rb") as fh:
        pw = pickle.load(fh, encoding="latin1")
    std = np.asarray(pw["param_std"], dtype=np.float64)
    sig_id, sig_ex = std[12:52], std[52:62]
    n_full = u.size // 3

    ix = np.loadtxt(BFM_CROP, dtype=np.int64)
    T = np.asarray(scipy.io.loadmat(cfg.parent / "visualize" / "tri.mat")["tri"]).T.astype(np.int64) - 1
    inv = -np.ones(n_full, dtype=np.int64)
    inv[ix] = np.arange(len(ix))
    T_crop = inv[T][(inv[T] >= 0).all(axis=1)]
    originals = sorted(BFM_REMESH_ORIGINALS.glob("id*_GTready_original.npz"))
    if originals:
        with np.load(originals[0]) as d:
            F = np.asarray(d["F"], dtype=np.int64)
        oriented = {tuple(t) for t in F.tolist()} | {(b, c, a) for a, b, c in F.tolist()} \
            | {(c, a, b) for a, b, c in F.tolist()}
        missing = sum(1 for t in T_crop.tolist() if tuple(t) not in oriented)
        if missing:
            raise ValueError(f"{originals[0].name}: {missing} triangles of tri.mat missing or flipped")
        faces_source = f"{originals[0]} (contains the {len(T_crop)} of tri.mat, same orientation)"
    else:
        F, faces_source = T_crop, "external/3DDFA_v1/visualize/tri.mat restricted to the crop (mouth open)"
    if F.max() != len(ix) - 1:
        raise ValueError("triangles of the BFM crop not compact")

    rows = _rows(ix)
    mean = u[rows].reshape(-1, 3)
    id_basis = (W_id[rows] * sig_id).reshape(len(ix), 3, -1)
    ex_basis = (W_ex[rows] * sig_ex).reshape(len(ix), 3, -1)
    js = json.loads(BFM_LMK_JSON.read_text())
    if js["Npoints"] != len(ix):
        raise ValueError(f"{BFM_LMK_JSON.name}: {js['Npoints']} points, crop of {len(ix)}")
    return MorphableModel(
        name=name, role=ROLES[name], faces=F, mean=mean, id_basis=id_basis, id_sigma=sig_id,
        expr=ExpressionSpace("pca", [f"exp{i:02d}" for i in range(ex_basis.shape[2])], np.arange(ex_basis.shape[2]),
                             basis=ex_basis, scale=EXPR_SCALE[name],
                             note="w_exp_sim x param_std[52:62]; mean u_exp = expression 0"),
        frame=Frame("+x", "+y", "+z", "inward", "um", 1e-3, "measured: landmarks 68 of keypoints_sim on the mean"),
        landmarks=np.asarray(js["lmk_indices"]), landmark_ids=np.arange(17, 68), landmark_scheme="ibug51",
        region="crop p23470 (REMESH data)", region_vertices=ix,
        info={"file": str(cfg), "faces_source": faces_source,
              "param_mean_id_first3_not_used": np.asarray(pw["param_mean"])[12:15].tolist()},
        aliases=ALIASES[name])


# ----------------------------------------------------------------------------- ICT-FaceKit

def load_ict(name: str = "ict") -> MorphableModel:
    """ICT-FaceKit light: ``v2_work/genict/ict_model.load_ict`` with all 53 blendshapes.

    Region: geometry #0 "Face" (9409 vertices, quads split in two). Expression pool: the 53
    minus the 8 ``eyeLook*`` (gaze, WS5). Units ~cm (outer eye corners at 8.92).
    """
    from ict_model import load_ict as _load
    md = model_path(name)
    names = json.loads((md / "vertex_indices.json").read_text())["expressions"]
    m = _load(md, n_shape=100, expressions=tuple(names))
    ex = np.stack([m["exprdirs"][n] for n in names], axis=-1)
    return MorphableModel(
        name=name, role=ROLES[name], faces=m["f"], mean=m["v_template"], id_basis=m["shapedirs"],
        id_sigma=np.ones(m["shapedirs"].shape[2]),
        expr=ExpressionSpace("blendshape", list(names), _pool_without_gaze(names), basis=ex,
                             note="WS5 recipe, pool without eyeLook*"),
        frame=Frame("+x", "+y", "+z", "outward", "cm", 10.0, "measured: landmarks 68 of the README"),
        landmarks=np.asarray(ICT_LMK68), landmark_ids=np.arange(68), landmark_scheme="ibug68",
        region="geometry #0 Face of the README", region_vertices=np.arange(len(m["v_template"])),
        info={"file": str(md), "identity": "deltas identityNNN - neutral, already at +1 sigma (randomize_identity)"},
        aliases=ALIASES[name])


# ----------------------------------------------------------------------------- GNM Head

def load_gnm(name: str = "gnm") -> MorphableModel:
    """GNM Head v3.0: ``experiments/zs3dmm/gnm_model`` (hockey_mask, fan-split quads, verified neutral pose).

    Expression: the PCA basis (383) with the pool of ``make_zs_expr_topologies`` (350: lower part of the
    face and eye regions; tongue and pupils at zero), sigma 0.5 of the training data. No
    landmark in the file; the right/left orientation is checked here on the ``left`` group.
    """
    import gnm_model
    path = model_path(name)
    m = gnm_model.load_gnm(path)
    ex = gnm_model.load_gnm_expressions(path)
    used = m["face_vertices"].astype(np.int64)
    _, F = gnm_model.face_patch(m["v_template"], m)
    with np.load(path) as z:
        groups = [str(n) for n in z["vertex_group_names"]]
        left = z["vertex_groups"][groups.index("left")] > 1e-4
        nv = len(z["template_vertex_positions"])
    if not m["v_template"][:nv][left, 0].mean() > 0:
        raise ValueError("GNM: the 'left' group is not at +x")
    pool = np.asarray([i for g in GNM_POOL_GROUPS for i in ex["groups"][g]])
    return MorphableModel(
        name=name, role=ROLES[name], faces=F, mean=m["v_template"][used], id_basis=m["shapedirs"][used],
        id_sigma=np.ones(m["shapedirs"].shape[2]),
        expr=ExpressionSpace("pca", ex["names"], pool, basis=ex["exprdirs"][used], scale=EXPR_SCALE[name],
                             note="pool of 350 (lower_face, eyes); sigma 0.5 = GNM_DISTILL"),
        frame=Frame("+x", "+y", "+z", "outward", "m", 1000.0, "gnm_model (+Y up, +Z nose), 'left' group at +x"),
        region="hockey_mask, quads fan-split from the centre", region_vertices=used,
        info={"file": str(path), **{k: m["info"][k] for k in ("n_head_basis_in_file", "pose_neutral_max_dev_m")}},
        aliases=ALIASES[name])


# ----------------------------------------------------------------------------- FLAME

def load_flame(name: str = "flame2020") -> MorphableModel:
    """FLAME 2020 / 2023 Open: ``v2_work/genflame/flame_model.load_flame`` (pickle without chumpy).

    ``shapedirs`` (5023, 3, 400): 300 identity then 100 expression, already at +1 sigma. Region: the
    "face" mask of ``FLAME_masks.pkl``, triangles with all three vertices inside, largest
    component (``experiments/flame/flame_mask.crop_faces``): 1787 vertices, 3408 triangles, those of the
    FLAME zero-shot set. Landmarks: the 51 of ``assets/utils/FLAME-face.json`` on the same region.
    Open space (``FORMA_UGT_SPACE=open``): the region is ``face_mask`` of the space's ``flame_region.npz`` (the
    own mask of ``flame_region.py --mask own``, without FLAME_masks.pkl) and no landmarks (they are indices of
    ``face``; the stream does not need them).
    """
    from flame_model import load_flame as _load
    path = model_path(name)
    m = _load(str(path))
    if UGT_SPACE:
        masks_file = UGT_DIR / "flame_region.npz"
        with np.load(masks_file) as z:
            face = np.asarray(z["face_mask"], dtype=np.int64)
    else:
        masks_file = model_path("flame_masks")
        with open(masks_file, "rb") as fh:
            face = np.asarray(pickle.load(fh, encoding="latin1")["face"], dtype=np.int64)
    n_full = len(m["v_template"])
    keep = np.zeros(n_full, dtype=bool)
    keep[face] = True
    F_full = mo.largest_component(m["f"][keep[m["f"]].all(axis=1)])
    used, F = _compact(F_full, n_full)
    lmk = {}
    if not UGT_SPACE:
        js = json.loads(FLAME_LMK_JSON.read_text())
        if js["Npoints"] != len(used):
            raise ValueError(f"{FLAME_LMK_JSON.name}: {js['Npoints']} points, region of {len(used)}")
        lmk = {"landmarks": np.asarray(js["lmk_indices"]), "landmark_ids": np.arange(17, 68), "landmark_scheme": "ibug51"}
    return MorphableModel(
        name=name, role=ROLES[name], faces=F, mean=m["v_template"][used], id_basis=m["shapedirs"][used, :, :300],
        id_sigma=np.ones(300),
        expr=ExpressionSpace("pca", [f"exp{i:03d}" for i in range(100)], np.arange(100),
                             basis=m["shapedirs"][used, :, 300:400], scale=EXPR_SCALE[name]),
        frame=Frame("+x", "+y", "+z", "outward", "m", 1000.0, "measured: landmarks 51 on the mean"), **lmk,
        region=f"own mask of the space {UGT_SPACE}" if UGT_SPACE else "face mask of FLAME_masks.pkl",
        region_vertices=used, info={"file": str(path), "masks": str(masks_file)}, aliases=ALIASES[name])


# ----------------------------------------------------------------------------- FaceScape

def _cache_dir() -> Path:
    return Path(os.environ.get("FORMA_MM_CACHE", Path.home() / ".cache" / "forma_mm"))


def _facescape50_expr_mix(path50: Path, core50: np.ndarray, id_mean50_0: float) -> tuple[np.ndarray, dict]:
    """U_exp^T of the file 50_52_id_exp: core50[:, :, 0] = +-core300[:, :, 0] @ U (residual 2e-7, measured).

    File 50 has PCA on the expressions too: the neutral is not an axis, it is row 0 of U.
    U is derived ONCE from file 300 (which is needed only for this) and cached outside the
    repo (``FORMA_MM_CACHE``, default ~/.cache/forma_mm): it is data derived from FaceScape. The
    sign: the first identity factor (the mean shape, 1/sqrt(847)) has opposite sign in the two
    files (``id_mean[0]`` -0.0344 in the 300, +0.0344 in the 50), and least squares dumps it on U;
    without the correction the neutral of file 50 comes out flipped (selftest, job <job>)."""
    p300 = model_path("facescape")
    key = f"facescape50_umix_signed_{path50.stat().st_size}_{p300.stat().st_size}.npz"
    cache = _cache_dir() / key
    if cache.is_file():
        with np.load(cache) as c:
            return c["mix"], {"expr_mix_cache": str(cache), "expr_mix_rel_residual": float(c["residual"])}
    with np.load(p300) as z:
        A = np.asarray(z["shape_bm_core"][:, :, 0], dtype=np.float64)
        sign = float(np.sign(z["id_mean"][0]) * np.sign(id_mean50_0))
    B = np.asarray(core50[:, :, 0], dtype=np.float64)
    U, *_ = np.linalg.lstsq(A, sign * B, rcond=None)
    residual = float(np.linalg.norm(A @ U - sign * B) / np.linalg.norm(B))
    if residual > 1e-4 or np.abs(U @ U.T - np.eye(len(U))).max() > 1e-3:
        raise ValueError(f"FaceScape 50: U_exp not orthogonal or residual {residual:.2e}")
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, mix=U.T, residual=residual)
    return U.T, {"expr_mix_cache": str(cache), "expr_mix_rel_residual": residual}


def load_facescape(name: str = "facescape") -> BilinearModel:
    """FaceScape bilinear v1.6, ``shape_bm_core`` (3 x 26278, 52 expressions, k identities).

    Toolkit forward (``facescape_bm.gen_full``): ``core . id . exp`` with the core converted into
    residuals along the expressions. Measured on file 300: the raw slices ``core[:, e, :]`` are
    ABSOLUTE shapes (0 is the neutral, the others are 0.05-4.4 mm from it on average), hence the 51
    expression weights are residuals against the neutral. Identity: the Tucker factors are not centered
    (``id_mean``, the first component is 1/sqrt(847)) and have variance ``id_var`` (= 1/847 except
    the first): z = (w - id_mean) / sqrt(id_var) ~ N(0, 1) is the prior (the toolkit's
    sampler is ``np.random.normal(id_mean, sqrt(id_var))``). Units mm, +y up, +z nose
    (outer eye corners at 88 mm). Region: ``fv_indices_front`` (1-based), the face from the
    forehead to the chin without ears, eyes open: 12,596 vertices, 24,765 triangles, one
    component, all 68 landmarks ``lm_list_v16`` inside. The core is kept only for the patch
    (2.4 GB float32 with file 300; loading reads 4.9 and takes ~75 s).

    Expression pool: all 51 blendshapes. The file has no names, so the exclusion of the
    gaze of ICT and FaceVerse cannot be done here (blendshapes 1-19 move 0.1-0.4 mm on average
    over the region, the open mouth 4.4).
    """
    path = model_path(name)
    with np.load(path, allow_pickle=True) as z:
        n_full = int(z["vert_num"])
        F_front = z[FACESCAPE_PATCH].astype(np.int64) - 1
        core_full = z["shape_bm_core"]                              # (3N, 52, k) float32
        id_mean = z["id_mean"].astype(np.float64)
        id_sigma = np.sqrt(z["id_var"].astype(np.float64))
        lm_native = z["lm_list_v16"].astype(np.int64)
    if F_front.min() < 0 or F_front.max() != n_full - 1:
        raise ValueError(f"{FACESCAPE_PATCH}: indices in [{F_front.min()}, {F_front.max()}], expected 1-based")
    used, F = _compact(mo.largest_component(F_front), n_full)
    core = np.ascontiguousarray(core_full[_rows(used)])            # (3n, 52, k)
    info = {"file": str(path), "core_shape_file": list(core_full.shape)}
    if core.shape[1] != 52:
        raise ValueError(f"shape_bm_core {core_full.shape}: expected 52 expressions")
    if name == "facescape50":
        mix, extra = _facescape50_expr_mix(path, core_full, float(id_mean[0]))
        info.update(extra)
    else:
        mix = np.eye(52)
    del core_full
    # (3n, k): the neutral, in float32 like the core (a float64 copy of the core would be 4.7 GB)
    C_n = np.tensordot(core, mix[:, 0].astype(np.float32), axes=([1], [0])).astype(np.float64)
    n = len(used)
    lmk, lmk_ids = _lmk_in_patch(lm_native, used)
    if len(lmk) != 68:
        raise ValueError(f"landmarks outside the region: {68 - len(lmk)}")
    model = BilinearModel(
        name=name, role=ROLES[name], faces=F, mean=(C_n @ id_mean).reshape(n, 3),
        id_basis=(C_n * id_sigma).reshape(n, 3, -1), id_sigma=id_sigma,
        expr=ExpressionSpace("blendshape", [f"bs{k:02d}" for k in range(1, 52)], np.arange(51),
                             note="WS5 recipe on the 51 blendshapes (no names in the file: no gaze exclusion)"),
        frame=Frame("+x", "+y", "+z", "outward", "mm", 1.0, "measured: landmarks 68 lm_list_v16 on the mean"),
        landmarks=lmk, landmark_ids=lmk_ids, landmark_scheme="ibug68", id_mean_coef=id_mean,
        region=f"{FACESCAPE_PATCH} (FaceScape toolkit v1.6)", region_vertices=used, info=info,
        aliases=ALIASES[name])
    model.core = core
    model.expr_mix = mix
    return model


# ----------------------------------------------------------------------------- HIFI3D, FaceVerse

def load_hifi3d(name: str = "hifi3d") -> MorphableModel:
    """HIFI3D (AI-NExT-Shape.mat): ``experiments/zs3dmm/hifi_model`` (region ``mask_face``, 500 modes).

    Expression: ``basis_exp`` (199 modes, decreasing norms 37.6 ... 0.19: already scaled like
    ``basis_shape``), same vertex layout. Landmarks: ``keypoints`` (86, HIFI3D scheme,
    0-based: 78 inside the patch, the others on the contour outside). Units estimated cm (patch 15.9 x
    17.2 x 10.8, against 15.1 x 17.9 x 11.5 cm of the FLAME region); ICT frame (zs_identities.py).
    """
    import hifi_model
    path = model_path(name)
    m = hifi_model.load_hifi(path)
    mat = hifi_model.read_mat(path)
    E = np.asarray(mat["basis_exp"], dtype=np.float64)
    if E.shape[1] != 3 * len(m["v_template"]):
        E = E.T
    ex = np.moveaxis(hifi_model._to_vertices(E, m["info"]["layout"]), 0, -1)   # (nv, 3, 199)
    used = m["face_vertices"].astype(np.int64)
    _, F = hifi_model.face_patch(m["v_template"], m)
    lmk, lmk_ids = _lmk_in_patch(np.asarray(mat["keypoints"]).ravel().astype(np.int64), used)
    return MorphableModel(
        name=name, role=ROLES[name], faces=F, mean=m["v_template"][used], id_basis=m["shapedirs"][used],
        id_sigma=np.ones(m["shapedirs"].shape[2]),
        expr=ExpressionSpace("pca", [f"exp{i:03d}" for i in range(ex.shape[2])], np.arange(ex.shape[2]),
                             basis=ex[used], scale=EXPR_SCALE[name]),
        frame=Frame("+x", "+y", "+z", "outward", "cm", 10.0, "ICT frame (zs_identities.py); cm estimated from the bbox"),
        landmarks=lmk, landmark_ids=lmk_ids, landmark_scheme="hifi86",
        region="mask_face of the .mat", region_vertices=used, info={"file": str(path)}, aliases=ALIASES[name])


def load_faceverse(name: str = "faceverse") -> MorphableModel:
    """FaceVerse v2: ``experiments/zs3dmm/fv_model`` (full mesh, 150 modes, 52 ARKit blendshapes).

    Frame measured on the 66 ``keypoints`` (the first 48 in iBUG order): up -y, nose -z, outer
    corner of the left eye (45) at +x. Own units: outer eye corners at 0.554,
    hence 90 / 0.554 = 162.6 mm per unit (estimate). Expression pool: the 52 minus the 8
    ``eyeLook*``, like the FaceVerse set with expressions.
    """
    import fv_model
    path = model_path(name)
    m = fv_model.load_fv(path)
    ex = fv_model.load_fv_expressions(path)
    d = np.load(path, allow_pickle=True).item()
    used = m["face_vertices"].astype(np.int64)
    _, F = fv_model.face_patch(m["v_template"], m)
    kp = np.asarray(d["keypoints"]).astype(np.int64)
    eye = float(np.linalg.norm(m["v_template"][kp[45]] - m["v_template"][kp[36]]))
    lmk, lmk_ids = _lmk_in_patch(kp, used)
    return MorphableModel(
        name=name, role=ROLES[name], faces=F, mean=m["v_template"][used], id_basis=m["shapedirs"][used],
        id_sigma=np.ones(m["shapedirs"].shape[2]),
        expr=ExpressionSpace("blendshape", ex["names"], _pool_without_gaze(ex["names"]), basis=ex["exprdirs"][used],
                             note="WS5 recipe, pool without eyeLook* (like FACEVERSE_ZS/expr_topo)"),
        frame=Frame("+x", "-y", "-z", "outward", "faceverse", EYE_OUTER_REFERENCE_MM / eye,
                    f"measured on the keypoints; mm per unit = {EYE_OUTER_REFERENCE_MM:.0f} mm / {eye:.4f}"),
        landmarks=lmk, landmark_ids=lmk_ids, landmark_scheme="faceverse66",
        region="full mesh", region_vertices=used, info={"file": str(path)}, aliases=ALIASES[name])


LOADERS = {"bfm2019": load_bfm2019, "bfm2019_face12": load_bfm2019, "bfm2019_fullhead": load_bfm2019,
           "bfm3ddfa": load_bfm3ddfa, "ict": load_ict, "gnm": load_gnm, "flame2020": load_flame,
           "flame2023": load_flame, "facescape": load_facescape, "facescape50": load_facescape,
           "hifi3d": load_hifi3d, "faceverse": load_faceverse}
