"""Mean template of each domain, in the frame and units of ITS data, and neutral identities.

    template(name) -> dict(name, V, F_target, F_render, basis, units, frame, note)

  - ``V``: mean shape (nv, 3) float64, frame and units of the domain data on disk (the
    canonical transform applies to those);
  - ``F_target``: the skin triangles on which NICP and barycentric map are done (the single
    largest connected component, no eyeballs, teeth, tongue);
  - ``F_render``: all the triangles, for the render of the landmarks (with the eyeballs the detector sees eyes);
  - ``basis``: (nv, 3, k) if the identities are linear combinations ``V + basis @ w`` (the barycentric
    map is linear, hence s_i = map(V) + map(basis) @ w, without generating meshes), otherwise
    None.

The vertices are those of the WHOLE model when the identities are defined by the weights (GNM, HIFI3D: the
whole head, not the face patch of the eval views, so the coverage of the FLAME region does not
depend on the crop of each protocol); for BFM and Multiface, which exist only as meshes, the
topology of the meshes.

Domains: flame, bfm, ict, gnm, facescape, hifi3d, faceverse, multiface. In the open spaces (``ugt.OPEN``,
``FORMA_UGT_SPACE=open*``) ``flame`` is FLAME 2023 Open and the domains of the space are flame, ict, gnm (the other templates
stay loadable, to measure the coverage).
"""

from __future__ import annotations

import json
import tarfile
from functools import lru_cache
from pathlib import Path

import numpy as np

from ugt import OPEN, REPO_ROOT, largest_component, umeyama, apply_sim

HOME = Path.home()
DATASETS = REPO_ROOT / "datasets"
DOMAINS = ("flame", "bfm", "ict", "gnm", "facescape", "hifi3d", "faceverse", "multiface")
TRAIN_DOMAINS = ("flame", "bfm", "ict", "gnm", "facescape")
if OPEN:
    DOMAINS = TRAIN_DOMAINS = ("flame", "ict", "gnm")
FLAME2023_PKL = REPO_ROOT / "v2_work" / "genflame" / "official" / "FLAME2023Open" / "flame2023_Open.pkl"

GNM_NPZ = HOME / "data" / "gnm_head" / "gnm_head.npz"
HIFI_MAT = HOME / "data" / "hifi3d" / "files" / "AI-NEXT-Shape.mat"
HIFI_NOAUG_MAT = HOME / "data" / "hifi3d" / "files" / "AI-NEXT-Shape-NoAug.mat"
FV_NPY = HOME / "data" / "faceverse" / "faceverse_simple_v2.npy"
FS_NPZ = HOME / "data" / "facescape_bilinear" / "facescape_bm_v1.6_847_300_52_id.npz"
BFM_REMESH = DATASETS / "REMESH" / "npz_data_topo_500"
BFM_3DDFA = REPO_ROOT / "external" / "3DDFA_v1" / "train.configs"
BFM_CROP_IDX = REPO_ROOT / "assets" / "utils" / "ix_23470_relative_to_53215.txt"
MULTIFACE_TRACKED = DATASETS / "Multiface" / "prep" / "tracked"
MULTIFACE_NEUTRAL = ("E001_Neutral_Eyes_Open", "EXP_eye_neutral")
FS_CACHE = REPO_ROOT / "datasets" / "UNIFIED_GT" / "cache" / "facescape_neutral_template.npz"


def _pack(name, V, F_target, F_render=None, basis=None, units="", frame="", note="") -> dict:
    V = np.ascontiguousarray(V, dtype=np.float64)
    F_target = np.ascontiguousarray(largest_component(np.asarray(F_target, dtype=np.int64)))
    F_render = F_target if F_render is None else np.ascontiguousarray(F_render, dtype=np.int64)
    return {"name": name, "V": V, "F_target": F_target, "F_render": F_render, "basis": basis,
            "units": units, "frame": frame, "note": note}


# ------------------------------------------------------------------------------ FLAME

def flame() -> dict:
    from flame_model import N_SHAPE, load_flame, model_path

    if OPEN:
        m = load_flame(str(FLAME2023_PKL))
        note = "FLAME 2023 Open flame2023_Open.pkl (CC BY 4.0, v2_work/genflame/flame_model.py), 300 modes"
    else:
        m = load_flame(model_path())
        note = "official FLAME 2020 generic_model.pkl (v2_work/genflame/flame_model.py), 300 modes"
    return _pack("flame", m["v_template"], m["f"], m["f"], m["shapedirs"][:, :, :N_SHAPE],
                 units="metres", frame="FLAME: +y up, +z nose", note=note)


# -------------------------------------------------------------------------------- BFM

def bfm_original_paths() -> list[Path]:
    return sorted(BFM_REMESH.glob("id*_GTready_original.npz"))


def load_bfm_original(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path) as d:
        return np.asarray(d["V"], dtype=np.float64), np.asarray(d["F"], dtype=np.int64)


@lru_cache(maxsize=1)
def bfm() -> dict:
    """Mean of the 500 REMESH ``original`` (crop p23470 of the BFM with 53,215 vertices), in their frame.

    The 500 meshes were aligned one by one (similarity) to the same reference mesh,
    hence they have a common frame: their vertex-by-vertex mean is the template in the frame of the
    data. The coefficients do not exist (data_scale/PLAN.md:155: outside the 3DDFA subspace), hence
    no basis. Check: the 3DDFA mean (``u_shp``, ``u_shp + u_exp``) cropped with the
    p23470 crop and brought onto the mean with a similarity (``bfm_3ddfa_check``).
    """
    Vs = []
    F0 = None
    for p in bfm_original_paths():
        V, F = load_bfm_original(p)
        if F0 is None:
            F0 = F
        elif not np.array_equal(F, F0):
            raise ValueError(f"{p.name}: faces different from the first original")
        Vs.append(V)
    V = np.mean(Vs, axis=0)
    return _pack("bfm", V, F0, units="micrometres (BFM)",
                 frame="frame of the REMESH originals (similarity towards a reference mesh)",
                 note=f"mean of the {len(Vs)} originals of datasets/REMESH/npz_data_topo_500 (crop p23470)")


def bfm_3ddfa_check() -> dict:
    """RMS (BFM units) between the REMESH mean and the cropped 3DDFA mean, after similarity."""
    ix = np.loadtxt(BFM_CROP_IDX, dtype=np.int64)
    V = bfm()["V"]
    out = {}
    for tag, files in (("u_shp", ("u_shp.npy",)), ("u_shp+u_exp", ("u_shp.npy", "u_exp.npy"))):
        u = sum(np.load(BFM_3DDFA / f).astype(np.float64).ravel() for f in files).reshape(-1, 3)[ix]
        s, R, t = umeyama(u, V)
        out[tag] = float(np.sqrt(((apply_sim(u, s, R, t) - V) ** 2).sum(1).mean()))
    out["template_rms_radius"] = float(np.sqrt(((V - V.mean(0)) ** 2).sum(1).mean()))
    return out


# -------------------------------------------------------------------------------- ICT

def ict() -> dict:
    from ict_model import load_ict

    m = load_ict()
    return _pack("ict", m["v_template"], m["f"], m["f"], m["shapedirs"],
                 units="ICT (about centimetres)", frame="ICT: +y up, +z nose",
                 note="patch Face (geometry #0, 9409 vertices) of v2_work/genict/ict_model.py, 100 modes")


# -------------------------------------------------------------------------------- GNM

@lru_cache(maxsize=1)
def _gnm_raw() -> dict:
    with np.load(GNM_NPZ) as z:
        return {k: z[k] for k in ("template_vertex_positions", "vertex_identity_basis", "identity_names",
                                  "triangles", "vertex_group_names", "vertex_groups")}


def gnm() -> dict:
    """Whole GNM head (17,821 vertices, metres), ``skin_exterior`` triangles as target.

    The identities (GNM_DISTILL, experiments/zs3dmm/gnm_model.py) are ``template + bases head_* @ w``: the
    data patch (hockey_mask with the quad centres) is a linear subset of the same
    vertices, hence the map on the whole head holds for the same weights.
    """
    z = _gnm_raw()
    names = [str(n) for n in z["identity_names"]]
    head = [i for i, n in enumerate(names) if n.startswith("head_")]
    groups = [str(n) for n in z["vertex_group_names"]]
    skin = z["vertex_groups"][groups.index("skin_exterior")] > 1e-4
    F = z["triangles"].astype(np.int64)
    basis = np.moveaxis(z["vertex_identity_basis"][head].astype(np.float64), 0, -1)  # (nv, 3, 170)
    return _pack("gnm", z["template_vertex_positions"], F[skin[F].all(1)], F, basis,
                 units="metres", frame="GNM: +y up, +z nose",
                 note="whole head of gnm_head.npz, target skin_exterior, 170 head_* bases")


# ----------------------------------------------------------------------------- HIFI3D

def hifi3d() -> dict:
    """Whole HIFI3D head: vertices and basis of AI-NEXT-Shape.mat (the identity model),
    triangles of the whole head from AI-NEXT-Shape-NoAug.mat (same 20,481 vertices; the ``tri`` of
    AI-NEXT-Shape.mat is only the face, hifi_model.py)."""
    import scipy.io
    from hifi_model import load_hifi

    m = load_hifi(HIFI_MAT)
    tri = np.asarray(scipy.io.loadmat(str(HIFI_NOAUG_MAT))["tri"]).astype(np.int64)
    if tri.shape[1] != 3:
        tri = tri.T
    if tri.max() == len(m["v_template"]):
        tri = tri - 1
    face = {tuple(sorted(t)) for t in m["f"].tolist()}
    head = {tuple(sorted(t)) for t in tri.tolist()}
    if not face <= head:
        raise ValueError("the face triangles of AI-NEXT-Shape do not fit in the head of NoAug")
    return _pack("hifi3d", m["v_template"], tri, tri, m["shapedirs"],
                 units="units of the .mat", frame="HIFI3D: +y up, +z nose",
                 note="AI-NEXT-Shape.mat (500 modes), triangles of the head from AI-NEXT-Shape-NoAug.mat")


# -------------------------------------------------------------------------- FaceVerse

def faceverse() -> dict:
    from fv_model import load_fv

    m = load_fv(FV_NPY)
    return _pack("faceverse", m["v_template"], m["f_face"], m["f"], m["shapedirs"],
                 units="units of the .npy", frame="native of FaceVerse v2",
                 note="full mesh of faceverse_simple_v2.npy (fv_model.py), 150 modes")


# -------------------------------------------------------------------------- FaceScape

def facescape() -> dict:
    """Bilinear FaceScape v1.6 (300 PCA identities x 52 expressions), neutral expression (index 0)
    and mean identity ``id_mean``: ``V = core[:, 0, :] @ id_mean`` (gen_full of the toolkit with
    exp_vec = e_0). The 4.9 GB core is read once: the mean is cached (only the
    mean, not the model)."""
    if FS_CACHE.exists():
        with np.load(FS_CACHE) as d:
            V, F = d["V"], d["F"]
    else:
        with np.load(FS_NPZ, allow_pickle=True) as d:
            core = d["shape_bm_core"]                     # (3n, 52, 300)
            id_mean = d["id_mean"].astype(np.float64)
            F = d["fv_indices"].astype(np.int64) - 1      # 1-based in the file
        V = (core[:, 0, :].astype(np.float64) @ id_mean).reshape(-1, 3)
        del core
        FS_CACHE.parent.mkdir(parents=True, exist_ok=True)
        np.savez(FS_CACHE, V=V, F=F)
    return _pack("facescape", V, F, F, None, units="FaceScape (millimetres)",
                 frame="native of the bilinear v1.6",
                 note="facescape_bm_v1.6_847_300_52_id.npz, neutral, id_mean")


# -------------------------------------------------------------------------- Multiface

def multiface_neutral_paths() -> dict[str, list[Path]]:
    out: dict[str, list[Path]] = {}
    for p in sorted(MULTIFACE_TRACKED.glob("*.npz")):
        subj, seg, _ = p.stem.split("__")
        if seg in MULTIFACE_NEUTRAL:
            out.setdefault(subj, []).append(p)
    return out


@lru_cache(maxsize=1)
def multiface() -> dict:
    """Tracked topology of Multiface (5,471 vertices, mm). Template: per subject the mean of the
    neutral frames (E001_Neutral_Eyes_Open / EXP_eye_neutral), then generalized Procrustes across the 13
    subjects, in the frame of the first (the tracked meshes have the head pose of each frame)."""
    per_subj = []
    F0 = None
    for subj, paths in sorted(multiface_neutral_paths().items()):
        Vs = []
        for p in paths:
            with np.load(p) as d:
                V, F = np.asarray(d["V"], np.float64), np.asarray(d["F"], np.int64)
            if F0 is None:
                F0 = F
            elif not np.array_equal(F, F0):
                raise ValueError(f"{p.name}: different faces")
            if Vs:
                V = apply_sim(V, *umeyama(V, Vs[0], scale=False))
            Vs.append(V)
        per_subj.append(np.mean(Vs, axis=0))
    mean = per_subj[0]
    for _ in range(10):
        aligned = [apply_sim(X, *umeyama(X, mean)) for X in per_subj]
        new = np.mean(aligned, axis=0)
        new = apply_sim(new, *umeyama(new, per_subj[0]))
        if np.abs(new - mean).max() < 1e-6:
            break
        mean = new
    return _pack("multiface", mean, F0, units="millimetres",
                 frame="frame of the first subject (002421669); the tracked meshes have the pose of each frame",
                 note=f"GPA mean of the neutral frames of {len(per_subj)} subjects, topology tracked")


def template(name: str) -> dict:
    return {"flame": flame, "bfm": bfm, "ict": ict, "gnm": gnm, "facescape": facescape,
            "hifi3d": hifi3d, "faceverse": faceverse, "multiface": multiface}[name]()


# ------------------------------------------------------------------------- identities

def _shard_manifest(tar_path: Path) -> dict:
    with tarfile.open(tar_path) as t:
        return json.load(t.extractfile("manifest.json"))


def ict_weights(sids: list[str]) -> np.ndarray:
    """Weights (n, 100) of the ICT identities: ICT-5000 (id10000-14999, datasets/ICT/identities) and new ICT
    (id20000-, manifest of the shards of datasets/ICT_SCALE)."""
    want = {s: i for i, s in enumerate(sids)}
    W = np.full((len(sids), 100), np.nan)
    for s, i in want.items():
        g = int(s[2:])
        if 10000 <= g < 15000:
            with np.load(DATASETS / "ICT" / "identities" / f"ict{g - 10000:04d}.npz") as d:
                W[i] = d["weights"]
    rest = {s for s in want if int(s[2:]) >= 20000}
    if rest:
        for tar in sorted((DATASETS / "ICT_SCALE" / "shards").glob("shard_*.tar")):
            for rec in _shard_manifest(tar)["identities"]:
                if rec["sid"] in rest:
                    W[want[rec["sid"]]] = rec["weights"]
    if np.isnan(W).any():
        raise ValueError(f"ICT weights missing for {int(np.isnan(W).any(1).sum())} identities")
    return W


def gnm_weights(sids: list[str]) -> np.ndarray:
    """Weights (n, 170) of the GNM_DISTILL identities (manifest of the shards)."""
    want = {s: i for i, s in enumerate(sids)}
    W = None
    for tar in sorted((DATASETS / "GNM_DISTILL" / "shards").glob("gnm_shard_*.tar")):
        for rec in _shard_manifest(tar)["identities"]:
            if rec["sid"] in want:
                w = np.asarray(rec["weights"], dtype=np.float64)
                if W is None:
                    W = np.full((len(sids), len(w)), np.nan)
                W[want[rec["sid"]]] = w
    if W is None or np.isnan(W).any():
        raise ValueError("GNM weights missing")
    return W


def zs_weights(domain: str, sids: list[str]) -> np.ndarray:
    """Weights of the zero-shot identities: HIFI3D id900000+i -> hifiNNNN, FaceVerse id910000+i -> fvNNNN."""
    root, prefix, off = {"hifi3d": ("HIFI3D", "hifi", 900000), "faceverse": ("FACEVERSE_ZS", "fv", 910000)}[domain]
    out = []
    for s in sids:
        with np.load(DATASETS / root / "identities" / f"{prefix}{int(s[2:]) - off:04d}.npz") as d:
            out.append(np.asarray(d["weights"], dtype=np.float64))
    return np.stack(out)


def zs_stored_vertices(domain: str, sid: str) -> np.ndarray:
    """The saved shape (patch) of a zero-shot identity, for the weights -> mesh check."""
    root, prefix, off = {"hifi3d": ("HIFI3D", "hifi", 900000), "faceverse": ("FACEVERSE_ZS", "fv", 910000)}[domain]
    with np.load(DATASETS / root / "identities" / f"{prefix}{int(sid[2:]) - off:04d}.npz") as d:
        return np.asarray(d["V"], dtype=np.float64)
