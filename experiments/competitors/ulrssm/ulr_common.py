"""ULRSSM (Cao, Roetzer, Bernard, "Unsupervised Learning of Robust Spectral Shape Matching", ACM TOG / SIGGRAPH 2023)
as a "learned dense correspondence + distance" competitor: shared part of ``ulr_data.py``, ``ulr_train.py``,
``ulr_eval.py``, ``ulr_paired.py``.

Third-party code NOT copied into the repo: the official repo (MIT license, Copyright (c) 2021 Dongliang Cao,
<url-removed> commit ``ULRSSM_COMMIT``) is
cloned outside the repo in ``ULRSSM_DIR`` (default ``~/ext/ulrssm``) and IMPORTED: DiffusionNet, RegularizedFMNet,
Similarity, SURFMNetLoss, SquaredFrobeniusLoss, ``get_operators`` (operators and cache on disk). Here only the glue:
views, preparation of the meshes, point-to-point map, Procrustes, outputs.

Hyperparameters (``CFG``): those of ``options/train/faust.yaml`` (the default configuration of the work for full
shapes), except ``input_type`` which is an argument (``xyz`` or ``wks``, see ``ulr_train.py``).

Preparation of a mesh (``prep``), the same for training, template and evaluation:
  1. referenced vertices, coordinates in the canonical frame (+y up, face towards +z; mm for the evaluation views);
  2. face orientation (``orient``): flipped if the area-weighted mean normal has z < 0, so that the face looks
     towards +z as in the views of the training generators (FaceVerse is saved with the faces flipped, cf.
     ``zs_stage.py --flip-faces``). The DiffusionNet features depend on the orientation of the tangent frames;
  3. normalization of ULRSSM's ``preprocess.py``: centre of the vertices, division by the square root of the total area;
  4. ``get_operators`` with ``K_FMAP`` = 200 eigenvectors in the cache of the job (DiffusionNet finds them again by hash).

Point-to-point map (``p2p``) = ULRSSM's ``FMNetModel.validate_single`` in the isometric case (that of the default
tests): Pyx = argmax over x of the cosine similarity of the features (``Similarity`` with ``hard``), Cxy =
evecs_trans_y Pyx evecs_x, p2p = nearest neighbour of evecs_y among the rows of evecs_x Cxy^T (``fmap2pointmap``). Here in
blocks on the GPU (``torch.cdist`` 73k x 73k does not fit in memory): argmin of |g_x|^2 - 2 e_y . g_x, the same
quantity as cdist up to numerical ties (check in ``ulr_eval.py smoke``).

Per-pair distance (``pair_rms``): map B -> A, weighted rigid alignment WITHOUT scale (Umeyama) of the points of A onto the vertices of B,
RMS weighted with the barycentric areas of B; then the same in the A -> B direction; d = mean of the two directions. FR: coordinates in
mm; SR: every mesh x CS_ref / CS_i (CS_i = robust centroid size, ``blmm.mesh_scalars``; "mm at the reference
size", like the ``cs`` mode of blmm and ``gw_percettivi``).

Views (``view``): those of ``bp.VIEWS`` (100 evaluated subjects x 6 topologies, crop included; FaMoS TEST the 15
gallery scans) or a new domain WITHOUT modifying the code with ``--spec <json>``, in the same format as
``experiments/competitors/gw_percettivi/gp_common.py``:

    {"name": "ava256", "dir": "datasets/AVA256/eval_view/npz", "subjects": [...] | "subjects_file": "...",
     "topologies": ["crop", "down8k", "noisy", "original", "remesh", "up60k"],
     "frame": {"u": 1.0, "R": [[1,0,0],[0,1,0],[0,0,1]], "t": [0,0,0]}, "L": <mm>, "cs_ref": <mm>}

(meshes ``<dir>/<subject>_GTready_<topology>.npz`` with ``V``, ``F``; ``frame``: V_mm = u R V + t towards the canonical
frame, +y up, face towards +z: the ``xyz`` input of DiffusionNet is NOT rotation-invariant).

Pairs (``pairs``): all i < j of different subjects (178,200 per view, crop included: all_cross plus the pairs
with the same topology, the rows of the unified matrix); ``--pairs all_cross`` different topologies only (148,500,
like ``gp_common.pairs``; this is how the zero-shot parts of HIFI3D, FaceScape and FaceVerse were computed). FaMoS: the
105 pairs of the 15 scans.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

THIS = Path(__file__).resolve().parent
EXPERIMENTS = THIS.parents[1]
REPO = EXPERIMENTS.parent
for _p in (EXPERIMENTS / "baselines_mm", EXPERIMENTS / "baselines_param"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import blmm  # noqa: E402

ULRSSM_DIR = Path(os.environ.get("ULRSSM_DIR", Path.home() / "ext" / "ulrssm"))
ULRSSM_COMMIT = "0625cbcbb7cd007893dd665b21ef55b275563472"
OUT = EXPERIMENTS / "runs" / "evidence" / "competitors_new" / "ulrssm"
RUNS = EXPERIMENTS / "runs" / "competitors_ulrssm"                 # checkpoints (outside git: *.pth)
DATA = REPO / "datasets" / "ULRSSM_FACES"                  # generated training meshes (outside git)
VIEWS = ("hifi3d", "facescape", "faceverse", "faceverse_neutral", "famos")          # bp.VIEWS
MODES = ("fr", "sr")
K_FMAP = 200                                               # num_evecs (dataset) = n_eig of preprocess.py
# options/train/faust.yaml: network, fmap, permutation, optimization, losses (in_channels depends on the input)
CFG = {"out_channels": 256, "wks_channels": 128, "fmap_bidirectional": True, "tau": 0.07, "lr": 1.0e-3,
       "eta_min": 1.0e-4, "epochs": 15, "w_bij": 1.0, "w_orth": 1.0, "w_lap": 0.0, "w_align": 1.0, "clip": 1.0,
       "val_freq": 4000, "seed": 1234}
CHUNK = 4096                                               # rows per block of the map on the GPU


# ------------------------------------------------------------------------------------------- ULRSSM

def ulrssm():
    """The ULRSSM modules (imported from the clone, never copied): dict name -> object."""
    if not (ULRSSM_DIR / "networks" / "diffusion_network.py").exists():
        raise SystemExit(f"ULRSSM missing in {ULRSSM_DIR}: git clone <url-removed>"
                         f"Unsupervised-Learning-of-Robust-Spectral-Shape-Matching.git {ULRSSM_DIR}")
    if str(ULRSSM_DIR) not in sys.path:
        sys.path.insert(0, str(ULRSSM_DIR))
    from networks.diffusion_network import DiffusionNet
    from networks.fmap_network import RegularizedFMNet
    from networks.permutation_network import Similarity
    from losses.fmap_loss import SURFMNetLoss, SquaredFrobeniusLoss
    from utils.geometry_util import get_operators
    return {"DiffusionNet": DiffusionNet, "RegularizedFMNet": RegularizedFMNet, "Similarity": Similarity,
            "SURFMNetLoss": SURFMNetLoss, "SquaredFrobeniusLoss": SquaredFrobeniusLoss, "get_operators": get_operators}


def feature_net(input_type: str, cache_dir: str | None):
    """DiffusionNet of ``faust.yaml`` (in 128 WKS or 3 xyz, out 256, the rest default)."""
    m = ulrssm()
    cin = CFG["wks_channels"] if input_type == "wks" else 3
    return m["DiffusionNet"](in_channels=cin, out_channels=CFG["out_channels"], cache_dir=cache_dir,
                             input_type=input_type)


def load_net(ckpt: Path, device, cache_dir: str):
    """(network in eval, input_type) from a checkpoint of ``ulr_train.py`` or from a published one (``checkpoints/*.pth``:
    ``networks.feature_extractor``; input inferred from the first linear layer)."""
    import torch
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)
    fe = {k.replace("module.", ""): v for k, v in sd["networks"]["feature_extractor"].items()}   # resume_model
    input_type = sd.get("input_type") or ("wks" if fe["first_linear.weight"].shape[1] == CFG["wks_channels"] else "xyz")
    net = feature_net(input_type, cache_dir)
    net.load_state_dict(fe)
    return net.to(device).eval(), input_type


# --------------------------------------------------------------------------------------- preparation

def orient(V: np.ndarray, F: np.ndarray) -> tuple[np.ndarray, bool]:
    """(F, flipped?): faces flipped if the area-weighted mean normal has a negative z component."""
    t = V[F]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]).sum(0)
    if n[2] < 0:
        return np.ascontiguousarray(F[:, ::-1]), True
    return F, False


def referenced(V: np.ndarray, F: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Only the vertices referenced by the faces (ULRSSM's eigsh cannot handle isolated vertices: mass 0)."""
    used = np.unique(F)
    if len(used) == len(V):
        return V, F
    remap = -np.ones(len(V), dtype=np.int64)
    remap[used] = np.arange(len(used))
    return V[used], remap[F]


def normalize(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    """ULRSSM's ``preprocess.py``: centre of the vertices, / sqrt(total area) (sum of the potpourri3d mass)."""
    import potpourri3d as pp3d
    X = V - V.mean(0)
    return (X / np.sqrt(pp3d.vertex_areas(X, F).sum())).astype(np.float32)


def prep(V: np.ndarray, F: np.ndarray, cache_dir: str) -> dict:
    """Mesh ready for ULRSSM: normalized vertices (float32), oriented faces (int64), operators in cache;
    ``evecs`` (n, K_FMAP), ``evals`` (K_FMAP,), ``mass`` (n,) float32, ``flipped``, seconds."""
    import torch
    t0 = time.perf_counter()
    F, flipped = orient(V, np.asarray(F, dtype=np.int64))
    Xn = normalize(V, F)
    out = ulrssm()["get_operators"](torch.from_numpy(Xn), torch.from_numpy(F).long(), k=K_FMAP, cache_dir=cache_dir)
    return {"verts": Xn, "faces": F, "mass": out[1].numpy(), "evals": out[3].numpy(), "evecs": out[4].numpy(),
            "flipped": flipped, "seconds": time.perf_counter() - t0}


# --------------------------------------------------------------------------------------- map, distances

def features(net, verts: np.ndarray, faces: np.ndarray, device):
    """L2-normalized features (n, 256) (``compute_permutation_matrix``), float32 on the GPU."""
    import torch
    import torch.nn.functional as Fn
    with torch.no_grad():
        f = net(torch.from_numpy(verts)[None].to(device), torch.from_numpy(faces).long()[None].to(device))[0]
    return Fn.normalize(f.float(), dim=-1, p=2)


def _argmax_rows(Q, K, chunk: int = CHUNK):
    """argmax_k (Q_i . K_k) for every row i of Q, in blocks."""
    import torch
    out = torch.empty(len(Q), dtype=torch.long, device=Q.device)
    for a in range(0, len(Q), chunk):
        out[a:a + chunk] = (Q[a:a + chunk] @ K.T).argmax(1)
    return out


def p2p(fx, fy, ex, ey, my, chunk: int = CHUNK):
    """ULRSSM map y -> x (index of a vertex of x for every vertex of y): normalized features ``fx``, ``fy``,
    eigenvectors ``ex`` (nx, K), ``ey`` (ny, K), mass ``my`` (ny,)."""
    import torch
    pyx = _argmax_rows(fy.float(), fx.float(), chunk)              # hard Pyx (Similarity, argmax over x)
    Cxy = (ey.T * my[None]) @ ex[pyx]                               # evecs_trans_y @ Pyx @ evecs_x, (K, K)
    G = ex @ Cxy.T                                                  # (nx, K)
    g2 = (G * G).sum(1)
    out = torch.empty(len(ey), dtype=torch.long, device=ey.device)
    for a in range(0, len(ey), chunk):                              # nn_query(G, ey): argmin |g|^2 - 2 e.g
        out[a:a + chunk] = (g2[None] - 2.0 * ey[a:a + chunk] @ G.T).argmin(1)
    return out


def rigid_rms(X, Y, w):
    """Weighted RMS (w) after the weighted rigid alignment WITHOUT scale of X onto Y (Umeyama, reflection excluded), float64."""
    import torch
    X, Y, w = X.double(), Y.double(), w.double()
    wn = w / w.sum()
    mx, my = wn @ X, wn @ Y
    C = ((Y - my) * wn[:, None]).T @ (X - mx)
    U, _, Vt = torch.linalg.svd(C)
    d = torch.sign(torch.linalg.det(U @ Vt))
    D = torch.diag(torch.stack([torch.ones_like(d), torch.ones_like(d), d]))
    R = U @ D @ Vt
    r = (X - mx) @ R.T + my - Y
    return float(torch.sqrt(wn @ (r * r).sum(1)))


def pair_rms(A: dict, B: dict, chunk: int = CHUNK) -> tuple[float, float, float, float]:
    """(FR, SR, FR B->A, FR A->B) of a pair; ``A``, ``B`` = dicts on the GPU with ``f`` (features), ``e`` (evecs),
    ``m`` (normalized mass), ``V`` (mm), ``w`` (areas mm^2), ``s`` (CS_ref / CS_i)."""
    ba = p2p(A["f"], B["f"], A["e"], B["e"], B["m"], chunk)        # every vertex of B -> a vertex of A
    ab = p2p(B["f"], A["f"], B["e"], A["e"], A["m"], chunk)
    fr1 = rigid_rms(A["V"][ba], B["V"], B["w"])
    fr2 = rigid_rms(B["V"][ab], A["V"], A["w"])
    sr1 = rigid_rms(A["V"][ba] * A["s"], B["V"] * B["s"], B["w"])
    sr2 = rigid_rms(B["V"][ab] * B["s"], A["V"] * A["s"], A["w"])
    return 0.5 * (fr1 + fr2), 0.5 * (sr1 + sr2), fr1, fr2


# ------------------------------------------------------------------------------------------- views

def view(name: str, spec: Path | None = None) -> dict:
    """{name, domain, items [(subject, topology, path)], cs_ref, frame | None, scalars (cache or None)}
    (``gp_common.view``, same format as the spec)."""
    if spec is not None:
        s = json.loads(Path(spec).read_text())
        d = Path(s["dir"]) if Path(s["dir"]).is_absolute() else REPO / s["dir"]
        subj = s.get("subjects") or json.loads(Path(s["subjects_file"]).read_text())
        items = [(str(x), t, d / f"{x}_GTready_{t}.npz") for x in sorted(subj) for t in s["topologies"]]
        return {"name": s["name"], "domain": s["name"], "items": items, "cs_ref": float(s["cs_ref"]),
                "frame": s["frame"], "scalars": None}
    import bp
    prm = blmm.params()["domains"][blmm.VIEWS[name]["domain"]]
    if name == "famos":
        items = bp.meshes("famos")
    else:
        items = [(x, t, blmm.mesh_path(name, x, t)) for x in blmm.subjects(name) for t in blmm.TOPOLOGIES]
    try:
        sc = blmm.scalars_of(name)
    except FileNotFoundError:
        sc = None
    return {"name": name, "domain": blmm.VIEWS[name]["domain"], "items": items, "cs_ref": float(prm["cs_ref"]),
            "frame": None, "scalars": sc}


def to_mm(v: dict, V: np.ndarray, path: Path) -> np.ndarray:
    if v["frame"] is None:
        return blmm.to_mm(v["name"], V, Path(path).stem)
    f = v["frame"]
    return float(f["u"]) * V @ np.asarray(f["R"], dtype=np.float64).T + np.asarray(f["t"], dtype=np.float64)


def size_of(v: dict, path: Path, V: np.ndarray, F: np.ndarray) -> tuple[float, str]:
    """Robust centroid size (mm) and its source (cache of the view or ``blmm.mesh_scalars``)."""
    sc = v["scalars"]
    if sc is not None and blmm.rel(path) in sc:
        return float(sc[blmm.rel(path)]["cs"]), "cache"
    return float(blmm.mesh_scalars(V, F)["cs"]), "computed"


def pairs(items: list, cross_topology_only: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Pairs i < j of different subjects (the 178,200 rows of the unified matrix per view: all_cross plus same
    topology); ``cross_topology_only``: different topologies only (the 148,500 of all_cross, ``gp_common.pairs``). With
    a single topology (FaMoS) the two definitions coincide."""
    s = np.asarray([x for x, _, _ in items])
    t = np.asarray([y for _, y, _ in items])
    i, j = np.triu_indices(len(items), 1)
    keep = s[i] != s[j]
    if cross_topology_only and len(set(t)) > 1:
        keep &= t[i] != t[j]
    return i[keep], j[keep]


# ------------------------------------------------------------------------------------------- template

def template_gnm() -> dict:
    """Fixed template of the per-mesh variant: the mean of GNM Head (hockey_mask, a training generator) in the
    canonical frame of the generators (``sources.MMSource.view_mesh`` with z = 0, without expression), and its barycentric
    map onto the 1478 points of the unified region (``unified_space.npz``, positions in the patch as in
    ``MMSource.__init__``). Check: the mapped points of the mean = ``mean_u`` of the source in the canonical frame."""
    sys.path.insert(0, str(REPO / "v3_work" / "stream"))
    import sources as S
    uni = S.Unified()
    src = S.MMSource("gnm", uni)
    V, F, tag = src.view_mesh(np.zeros(src.n_id), np.random.default_rng(0), False)
    if tag != "neutral" or src.subdiv or src.work is not None:
        raise SystemExit("GNM template: unexpected view")
    vidx, bary = uni.map_of("gnm")
    rv = np.asarray(src.model.region_vertices if src.model.region_vertices is not None else np.arange(src.model.n_verts))
    pos = np.searchsorted(rv, vidx)
    c = src.canon
    ref = c["scale"] * (src.mean_u @ np.asarray(c["R"]).T) + np.asarray(c["t"])
    err = float(np.abs(np.einsum("nkd,nk->nd", V[pos], bary) - ref).max())
    if err > 1e-6:
        raise SystemExit(f"GNM template: unified points different from mean_u ({err:.2e})")
    return {"V": np.asarray(V, dtype=np.float64), "F": np.asarray(F, dtype=np.int64), "pos": pos, "bary": bary,
            "n_unified": int(len(pos)), "check_unified": err}


# ------------------------------------------------------------------------------------------- outputs

def atomic_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=1) + "\n")
    os.replace(tmp, path)


def stamp() -> dict:
    return {"host": os.uname().nodename, "job": os.environ.get("SLURM_JOB_ID", "none"),
            "date": time.strftime("%Y-%m-%d %H:%M:%S")}
