"""Identity sources of the producers: a training domain = how an identity, its expressions and its neutral shape
are sampled in the space of the unified GT.

Domains (``DOMAINS``) and size n_d for the temperature balancing (p_d ~ n_d^alpha, ``domain_probs``):
  bfm2019    BFM 2019 (mesh model2019_bfm, 47,439 v.), 199 modes; working topology decimated to ~``V_WORK``
  ict        ICT-FaceKit, patch Face (9,409 v.), 100 modes, 53 blendshapes
  gnm        GNM Head, hockey_mask (9,022 v.), 170 modes, 383 pca expressions
  flame2020  FLAME 2020, "face" mask (1,787 v.), 300 modes, 100 pca expressions
  famos      FaMoS, the 80 TRAIN persons of experiments/famos/split.json: real frames (true expressions) and neutral
n_d = identity modes for the 3DMMs (the dimension of the subspace), persons for FaMoS: with alpha = 0 (default)
the domains are uniform, with alpha = 1 proportional to n_d.

3DMM identities: ``MorphableModel.sample_identity`` (wide tails, design notes (not included)), expressions from the
model prior (``sample_expression``). All the models are linear: the bases are projected ONCE onto the
working topology and onto the points of the unified region, so a mesh costs two matrix-vector products.

GT: s_i (``shapes.Space``, the same function as the unified GT in datasets/UNIFIED_GT) from the NEUTRAL shape
of the identity: points of the barycentric map of the domain (``unified_space.npz``; BFM 2019 from
``datasets/STREAM/maps/bfm2019.npz``), weighted similarity Procrustes towards mu, sqrt(w) * a. FaMoS: from the
reference neutral of experiments/famos/famos_subsample.py (``V_neutral``), map ``flame``.

Frame of the views: canonical FLAME in mm (``MorphableModel.canonical_transform``; BFM 2019 with the similarity
of its correspondence). FaMoS: each frame rigidly aligned (without scale) to the mean FLAME patch.

Model to be released (``build_sources(..., release=True)``, ``producer.py --release``; design notes (not included)): also the
test and development 3DMMs, ``RELEASE_ONLY`` (HIFI3D, FaceVerse; FaceScape, bilinear: ``MMSource`` carries onto the
working topology the full mesh of the model, identity and expression together), sampled with
``purpose="release"``; without ``release`` they are forbidden (ValueError) as before (RoleError of the library). FaMoS on the
FLAME 2023 Open template (mask, faces and mean for the rigid alignment; never FLAME 2020) and without the held-out
persons of the monitoring (``famos_exclude``). Preset ``release``: all the sources of the released model.

Subdivision (opt-in, ``build_sources(..., subdiv={domain: n})``, ``producer.py --subdiv``; off by default): the
mesh of each view of a 3DMM, in native units and before the canonical frame, subdivided 1-to-4 n times with the
midpoints (``igl.upsample``, linear: like the FLAME sets of D1, ``experiments/diagnostics/d1_gen.work_mesh``); the GT stays
that of the points of the unified region (unchanged). No extra draw from the generator.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
UGT_DIR = REPO_ROOT / "v3_work" / "unified_gt"
for _p in (REPO_ROOT, UGT_DIR, REPO_ROOT / "v2_work" / "genict"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

STREAM_DATA = REPO_ROOT / "datasets" / "STREAM"
CACHE_DIR = STREAM_DATA / "cache"
MAPS_DIR = STREAM_DATA / "maps"
FAMOS_TRAIN = REPO_ROOT / "datasets" / "FAMOS" / "train"
FAMOS_SPLIT = REPO_ROOT / "experiments" / "famos" / "split.json"
TRAIN_GT_JSON = REPO_ROOT / "datasets" / "UNIFIED_GT" / "train" / "gt_unified_bfm_ict_gnm.json"

DOMAINS = ("bfm2019", "ict", "gnm", "flame2020", "famos")
# flame2023 = FLAME 2023 Open (CC BY 4.0), same topology as FLAME 2020: same unified map
MAP_KEY = {"ict": "ict", "gnm": "gnm", "flame2020": "flame", "flame2023": "flame", "famos": "flame",
           "hifi3d": "hifi3d", "faceverse": "faceverse", "facescape": "facescape"}   # bfm2019: MAPS_DIR
# test (HIFI3D, FaceVerse) and development (FaceScape) 3DMMs: only in the model to be released (release=True)
RELEASE_ONLY = ("hifi3d", "faceverse", "facescape")
ALL_DOMAINS = DOMAINS + ("flame2023",) + RELEASE_ONLY
# --sources: presets (literature/LICENZE_RILASCIO_2026-10-09.md). massive = max = all the sources of the massive run (FLAME
# 2023 Open instead of FLAME 2020, not redistributable); validated = the domains of the decisive arms C3F/C3M (BFM, ICT,
# GNM; BFM 2019 instead of BFM REMESH, which the stream does not have); open_core = the open core, for the releasable weights
SOURCE_PRESETS = {"massive": ("bfm2019", "ict", "gnm", "flame2023", "famos"),
                  "max": ("bfm2019", "ict", "gnm", "flame2023", "famos"), "validated": ("bfm2019", "ict", "gnm"),
                  "open_core": ("gnm", "ict", "flame2023"), "legacy": DOMAINS,
                  "release": ("bfm2019", "ict", "gnm", "flame2023", "hifi3d", "faceverse", "facescape", "famos")}
# license of each source and rank (0 = redistributable meshes; 1 = recipe and seeds only): a view inherits the most
# restrictive one among the sources involved (inherited_license). This is NOT legal advice.
LICENSES = {"gnm": ("Apache-2.0 (google/GNM, NOTICE)", 0), "ict": ("MIT (ICT-FaceKit Light, commit da5f95a)", 0),
            "flame2023": ("CC-BY-4.0 (FLAME 2023 Open, usage restrictions)", 0),
            "flame2020": ("FLAME 2020 (MPI): recipe only", 1), "bfm2019": ("BFM 2019 (Basel): recipe only", 1),
            "famos": ("FaMoS (MPI): recipe only, real persons", 2),
            "hifi3d": ("HIFI3D++ (Tencent AI-NEXT): recipe only", 1),
            "faceverse": ("FaceVerse v2 (Tsinghua): recipe only", 1),
            "facescape": ("FaceScape bilinear (Nanjing Univ.): recipe only", 1)}


def parse_sources(txt: str) -> list[str]:
    """Preset (``validated``, ``max`` = ``massive``, ``open_core``, ``legacy``) or comma-separated domains."""
    out = []
    for item in (x for x in txt.split(",") if x):
        for d in SOURCE_PRESETS.get(item, (item,)):
            if d not in ALL_DOMAINS:
                raise ValueError(f"source {d!r} not in {ALL_DOMAINS} nor among the presets {tuple(SOURCE_PRESETS)}")
            if d not in out:
                out.append(d)
    return out


def inherited_license(domains) -> tuple[str, int]:
    """The most restrictive license among the sources involved (the sources without an entry count as the most restrictive)."""
    tags = [LICENSES.get(d, (f"{d}: not verified", 9)) for d in domains]
    return max(tags, key=lambda t: t[1])
V_WORK = 10_000          # vertices of the working topology when the native patch exceeds V_MAX
V_MAX = 12_000


def domain_probs(sizes: dict, alpha: float) -> dict:
    """p_d proportional to n_d^alpha (sampler_v3.domain_probs, here on the stream domains)."""
    w = {d: float(n) ** float(alpha) for d, n in sizes.items() if n > 0}
    tot = sum(w.values())
    return {d: v / tot for d, v in sorted(w.items())}


def gt_scale_mm() -> float:
    """mm per unit of the unified training GT (the maximum of D_orig): the on-the-fly GT uses the same scale."""
    return float(json.loads(TRAIN_GT_JSON.read_text())["mm_per_unit"])


def _space():
    from shapes import Space   # v3_work/unified_gt/shapes.py: the same function as the unified GTs
    return Space()


class Unified:
    """Space of the unified GT: maps per domain and s_i of a shape (n, 3) of mapped points."""

    def __init__(self) -> None:
        self.sp = _space()
        self.n = int(len(self.sp.mu))
        self.A = float(self.sp.A)

    def map_of(self, domain: str) -> tuple[np.ndarray, np.ndarray]:
        """(vidx (n, 3), bary (n, 3)) in the full NATIVE numbering of the domain's model."""
        if domain in MAP_KEY:
            k = MAP_KEY[domain]
            return self.sp.z[f"vidx_{k}"], self.sp.z[f"bary_{k}"]
        path = MAPS_DIR / f"{domain}.npz"
        if not path.exists():
            raise FileNotFoundError(f"{domain}: unified map missing ({path}); for BFM 2019: "
                                    "v3_work/stream/bfm2019_map.py")
        with np.load(path) as z:
            return z["vidx"], z["bary"]

    def svec(self, P: np.ndarray) -> np.ndarray:
        """s_i (3n,) float32 from the mapped points (n, 3), in any frame and units (the Procrustes removes them)."""
        a, _, _ = self.sp.align(np.asarray(P, dtype=np.float64)[None])
        return self.sp.svec(a)[0]


def _bary_embed(Vq: np.ndarray, V: np.ndarray, F: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Closest point of each Vq on the surface (V, F): (vertices of the triangle (q, 3), barycentrics)."""
    import igl
    _, I, C = igl.point_mesh_squared_distance(Vq, V, F.astype(np.int64))
    tri = F[I].astype(np.int64)
    # barycentrics of the closest point C in its triangle (area formula via dot products)
    a, b, c = (V[tri[:, k]] for k in range(3))
    v0, v1, v2 = b - a, c - a, C - a
    d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1)
    d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
    den = d00 * d11 - d01 * d01
    w1 = (d11 * d20 - d01 * d21) / den
    w2 = (d00 * d21 - d01 * d20) / den
    B = np.clip(np.stack([1.0 - w1 - w2, w1, w2], axis=1), 0.0, 1.0)
    return tri, B / B.sum(1, keepdims=True)


def work_topology(model, v_work: int = V_WORK) -> dict:
    """FIXED working topology of a model with a too dense patch: the decimated mean (igl.qslim, like the
    generators) at ~2 v_work triangles, the vertices glued to the mean surface with barycentrics. A mesh
    of the model is carried onto the topology with the same barycentrics (linear, hence also the bases).
    Cached in datasets/STREAM/cache."""
    import mesh_ops as mo
    path = CACHE_DIR / f"{model.name}_work{v_work}.npz"
    if path.exists():
        with np.load(path) as z:
            return {k: z[k] for k in z.files}
    U, G = mo.decimate_to(model.mean, model.faces, 2 * v_work)
    U, G = mo.prepare_open_surface(U, G)
    tri, B = _bary_embed(U, model.mean, model.faces)
    out = {"tri": tri, "bary": B, "faces": G.astype(np.int32), "n_full": np.int64(model.n_verts)}
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, **out)
    tmp.replace(path)
    return out


def _full_unified(name: str, vidx: np.ndarray, bary: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(mean (n, 3), identity basis (n, 3, k)) on the points of the unified region from the WHOLE model (the map is
    in the full native numbering, like the E12 GTs), in the coefficient convention of the library
    (v3_work/mm/loaders.py). Only the 3DMMs of the model to be released whose patch does not cover the region."""
    from v3_work.mm import loaders as LD
    path = LD.model_path(name)
    u, inv = np.unique(vidx, return_inverse=True)
    inv = inv.reshape(vidx.shape)
    if name == "hifi3d":
        import hifi_model
        m = hifi_model.load_hifi(path)
        mean, basis = m["v_template"][u], m["shapedirs"][u]
    elif name == "faceverse":
        import fv_model
        m = fv_model.load_fv(path)
        mean, basis = m["v_template"][u], m["shapedirs"][u]
    elif name == "facescape":              # load_facescape: neutral = slice 0 of the core, z = (w - id_mean) / sigma
        with np.load(path, allow_pickle=True) as z:
            C = np.asarray(z["shape_bm_core"][LD._rows(u)][:, 0, :], dtype=np.float64)     # (3u, k)
            id_mean, id_sigma = z["id_mean"].astype(np.float64), np.sqrt(z["id_var"].astype(np.float64))
        mean, basis = (C @ id_mean).reshape(len(u), 3), (C * id_sigma).reshape(len(u), 3, -1)
    else:
        raise ValueError(f"{name}: unified region outside the patch and no whole model")
    return _project(np.asarray(mean, np.float64), inv, bary), _project(np.asarray(basis, np.float64), inv, bary)


def _project(basis: np.ndarray, tri: np.ndarray, bary: np.ndarray) -> np.ndarray:
    """Basis (n, 3, k) (or mean (n, 3)) carried to the barycentric points (q, 3, k)."""
    if basis.ndim == 2:
        return np.einsum("qkd,qk->qd", basis[tri], bary)
    return np.einsum("qkdj,qk->qdj", basis[tri], bary)


class MMSource:
    """A linear 3DMM of the v3_work/mm library, role train. ``identity`` -> (z, s_i); ``view`` -> canonical mesh."""

    kind = "mm"

    def __init__(self, name: str, unified: Unified, v_max: int = V_MAX, v_work: int = V_WORK, subdiv: int = 0,
                 purpose: str = "train", expr_scale: float = 1.0) -> None:
        self.expr_scale = float(expr_scale)    # amplitude of the expressions (1 = the model prior, the default)
        from v3_work.mm import BilinearModel, load_for_training, load_model
        if purpose == "release":       # model to be released: also the dev and test 3DMMs (RELEASE_ONLY)
            m = load_model(name)
        elif purpose == "train":
            m = load_for_training(name)
        else:
            raise ValueError(f"{name}: purpose {purpose!r} (train | release)")
        # bilinear (FaceScape): neutral linear in the identity (mean, id_basis), expression from the full mesh
        self.bilinear = isinstance(m, BilinearModel)
        if self.bilinear and subdiv:
            raise ValueError(f"{name}: subdivision not supported on the bilinear model")
        self.purpose = purpose
        self._core = None                  # bilinear: (identity key, identity core) of the last view
        self.name, self.model = name, m
        self.n_id = m.n_id
        self.subdiv = int(subdiv)          # 1-to-4 subdivisions of each view (0 = none, the default)
        # points of the unified region: from the native numbering to the position in the patch
        vidx, bary = unified.map_of(name)
        rv = np.asarray(m.region_vertices if m.region_vertices is not None else np.arange(m.n_verts))
        pos = np.searchsorted(rv, vidx)
        inside = (pos < len(rv)) & (rv[np.minimum(pos, len(rv) - 1)] == vidx)
        if inside.all():
            self.mean_u, self.id_u = _project(m.mean, pos, bary), _project(m.id_basis, pos, bary)
        elif purpose == "release":     # HIFI3D, FaceScape: the unified region goes outside the patch (map on the whole model)
            self.mean_u, self.id_u = _full_unified(name, vidx, bary)
            ok = inside.all(axis=1)    # check: the points with the three vertices in the patch equal to the computation on the patch
            pm = _project(m.mean, np.minimum(pos[ok], len(rv) - 1), bary[ok])
            pb = _project(m.id_basis, np.minimum(pos[ok], len(rv) - 1), bary[ok])
            tol = 1e-6 * float(np.abs(m.mean).max())
            if not ok.any() or np.abs(pm - self.mean_u[ok]).max() > tol or np.abs(pb - self.id_u[ok]).max() > tol:
                raise ValueError(f"{name}: unified points from the whole model differ from those of the patch")
            self.unified_outside = int((~ok).sum())
        else:
            raise ValueError(f"{name}: vertices of the unified map outside the model patch")
        # working topology: the patch if it is small enough, otherwise the decimated mean
        if m.n_verts <= v_max:
            self.work = None
            self.faces = m.faces
            self.mean_w, self.id_w, self.ex_w = m.mean, m.id_basis, (None if self.bilinear else m.expr.basis)
        else:
            wt = work_topology(m, v_work)
            self.work = wt
            self.faces = wt["faces"]
            self.mean_w = _project(m.mean, wt["tri"], wt["bary"])
            self.id_w = _project(m.id_basis, wt["tri"], wt["bary"])
            self.ex_w = None if self.bilinear else _project(m.expr.basis, wt["tri"], wt["bary"])
        self.canon = self._canonical(unified)
        if self.canon["flip_faces"]:
            self.faces = np.ascontiguousarray(self.faces[:, ::-1])

    def _canonical(self, unified: Unified) -> dict:
        p = self.model.canonical_params()
        if p["source"].startswith("fallback") and (MAPS_DIR / f"{self.name}.npz").exists():
            with np.load(MAPS_DIR / f"{self.name}.npz") as z:      # BFM 2019: similarity of the correspondence
                if "canon_s" in z.files:
                    p = {"scale": float(z["canon_s"]), "R": z["canon_R"], "t": z["canon_t"],
                         "flip_faces": bool(z["canon_flip"]), "source": f"correspondence {MAPS_DIR / self.name}.npz"}
        return p

    def identity(self, rng: np.random.Generator) -> np.ndarray:
        return self.model.sample_identity(rng, purpose=self.purpose)

    def neutral_points(self, z: np.ndarray) -> np.ndarray:
        """Points of the unified region of the neutral shape (n, 3), native units."""
        return self.mean_u + self.id_u @ np.asarray(z, dtype=np.float64)

    def view_mesh(self, z: np.ndarray, rng: np.random.Generator, expr: bool) -> tuple[np.ndarray, np.ndarray, str]:
        """(canonical V in mm, F, expression label) of a view of identity ``z``."""
        V = self.mean_w + self.id_w @ np.asarray(z, dtype=np.float64)
        tag = "neutral"
        if expr:
            e = self.model.sample_expression(rng, purpose=self.purpose)
            if self.expr_scale != 1.0:
                e = self.scale_expression(e)
            V = self._bilinear_expr(z, e) if self.bilinear else V + self.ex_w @ e
            tag = "expr"
        F = self.faces
        if self.subdiv:
            V, F = self.upsample(V)
        c = self.canon
        return c["scale"] * (V @ np.asarray(c["R"]).T) + np.asarray(c["t"]), F, tag

    def scale_expression(self, e: np.ndarray) -> np.ndarray:
        """Expression coefficients x ``expr_scale``, no extra draw from the generator: pca = sigma of the
        coefficients x expr_scale (wider tail); blendshapes (ICT) truncated at 1, the model maximum (beyond it
        it would be an extrapolation of the blendshapes, not an expression)."""
        e = np.asarray(e, dtype=np.float64) * self.expr_scale
        return np.minimum(e, 1.0) if self.model.expr.kind == "blendshape" else e

    def _bilinear_expr(self, z: np.ndarray, e: np.ndarray) -> np.ndarray:
        """Bilinear: the full mesh of the model (identity ``z``, expression ``e``) on the working topology. The identity
        core (BilinearModel._identity_core) is computed once per identity (the views of the group)."""
        m = self.model
        key = np.asarray(z, dtype=np.float64).tobytes()
        if self._core is None or self._core[0] != key:
            self._core = (key, m._identity_core(z))
        V = (self._core[1] @ m._abs_weights(np.asarray(e, dtype=np.float64))).reshape(m.n_verts, 3)
        return V if self.work is None else _project(V, self.work["tri"], self.work["bary"])

    def upsample(self, V: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(V, F) subdivided 1-to-4 ``self.subdiv`` times with the midpoints (igl.upsample, like d1_gen.work_mesh)."""
        import igl
        Vs, Fs = igl.upsample(np.asarray(V, dtype=np.float64), np.asarray(self.faces, dtype=np.int64), self.subdiv)
        return Vs, np.ascontiguousarray(Fs, dtype=np.asarray(self.faces).dtype)

    def describe(self) -> dict:
        out = {"name": self.name, "kind": self.kind, "n_id": self.n_id, "n_verts_work": int(len(self.mean_w)),
               "n_faces_work": int(len(self.faces)), "work_topology": "patch" if self.work is None else "decimated",
               "canonical": self.canon["source"]}
        if self.purpose != "train":
            out.update(purpose=self.purpose, role=self.model.role, bilinear=self.bilinear,
                       unified_outside_patch=getattr(self, "unified_outside", 0))
        if self.subdiv:
            Vs, Fs = self.upsample(self.mean_w)
            out.update(subdiv=self.subdiv, n_verts_view=int(len(Vs)), n_faces_view=int(len(Fs)))
        return out


def _npz_memmap(path: Path, key: str) -> np.ndarray:
    """Memmap of a NON-compressed member of an npz (data_v3.npz_member_memmap): the page cache is shared among
    the processes of the node, so 80 FaMoS persons (3 GB) are in RAM only once."""
    import zipfile
    with zipfile.ZipFile(path) as zf:
        info = zf.getinfo(f"{key}.npy")
        if info.compress_type != zipfile.ZIP_STORED:
            with np.load(path) as z:
                return z[key]
        with open(path, "rb") as fh:
            fh.seek(info.header_offset)
            local = fh.read(30)
            n_name, n_extra = int.from_bytes(local[26:28], "little"), int.from_bytes(local[28:30], "little")
            fh.seek(info.header_offset + 30 + n_name + n_extra)
            version = np.lib.format.read_magic(fh)
            read = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
            shape, fortran, dtype = read(fh)
            off = fh.tell()
    return np.memmap(path, dtype=dtype, mode="r", offset=off, shape=shape, order="F" if fortran else "C")


class FamosSource:
    """FaMoS, TRAIN persons only: an identity is a person, its views are the reference neutral or a
    registered frame (real expression), on the "face" mask of FLAME 2020 (``template``; the model to be
    released uses FLAME 2023 Open, same topology and mask). ``exclude``: TRAIN persons kept out (held-out
    of the monitoring of the model to be released)."""

    kind = "famos"

    def __init__(self, unified: Unified, template: str = "flame2020", exclude=()) -> None:
        from v3_work.mm import load_model
        if template not in ("flame2020", "flame2023"):
            raise ValueError(f"FaMoS: template {template!r} (flame2020 | flame2023)")
        split = json.loads(FAMOS_SPLIT.read_text())
        exclude = sorted(set(exclude))
        bad = sorted(set(exclude) - set(split["train"]))
        if bad:
            raise ValueError(f"FaMoS: persons to exclude outside TRAIN: {bad}")
        self.template, self.excluded = template, exclude
        self.persons = sorted(set(split["train"]) - set(exclude))
        test = set(split["test"])
        files = {p: FAMOS_TRAIN / f"{p}.npz" for p in self.persons}
        missing = [p for p, f in files.items() if not f.exists()]
        if missing:
            raise FileNotFoundError(f"FaMoS: missing {missing[:3]} in {FAMOS_TRAIN}")
        if test & set(self.persons):
            raise SystemExit("FaMoS: TEST persons in the training split")
        self.files = files
        self.n_id = len(self.persons)
        flame = load_model(template)
        self.rv = np.asarray(flame.region_vertices)
        p = flame.canonical_params()
        self.faces = flame.faces[:, ::-1].copy() if p["flip_faces"] else flame.faces
        self.target = p["scale"] * (flame.mean @ np.asarray(p["R"]).T) + np.asarray(p["t"])   # mean patch, mm
        self.vidx, self.bary = unified.map_of("famos")
        self._mm: dict = {}

    def _data(self, person: str) -> tuple[np.ndarray, np.ndarray]:
        d = self._mm.get(person)
        if d is None:
            d = (_npz_memmap(self.files[person], "V"), _npz_memmap(self.files[person], "V_neutral"))
            self._mm[person] = d
        return d

    def identity(self, rng: np.random.Generator) -> str:
        return self.persons[int(rng.integers(len(self.persons)))]

    def neutral_points(self, person: str) -> np.ndarray:
        Vn = np.asarray(self._data(person)[1], dtype=np.float64)
        return np.einsum("nkd,nk->nd", Vn[self.vidx], self.bary)

    def view_mesh(self, person: str, rng: np.random.Generator, expr: bool) -> tuple[np.ndarray, np.ndarray, str]:
        from ugt import apply_sim, umeyama
        V, Vn = self._data(person)
        if expr:
            i = int(rng.integers(len(V)))
            X, tag = np.asarray(V[i], dtype=np.float64)[self.rv], "expr"
        else:
            i = -1
            X, tag = np.asarray(Vn, dtype=np.float64)[self.rv], "neutral"
        self.last_frame = i            # provenance: index of the registered frame (-1 = reference neutral)
        return apply_sim(X, *umeyama(X, self.target, scale=False)), self.faces, tag

    def describe(self) -> dict:
        out = {"name": "famos", "kind": self.kind, "n_id": self.n_id, "n_verts_work": int(len(self.rv)),
               "n_faces_work": int(len(self.faces)), "persons": len(self.persons)}
        if self.template != "flame2020" or self.excluded:
            out.update(template=self.template, excluded=self.excluded)
        return out


def build_sources(domains, unified: Unified | None = None, v_max: int = V_MAX, v_work: int = V_WORK,
                  subdiv: dict | None = None, release: bool = False, famos_exclude=(), expr_scale: float = 1.0) -> dict:
    """Sources of the domains; ``subdiv`` {domain: n} subdivides the views of those 3DMMs (opt-in, empty = none).
    ``expr_scale``: amplitude of the expressions of the 3DMMs (MMSource.scale_expression; 1 = the prior, the default; not FaMoS).
    ``release``: model to be released (RELEASE_ONLY with purpose release, FaMoS on FLAME 2023 Open without
    ``famos_exclude``); without it, the RELEASE_ONLY domains are an error."""
    gated = sorted(set(domains) & set(RELEASE_ONLY))
    if gated and not release:
        raise ValueError(f"{gated}: test/development 3DMM, only in the model to be released (release=True, "
                         "producer.py --release)")
    if famos_exclude and not release:
        raise ValueError("famos_exclude only with release=True")
    unified = unified or Unified()
    subdiv = {d: int(n) for d, n in (subdiv or {}).items() if int(n) > 0}
    bad = sorted(set(subdiv) - (set(domains) - {"famos"}))
    if bad:
        raise ValueError(f"subdivision for {bad}: they are not 3DMMs among the sources {list(domains)}")
    out = {}
    for d in domains:
        if d not in ALL_DOMAINS:
            raise ValueError(f"domain {d!r} not in {ALL_DOMAINS}")
        if d == "famos":
            out[d] = FamosSource(unified, **({"template": "flame2023", "exclude": famos_exclude} if release else {}))
        else:
            out[d] = MMSource(d, unified, v_max=v_max, v_work=v_work, **({"subdiv": subdiv[d]} if d in subdiv else {}),
                              **({"purpose": "release"} if release and d in RELEASE_ONLY else {}),
                              **({"expr_scale": float(expr_scale)} if float(expr_scale) != 1.0 else {}))
    return out
