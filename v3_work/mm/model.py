"""Common interface of the 3DMMs (``MorphableModel``) and shared samplers.

A model is always restricted to its FACE REGION (the patch of the REMESH-2 and
zero-shot sets): ``faces`` are the triangles of the patch with compacted indices, ``mean`` the mean neutral
patch, everything in the NATIVE units and frame of the model file. The canonical frame (FLAME:
+x the subject's left, +y up, +z out of the face, outward normals, millimetres) is given by
``canonical_transform``, which reads ``datasets/UNIFIED_GT/canonical_transforms.json`` if present (with
``FORMA_UGT_SPACE=open`` that of the open space, ``datasets/UNIFIED_GT_OPEN``: v3_work/unified_gt/ugt.py).

Coefficients
------------
Identity: ALWAYS standardized, ``z ~ N(0, 1)`` is the model prior. ``id_basis`` (n, 3, k)
is the displacement for +1 sigma, ``id_sigma`` (k,) the sigma of the native coefficient (1 where the basis
of the file is already scaled), ``id_mean_coef`` the mean of the native coefficient (zero except
FaceScape, whose Tucker factors are not centered). Expression: NATIVE coefficients, because
the semantics changes between models:
  - ``pca`` (BFM, FLAME, GNM, HIFI3D): in units of sigma like the identity, sampled
    N(0, s^2) over the pool, ``s`` calibrated (``expr.scale``, see ``loaders``);
  - ``blendshape`` (ICT, FaceVerse, FaceScape): weights in [0, 1], WS5 recipe
    (``experiments/ict/ict_expressions_random.py``): 3-8 active blendshapes from the pool, U(0.3, 1.0).

Roles
-----
``role`` = ``train`` | ``dev`` | ``test``. Each sampler has ``purpose`` (default
``"train"``): with ``purpose="train"`` a ``dev`` or ``test`` model raises ``RoleError``
(``assert_trainable``, a real exception: an ``assert`` would vanish with ``python -O``). Whoever generates
an evaluation set says so explicitly with ``purpose="eval"``. ``mesh`` is not protected: it does not
sample anything. ``purpose="release"``: the ONLY model to be released (decision of 13 October 2026,
design notes (not included)), trained also on the dev and test models; never in the paper runs (only
``v3_work/stream/sources.py`` asks for it, with ``release=True``).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
# space of the unified GT (v3_work/unified_gt/ugt.py: FORMA_UGT_SPACE, empty = that of E8)
UGT_SPACE = os.environ.get("FORMA_UGT_SPACE", "").strip()
UGT_DIR = REPO_ROOT / "datasets" / (f"UNIFIED_GT_{UGT_SPACE.upper()}" if UGT_SPACE else "UNIFIED_GT")
CANONICAL_JSON = UGT_DIR / "canonical_transforms.json"

ROLES = ("train", "dev", "test")
PURPOSES = ("train", "eval", "release")

# Heavy tails (design notes (not included)): per COEFFICIENT, 80% N(0,1) and 20% N(0,2^2),
# truncated at 3.5 sigma by rejection (the mode's sigma, i.e. |z| <= 3.5 in standard units).
TAIL_FRACTION = 0.2
TAIL_SIGMA = 2.0
TRUNC_SIGMA = 3.5

# WS5 recipe of the blendshape expressions (experiments/ict/ict_expressions_random.py), endpoints included.
N_ACTIVE_MIN = 3
N_ACTIVE_MAX = 8
COEF_LOW = 0.3
COEF_HIGH = 1.0

# Local deformations (sec. 2, point 2) and perturbation pairs (point 3).
RBF_AMPLITUDE_MM = (1.0, 3.0)
RBF_RADIUS_MM = (10.0, 30.0)
DELTA_SIGMA_RANGE = (0.2, 0.5)


class RoleError(RuntimeError):
    """A ``dev``/``test`` model requested by a training sampler."""


def assert_trainable(model: "MorphableModel") -> None:
    if model.role != "train":
        raise RoleError(f"{model.name}: role={model.role!r}, forbidden in the training samplers "
                        f"(design notes (not included)); for an evaluation set pass purpose='eval'")


def sample_coefficients(rng: np.random.Generator, k: int, tails: bool = True,
                        trunc: float = TRUNC_SIGMA) -> np.ndarray:
    """(k,) standardized coefficients.

    ``tails=True``: per-coefficient mixture (``TAIL_FRACTION`` at sigma ``TAIL_SIGMA``);
    ``tails=False``: N(0, 1). ``trunc`` > 0 truncates |z| <= trunc by rejection, on the SAME
    mixture component; ``trunc=0`` no truncation. With ``tails=False, trunc=0`` the
    generator stream is that of ``rng.normal(size=k)``, i.e. the sampler of the existing
    zero-shot sets (``zs_identities.py``: N(0, 1) not truncated).
    """
    scale = np.where(rng.random(k) < TAIL_FRACTION, TAIL_SIGMA, 1.0) if tails else np.ones(k)
    z = rng.normal(0.0, 1.0, size=k) * scale
    if trunc > 0:
        bad = np.abs(z) > trunc
        while bad.any():
            z[bad] = rng.normal(0.0, 1.0, size=int(bad.sum())) * scale[bad]
            bad = np.abs(z) > trunc
    return z


def sample_expression_coefficients(rng: np.random.Generator, expr: "ExpressionSpace") -> np.ndarray:
    """The sampler of ``MorphableModel.sample_expression`` without the model (and without the
    role check, which the method does): used by the workers that do not have the FaceScape core."""
    e = np.zeros(len(expr.names))
    pool = expr.pool
    if expr.kind == "blendshape":
        # same call order as make_zs_expr_topologies.sample_expression
        n_active = int(rng.integers(N_ACTIVE_MIN, N_ACTIVE_MAX + 1))
        idx = rng.choice(len(pool), size=n_active, replace=False)
        e[pool[idx]] = rng.uniform(COEF_LOW, COEF_HIGH, size=n_active)
    elif expr.kind == "pca":
        if expr.scale is None:
            raise ValueError("expression scale not calibrated (loaders.EXPR_SCALE)")
        e[pool] = rng.normal(0.0, expr.scale, size=len(pool))
    else:
        raise ValueError("no expression basis")
    for i, v in expr.fixed.items():     # BFM 2019: the mean deformation of the expressions,
        e[i] = v * (expr.scale if expr.kind == "pca" else 1.0)   # scaled like the rest
    return e


def vertex_normals(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Per-vertex normals, area-weighted mean of the triangles, in the orientation of the triangles."""
    tri = V[F]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])   # norm = 2 x area
    vn = np.zeros_like(V)
    for c in range(3):
        np.add.at(vn, F[:, c], fn)
    n = np.linalg.norm(vn, axis=1, keepdims=True)
    return vn / np.where(n > 0, n, 1.0)


def vertex_areas(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Barycentric area per vertex (one third of each incident triangle)."""
    tri = V[F]
    a = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    out = np.zeros(len(V))
    for c in range(3):
        np.add.at(out, F[:, c], a / 3.0)
    return out


def rbf_bump(V: np.ndarray, normals: np.ndarray, center: int, radius: float, amplitude: float) -> np.ndarray:
    """Bump along the normal, compactly supported Wendland C2 RBF: peak ``amplitude`` at the
    centre, zero beyond ``radius`` (Euclidean distance). Units of ``V``."""
    d = np.linalg.norm(V - V[center], axis=1) / radius
    phi = np.where(d < 1.0, (1.0 - d) ** 4 * (4.0 * d + 1.0), 0.0)
    return V + (amplitude * phi)[:, None] * normals


@dataclass(frozen=True)
class Frame:
    """NATIVE frame: which axis (with sign) points to the subject's left, up, out of the face."""

    left: str
    up: str
    forward: str
    normals: str          # "outward" | "inward": orientation of the triangles of ``faces``
    units: str
    mm_per_unit: float
    note: str = ""

    def rotation(self) -> np.ndarray:
        """R (3, 3) with x_canonical = R @ x_native: rows = native axes of left, up, forward."""
        def axis(s: str) -> np.ndarray:
            v = np.zeros(3)
            v["xyz".index(s[-1])] = -1.0 if s.startswith("-") else 1.0
            return v
        R = np.stack([axis(self.left), axis(self.up), axis(self.forward)])
        if not np.isclose(np.linalg.det(R), 1.0):
            raise ValueError(f"frame {self}: axes not right-handed (det {np.linalg.det(R):+.0f})")
        return R


@dataclass
class ExpressionSpace:
    kind: str                         # "pca" | "blendshape" | "none"
    names: list[str]
    pool: np.ndarray                  # samplable indices
    basis: np.ndarray | None = None   # (n, 3, ke) for the linear models, native per coefficient
    scale: float = 1.0                # pca: sigma of the sampled coefficients
    note: str = ""
    fixed: dict = field(default_factory=dict)   # fixed coefficients (x scale if pca) in every expression


@dataclass
class MorphableModel:
    name: str
    role: str
    faces: np.ndarray                 # (m, 3) int32, compacted patch
    mean: np.ndarray                  # (n, 3) float64, mean neutral patch, native units
    id_basis: np.ndarray              # (n, 3, k): +1 sigma per standardized coefficient
    id_sigma: np.ndarray              # (k,) sigma of the native coefficient
    expr: ExpressionSpace
    frame: Frame
    landmarks: np.ndarray | None = None        # indices in the patch
    landmark_ids: np.ndarray | None = None     # landmark number in the scheme
    landmark_scheme: str | None = None
    landmark_names: list[str] | None = None    # schemes with names (BFM 2019)
    id_mean_coef: np.ndarray | None = None     # mean of the native coefficient (FaceScape)
    region: str = ""
    region_vertices: np.ndarray | None = None  # indices in the full native topology
    info: dict = field(default_factory=dict)
    aliases: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.role not in ROLES:
            raise ValueError(f"{self.name}: role {self.role!r} not in {ROLES}")
        self.faces = np.ascontiguousarray(self.faces, dtype=np.int32)
        if self.faces.min() < 0 or self.faces.max() != len(self.mean) - 1:
            raise ValueError(f"{self.name}: faces in [{self.faces.min()}, {self.faces.max()}] "
                             f"for {len(self.mean)} vertices")

    # ------------------------------------------------------------------ dimensions
    @property
    def n_verts(self) -> int:
        return len(self.mean)

    @property
    def n_id(self) -> int:
        return int(self.id_basis.shape[2])

    @property
    def n_expr(self) -> int:
        return len(self.expr.names)

    # ------------------------------------------------------------------ forward
    def native_identity(self, id_z: np.ndarray) -> np.ndarray:
        """Coefficients in the file format: mean + sigma * z."""
        z = np.asarray(id_z, dtype=np.float64)
        mu = 0.0 if self.id_mean_coef is None else self.id_mean_coef
        return mu + self.id_sigma * z

    def expr_basis_at(self, id_z: np.ndarray | None = None) -> np.ndarray:
        """(n, 3, ke) expression basis; in the linear models it does not depend on the identity."""
        if self.expr.basis is None:
            raise ValueError(f"{self.name}: no expression basis")
        return self.expr.basis

    def mesh(self, id_z: np.ndarray | None = None, expr: np.ndarray | None = None) -> np.ndarray:
        """Vertices (n, 3) float64 of the patch, native units and frame. ``None`` = mean / neutral."""
        V = self.mean.copy()
        if id_z is not None:
            z = np.asarray(id_z, dtype=np.float64).ravel()
            if len(z) != self.n_id:
                raise ValueError(f"{self.name}: {len(z)} identity coefficients, expected {self.n_id}")
            V += self.id_basis @ z
        if expr is not None:
            e = np.asarray(expr, dtype=np.float64).ravel()
            if len(e) != self.n_expr:
                raise ValueError(f"{self.name}: {len(e)} expression coefficients, expected {self.n_expr}")
            V += self.expr_basis_at(id_z) @ e
        return V

    def landmark_positions(self, V: np.ndarray) -> np.ndarray | None:
        return None if self.landmarks is None else np.asarray(V)[self.landmarks]

    # ------------------------------------------------------------------ samplers
    def _guard(self, purpose: str) -> None:
        if purpose not in PURPOSES:
            raise ValueError(f"purpose {purpose!r} not in {PURPOSES}")
        if purpose == "train":
            assert_trainable(self)

    def sample_identity(self, rng: np.random.Generator, tails: bool = True, trunc: float = TRUNC_SIGMA,
                        purpose: str = "train") -> np.ndarray:
        """(k,) standardized coefficients; see ``sample_coefficients``."""
        self._guard(purpose)
        return sample_coefficients(rng, self.n_id, tails=tails, trunc=trunc)

    def sample_expression(self, rng: np.random.Generator, purpose: str = "train") -> np.ndarray:
        """(ke,) NATIVE expression coefficients, dense (zero outside the active ones / the pool)."""
        self._guard(purpose)
        return sample_expression_coefficients(rng, self.expr)

    def local_rbf_deform(self, verts: np.ndarray, rng: np.random.Generator, n_bumps: int = 1,
                         purpose: str = "train", return_params: bool = False):
        """RBF bump along the normal: amplitude U(1, 3) mm with random sign, support radius
        U(10, 30) mm, centre on a vertex chosen by area. ``verts`` in the topology of the patch
        and in native units (the measures in mm go through ``frame.mm_per_unit``)."""
        self._guard(purpose)
        V = np.asarray(verts, dtype=np.float64)
        if V.shape != self.mean.shape:
            raise ValueError(f"{self.name}: verts {V.shape}, expected {self.mean.shape} (topology of the patch)")
        params = []
        for _ in range(n_bumps):
            area = vertex_areas(V, self.faces)
            center = int(rng.choice(len(V), p=area / area.sum()))
            radius_mm = float(rng.uniform(*RBF_RADIUS_MM))
            amp_mm = float(rng.uniform(*RBF_AMPLITUDE_MM)) * (1.0 if rng.random() < 0.5 else -1.0)
            V = rbf_bump(V, vertex_normals(V, self.faces), center,
                         radius_mm / self.frame.mm_per_unit, amp_mm / self.frame.mm_per_unit)
            params.append({"center": center, "radius_mm": radius_mm, "amplitude_mm": amp_mm})
        return (V, params) if return_params else V

    def perturbation_pair(self, id_z: np.ndarray, delta_sigma: float | None, rng: np.random.Generator,
                          expr: np.ndarray | None = None, purpose: str = "train"):
        """Pair (X, X + delta): ``delta`` ~ N(0, delta_sigma^2) per standardized coefficient,
        ``delta_sigma`` in [0.2, 0.5] (``None`` = drawn uniformly). Per coefficient, not in
        norm: the expected distance in coefficient space is ``delta_sigma / sqrt(2)`` of
        that between two independent identities (14-35%), whatever the number of modes.
        Returns ``(V_a, V_b, id_b, delta_sigma)``; same expression ``expr`` on both sides."""
        self._guard(purpose)
        lo, hi = DELTA_SIGMA_RANGE
        if delta_sigma is None:
            delta_sigma = float(rng.uniform(lo, hi))
        if not lo <= delta_sigma <= hi:
            raise ValueError(f"delta_sigma {delta_sigma} outside [{lo}, {hi}]")
        id_a = np.asarray(id_z, dtype=np.float64)
        id_b = id_a + rng.normal(0.0, delta_sigma, size=self.n_id)
        return self.mesh(id_a, expr), self.mesh(id_b, expr), id_b, delta_sigma

    # ------------------------------------------------------------------ canonical frame
    def canonical_params(self, json_path: Path | str | None = None) -> dict:
        """``{scale, R, t, flip_faces, source}`` with x_can = scale * R @ x + t (mm).

        From the JSON of ``datasets/UNIFIED_GT/canonical_transforms.json`` (or ``FORMA_MM_CANONICAL_JSON``)
        if it exists and has an entry for the model (name or alias), otherwise from the native frame: only
        axes and units, no translation. Caution: the similarity of the JSON (unified.py) brings
        the mean template of the domain ONTO the FLAME mean, scale included, so it is not a pure
        change of units (BFM 1.04e-3 instead of 1e-3); the library's measures in mm (RBF bump)
        always use ``frame.mm_per_unit``."""
        path = Path(json_path or os.environ.get("FORMA_MM_CANONICAL_JSON", "") or CANONICAL_JSON)
        entry = _json_entry(path, (self.name,) + tuple(self.aliases)) if path.is_file() else None
        if entry is not None:
            p = _parse_entry(entry, path)
            if p.get("flip_faces") is None:
                p["flip_faces"] = self.frame.normals == "inward"
            p["source"] = f"json:{path}"
            return p
        return {"scale": float(self.frame.mm_per_unit), "R": self.frame.rotation(), "t": np.zeros(3),
                "flip_faces": self.frame.normals == "inward", "source": "fallback (axes and units of the native frame)"}

    def canonical_transform(self, verts: np.ndarray, faces: np.ndarray | None = None,
                            json_path: Path | str | None = None):
        """Vertices in the canonical frame in mm; with ``faces``, also the triangles with outward orientation."""
        p = self.canonical_params(json_path)
        Vc = p["scale"] * (np.asarray(verts, dtype=np.float64) @ p["R"].T) + p["t"]
        if faces is None:
            return Vc
        F = np.asarray(faces)
        return Vc, (np.ascontiguousarray(F[:, ::-1]) if p["flip_faces"] else F)

    # ------------------------------------------------------------------ description
    def describe(self) -> dict:
        return {
            "name": self.name, "role": self.role, "region": self.region,
            "n_verts": self.n_verts, "n_faces": int(len(self.faces)),
            "n_id": self.n_id, "n_expr": self.n_expr, "expr_kind": self.expr.kind,
            "expr_pool": int(len(self.expr.pool)), "expr_scale": self.expr.scale, "expr_note": self.expr.note,
            "id_sigma_first5": [float(x) for x in self.id_sigma[:5]],
            "landmark_scheme": self.landmark_scheme,
            "n_landmarks": None if self.landmarks is None else int(len(self.landmarks)),
            "frame": {k: getattr(self.frame, k) for k in ("left", "up", "forward", "normals", "units",
                                                          "mm_per_unit", "note")},
            "info": self.info,
        }


@dataclass
class BilinearModel(MorphableModel):
    """FaceScape: V = sum_e a_e C_e @ (mu + sigma * z), expression and identity not separable.

    ``core`` (3n, 52, k_file) is restricted to the patch; ``expr_mix`` (52, 52) maps the columns
    of the file's expression basis onto the 52 RAW expressions (0 is the neutral): identity
    for file 300, U_exp^T for file 50 with PCA on the expressions. ``mean`` and ``id_basis``
    are those of the neutral (linear in the identity). The expression weights of the API are the 51
    RESIDUALS of the FaceScape toolkit: a = (1 - sum w) e_0 + sum_k w_k e_k."""

    core: np.ndarray | None = None
    expr_mix: np.ndarray | None = None

    def _abs_weights(self, w: np.ndarray) -> np.ndarray:
        a = np.zeros(self.n_expr + 1)
        a[0] = 1.0 - float(np.sum(w))
        a[1:] = w
        return a

    def _identity_core(self, id_z: np.ndarray | None) -> np.ndarray:
        """(3n, 52) = core @ native coefficients, in the RAW expression basis (52)."""
        w = self.native_identity(np.zeros(self.n_id) if id_z is None else id_z).astype(np.float32)
        M = (self.core @ w).astype(np.float64)                    # (3n, 52) in the file basis
        return M @ self.expr_mix                                  # columns = raw expressions

    def expr_basis_at(self, id_z: np.ndarray | None = None) -> np.ndarray:
        M = self._identity_core(id_z)
        D = M[:, 1:] - M[:, :1]                                   # residuals against the neutral
        return D.reshape(self.n_verts, 3, self.n_expr)

    def mesh(self, id_z: np.ndarray | None = None, expr: np.ndarray | None = None) -> np.ndarray:
        if expr is None:
            return MorphableModel.mesh(self, id_z, None)
        e = np.asarray(expr, dtype=np.float64).ravel()
        if len(e) != self.n_expr:
            raise ValueError(f"{self.name}: {len(e)} expression coefficients, expected {self.n_expr}")
        if id_z is not None and len(np.ravel(id_z)) != self.n_id:
            raise ValueError(f"{self.name}: {len(np.ravel(id_z))} identity coefficients, expected {self.n_id}")
        return (self._identity_core(id_z) @ self._abs_weights(e)).reshape(self.n_verts, 3)


# ---------------------------------------------------------------------- frames JSON

@lru_cache(maxsize=8)
def _read_json(path: str, mtime_ns: int, size: int) -> dict:
    """The frames JSON, re-read only if it changes (``canonical_transform`` is called for every mesh)."""
    return json.loads(Path(path).read_text())


def _json_entry(path: Path, names: tuple[str, ...]) -> dict | None:
    """Entry of the model in ``{"domains": {name: entry}}`` (the format of v3_work/unified_gt/unified.py),
    ``{"models": {...}}`` or ``{name: entry}``."""
    st = Path(path).stat()
    data = _read_json(str(path), st.st_mtime_ns, st.st_size)
    table = (data.get("domains") or data.get("models") or data) if isinstance(data, dict) else {}
    for n in names:
        if isinstance(table.get(n), dict):
            return table[n]
    return None


def _parse_entry(e: dict, path: Path) -> dict:
    """Similarity from the NATIVE coordinates to the canonical frame in mm: ``matrix`` (4x4 or 3x4, A = s R)
    or ``R``/``rotation`` + ``t``/``translation`` + ``s``/``scale``; ``flip_faces`` optional."""
    if "matrix" in e:
        M = np.asarray(e["matrix"], dtype=np.float64)
        A, t = M[:3, :3], M[:3, 3]
        det = float(np.linalg.det(A))
        if det <= 0:
            raise ValueError(f"{path}: matrix with determinant {det:+.3g} (reflection or degenerate)")
        s = det ** (1.0 / 3.0)
        R = A / s
    else:
        R = np.asarray(e.get("R", e.get("rotation", np.eye(3))), dtype=np.float64)
        t = np.asarray(e.get("t", e.get("translation", np.zeros(3))), dtype=np.float64)
        s = float(e.get("s", e.get("scale", 1.0)))
    if not np.allclose(R @ R.T, np.eye(3), atol=1e-4) or not np.isclose(np.linalg.det(R), 1.0, atol=1e-4):
        raise ValueError(f"{path}: R is not a proper rotation")
    flip = e.get("flip_faces")
    return {"scale": float(s), "R": R, "t": np.asarray(t, dtype=np.float64).reshape(3),
            "flip_faces": None if flip is None else bool(flip)}
