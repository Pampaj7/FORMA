"""Data multipliers: identity hybrids across 3DMMs, expression transfer, RBF bumps, on the fly.

    from v3_work.mm_aug import AugConfig, sample_view_spec
    cfg = AugConfig()                                  # probabilities of the kinds in cfg.p_kind
    spec = sample_view_spec(np.random.default_rng(0), cfg)
    spec["V"], spec["F"]          # view in the canonical frame of the stream (sources.MMSource.view_mesh), float64 / int32
    spec["neutral_points"]        # (1478, 3) NEUTRAL shape on the unified region, native units of the template
    spec["gt_domain"]             # key for stream/targets.CanonTargets: FR, SR and S_i from neutral_points
    spec["provenance"]            # everything needed to regenerate the sample (rebuild_view_spec) and filter it by license

Kinds (``KINDS``), per view; the template A is always a training model of the stream (``TEMPLATES``):
  pure           identity of A (wide tails of the library) and, with ``p_expr``, an expression from the prior of A;
                 ``famos`` (if in ``templates``): a TRAIN person, neutral or a registered frame;
  hybrid         X = mean_A + alpha Delta_A + beta T_{B->A}(Delta_B), B != A: Delta = identity minus mean;
                 (alpha, beta) = (cos theta, sin theta), theta ~ U(``theta_deg``): the variance of two independent
                 deformations stays that of one. Native expression of A with ``p_expr``;
  expr_transfer  identity of A and an expression of B != A (FLAME 100, GNM 383, ICT 53, BFM 2019 100 with their
                 prior) or of FaMoS TRAIN (frame minus neutral of the same person, robust rigid fit on the neutral);
  rbf            identity of A plus 1-3 RBF bumps of the library (amplitude 1-3 mm, radius 10-30 mm) centred
                 in the region: the bump is part of the identity, hence also of the GT neutral.

Transport (``transfer.RegionTransfer``): the field of B on the points of the unified region, in the FLAME frame in true mm,
carried to the vertices of A (barycentric inside the region, biharmonic blending in a 40 mm band outside,
zero beyond). GT: the neutral on the region points is EXACT, mean_u + alpha id_u z_A + beta g_B (the transport is
interpolating on the points), hence FR/SR of the sample are those of the shape generated on template A. An expression
(native or transferred) never enters the neutral.

Validity (``cfg.validate``): ``cheap`` = flipped and degenerate triangles against the template, ``full`` = also the
NEW self-intersections, i.e. with at least one triangle outside the zone already intersected in the template, dilated by 2
rings (the lips of the mean interpenetrate at the mouth corners); thresholds per template = p99 of the pure samples of the same template (``thresholds.json``, ``stats.py
--calibrate``): a sample must not be worse than those the native model generates. A rejected
sample is redrawn (same generator, up to ``max_tries``), then it falls back to the pure one.

Determinism and provenance: ``sample_view_spec`` draws a single integer from the generator, the sample seed;
everything else comes from ``default_rng(seed)`` (``view_spec_from_seed``). ``provenance`` has the seed, the kind, the
sources with alpha and beta, all the coefficients, the bumps, the FaMoS person and frame, the attempts, and the
licenses: ``rebuild_view_spec(provenance)`` rebuilds the view from the coefficients without a generator (same
arrays, bit for bit). License of the sample = the most restrictive of the sources (``LICENSES``, ``redistributable``).
Nothing is written to disk.
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
for _p in (REPO_ROOT, REPO_ROOT / "v3_work" / "stream", REPO_ROOT / "v3_work" / "unified_gt",
           REPO_ROOT / "v3_work" / "canonical_gt"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from . import transfer as TR  # noqa: E402

AUG_VERSION = "mm_aug-1"
TEMPLATES = ("bfm2019", "ict", "gnm", "flame2020")          # the training 3DMMs of the stream
EXPR_SOURCES = TEMPLATES + ("famos",)
# FLAME 2023 Open (CC BY 4.0, the FLAME of the massive run and of the open core): same topology, region and units as
# FLAME 2020, hence admitted as template and source; validity thresholds those of FLAME 2020 (THRESHOLD_ALIAS)
ALL_TEMPLATES = TEMPLATES + ("flame2023",)
ALL_SOURCES = ALL_TEMPLATES + ("famos",)
THRESHOLD_ALIAS = {"flame2023": "flame2020"}
KINDS = ("pure", "hybrid", "expr_transfer", "rbf")
THRESHOLDS_JSON = THIS_DIR / "thresholds.json"
PHYSICAL_UNITS = {"mm", "cm", "m", "um"}                     # declared units (the GT size is reliable)
SI_ZONE_RINGS = 2                                            # dilation of the zone already intersected in the template

# Licenses of the sources. ``redistributable``: a derivative can be published. ``evidence``: where we read it;
# "not verified in the repo" = to be checked before a release. A sample inherits the most restrictive one.
LICENSES = {
    "ict": {"license": "MIT", "redistributable": True, "evidence": "external/ICT-FaceKit/LICENSE"},
    "gnm": {"license": "Apache-2.0", "redistributable": True, "evidence": "~design notes (not included)"},
    "flame2023": {"license": "CC-BY-4.0 (FLAME 2023 Open, usage restrictions)", "redistributable": True,
                  "evidence": "release/LICENSE_MATRIX.md"},
    "flame2020": {"license": "FLAME (MPI-IS), non-commercial research only", "redistributable": False,
                  "evidence": "not verified in the repo"},
    "bfm2019": {"license": "BFM 2019 (Univ. Basel), non-commercial research only", "redistributable": False,
                "evidence": "not verified in the repo"},
    "famos": {"license": "FaMoS (MPI-IS), non-commercial research only", "redistributable": False,
              "evidence": "design notes (not included) (MPI license)"},
}


@dataclass(frozen=True)
class AugConfig:
    p_kind: tuple = (("pure", 0.4), ("hybrid", 0.3), ("expr_transfer", 0.15), ("rbf", 0.15))
    templates: tuple = TEMPLATES          # template A; "famos" here = FaMoS also as a pure domain
    hybrid_sources: tuple = TEMPLATES     # B of the hybrids
    expr_sources: tuple = EXPR_SOURCES    # B of the expression transfers
    p_expr: float = 0.6                   # native expression in the pure, hybrid, rbf views
    theta_deg: tuple = (0.0, 90.0)        # (alpha, beta) = (cos, sin) theta
    n_bumps: tuple = (1, 3)
    validate: str = "cheap"               # none | cheap | full
    max_tries: int = 10
    band_mm: float = TR.BAND_MM

    def kind_probs(self) -> dict:
        p = {k: float(v) for k, v in self.p_kind}
        bad = set(p) - set(KINDS)
        if bad:
            raise ValueError(f"unknown kinds: {bad}")
        tot = sum(p.values())
        return {k: v / tot for k, v in p.items() if v > 0}

    def to_dict(self) -> dict:
        return {k: (list(map(list, v)) if k == "p_kind" else list(v) if isinstance(v, tuple) else v)
                for k, v in self.__dict__.items()}


def config_from_dict(d: dict) -> AugConfig:
    d = dict(d)
    d["p_kind"] = tuple((k, float(v)) for k, v in d["p_kind"])
    for k in ("templates", "hybrid_sources", "expr_sources", "theta_deg", "n_bumps"):
        d[k] = tuple(d[k])
    return AugConfig(**d)


# ------------------------------------------------------------------------------------------- domains

def _project(basis: np.ndarray, tri: np.ndarray, bary: np.ndarray) -> np.ndarray:
    if basis.ndim == 2:
        return np.einsum("qkd,qk->qd", basis[tri], bary)
    return np.einsum("qkdj,qk->qdj", basis[tri], bary)


class Template:
    """A 3DMM of the stream (``sources.MMSource``) with frames in true mm, transport and maps to the region."""

    def __init__(self, src, F_u: np.ndarray, band_mm: float):
        self.src, self.name, self.model = src, src.name, src.model
        self.u = float(self.model.frame.mm_per_unit)
        self.R = np.asarray(src.canon["R"], dtype=np.float64)
        self.faces = np.asarray(src.faces)
        # expression basis on the region points (MMSource projects only mean and identity)
        vidx, bary = _UNI().map_of(self.name)
        rv = np.asarray(self.model.region_vertices if self.model.region_vertices is not None
                        else np.arange(self.model.n_verts))
        pos = np.searchsorted(rv, vidx)
        self.ex_u = _project(self.model.expr.basis, pos, bary)
        self.ref_mm = self.to_mm(src.mean_w)
        self.rt = TR.RegionTransfer(self.ref_mm, self.faces, self.to_mm(src.mean_u), F_u, band_mm=band_mm)
        # region points on the working topology (for the bumps: GT from the mesh)
        self.u2w_tri, self.u2w_bary, self.u2w_dist = TR.closest_on_mesh(self.to_mm(src.mean_u), self.ref_mm,
                                                                         self.faces)
        self.inside_idx = np.flatnonzero(self.rt.inside)
        self.size_ok = self.model.frame.units in PHYSICAL_UNITS

    def to_mm(self, X: np.ndarray) -> np.ndarray:
        """Native -> FLAME frame in true mm (canonical rotation of the stream, declared unit; no translation:
        valid for positions and displacements)."""
        return self.u * (np.asarray(X, dtype=np.float64) @ self.R.T)

    def from_mm(self, Y: np.ndarray) -> np.ndarray:
        return (np.asarray(Y, dtype=np.float64) @ self.R) / self.u

    def u2w(self, D: np.ndarray) -> np.ndarray:
        """Field (n_w, 3) on the working vertices -> region points (barycentric on the working topology)."""
        return np.einsum("qkd,qk->qd", np.asarray(D)[self.faces[self.u2w_tri]], self.u2w_bary)

    def canonical(self, V: np.ndarray) -> np.ndarray:
        """The view in the stream frame (MMSource.view_mesh): similarity of the json."""
        c = self.src.canon
        return c["scale"] * (V @ np.asarray(c["R"]).T) + np.asarray(c["t"])

    def mm_factor(self) -> float:
        """True mm per unit of the canonical view (= targets.CanonTargets.mm_factor)."""
        return self.u / float(self.src.canon["scale"])


class Famos:
    """FaMoS TRAIN (``sources.FamosSource``): real expressions = frame - neutral of the same person."""

    def __init__(self, src, flame_ref_u_mm: np.ndarray, w: np.ndarray):
        self.src, self.persons = src, src.persons
        self.ref, self.w = flame_ref_u_mm, w

    def n_frames(self, person: str) -> int:
        return int(len(self.src._data(person)[0]))

    def points(self, X: np.ndarray) -> np.ndarray:
        return np.einsum("nkd,nk->nd", np.asarray(X, dtype=np.float64)[self.src.vidx], self.src.bary)

    def expression_mm(self, person: str, frame: int) -> np.ndarray:
        """g (n_u, 3) in the FLAME frame in mm: frame aligned to the neutral with the robust rigid fit (Tukey, like the
        FR GT: the expression does not drag the pose), minus the neutral, rotated with the neutral rigid -> FLAME mean."""
        V, Vn = self.src._data(person)
        Pn, Pf = self.points(Vn), self.points(V[int(frame)])
        A = robust_rigid(Pf, Pn, self.w)
        _, R0, _ = rigid(Pn, self.ref, self.w)
        return (A - Pn) @ R0.T


def rigid(X: np.ndarray, Y: np.ndarray, w: np.ndarray):
    import cgt
    R, t = cgt.rigid_fit(X[None], Y, w[None])
    return np.einsum("vb,ab->va", X, R[0]) + t[0], R[0], t[0]


def robust_rigid(X: np.ndarray, Y: np.ndarray, w: np.ndarray, n_iter: int = 50) -> np.ndarray:
    """X rigidly aligned onto Y: IRLS with Tukey (c = 3 weighted medians), the rule of ``cgt.rigid_robust``."""
    import cgt
    A, _, _ = rigid(X, Y, w)
    for _ in range(n_iter):
        r = np.linalg.norm(A - Y, axis=1)
        c = max(cgt.TUKEY_C * float(cgt.weighted_median(r[None], w)[0]), 1e-12)
        psi = np.clip(1.0 - (r / c) ** 2, 0.0, None) ** 2
        A2, _, _ = rigid(X, Y, w * psi)
        done = np.abs(A2 - A).max() < 1e-9
        A = A2
        if done:
            break
    return A


@lru_cache(maxsize=1)
def _UNI():
    import sources as S
    return S.Unified()


class AugLibrary:
    """Models, transports and thresholds, loaded once per process (the producers fork afterwards)."""

    def __init__(self, cfg: AugConfig):
        import sources as S
        need = set(cfg.templates) | set(cfg.hybrid_sources) | set(cfg.expr_sources)
        bad = need - set(ALL_SOURCES)
        if bad:
            raise ValueError(f"non-training or unknown sources: {bad} (allowed {ALL_SOURCES})")
        self.uni = _UNI()
        self.F_u = self.uni.sp.z["F"]
        mm = sorted(need - {"famos"}, key=ALL_TEMPLATES.index)
        srcs = S.build_sources(mm + (["famos"] if "famos" in need else []), self.uni)
        self.srcs = srcs
        self.tpl = {d: Template(srcs[d], self.F_u, cfg.band_mm) for d in mm}
        self.famos = None
        if "famos" in need:
            fl = self.tpl.get("flame2020") or Template(S.MMSource("flame2020", self.uni), self.F_u, cfg.band_mm)
            self.famos = Famos(srcs["famos"], fl.to_mm(fl.src.mean_u), self.uni.sp.W)
        self.thresholds = json.loads(THRESHOLDS_JSON.read_text()) if THRESHOLDS_JSON.exists() else {}
        self._targets = None

    def targets(self):
        """``stream/targets.CanonTargets`` with the frames of these models (FR, SR, S_i from the neutral)."""
        if self._targets is None:
            from targets import CanonTargets
            self._targets = CanonTargets(self.srcs)
        return self._targets


@lru_cache(maxsize=4)
def get_library(cfg: AugConfig) -> AugLibrary:
    return AugLibrary(cfg)


# ------------------------------------------------------------------------------------------ draws

def _lst(x) -> list:
    return [float(v) for v in np.asarray(x, dtype=np.float64).ravel()]


def draw_identity(rng: np.random.Generator, kind: str, A: str, cfg: AugConfig, lib: AugLibrary) -> dict:
    """Explicit parameters of the identity (kind ``pure`` | ``hybrid`` | ``rbf``) on template A."""
    if A == "famos":
        return {"kind": "pure", "A": "famos", "person": lib.famos.persons[int(rng.integers(len(lib.famos.persons)))]}
    t = lib.tpl[A]
    ident = {"kind": kind, "A": A, "z_A": _lst(t.model.sample_identity(rng))}
    if kind == "hybrid":
        Bs = [b for b in cfg.hybrid_sources if b != A]
        B = Bs[int(rng.integers(len(Bs)))]
        theta = float(np.radians(rng.uniform(*cfg.theta_deg)))
        ident.update(B=B, z_B=_lst(lib.tpl[B].model.sample_identity(rng)), theta_deg=float(np.degrees(theta)),
                     alpha=float(np.cos(theta)), beta=float(np.sin(theta)))
    elif kind == "rbf":
        from v3_work.mm.model import RBF_AMPLITUDE_MM, RBF_RADIUS_MM
        n = int(rng.integers(cfg.n_bumps[0], cfg.n_bumps[1] + 1))
        V = t.ref_mm + t.to_mm(t.src.id_w @ np.asarray(ident["z_A"]))
        area = _vertex_areas(V, t.faces)[t.inside_idx]
        bumps = []
        for _ in range(n):
            bumps.append({"center": int(t.inside_idx[int(rng.choice(len(area), p=area / area.sum()))]),
                          "radius_mm": float(rng.uniform(*RBF_RADIUS_MM)),
                          "amplitude_mm": float(rng.uniform(*RBF_AMPLITUDE_MM)) * (1.0 if rng.random() < 0.5 else -1.0)})
        ident["bumps"] = bumps
    elif kind != "pure":
        raise ValueError(kind)
    return ident


def draw_expression(rng: np.random.Generator, A: str, mode: str, cfg: AugConfig, lib: AugLibrary) -> dict | None:
    """``mode``: ``none`` | ``native`` (prior of A) | ``transfer`` (B != A from ``expr_sources``)."""
    if mode == "none":
        return None
    if mode == "native":
        return {"mode": "native", "source": A, "coef": _lst(lib.tpl[A].model.sample_expression(rng))}
    Bs = [b for b in cfg.expr_sources if b != A]
    B = Bs[int(rng.integers(len(Bs)))]
    if B == "famos":
        person = lib.famos.persons[int(rng.integers(len(lib.famos.persons)))]
        return {"mode": "transfer", "source": "famos", "person": person,
                "frame": int(rng.integers(lib.famos.n_frames(person)))}
    return {"mode": "transfer", "source": B, "coef": _lst(lib.tpl[B].model.sample_expression(rng))}


def _vertex_areas(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    a = 0.5 * np.linalg.norm(TR.face_normals(V, F, unit=False), axis=1) / 3.0
    out = np.zeros(len(V))
    for k in range(3):
        np.add.at(out, F[:, k], a)
    return out


# ------------------------------------------------------------------------------------------ construction

def build_identity(ident: dict, lib: AugLibrary) -> tuple[np.ndarray, np.ndarray]:
    """(neutral on the working vertices, neutral on the region points), native units of A. Deterministic."""
    t = lib.tpl[ident["A"]]
    s = t.src
    z = np.asarray(ident["z_A"], dtype=np.float64)
    if ident["kind"] == "hybrid":
        tb = lib.tpl[ident["B"]]
        g = tb.to_mm(tb.src.id_u @ np.asarray(ident["z_B"], dtype=np.float64))     # Delta_B, mm, FLAME frame
        a, b = float(ident["alpha"]), float(ident["beta"])
        Vw = s.mean_w + a * (s.id_w @ z) + b * t.from_mm(t.rt.apply(g))
        P = s.mean_u + a * (s.id_u @ z) + b * t.from_mm(g)                        # exact on the points
        return Vw, P
    Vw, P = s.mean_w + s.id_w @ z, s.mean_u + s.id_u @ z
    if ident["kind"] == "rbf":
        from v3_work.mm.model import rbf_bump, vertex_normals
        X0 = t.to_mm(Vw)
        X = X0
        for bp in ident["bumps"]:
            X = rbf_bump(X, vertex_normals(X, t.faces), bp["center"], bp["radius_mm"], bp["amplitude_mm"])
        D = t.from_mm(X - X0)
        Vw, P = Vw + D, P + t.u2w(D)
    return Vw, P


def build_expression(expr: dict | None, A: str, lib: AugLibrary) -> np.ndarray | None:
    """Expression displacement (n_w, 3) on the working vertices of A, native units."""
    if expr is None:
        return None
    t = lib.tpl[A]
    if expr["mode"] == "native":
        return t.src.ex_w @ np.asarray(expr["coef"], dtype=np.float64)
    if expr["source"] == "famos":
        g = lib.famos.expression_mm(expr["person"], expr["frame"])
    else:
        tb = lib.tpl[expr["source"]]
        g = tb.to_mm(tb.ex_u @ np.asarray(expr["coef"], dtype=np.float64))
    return t.from_mm(t.rt.apply(g))


def _famos_view(ident: dict, expr: dict | None, lib: AugLibrary) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    from ugt import apply_sim, umeyama
    src = lib.famos.src
    V, Vn = src._data(ident["person"])
    X = np.asarray(V[expr["frame"]] if expr else Vn, dtype=np.float64)[src.rv]
    return apply_sim(X, *umeyama(X, src.target, scale=False)), src.faces, src.neutral_points(ident["person"])


# ------------------------------------------------------------------------------------------ licenses

def license_of(sources: list[str]) -> dict:
    lic = {s: LICENSES[s] for s in sources}
    red = all(v["redistributable"] for v in lic.values())
    restrictive = [s for s in sources if not LICENSES[s]["redistributable"]]
    return {"sources": lic, "redistributable": red,
            "license": "; ".join(sorted({LICENSES[s]["license"] for s in (restrictive or sources)}))}


def _sources_of(ident: dict, expr: dict | None) -> list[str]:
    out = [ident["A"]]
    if ident.get("B"):
        out.append(ident["B"])
    if expr is not None and expr.get("source") and expr["source"] not in out:
        out.append(expr["source"])
    return out


# ------------------------------------------------------------------------------------------ API

def assemble(prov: dict, lib: AugLibrary, check: str = "none") -> dict:
    """The view from the explicit parameters of ``prov`` (identity, expression): no generator."""
    ident, expr = prov["identity"], prov["expression"]
    A = ident["A"]
    if A == "famos":
        V, F, P = _famos_view(ident, expr, lib)
        out = {"V": V, "F": F, "neutral_points": P, "gt_domain": "famos", "mm_factor": 1.0, "size_mask": True,
               "checks": None}
    else:
        t = lib.tpl[A]
        Vw, P = build_identity(ident, lib)
        D = build_expression(expr, A, lib)
        Vn = Vw if D is None else Vw + D
        checks = None
        if check != "none":
            X = t.to_mm(Vn)
            checks = TR.mesh_checks(X, t.faces, t.ref_mm, full=False)
            if check == "full" and checks["finite"]:
                checks["self_intersections_new"] = _new_intersections(t, X)
        size_ok = t.size_ok and (ident.get("B") is None or lib.tpl[ident["B"]].size_ok)
        out = {"V": t.canonical(Vn), "F": t.faces, "neutral_points": P, "gt_domain": A,
               "mm_factor": t.mm_factor(), "size_mask": bool(size_ok), "checks": checks}
    out.update(template=A, kind=prov["kind"], expr="neutral" if expr is None else "expr", provenance=prov)
    return out


def _new_intersections(t: Template, X: np.ndarray) -> int:
    """NEW self-intersections: pairs with at least one triangle outside the zone already intersected in the template (the
    vertices of the triangles that intersect in the mean, dilated by ``SI_ZONE_RINGS`` rings: the lips of the
    mean interpenetrate at the mouth corners, and every identity moves those pairs a little)."""
    if not hasattr(t, "_si_zone"):
        si = TR.self_intersections(t.ref_mm, t.faces)
        zone = np.zeros(len(t.ref_mm), dtype=bool)
        zone[t.faces[si.ravel()].ravel()] = True
        E = t.rt.edges
        for _ in range(SI_ZONE_RINGS):
            z = zone.copy()
            z[E[:, 0][zone[E[:, 1]]]] = True
            z[E[:, 1][zone[E[:, 0]]]] = True
            zone = z
        t._si_zone = zone[t.faces].any(1)                 # triangles touching the zone
    si = TR.self_intersections(X, t.faces)
    return int((~(t._si_zone[si[:, 0]] & t._si_zone[si[:, 1]])).sum()) if len(si) else 0


def valid(spec: dict, lib: AugLibrary) -> bool:
    c = spec["checks"]
    if c is None:
        return True
    th = lib.thresholds.get(THRESHOLD_ALIAS.get(spec["template"], spec["template"]), {})
    if not c["finite"]:
        return False
    if c["flipped"] > th.get("flipped", 0) or c["degenerate"] > th.get("degenerate", 0):
        return False
    if "self_intersections_new" in c and c["self_intersections_new"] > th.get("self_intersections_new", 0):
        return False
    return True


def draw_view(rng: np.random.Generator, kind: str, A: str, cfg: AugConfig, lib: AugLibrary) -> dict:
    """Explicit parameters (identity, expression) of a view of kind ``kind`` on template A."""
    if A == "famos":
        ident = draw_identity(rng, "pure", A, cfg, lib)
        expr = None
        if rng.random() < cfg.p_expr:
            expr = {"mode": "frame", "frame": int(rng.integers(lib.famos.n_frames(ident["person"])))}
        return {"identity": ident, "expression": expr}
    ident = draw_identity(rng, "pure" if kind == "expr_transfer" else kind, A, cfg, lib)
    if kind == "expr_transfer":
        mode = "transfer"
    else:
        mode = "native" if rng.random() < cfg.p_expr else "none"
    return {"identity": ident, "expression": draw_expression(rng, A, mode, cfg, lib)}


def view_spec_from_seed(seed: int, cfg: AugConfig, lib: AugLibrary | None = None) -> dict:
    """The sample of seed ``seed``: kind, template and coefficients from ``default_rng(seed)``, redrawn until the
    view is valid (at most ``max_tries``; then the pure one of the same template)."""
    lib = lib or get_library(cfg)
    rng = np.random.default_rng(int(seed))
    probs = cfg.kind_probs()
    kinds = list(probs)
    kind = kinds[int(rng.choice(len(kinds), p=np.asarray([probs[k] for k in kinds])))]
    tpls = [a for a in cfg.templates if a != "famos" or kind == "pure"]
    A = tpls[int(rng.integers(len(tpls)))]
    for attempt in range(cfg.max_tries + 1):
        k = kind if attempt < cfg.max_tries else "pure"     # last attempt: the pure one
        params = draw_view(rng, k, A, cfg, lib)
        prov = _provenance(seed, kind, k, attempt, params, cfg)
        spec = assemble(prov, lib, check=("none" if A == "famos" else cfg.validate))
        if cfg.validate == "none" or valid(spec, lib) or attempt == cfg.max_tries:
            prov["valid"] = bool(cfg.validate == "none" or valid(spec, lib))
            return spec
    raise AssertionError("not reached")


def _provenance(seed: int, kind_drawn: str, kind: str, attempt: int, params: dict, cfg: AugConfig) -> dict:
    srcs = _sources_of(params["identity"], params["expression"])
    return {"version": AUG_VERSION, "seed": int(seed), "kind": kind, "kind_drawn": kind_drawn, "attempt": attempt,
            "template": params["identity"]["A"], "identity": params["identity"], "expression": params["expression"],
            "sources_used": srcs, **license_of(srcs), "config": cfg.to_dict()}


def sample_view_spec(rng: np.random.Generator, cfg: AugConfig, lib: AugLibrary | None = None) -> dict:
    """One view: kind according to ``cfg.p_kind``; ONLY the sample seed is drawn from the generator.

    Returns ``V`` (canonical frame of the stream), ``F``, ``template``, ``kind``, ``expr``, ``neutral_points`` and
    ``gt_domain`` (FR/SR targets: ``targets.CanonTargets()(gt_domain, neutral_points)``, or ``gt_targets``),
    ``mm_factor`` (true mm per unit of the view, for ``area_mm2``), ``size_mask`` (True = the GT size is
    reliable: declared units in all identity sources), ``checks`` and ``provenance``."""
    seed = int(rng.integers(0, 2 ** 63 - 1))
    return view_spec_from_seed(seed, cfg, lib)


def rebuild_view_spec(prov: dict, lib: AugLibrary | None = None, check: str | None = None) -> dict:
    """The view from the provenance coefficients (not from the seed): same arrays as when it was generated."""
    cfg = config_from_dict(prov["config"])
    lib = lib or get_library(cfg)
    return assemble(prov, lib, check=cfg.validate if check is None else check)


def gt_targets(spec: dict, lib: AugLibrary) -> dict:
    """FR, SR, S_i of the neutral (the stream function, ``targets.CanonTargets``)."""
    return lib.targets()(spec["gt_domain"], spec["neutral_points"])


def provenance_json(prov: dict) -> str:
    return json.dumps(prov, sort_keys=True)


__all__ = ["AUG_VERSION", "AugConfig", "AugLibrary", "EXPR_SOURCES", "KINDS", "LICENSES", "TEMPLATES",
           "assemble", "build_expression", "build_identity", "config_from_dict", "draw_view", "get_library",
           "gt_targets", "rebuild_view_spec", "sample_view_spec", "view_spec_from_seed"]
