"""Variable partiality of the views: OPT-IN augment of the secondary run (``producer.py --partial-p``), off by default.

Why: the learned models collapse on the pairs with a cropped border (Spearman from ~0.67-0.76 to ~0.24-0.38), despite
having the ``crop`` view in training (mesh_ops.make_crop: ONE fixed geodesic band, 0.06 x diagonal from the border
points beyond the 70th percentile of the radius, ~4-5% of the vertices, deterministic per identity). Here the removed part
changes at every view, following v2_work/train_v2/make_support_bank.py (CROP_QUANTILE 0.5-0.9, bands and holes).

With probability ``p`` per view, AFTER the discretization (views.discretize: the partiality adds to original,
remesh, down8k, noisy, crop, up60k), a drawn area fraction is removed (``MODES``):
  band   geodesic band from the border (Dijkstra on the edges) of area r ~ U(lo, hi); sources: with prob. 1/2 the border
         points beyond the percentile P ~ U(0, 90) of the radius from the median (P = 70 are those of the evaluation
         crop, P = 0 the whole border), otherwise an arc of the border of width U(60, 240) degrees in the plane of the
         face (the two principal axes);
  plane  planar cut: the faces beyond a line in the face plane are removed, uniform direction, area r ~ U(lo, hi);
  holes  only internal holes (1 or 2), each of area U(HOLE_ONLY);
plus, after band and plane, 0-2 small internal holes (``EXTRA_HOLES``, each U(HOLE_EXTRA)). A hole is a geodesic
ball around a vertex far from the border (1.5 x the expected radius of the hole), hence an internal border ring.
The area is removed by FACES in key order (distance or projection to the barycentre), up to the wanted fraction: the
realized loss is the drawn one up to one face, plus the detached splinters (mesh_ops.prepare_open_surface:
no degenerates, a single component, no isolated vertex). With lo, hi = 0.03, 0.40 the log of the sqrt(area) ratio
goes from about -0.015 to -0.26: it covers and exceeds the evaluation crop (-0.05 / -0.13).

Validity: realized loss <= ``max_loss`` and at least ``min_verts`` vertices, otherwise it is redrawn (``tries``) and
at the end the view stays whole (``fallback``); the operators (views.operators) are computed by make_view as always.

Targets: unchanged, as for ``crop``: s_i, FR/SR, S_i of the group come from the neutral shape of the identity
(producer.make_group, targets.py); the ``area_mm2`` of the view is the area of the partial mesh (views.make_view), hence
the global input (global_v3.frame_params: f = sqrt(area_mm2 / served area)) stays in true mm.

Seed: ``view_seed(noise_seed)`` = SeedSequence([noise_seed, SALT]), from the view's noise seed, already
deterministic and recorded in the provenance (producer.view_recipe, ``noise_seed`` in the metadata): the partiality
does NOT draw anything from the group's generator, hence with equal seeds a ring with and without ``--partial-p`` has the
same identities, expressions, discretizations and noise, and differs only in the removed parts. Realized parameters
in the view metadata (``partial``), the configuration in the shard recipe: regen.py regenerates it.
"""
from __future__ import annotations

import numpy as np

SALT = 0x50415254                       # "PART": SeedSequence([noise_seed, SALT])
VERSION = 1
DEFAULTS = {
    "v": VERSION, "p": 0.0, "lo": 0.03, "hi": 0.40,
    "modes": {"band": 0.5, "plane": 0.3, "holes": 0.2},
    "band_pct": [0.0, 90.0],            # percentile of the radius of the sources ("radius" family)
    "band_arc_deg": [60.0, 240.0],      # width of the border arc ("arc" family)
    "extra_holes_p": [0.6, 0.3, 0.1],   # 0, 1, 2 holes after band and plane
    "hole_extra": [0.005, 0.02],        # area of each of those holes
    "hole_only_p": [0.5, 0.5],          # 1, 2 holes in the holes mode
    "hole_only": [0.01, 0.05],
    "max_loss": 0.5, "min_verts": 300, "tries": 3,
}


def config(p: float, area: str = "") -> dict | None:
    """Configuration (in the shard recipe) from ``--partial-p`` and ``--partial-area lo,hi``; None if p <= 0."""
    if not float(p) > 0:
        return None
    if float(p) > 1:
        raise SystemExit(f"--partial-p {p}: per-view probability in (0, 1]")
    cfg = {**DEFAULTS, "p": float(p)}
    if area:
        lo, hi = (float(x) for x in area.split(","))
        if not 0 < lo <= hi < cfg["max_loss"]:
            raise SystemExit(f"--partial-area {area}: required 0 < lo <= hi < {cfg['max_loss']}")
        cfg.update(lo=lo, hi=hi)
    return cfg


def view_seed(noise_seed: int) -> list[int]:
    return [int(noise_seed), SALT]


# --- geometry ----------------------------------------------------------------------------------------

def face_areas(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    t = V[F]
    return 0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)


def edge_graph(V: np.ndarray, F: np.ndarray):
    """Symmetric graph of the edges (csr, weights = lengths) for scipy's Dijkstra."""
    from scipy.sparse import coo_matrix
    import mesh_ops as mo
    E = mo.extract_unique_edges(F)
    w = np.linalg.norm(V[E[:, 0]] - V[E[:, 1]], axis=1)
    w = np.maximum(w, 1e-12)                            # a zero-length edge would be "absent" for csgraph
    n = len(V)
    return coo_matrix((np.concatenate([w, w]), (np.concatenate([E[:, 0], E[:, 1]]),
                                                 np.concatenate([E[:, 1], E[:, 0]]))), shape=(n, n)).tocsr()


def geodesic_from(G, sources: np.ndarray) -> np.ndarray:
    from scipy.sparse.csgraph import dijkstra
    return dijkstra(G, directed=False, indices=np.asarray(sources, dtype=np.int64), min_only=True)


def frame(V: np.ndarray, Af: np.ndarray, F: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(centre, principal axes as columns, decreasing variance) area-weighted: e1, e2 = face plane."""
    w = np.zeros(len(V))
    np.add.at(w, F.reshape(-1), np.repeat(Af / 3.0, 3))
    c = (w[:, None] * V).sum(0) / w.sum()
    X = V - c
    C = (w[:, None] * X).T @ X / w.sum()
    ev, U = np.linalg.eigh(C)
    return c, U[:, np.argsort(ev)[::-1]]


def cut_faces(F: np.ndarray, Af: np.ndarray, key: np.ndarray, frac: float) -> np.ndarray:
    """Mask of the faces to KEEP: away those with the lowest key up to ``frac`` of the area (stable order)."""
    order = np.argsort(key, kind="stable")
    cum = np.cumsum(Af[order])
    k = int(np.searchsorted(cum, frac * cum[-1], side="left")) + 1
    keep = np.ones(len(F), dtype=bool)
    keep[order[:min(k, len(F))]] = False
    return keep


def clean(V: np.ndarray, F: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    import mesh_ops as mo
    return mo.prepare_open_surface(V, F)


def band(V, F, rng, cfg, frac) -> tuple[np.ndarray, np.ndarray, dict]:
    import mesh_ops as mo
    Af = face_areas(V, F)
    bnd = mo.extract_boundary_vertices(F)
    info: dict = {}
    if rng.random() < 0.5:
        pct = float(rng.uniform(*cfg["band_pct"]))
        r = np.linalg.norm(V[bnd] - np.median(V, axis=0), axis=1)
        src = bnd[r >= np.percentile(r, pct)]
        info.update(family="radius", pct=round(pct, 3))
    else:
        c, U = frame(V, Af, F)
        ang = np.degrees(np.arctan2((V[bnd] - c) @ U[:, 1], (V[bnd] - c) @ U[:, 0]))
        a0, width = float(rng.uniform(-180.0, 180.0)), float(rng.uniform(*cfg["band_arc_deg"]))
        src = bnd[np.mod(ang - a0, 360.0) <= width]
        info.update(family="arc", a0=round(a0, 3), width=round(width, 3))
    if src.size == 0:
        src = bnd
    d = geodesic_from(edge_graph(V, F), src)
    d[~np.isfinite(d)] = np.inf
    keep = cut_faces(F, Af, d[F].mean(1), frac)
    Vo, Fo = clean(V, F[keep])
    return Vo, Fo, info


def plane(V, F, rng, cfg, frac) -> tuple[np.ndarray, np.ndarray, dict]:
    Af = face_areas(V, F)
    c, U = frame(V, Af, F)
    th = float(rng.uniform(0.0, 2 * np.pi))
    u = np.cos(th) * U[:, 0] + np.sin(th) * U[:, 1]
    keep = cut_faces(F, Af, -(V[F].mean(1) - c) @ u, frac)      # first away the faces furthest along u
    Vo, Fo = clean(V, F[keep])
    return Vo, Fo, {"theta": round(th, 6)}


def hole(V, F, rng, frac) -> tuple[np.ndarray, np.ndarray, bool]:
    """Geodesic ball of area ``frac`` around a vertex far from the border; (V, F, done)."""
    import mesh_ops as mo
    Af = face_areas(V, F)
    G = edge_graph(V, F)
    db = geodesic_from(G, mo.extract_boundary_vertices(F))
    rad = np.sqrt(frac * Af.sum() / np.pi)
    cand = np.flatnonzero(np.isfinite(db) & (db > 1.5 * rad))
    if cand.size == 0:
        return V, F, False
    d = geodesic_from(G, [int(cand[int(rng.integers(cand.size))])])
    d[~np.isfinite(d)] = np.inf
    keep = cut_faces(F, Af, d[F].mean(1), frac)
    Vo, Fo = clean(V, F[keep])
    return Vo, Fo, True


def _draw(V, F, rng, cfg) -> tuple[np.ndarray, np.ndarray, dict]:
    modes = list(cfg["modes"])
    mode = modes[int(rng.choice(len(modes), p=np.asarray([cfg["modes"][m] for m in modes], dtype=np.float64)))]
    info: dict = {"mode": mode}
    if mode in ("band", "plane"):
        r = float(rng.uniform(cfg["lo"], cfg["hi"]))
        V, F, extra = (band if mode == "band" else plane)(V, F, rng, cfg, r)
        info.update(target=round(r, 6), **extra)
        n_h = int(rng.choice(len(cfg["extra_holes_p"]), p=cfg["extra_holes_p"]))
        hr = cfg["hole_extra"]
    else:
        n_h = 1 + int(rng.choice(len(cfg["hole_only_p"]), p=cfg["hole_only_p"]))
        hr = cfg["hole_only"]
    sizes, made = [], 0
    for _ in range(n_h):
        h = float(rng.uniform(*hr))
        sizes.append(round(h, 6))
        V, F, ok = hole(V, F, rng, h)
        made += int(ok)
    info.update(holes=made, hole_sizes=sizes)
    return V, F, info


def apply(V: np.ndarray, F: np.ndarray, cfg: dict, noise_seed: int) -> tuple[np.ndarray, np.ndarray, dict]:
    """(V, F, info) of the view: partial with probability cfg['p'], from the seed ``view_seed(noise_seed)``.
    ``info`` goes in the view metadata: on, seed, mode and drawn parameters, realized area loss."""
    rng = np.random.default_rng(np.random.SeedSequence(view_seed(noise_seed)))
    info: dict = {"on": False, "seed": view_seed(noise_seed)}
    if not rng.random() < float(cfg["p"]):
        return V, F, info
    A0, n0 = float(face_areas(V, F).sum()), len(V)
    for t in range(int(cfg["tries"])):
        Vo, Fo, d = _draw(V, F, rng, cfg)
        loss = 1.0 - float(face_areas(Vo, Fo).sum()) / A0
        if 0.0 < loss <= float(cfg["max_loss"]) and len(Vo) >= int(cfg["min_verts"]):
            Vo = np.asarray(Vo, dtype=np.float64)
            return Vo, np.ascontiguousarray(Fo, dtype=np.int32), {
                **info, "on": True, "try": t, **d, "loss": round(loss, 6), "n_in": n0, "n_out": int(len(Vo))}
    return V, F, {**info, "fallback": True}
