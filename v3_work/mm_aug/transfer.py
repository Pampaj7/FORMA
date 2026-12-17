"""Transport of a displacement field from the unified region to a template, with biharmonic blending.

A template A (the working topology of the stream: ``sources.MMSource``, patch or decimated mean) has its own
map of the unified region (1478 points of the FLAME region, ``unified_space.npz``; BFM 2019 from
``datasets/STREAM/maps``): the points ``P_A`` lie on the mean surface of A. A field g on the points (one per
point, (n_u, 3)) is carried to the vertices of A in three parts:
  1. INSIDE the region: closest point of the vertex on the unified triangulation ``(P_A, F_u)`` (FLAME frame,
     true mm), inside if it is closer than ``IN_MM`` and the normal agrees (cosine > ``COS_IN``); the value is
     the barycentric interpolation of g on that triangle, exact on the points;
  2. OUTSIDE, within ``BAND_MM`` of geodesic distance from the region (Dijkstra on the edges of A): BIHARMONIC
     blending (L^T M^-1 L, cotangents and Voronoi mass of igl on the mean of A in mm), constrained to the values
     of the region and to zero beyond the band. It also fills the holes of the region (eyes, mouth, nostrils) and
     blends the outer border with continuity of the value and, approximately, of the derivative;
  3. beyond the band: zero (ears, neck, back of the head stay those of A).
Everything is linear in g: ``apply`` costs a sparse product and a solve with the precomputed LU factor.

Units and frame: g enters in the FLAME frame in true mm (``to_flame_mm`` of the source model: u_B R_B, with
u = declared ``frame.mm_per_unit``, like the E12 FR GT, and R the canonical rotation of the stream); it exits in the
NATIVE units of A (``from_flame_mm``). The relative size of the domains is NOT normalized: a displacement of 5 mm
stays 5 mm.

Validity checks (``mesh_checks``): triangles flipped with respect to the template, degenerate triangles (area
below ``AREA_RATIO_MIN`` times that of the template), self-intersections (separating axis test between nearby
triangles that do not share vertices, ``self_intersections``) and continuity of the blending (``edge_strain``).
"""
from __future__ import annotations

import numpy as np

IN_MM = 1.0             # maximum distance from the unified triangulation for an "inside" vertex
COS_IN = 0.5            # agreement of the normals for an "inside" vertex
BAND_MM = 40.0          # geodesic width of the blending outside the region
AREA_RATIO_MIN = 0.02   # degenerate triangle: area < 2% of that of the template
SI_TOL_MM = 1e-4        # minimum overlap on the separating axes to count an intersection


# --------------------------------------------------------------------------------------- geometry

def face_normals(V: np.ndarray, F: np.ndarray, unit: bool = True) -> np.ndarray:
    tri = V[F]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    if unit:
        n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
    return n


def vertex_normals(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    n = face_normals(V, F, unit=False)
    out = np.zeros_like(V)
    for k in range(3):
        np.add.at(out, F[:, k], n)
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-30)


def unique_edges(F: np.ndarray) -> np.ndarray:
    E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    return np.unique(np.sort(E, axis=1), axis=0)


def closest_on_mesh(Q: np.ndarray, V: np.ndarray, F: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(triangle, barycentrics (q, 3), distance) of the closest point of each Q on the surface (V, F)."""
    import igl
    d2, I, Cp = igl.point_mesh_squared_distance(np.ascontiguousarray(Q, dtype=np.float64),
                                                np.ascontiguousarray(V, dtype=np.float64),
                                                np.ascontiguousarray(F, dtype=np.int64))
    I = np.asarray(I, dtype=np.int64).ravel()
    a, b, c = (V[F[I, k]] for k in range(3))
    v0, v1, v2 = b - a, c - a, Cp - a
    d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1)
    d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
    den = np.where(np.abs(d00 * d11 - d01 * d01) > 1e-30, d00 * d11 - d01 * d01, 1e-30)
    w1 = (d11 * d20 - d01 * d21) / den
    w2 = (d00 * d21 - d01 * d20) / den
    B = np.clip(np.stack([1.0 - w1 - w2, w1, w2], axis=1), 0.0, 1.0)
    return I, B / B.sum(1, keepdims=True), np.sqrt(np.maximum(np.asarray(d2).ravel(), 0.0))


# --------------------------------------------------------------------------------------- transport

class RegionTransfer:
    """Linear operator g (n_u, 3) on the region points -> displacements on the vertices of A.

    ``X``: vertices of the mean of A in the FLAME frame in true mm (n, 3); ``F``: triangles of A (outward orientation);
    ``P``: region points on A, same frame (n_u, 3); ``F_u``: triangles of the unified region."""

    def __init__(self, X: np.ndarray, F: np.ndarray, P: np.ndarray, F_u: np.ndarray,
                 band_mm: float = BAND_MM, in_mm: float = IN_MM):
        import scipy.sparse as sp
        from scipy.sparse.csgraph import dijkstra
        from scipy.sparse.linalg import splu

        n, n_u = len(X), len(P)
        self.n, self.n_u, self.band_mm = n, n_u, float(band_mm)
        tri, bary, dist = closest_on_mesh(X, P, F_u)
        nA = vertex_normals(X, F)
        nU = face_normals(P, F_u)
        if np.einsum("nd,nd->n", nA, vertex_normals(P, F_u)[F_u[tri, 0]]).mean() < 0:
            nU = -nU                                       # same orientation as the normals of A
        cos = np.einsum("nd,nd->n", nA, nU[tri])
        inside = (dist < in_mm) & (cos > COS_IN)
        # inside: barycentric interpolation on the triangle of the region
        ii = np.flatnonzero(inside)
        rows = np.repeat(ii, 3)
        self.B_in = sp.csr_matrix((bary[ii].ravel(), (rows, F_u[tri[ii]].ravel())), shape=(n, n_u))
        # geodesic distance (Dijkstra on the edges, mm) from the region
        E = unique_edges(F)
        le = np.linalg.norm(X[E[:, 0]] - X[E[:, 1]], axis=1)
        G = sp.csr_matrix((np.concatenate([le, le]), (np.concatenate([E[:, 0], E[:, 1]]),
                                                       np.concatenate([E[:, 1], E[:, 0]]))), shape=(n, n))
        geo = dijkstra(G, directed=False, indices=ii, min_only=True) if len(ii) else np.full(n, np.inf)
        free = ~inside & (geo <= band_mm)
        self.inside, self.free, self.geo = inside, free, geo
        self.edges, self.edge_len = E, le
        self.tri, self.bary, self.dist = tri, bary, dist
        # biharmonic blending on the free vertices: Q_ff x_f = -Q_fi x_i (the zeros beyond the band do not enter)
        import igl
        L = igl.cotmatrix(np.ascontiguousarray(X), np.ascontiguousarray(F, dtype=np.int64))
        M = igl.massmatrix(np.ascontiguousarray(X), np.ascontiguousarray(F, dtype=np.int64),
                           igl.MASSMATRIX_TYPE_VORONOI)
        m = np.asarray(M.diagonal()).ravel()
        Minv = sp.diags(1.0 / np.maximum(m, 1e-12 * max(m.max(), 1e-30)))
        Q = (L.T @ Minv @ L).tocsr()
        fi, ci = np.flatnonzero(free), ii
        self.free_idx = fi
        if len(fi):
            Qff = Q[fi][:, fi].tocsc()
            eps = 1e-10 * float(abs(Qff.diagonal()).max())
            self._lu = splu((Qff + eps * sp.identity(len(fi), format="csc")).tocsc())
            self.Q_fi = Q[fi][:, ci].tocsr()
            self.B_in_rows = self.B_in[ci]                # constraint values: "inside" rows of B_in
        else:
            self._lu = None

    def apply(self, g: np.ndarray) -> np.ndarray:
        """Displacements (n, 3) on the vertices of A from the field g (n_u, 3) (same units and frame as g)."""
        g = np.asarray(g, dtype=np.float64)
        out = np.asarray(self.B_in @ g)
        if self._lu is not None:
            rhs = -(self.Q_fi @ np.asarray(self.B_in_rows @ g))
            out[self.free_idx] = self._lu.solve(np.ascontiguousarray(rhs))
        return out

    def hard_cut(self, g: np.ndarray) -> np.ndarray:
        """The transport WITHOUT blending (zero outside the region): only to show the avoided discontinuity."""
        return np.asarray(self.B_in @ np.asarray(g, dtype=np.float64))

    def describe(self) -> dict:
        return {"n_vertices": int(self.n), "inside": int(self.inside.sum()), "free_band": int(self.free.sum()),
                "zero_beyond_band": int((~self.inside & ~self.free).sum()), "band_mm": self.band_mm,
                "inside_dist_mm_p95": float(np.percentile(self.dist[self.inside], 95)) if self.inside.any() else None}


def edge_strain(d: np.ndarray, rt: RegionTransfer) -> dict:
    """Continuity of the blending: |d_i - d_j| / |x_i - x_j| on the edges (d in mm), per zone of the edge.
    ``region``: both inside; ``seam``: one inside and one in the band (the border of the blending); ``band``: both
    in the band; ``edge_out``: one in the band and one beyond (zero)."""
    E = rt.edges
    s = np.linalg.norm(d[E[:, 0]] - d[E[:, 1]], axis=1) / np.maximum(rt.edge_len, 1e-9)
    zone = np.where(rt.inside, 0, np.where(rt.free, 1, 2))
    za, zb = np.sort(np.stack([zone[E[:, 0]], zone[E[:, 1]]], axis=1), axis=1).T
    out = {}
    for name, m in (("region", (za == 0) & (zb == 0)), ("seam", (za == 0) & (zb == 1)),
                    ("band", (za == 1) & (zb == 1)), ("edge_out", (za == 1) & (zb == 2))):
        if m.any():
            out[name] = {"p50": float(np.median(s[m])), "p99": float(np.percentile(s[m], 99)),
                         "max": float(s[m].max()), "n": int(m.sum())}
    return out


# --------------------------------------------------------------------------------------- checks

def self_intersections(V: np.ndarray, F: np.ndarray, tol: float = SI_TOL_MM, max_pairs: int = 20_000_000) -> np.ndarray:
    """(k, 2) pairs of intersecting triangles, among those that do NOT share vertices (separating axis
    test: 2 normals, 9 edge products, 6 in-plane edge normals for the nearly coplanar cases).
    Candidates: spheres from the barycentre that touch and boxes that overlap."""
    from scipy.spatial import cKDTree
    V = np.asarray(V, dtype=np.float64)
    T = V[F]
    c = T.mean(1)
    r = np.linalg.norm(T - c[:, None], axis=2).max(1)
    pairs = cKDTree(c).query_pairs(2.0 * float(r.max()), output_type="ndarray")
    if len(pairs) == 0:
        return np.zeros((0, 2), dtype=np.int64)
    if len(pairs) > max_pairs:
        raise ValueError(f"{len(pairs)} candidate pairs: mesh too degenerate for the test")
    i, j = pairs[:, 0], pairs[:, 1]
    keep = np.linalg.norm(c[i] - c[j], axis=1) <= r[i] + r[j]
    lo, hi = T.min(1), T.max(1)
    keep &= (lo[i] <= hi[j] + tol).all(1) & (lo[j] <= hi[i] + tol).all(1)
    i, j = i[keep], j[keep]
    share = (F[i][:, :, None] == F[j][:, None, :]).any((1, 2))
    i, j = i[~share], j[~share]
    if len(i) == 0:
        return np.zeros((0, 2), dtype=np.int64)
    A, B = T[i], T[j]
    eA = np.stack([A[:, 1] - A[:, 0], A[:, 2] - A[:, 1], A[:, 0] - A[:, 2]], axis=1)
    eB = np.stack([B[:, 1] - B[:, 0], B[:, 2] - B[:, 1], B[:, 0] - B[:, 2]], axis=1)
    nA, nB = np.cross(eA[:, 0], eA[:, 1]), np.cross(eB[:, 0], eB[:, 1])
    axes = [nA, nB] + [np.cross(eA[:, a], eB[:, b]) for a in range(3) for b in range(3)]
    # in-plane edge normals: without them, two nearby nearly coplanar triangles turn out "intersected"
    axes += [np.cross(nA, eA[:, a]) for a in range(3)] + [np.cross(nB, eB[:, b]) for b in range(3)]
    separated = np.zeros(len(i), dtype=bool)
    for ax in axes:
        nrm = np.linalg.norm(ax, axis=1)
        ok = nrm > 1e-12
        u = ax / np.where(ok, nrm, 1.0)[:, None]
        pa, pb = np.einsum("nkd,nd->nk", A, u), np.einsum("nkd,nd->nk", B, u)
        gap = np.maximum(pb.min(1) - pa.max(1), pa.min(1) - pb.max(1))
        separated |= ok & (gap > -tol)
    return np.stack([i[~separated], j[~separated]], axis=1)


def mesh_checks(V: np.ndarray, F: np.ndarray, V_ref: np.ndarray, full: bool = True) -> dict:
    """Validity checks of a mesh against the template of the same topology (same units, mm).
    ``full``: also the self-intersections (the most expensive test)."""
    n0 = face_normals(V_ref, F, unit=False)
    n1 = face_normals(V, F, unit=False)
    a0, a1 = 0.5 * np.linalg.norm(n0, axis=1), 0.5 * np.linalg.norm(n1, axis=1)
    cos = np.einsum("nd,nd->n", n0, n1) / np.maximum(4.0 * a0 * a1, 1e-30)
    ratio = a1 / np.maximum(a0, 1e-30)
    out = {"finite": bool(np.isfinite(V).all()), "flipped": int((cos < 0).sum()),
           "degenerate": int((ratio < AREA_RATIO_MIN).sum()), "area_ratio_min": float(ratio.min()),
           "area_ratio_max": float(ratio.max())}
    if full and out["finite"]:
        si = self_intersections(V, F)
        out["self_intersections"] = int(len(si))
    return out


def checks_ok(c: dict) -> bool:
    return bool(c["finite"] and c["flipped"] == 0 and c["degenerate"] == 0 and c.get("self_intersections", 0) == 0)
