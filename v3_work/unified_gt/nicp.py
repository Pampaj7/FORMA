"""NICP of the FLAME region onto a template, guided by the landmarks.

Reuses the pieces of ``faceBench/facebench/nonrigid_aligners/nonrigid_icp.py`` (the ``nonrigid_icp_align``
of ``experiments/indomain/ir_template.py``): edge-vertex incidence matrix
(``_triangles_to_edge_vertex_adjacent_matrix``), matrix D of the homogeneous vertices
(``_sparse_matrix_from_vertices``), solver of the normal equations (``_spsolve_system``), same
stiffness ``kron(M, diag(1, 1, 1, gamma))`` and same form of the system
``[alpha * A1; W D] X = [0; W U]``. Four differences, all from the method of Amberg et al. (CVPR
2007, "Optimal Step Nonrigid ICP") of which the faceBench function is a port:
  1. the stiffness graph is the edges of the FLAME triangles, not the 2D Delaunay on (x, y)
     of the points (which between the open eyes and the lips connects borders that are not close on the
     surface, and on the sides of the face, where the surface is almost parallel to z, folds over);
  2. the landmark rows ``beta * DL X = beta * U_L`` (Amberg, eq. 9), with the source landmark
     as a barycentric combination of three FLAME vertices;
  3. correspondences on the closest point of the target SURFACE (not on the vertex), discarded if
     they fall on the border of the target, if the normals diverge beyond 72 degrees (cos 0.3) or if they are
     beyond 3 times the median and beyond 0.1 in normalized coordinates (~9 mm; Amberg, section 3.2);
  4. D built once from the initial vertices: X is the total affine deformation, as in
     Amberg (faceBench rebuilds D from the current vertices at every iteration, so the stiffness
     constrains only the increment).
Normalized coordinates as in faceBench (centre of the source, maximum |x| = 1), so the
stiffness has its own scale; the schedule starts from its alphas (50, 30, 18) and goes down to 1.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

import ugt as C
from facebench.nonrigid_aligners.nonrigid_icp import (  # noqa: E402
    _sparse_matrix_from_vertices, _spsolve_system, _triangles_to_edge_vertex_adjacent_matrix)

ALPHAS = (50.0, 30.3, 18.4, 11.2, 6.8, 4.1, 2.5, 1.5, 1.0)
BETA = 1.0
GAMMA = 1.0
MAX_ITER = 20
TOL = 1e-4
NORMAL_COS = 0.3
DIST_FACTOR = 3.0
DIST_FLOOR = 0.1


def landmark_matrix(Vs: np.ndarray, Fs: np.ndarray, tri: np.ndarray, bary: np.ndarray) -> sp.csr_matrix:
    """(L, 4n): row l = sum_k bary_lk * [x, y, z, 1] of vertex k of triangle tri_l."""
    L, n = len(tri), len(Vs)
    rows, cols, vals = [], [], []
    Vh = np.concatenate([Vs, np.ones((n, 1))], axis=1)
    for k in range(3):
        v = Fs[tri, k]
        for c in range(4):
            rows.append(np.arange(L))
            cols.append(4 * v + c)
            vals.append(bary[:, k] * Vh[v, c])
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(L, 4 * n))


def on_boundary(F: np.ndarray, tri: np.ndarray, bary: np.ndarray, bnd_edge: np.ndarray,
                bnd_vert: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    """The point (tri, bary) lies on an edge or a border vertex of the target."""
    on_edge = (bary < eps) & bnd_edge[tri]
    on_vert = (bary > 1.0 - eps) & bnd_vert[F[tri]]
    return on_edge.any(1) | on_vert.any(1)


class Target:
    """Target in normalized coordinates: surface, border, oriented normals."""

    def __init__(self, V: np.ndarray, F: np.ndarray):
        self.V, self.F = V, F
        self.surf = C.Surface(V, F)
        self.bnd_edge = C.boundary_edge_mask(F)
        self.bnd_vert = C.boundary_vertices(F, len(V))
        self.normals = C.face_normals(V, F)

    def orient_like(self, P: np.ndarray, N: np.ndarray) -> bool:
        """Flips the normals of the target if on average they are opposite to those of the source; True if flipped."""
        c = self.surf.closest(P)
        if np.sum(np.einsum("nd,nd->n", self.normals[c["tri"]], N)) < 0:
            self.normals = -self.normals
            return True
        return False

    def match(self, P: np.ndarray, N: np.ndarray) -> dict:
        c = self.surf.closest(P)
        c["boundary"] = on_boundary(self.F, c["tri"], c["bary"], self.bnd_edge, self.bnd_vert)
        c["cos"] = np.einsum("nd,nd->n", self.normals[c["tri"]], N)
        return c


def nicp(Vs: np.ndarray, Fs: np.ndarray, target: Target, lm_tri: np.ndarray, lm_bary: np.ndarray,
         lm_target: np.ndarray, alphas=ALPHAS, beta: float = BETA, gamma: float = GAMMA) -> dict:
    """Deforms the source (Vs, Fs) onto the target; everything already in normalized coordinates.

    Returns the deformed ``Y`` (n, 3) and the log per alpha step.
    """
    n = len(Vs)
    M = _triangles_to_edge_vertex_adjacent_matrix(Fs.T)
    if M.shape[1] != n:
        raise ValueError("source vertices not referenced by the triangles")
    A1 = sp.kron(M, sp.diags([1.0, 1.0, 1.0, gamma])).tocsr()
    D = _sparse_matrix_from_vertices(Vs.T).tocsr()
    DL = landmark_matrix(Vs, Fs, lm_tri, lm_bary)
    X = np.tile(np.vstack([np.eye(3), np.zeros((1, 3))]), (n, 1))
    log = []
    for alpha in alphas:
        it = 0
        for it in range(1, MAX_ITER + 1):
            Y = D @ X
            c = target.match(Y, C.vertex_normals(Y, Fs))
            ok = ~c["boundary"] & (c["cos"] > NORMAL_COS)
            thr = max(DIST_FACTOR * np.median(c["dist"][ok]), DIST_FLOOR) if ok.any() else np.inf
            w = (ok & (c["dist"] < thr)).astype(np.float64)
            A = sp.vstack([alpha * A1, sp.diags(w) @ D, beta * DL]).tocsc()
            B = sp.csc_matrix(np.vstack([np.zeros((A1.shape[0], 3)), c["point"] * w[:, None],
                                         beta * lm_target]))
            Xn = _spsolve_system(A, B)
            step = float(np.linalg.norm(Xn - X) / np.sqrt(n))
            X = Xn
            if step < TOL:
                break
        Y = D @ X
        log.append({"alpha": alpha, "iterations": it, "valid_fraction": float(w.mean()),
                    "median_dist": float(np.median(c["dist"])),
                    "landmark_rms": float(np.sqrt(((DL @ X - lm_target) ** 2).sum(1).mean()))})
    return {"Y": D @ X, "log": log, "DL": DL, "X": X}
