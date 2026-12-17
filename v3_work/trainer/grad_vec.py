"""Vectorized ``build_grad`` of diffusion-net: copy of experiments/evidence/e9_bench/grad_vec.py (E9).

Same matrix as geometry.build_grad (diffusion-net/src/diffusion_net/geometry.py:209-273) without the per-vertex Python
loop: the per-vertex sums are ``np.bincount`` in the order of the edges and A_i^-1 is the closed 2x2
formula. Check of E9 (experiments/runs/evidence/e9/grad_check.json, 20 meshes from 3k to 60k vertices): gradX/gradY
IDENTICAL bit for bit after the cast to fp32 (maximum deviation 0), embeddings of the e108 checkpoint identical; about
197 times faster than the original build_grad. On the whole pre-pass eigsh dominates: E9 measures 9.3 against 7.8 meshes/s
(k 128, meshes 3k-60k, 100 processes).

``install()`` replaces ``geometry.build_grad`` in the current process only.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse

EPS_REG = 1e-5   # == eps_reg di geometry.build_grad


def build_grad_vec(verts, edges, edge_tangent_vectors):
    """Drop-in of ``geometry.build_grad``: same arguments, same complex csc (V, V)."""
    from diffusion_net.utils import toNP

    e = np.asarray(toNP(edges), dtype=np.int64)
    t = np.asarray(toNP(edge_tangent_vectors), dtype=np.float64)
    n = int(verts.shape[0])
    keep = e[0] != e[1]
    tail, tip, t = e[0, keep], e[1, keep], t[keep]
    tx, ty = t[:, 0], t[:, 1]
    a = np.bincount(tail, weights=tx * tx, minlength=n) + EPS_REG
    b = np.bincount(tail, weights=tx * ty, minlength=n)
    d = np.bincount(tail, weights=ty * ty, minlength=n) + EPS_REG
    det = a * d - b * b
    cx = (d[tail] * tx - b[tail] * ty) / det[tail]
    cy = (a[tail] * ty - b[tail] * tx) / det[tail]
    diag = -(np.bincount(tail, weights=cx, minlength=n) + 1j * np.bincount(tail, weights=cy, minlength=n))
    rows = np.concatenate([np.arange(n), tail])
    cols = np.concatenate([np.arange(n), tip])
    vals = np.concatenate([diag, cx + 1j * cy])
    return scipy.sparse.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsc()


def install() -> None:
    from diffusion_net import geometry
    geometry.build_grad = build_grad_vec
