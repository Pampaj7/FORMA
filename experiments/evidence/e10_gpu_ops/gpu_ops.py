#!/usr/bin/env python3
"""E10: DiffusionNet operators on GPU, same convention as ``prepass_ops.ops_areanorm``.

Reproduces ``diffusion_net.geometry.compute_operators`` step by step, with the same dtypes:
  - geometry: mesh centred with area 1 in fp64 (numpy, the same lines as ops_areanorm), then verts fp32;
  - cotangent Laplacian and mass = pp3d.cotan_laplacian(denom_eps=1e-10) and pp3d.vertex_areas
    (+1e-8 * mean), in fp64 on the fp32 verts, with scatter-add;
  - normals: fp32 faces normalized with eps 1e-6 (geometry.normalize), per-vertex sum in fp64,
    cast to fp32; tangent frames and tangent vectors of the edges in fp32;
  - gradients in fp64 with the closed formula of e9_bench/grad_vec.py (structure: L plus the diagonal);
  - eigenvectors of L phi = lambda M phi in standard form A = M^-1/2 (L + 1e-8 I) M^-1/2,
    phi = M^-1/2 psi (M-orthonormal like those of eigsh), eigenvalues < 0 clipped to 0.

Batch: B meshes concatenated (global indices) for all the geometry; for the eigenvectors A is block
diagonal on a padded layout (B, Vmax): the padding rows are empty and the dense blocks stay
zero there, so they never enter the subspace.

Solvers (``EIG``; the spectrum of A reaches lambda_max ~ 1e8 against lambda_128 ~ 1.4e3, see the internal note E10, not included):
  dense   dense eigh (torch.linalg.eigh = cusolver syevd), one mesh at a time; fp32 gets it wrong;
  lobpcg  torch.lobpcg on A with Jacobi preconditioner, one mesh at a time;
  clobpcg cupyx.scipy.sparse.linalg.lobpcg, Jacobi preconditioner;
  chfsi   subspace iteration with Chebyshev filter (Zhou-Saad 2007) on A: does not converge beyond ~3k vertices;
  si      shift-invert (A + tau I)^-1 factorized with cuDSS + Chebyshev filter, batch of meshes;
  bk      shift-invert with cuDSS + block Krylov, batch of meshes: the chosen path (equivalent to the CPU
          on the embeddings and the fastest).
"""
from __future__ import annotations

import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[2]
sys.path.insert(0, str(REPO_ROOT / "v2_work" / "potential"))
sys.path.insert(0, str(REPO_ROOT / "diffusion-net" / "src"))

EPS_MASS = 1e-8      # compute_operators: massvec += eps * mean, and L + eps I in eigsh
DENOM_EPS = 1e-10    # pp3d.cotan_laplacian(denom_eps=1e-10)
EPS_REG = 1e-5       # geometry.build_grad


# --- input / output ----------------------------------------------------------------------------

def prepare(src: Path) -> dict:
    """== prepass_ops.ops_areanorm up to ``Vt`` (without transform: the e108 run is nocanon)."""
    from areanorm_operators import total_area
    from potential_operators import load_mesh

    V, F = load_mesh(src)
    A = total_area(V, F)
    if not np.isfinite(A) or A <= 0:
        raise ValueError(f"invalid area: {A}")
    V = (V - V.mean(0)) / np.sqrt(A)
    return {"name": Path(src).name, "verts": V.astype(np.float32), "faces": F.astype(np.int32)}


def save_npz(data: dict, out: Path) -> None:
    """Same keys and dtypes as ops_areanorm (uncompressed npz, int32 indices)."""
    tmp = out.with_name(f".{out.name}.{os.getpid()}.tmp.npz")
    np.savez(tmp, **data)
    os.replace(tmp, out)


# --- geometry ----------------------------------------------------------------------------------

def _sync() -> None:
    """Waits on the current stream only: several workers on different streams do not serialize."""
    torch.cuda.current_stream().synchronize()


def _cross(a, b):
    return torch.cross(a, b, dim=-1)


def geometry_batch(meshes: list[dict], dev: torch.device, wiggle: bool = False) -> dict:
    """Laplacian, mass, frames and gradients of B concatenated meshes.

    Returns the global tensors and ``off`` (vertex offsets); the sparse entries are coalesced
    (row-column order), so those of each mesh are contiguous.
    """
    nv = [int(m["verts"].shape[0]) for m in meshes]
    nf = [int(m["faces"].shape[0]) for m in meshes]
    off = np.concatenate([[0], np.cumsum(nv)])
    N = int(off[-1])
    v32 = torch.from_numpy(np.concatenate([m["verts"] for m in meshes])).to(dev, non_blocking=True)
    F = torch.from_numpy(np.concatenate([m["faces"].astype(np.int64) + off[i]
                                         for i, m in enumerate(meshes)])).to(dev, non_blocking=True)
    mesh_of_v = torch.repeat_interleave(torch.arange(len(meshes), device=dev),
                                        torch.tensor(nv, device=dev))
    vd = v32.double()

    # cotangent Laplacian == pp3d.cotan_laplacian (same 4 entries per angle), fp64
    ii, jj, vals = [], [], []
    for c in range(3):
        fi, fj, fk = F[:, c], F[:, (c + 1) % 3], F[:, (c + 2) % 3]
        eki, ekj = vd[fi] - vd[fk], vd[fj] - vd[fk]
        cot = 0.5 * (eki * ekj).sum(1) / (torch.linalg.norm(_cross(eki, ekj), dim=1) + DENOM_EPS)
        ii += [fi, fj, fi, fj]
        jj += [fi, fj, fj, fi]
        vals += [cot, cot, -cot, -cot]
    L = torch.sparse_coo_tensor(torch.stack([torch.cat(ii), torch.cat(jj)]), torch.cat(vals),
                                (N, N)).coalesce()
    if torch.isnan(L.values()).any():
        raise RuntimeError("NaN Laplace matrix")

    # mass == pp3d.vertex_areas + eps * mean (per mesh)
    area = 0.5 * torch.linalg.norm(_cross(vd[F[:, 1]] - vd[F[:, 0]], vd[F[:, 2]] - vd[F[:, 0]]), dim=1)
    mass = torch.zeros(N, dtype=torch.float64, device=dev)
    for c in range(3):
        mass.index_add_(0, F[:, c], area)
    mass /= 3.0
    msum = torch.zeros(len(meshes), dtype=torch.float64, device=dev).index_add_(0, mesh_of_v, mass)
    mass += EPS_MASS * (msum / torch.tensor(nv, device=dev, dtype=torch.float64))[mesh_of_v]

    # normals == geometry.mesh_vertex_normals (fp32 faces with normalize eps 1e-6, fp64 sum)
    fn = _cross(v32[F[:, 1]] - v32[F[:, 0]], v32[F[:, 2]] - v32[F[:, 0]])
    fn = (fn / (torch.linalg.norm(fn, dim=-1) + 1e-6).unsqueeze(-1)).double()
    vn = torch.zeros(N, 3, dtype=torch.float64, device=dev)
    for c in range(3):
        vn.index_add_(0, F[:, c], fn)
    vn = (vn / torch.linalg.norm(vn, dim=-1, keepdim=True)).float()
    if torch.isnan(vn).any():
        if not wiggle:
            # compute_operators does the "wiggle" here; with wiggle=False (E10) the caller signals it
            raise ValueError("NaN normals (unreferenced vertices or degenerate faces)")
        vn = _wiggle_normals(v32, F, vn, off, nv)

    # frames == geometry.build_tangent_frames, fp32
    c1 = torch.tensor([1.0, 0.0, 0.0], device=dev).expand(N, -1)
    c2 = torch.tensor([0.0, 1.0, 0.0], device=dev).expand(N, -1)
    bx = torch.where((torch.abs((vn * c1).sum(-1)) < 0.9).unsqueeze(-1), c1, c2)
    bx = bx - vn * (bx * vn).sum(-1, keepdim=True)
    bx = bx / (torch.linalg.norm(bx, dim=-1) + 1e-6).unsqueeze(-1)
    by = _cross(vn, bx)
    frames = torch.stack((bx, by, vn), dim=-2)

    # tangent vectors of the edges (fp32) on the edges of L, then fp64 gradient == grad_vec
    li = L.indices()
    keep = li[0] != li[1]
    tail, tip = li[0, keep], li[1, keep]
    ev = v32[tip] - v32[tail]
    tx = (ev * bx[tail]).sum(-1).double()
    ty = (ev * by[tail]).sum(-1).double()
    z = lambda: torch.zeros(N, dtype=torch.float64, device=dev)  # noqa: E731
    a = z().index_add_(0, tail, tx * tx) + EPS_REG
    b = z().index_add_(0, tail, tx * ty)
    d = z().index_add_(0, tail, ty * ty) + EPS_REG
    det = a * d - b * b
    cx = (d[tail] * tx - b[tail] * ty) / det[tail]
    cy = (a[tail] * ty - b[tail] * tx) / det[tail]
    ar = torch.arange(N, device=dev)
    gidx = torch.stack([torch.cat([ar, tail]), torch.cat([ar, tip])])
    G = torch.sparse_coo_tensor(gidx, torch.stack([torch.cat([-z().index_add_(0, tail, cx), cx]),
                                                   torch.cat([-z().index_add_(0, tail, cy), cy])], 1),
                                (N, N, 2)).coalesce()
    return {"N": N, "off": off, "nv": nv, "nf": nf, "v32": v32, "F": F, "L": L, "mass": mass,
            "frames": frames, "G": G}


def _wiggle_normals(v32, F, vn, off, nv):
    """geometry.vertex_normals for meshes with NaN normals (added for v3_work/stream/gpu_producer.py): vertices of the bad
    vertices only displaced by (RandomState(777).rand - 0.5) x 1e-4 x diagonal of the bbox of the mesh, normals
    recomputed; if they stay NaN, unnormalized (RandomState(777).rand - 0.5), like the CPU."""
    vn = vn.clone()
    for b in range(len(nv)):
        o, n = int(off[b]), int(nv[b])
        bad = torch.isnan(vn[o:o + n]).any(1)
        if not bool(bad.any()):
            continue
        Vb = v32[o:o + n].double()
        sel = (F >= o).all(1) & (F < o + n).all(1)
        Fb = F[sel] - o
        rnd = torch.as_tensor(np.random.RandomState(seed=777).rand(n, 3) - 0.5, device=v32.device)
        scale = torch.linalg.norm(Vb.amax(0) - Vb.amin(0)) * 1e-4
        Vw = Vb + bad[:, None].double() * rnd * scale
        fn = _cross(Vw[Fb[:, 1]] - Vw[Fb[:, 0]], Vw[Fb[:, 2]] - Vw[Fb[:, 0]])
        fn = fn / (torch.linalg.norm(fn, dim=-1) + 1e-6).unsqueeze(-1)
        w = torch.zeros(n, 3, dtype=torch.float64, device=v32.device)
        for c in range(3):
            w.index_add_(0, Fb[:, c], fn)
        w = w / torch.linalg.norm(w, dim=-1, keepdim=True)
        still = torch.isnan(w).any(1)
        w[still] = rnd[still]
        vn[o:o + n] = w.float()
    return vn


def _seg(idx: torch.Tensor, off: np.ndarray) -> np.ndarray:
    """Boundaries of the entries (coalesced, sorted rows) of each mesh."""
    return torch.searchsorted(idx[0].contiguous(), torch.tensor(off, device=idx.device)).cpu().numpy()


# --- eigenvectors ------------------------------------------------------------------------------

def standard_form(geo: dict, vmax: int | None = None, dtype=torch.float64):
    """A = M^-1/2 (L + eps I) M^-1/2 in padded layout (B * vmax), CSR; dinv = M^-1/2 (B, vmax)."""
    L, mass, off, nv = geo["L"], geo["mass"], geo["off"], geo["nv"]
    B = len(nv)
    vmax = vmax or max(nv)
    dev = mass.device
    idx = L.indices()
    val = L.values().clone()
    val[idx[0] == idx[1]] += EPS_MASS
    mesh_of_v = torch.repeat_interleave(torch.arange(B, device=dev), torch.tensor(nv, device=dev))
    pad_of_v = mesh_of_v * vmax + (torch.arange(geo["N"], device=dev)
                                   - torch.tensor(off[:-1], device=dev)[mesh_of_v])
    dinv = mass.rsqrt()
    val = val * dinv[idx[0]] * dinv[idx[1]]
    A = torch.sparse_coo_tensor(pad_of_v[idx], val.to(dtype), (B * vmax, B * vmax)).coalesce()
    dpad = torch.zeros(B * vmax, dtype=torch.float64, device=dev)
    dpad[pad_of_v] = dinv
    return A.to_sparse_csr(), dpad.view(B, vmax), pad_of_v


def gershgorin_upper(A_csr: torch.Tensor, B: int, vmax: int) -> torch.Tensor:
    """Upper bound of the spectrum per mesh: max_i sum_j |A_ij| (symmetric A)."""
    crow = A_csr.crow_indices()
    rows = torch.repeat_interleave(torch.arange(B * vmax, device=crow.device), crow[1:] - crow[:-1])
    s = torch.zeros(B * vmax, dtype=torch.float64, device=crow.device)
    s.index_add_(0, rows, A_csr.values().abs().double())
    return s.view(B, vmax).amax(1)


def eig_dense(geo: dict, k: int, dtype=torch.float64) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """(b) dense eigh, one mesh at a time (dense A V x V in ``dtype``)."""
    out = []
    A, dinv, _ = standard_form(geo, dtype=dtype)
    vmax = dinv.shape[1]
    for b, n in enumerate(geo["nv"]):
        crow = A.crow_indices()[b * vmax: b * vmax + n + 1]
        lo, hi = int(crow[0]), int(crow[-1])
        sub = torch.sparse_csr_tensor(crow - lo, A.col_indices()[lo:hi] - b * vmax, A.values()[lo:hi],
                                      (n, n)).to_dense()
        w, U = torch.linalg.eigh(sub)
        out.append((w[:k].double(), U[:, :k].double() * dinv[b, :n, None]))
        del sub, U
    return out


def eig_lobpcg(geo: dict, k: int, tol: float = 1e-6, niter: int = 2000, nb: int | None = None,
               dtype=torch.float64, seed: int = 0) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """(a) torch.lobpcg on the standard form, Jacobi preconditioner (iK = diag(1/A_ii))."""
    out = []
    A, dinv, _ = standard_form(geo, dtype=dtype)
    vmax = dinv.shape[1]
    g = torch.Generator(device=A.device).manual_seed(seed)
    for b, n in enumerate(geo["nv"]):
        crow = A.crow_indices()[b * vmax: b * vmax + n + 1]
        lo, hi = int(crow[0]), int(crow[-1])
        sub = torch.sparse_csr_tensor(crow - lo, A.col_indices()[lo:hi] - b * vmax, A.values()[lo:hi],
                                      (n, n)).to_sparse_coo().coalesce()
        dg = torch.zeros(n, dtype=dtype, device=A.device)
        si = sub.indices()
        dm = si[0] == si[1]
        dg[si[0, dm]] = sub.values()[dm]
        iK = torch.sparse_coo_tensor(torch.arange(n, device=A.device).expand(2, -1), 1.0 / dg, (n, n))
        X0 = torch.randn(n, nb or k, dtype=dtype, device=A.device, generator=g)
        w, U = torch.lobpcg(sub, k=k, X=X0, iK=iK, niter=niter, tol=tol, largest=False)
        o = torch.argsort(w)
        out.append((w[o].double(), U[:, o].double() * dinv[b, :n, None]))
    return out


def eig_clobpcg(geo: dict, k: int, tol: float = 1e-6, maxiter: int = 2000, nb: int | None = None,
                seed: int = 0) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """(a) cupyx lobpcg on the fp64 standard form, Jacobi preconditioner."""
    import cupy as cp
    import cupyx.scipy.sparse as csp
    from cupyx.scipy.sparse.linalg import LinearOperator, lobpcg

    out = []
    A, dinv, _ = standard_form(geo, dtype=torch.float64)
    vmax = dinv.shape[1]
    rs = cp.random.RandomState(seed)
    for b, n in enumerate(geo["nv"]):
        crow = A.crow_indices()[b * vmax: b * vmax + n + 1]
        lo, hi = int(crow[0]), int(crow[-1])
        sub = csp.csr_matrix((cp.asarray(A.values()[lo:hi]), cp.asarray(A.col_indices()[lo:hi] - b * vmax),
                              cp.asarray(crow - lo)), shape=(n, n))
        idg = 1.0 / sub.diagonal()
        P = LinearOperator((n, n), matvec=lambda x, d=idg: d * x.ravel(),
                           matmat=lambda X, d=idg: d[:, None] * X, dtype=cp.float64)
        X0 = rs.standard_normal((n, nb or k))
        w, U = lobpcg(sub, X0, M=P, tol=tol, maxiter=maxiter, largest=False)
        w, U = torch.as_tensor(w, device=A.device), torch.as_tensor(U, device=A.device)
        o = torch.argsort(w)[:k]
        out.append((w[o], U[:, o] * dinv[b, :n, None]))
    return out


def _inner(X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
    """X_b @ Y_b^T per b, X (B, p, n), Y (B, q, n): one mm per mesh. With long n the cuBLAS batched GEMM
    in fp64 is ~12x slower (measured on V100: 10.1 against 0.85 ms at B=2, n=60k)."""
    out = torch.empty(X.shape[0], X.shape[1], Y.shape[1], dtype=X.dtype, device=X.device)
    for b in range(X.shape[0]):
        torch.mm(X[b], Y[b].T, out=out[b])
    return out


def _cholqr(X: torch.Tensor, rr_dtype) -> torch.Tensor:
    """X (B, n, m) -> orthonormal basis of the same span: CholeskyQR2 in rr_dtype, columns first
    normalized; where Cholesky fails (almost degenerate span) Householder QR."""
    Xd = X.to(rr_dtype)
    Xd = Xd / torch.linalg.norm(Xd, dim=1, keepdim=True).clamp_min(1e-300)
    for _ in range(2):
        Xt = Xd.transpose(1, 2)
        G = _inner(Xt, Xt)
        R, info = torch.linalg.cholesky_ex(G, upper=True)
        eye = torch.eye(R.shape[-1], dtype=R.dtype, device=R.device).expand_as(R)
        bad = info != 0
        Xn = Xd @ torch.linalg.solve_triangular(R, eye, upper=True)
        if bool(bad.any()):                  # Householder on the block BEFORE R^-1 (R is garbage)
            Xn[bad] = torch.linalg.qr(Xd[bad])[0]
        Xd = Xn
    return Xd


def _spmm(A: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
    B, n, m = X.shape
    return (A @ X.reshape(B * n, m)).view(B, n, m)


def cheb_filter(A, X, deg: int, a, ub, a0):
    """Scaled Chebyshev filter (Zhou-Saad 2007, alg. 4.1): damps [a, ub], amplifies [a0, a).
    a, ub, a0: (B,) per mesh; X (B, n, m) in the dtype of A."""
    dt = X.dtype
    e = ((ub - a) / 2).to(dt)[:, None, None]
    c = ((ub + a) / 2).to(dt)[:, None, None]
    sigma = e / (a0.to(dt)[:, None, None] - c)
    tau = 2.0 / sigma
    Y = (_spmm(A, X) - c * X) * (sigma / e)
    for _ in range(2, deg + 1):
        sigma_new = 1.0 / (tau - sigma)
        Yn = _spmm(A, Y)
        Yn.sub_(c * Y).mul_(2.0 * sigma_new / e).sub_((sigma * sigma_new) * X)
        X, Y, sigma = Y, Yn, sigma_new
    return Y


def eig_chfsi(geo: dict, k: int, nb: int | None = None, deg: int = 20, tol: float = 1e-5,
              max_outer: int = 30, dtype=torch.float32, rr_dtype=torch.float64, seed: int = 0,
              vmax: int | None = None, stats: dict | None = None):
    """(c) subspace iteration with Chebyshev filter, B meshes together.

    nb columns (default 1.5 k + 16); initial cut from Weyl (area 1: lambda_n ~ 4 pi n), then the
    maximum Ritz value. Filter in ``dtype``, orthonormalization and Rayleigh-Ritz in ``rr_dtype``.
    Convergence: residual ||A x - theta x|| <= tol * theta_nb for the first k pairs of each mesh.
    """
    nb = nb or (3 * k) // 2 + 16
    A64, dinv, _ = standard_form(geo, vmax=vmax, dtype=torch.float64)
    A = A64 if dtype == torch.float64 else A64.to(dtype)
    B, n = dinv.shape
    dev = A.device
    nvt = torch.tensor(geo["nv"], device=dev)
    mask = (torch.arange(n, device=dev)[None, :] < nvt[:, None]).to(dtype)[..., None]
    ub = gershgorin_upper(A64, B, n) * 1.01
    a = torch.full((B,), 4 * math.pi * nb, dtype=torch.float64, device=dev)
    a0 = torch.zeros(B, dtype=torch.float64, device=dev)
    g = torch.Generator(device=dev).manual_seed(seed)
    X = torch.randn(B, n, nb, dtype=dtype, device=dev, generator=g) * mask
    n_spmm, it = 0, 0
    for it in range(1, max_outer + 1):
        X = cheb_filter(A, X, deg, a, ub, a0)
        n_spmm += deg
        Q = _cholqr(X, rr_dtype) * mask.to(rr_dtype)
        AQ = _spmm(A64 if rr_dtype == torch.float64 else A, Q)
        n_spmm += 1
        H = Q.transpose(1, 2) @ AQ
        theta, S = torch.linalg.eigh((H + H.transpose(1, 2)) / 2)
        Q, AQ = Q @ S, AQ @ S
        res = torch.linalg.norm(AQ - Q * theta[:, None, :], dim=1)        # (B, nb)
        conv = (res[:, :k] <= tol * theta[:, -1:]).all(1)
        if bool(conv.all()):
            break
        a = torch.minimum(theta[:, -1], a * 4)  # theta_nb >= lambda_nb: lower bound of the damped part
        X = Q.to(dtype)
    if stats is not None:
        stats.update({"outer": it, "n_spmm": n_spmm, "nb": nb, "deg": deg,
                      "max_res_rel": float((res[:, :k] / theta[:, -1:]).max()),
                      "converged": bool(conv.all())})
    out = []
    for b, nvb in enumerate(geo["nv"]):
        out.append((theta[b, :k].double(), Q[b, :nvb, :k].double() * dinv[b, :nvb, None]))
    return out


# --- shift-invert with cuDSS --------------------------------------------------------------------

class CuDSS:
    """Sparse Cholesky on GPU (cuDSS 0.8 via ctypes, wheel nvidia-cudss-cu12 in .venv_e10).

    An SPD factorization of a CSR matrix (upper triangle, int32 indices, fp64 values) and
    solves with multiple right-hand sides, on the current torch stream."""

    R_64F, R_32I = 1, 10
    MTYPE_SPD, MVIEW_UPPER, BASE_ZERO, COL_MAJOR = 3, 2, 0, 0
    PHASE_ANALYSIS, PHASE_FACTORIZATION, PHASE_SOLVE = 3, 4, 0x3F0

    _lib = None

    @classmethod
    def lib(cls):
        if cls._lib is None:
            import ctypes
            import glob
            hits = [p for d in sys.path for p in glob.glob(os.path.join(d, "nvidia/cu12/lib/libcudss.so.0"))]
            if not hits:
                raise RuntimeError("libcudss.so.0 not found: use VENV=.venv_e10 (see README)")
            cls._lib = ctypes.CDLL(hits[0])
        return cls._lib

    def _ok(self, st, what):
        if st != 0:
            raise RuntimeError(f"cuDSS {what}: status {st}")

    CFG_REORDERING_ALG, CFG_HOST_NTHREADS = 0, 14
    REORDER = {"default": 0, "amd": 3, "nd": 4}

    def __init__(self, crow: torch.Tensor, col: torch.Tensor, val: torch.Tensor, n: int,
                 reorder: str = "default", host_threads: int = 0):
        import ctypes as C
        import glob
        self.C, L = C, self.lib()
        self.L = L
        vp, i64 = C.c_void_p, C.c_int64
        self.h, self.cfg, self.data = vp(), vp(), vp()
        self._ok(L.cudssCreate(C.byref(self.h)), "create")
        self._ok(L.cudssSetStream(self.h, vp(torch.cuda.current_stream().cuda_stream)), "stream")
        self._ok(L.cudssConfigCreate(C.byref(self.cfg)), "config")
        if reorder != "default":
            v = C.c_int(self.REORDER[reorder])
            self._ok(L.cudssConfigSet(self.cfg, C.c_int(self.CFG_REORDERING_ALG), C.byref(v), C.c_size_t(4)), "reorder")
        if host_threads:
            mt = glob.glob(os.path.join(os.path.dirname(L._name), "libcudss_mtlayer_gomp.so*"))[0]
            self._ok(L.cudssSetThreadingLayer(self.h, mt.encode()), "threading layer")
            v = C.c_int(host_threads)
            self._ok(L.cudssConfigSet(self.cfg, C.c_int(self.CFG_HOST_NTHREADS), C.byref(v), C.c_size_t(4)), "nthreads")
        self._ok(L.cudssDataCreate(self.h, C.byref(self.data)), "data")
        self.keep = (crow.int().contiguous(), col.int().contiguous(), val.double().contiguous())
        self.n = n
        self.A = vp()
        self._ok(L.cudssMatrixCreateCsr(
            C.byref(self.A), i64(n), i64(n), i64(self.keep[1].numel()), vp(self.keep[0].data_ptr()), vp(None),
            vp(self.keep[1].data_ptr()), vp(self.keep[2].data_ptr()), C.c_int(self.R_32I), C.c_int(self.R_32I),
            C.c_int(self.R_64F), C.c_int(self.MTYPE_SPD), C.c_int(self.MVIEW_UPPER), C.c_int(self.BASE_ZERO)),
            "matrix")
        self.nrhs = 0
        self.x, self.b = vp(), vp()

    def _dense(self, nrhs: int, xb: torch.Tensor, bb: torch.Tensor):
        C, L = self.C, self.L
        if self.nrhs:
            L.cudssMatrixDestroy(self.x)
            L.cudssMatrixDestroy(self.b)
        for m, t in ((self.x, xb), (self.b, bb)):
            self._ok(L.cudssMatrixCreateDn(C.byref(m), C.c_int64(self.n), C.c_int64(nrhs), C.c_int64(self.n),
                                           C.c_void_p(t.data_ptr()), C.c_int(self.R_64F), C.c_int(self.COL_MAJOR)),
                     "dense")
        self.nrhs = nrhs

    def _exec(self, phase, what):
        self._ok(self.L.cudssExecute(self.h, self.C.c_int(phase), self.cfg, self.data, self.A, self.x, self.b), what)

    def factor(self) -> None:
        dummy = torch.zeros(self.n, 1, dtype=torch.float64, device="cuda")
        self._dense(1, dummy, dummy)
        self._exec(self.PHASE_ANALYSIS, "analysis")
        self._exec(self.PHASE_FACTORIZATION, "factorization")
        self._dummy = dummy

    def solve(self, Bt: torch.Tensor) -> torch.Tensor:
        """Bt (nrhs, n) contiguous = n x nrhs column-major; returns K^-1 B in the same format."""
        C, L = self.C, self.L
        Bt = Bt.contiguous()
        Xt = torch.empty_like(Bt)
        if self.nrhs != Bt.shape[0]:
            self._dense(Bt.shape[0], Xt, Bt)
        else:
            self._ok(L.cudssMatrixSetValues(self.x, C.c_void_p(Xt.data_ptr())), "set x")
            self._ok(L.cudssMatrixSetValues(self.b, C.c_void_p(Bt.data_ptr())), "set b")
        self._exec(self.PHASE_SOLVE, "solve")
        return Xt

    def close(self) -> None:
        L = self.L
        if self.nrhs:
            L.cudssMatrixDestroy(self.x)
            L.cudssMatrixDestroy(self.b)
        L.cudssMatrixDestroy(self.A)
        L.cudssDataDestroy(self.h, self.data)
        L.cudssConfigDestroy(self.cfg)
        L.cudssDestroy(self.h)


def shift_factor(geo: dict, tau: float, reorder: str = "default", host_threads: int = 8):
    """A (standard form, padding) and the cuDSS factorization of K = A + tau I (upper triangle,
    padding rows = identity: the blocks stay zero there). Returns (A, dinv, solver, times)."""
    tm = {}
    t0 = time.perf_counter()
    A, dinv, _ = standard_form(geo, dtype=torch.float64)
    B, n = dinv.shape
    N = B * n
    dev = A.device
    nvt = torch.tensor(geo["nv"], device=dev)
    real = (torch.arange(n, device=dev)[None, :] < nvt[:, None]).reshape(-1)
    Ac = A.to_sparse_coo().coalesce()
    idx, val = Ac.indices(), Ac.values()
    up = idx[1] >= idx[0]
    idx, val = idx[:, up], val[up].clone()
    val[idx[0] == idx[1]] += tau
    pad = torch.nonzero(~real).flatten()
    K = torch.sparse_coo_tensor(torch.cat([idx, pad.expand(2, -1)], 1),
                                torch.cat([val, torch.ones(pad.numel(), dtype=val.dtype, device=dev)]),
                                (N, N)).coalesce().to_sparse_csr()
    _sync()
    tm["build_s"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    solver = CuDSS(K.crow_indices(), K.col_indices(), K.values(), N, reorder=reorder, host_threads=host_threads)
    solver.factor()
    _sync()
    tm["factor_s"] = time.perf_counter() - t0
    return A, dinv, solver, tm


def _ritz(A, Q, k: int):
    """Rayleigh-Ritz on A in the orthonormal subspace Q (B, n, m): the first k pairs and the residuals."""
    AQ = _spmm(A, Q)
    H = _inner(Q.transpose(1, 2), AQ.transpose(1, 2))
    theta, Sv = torch.linalg.eigh((H + H.transpose(1, 2)) / 2)
    X, AX = Q @ Sv[:, :, :k], AQ @ Sv[:, :, :k]
    res = torch.linalg.norm(AX - X * theta[:, None, :k], dim=1)
    return theta, X, res


def eig_si(geo: dict, k: int, nb: int | None = None, tau: float = 1.0, deg: int = 4, tol: float = 1e-5,
           max_outer: int = 20, seed: int = 0, reorder: str = "default", host_threads: int = 8,
           stats: dict | None = None):
    """(c1) shift-invert + Chebyshev: S = (A + tau I)^-1 factorized once with cuDSS (B meshes
    together, block-diagonal A); Chebyshev filter of degree ``deg`` on -S (damps
    [-1/(theta_nb + tau), 0], i.e. the eigenvalues beyond the cut), orthonormalization,
    Rayleigh-Ritz on A in fp64. Convergence: ||A q - theta q|| <= tol * theta_k for the first k pairs."""
    nb = nb or (3 * k) // 2 + 16
    A, dinv, solver, tm = shift_factor(geo, tau, reorder, host_threads)
    B, n = dinv.shape
    N = B * n
    dev = A.device
    t0 = time.perf_counter()
    nvt = torch.tensor(geo["nv"], device=dev)
    maskt = (torch.arange(n, device=dev)[None, :] < nvt[:, None]).view(1, B, n).double()  # (nb, B, n) = col-major
    g = torch.Generator(device=dev).manual_seed(seed)
    Xt = torch.randn(nb, B, n, dtype=torch.float64, device=dev, generator=g) * maskt
    lam_cut = torch.full((B,), 4 * math.pi * nb, dtype=torch.float64, device=dev)   # Weyl, area 1
    n_solve, it = 0, 0
    T = lambda Z: -solver.solve(Z.reshape(nb, N)).view(nb, B, n)  # noqa: E731
    for it in range(1, max_outer + 1):
        # Chebyshev on T = -S: damps [-1/(lam_cut + tau), 0], a0 = -1/tau
        a = (-1.0 / (lam_cut + tau))[None, :, None]
        e = -a / 2
        c = a / 2
        sigma = e / (-1.0 / tau - c)
        tau2 = 2.0 / sigma
        Y = (T(Xt) - c * Xt) * (sigma / e)
        n_solve += 1
        for _ in range(2, deg + 1):
            s_new = 1.0 / (tau2 - sigma)
            Yn = (T(Y) - c * Y) * (2.0 * s_new / e) - (sigma * s_new) * Xt
            n_solve += 1
            Xt, Y, sigma = Y, Yn, s_new
        Q = _cholqr(Y.permute(1, 2, 0), torch.float64) * maskt.view(B, n, 1)    # (B, n, nb)
        theta, Q, res = _ritz(A, Q, nb)
        conv = (res[:, :k] <= tol * theta[:, k - 1:k]).all(1)
        if bool(conv.all()):
            break
        lam_cut = theta[:, -1]
        Xt = Q.permute(2, 0, 1).contiguous()
    solver.close()
    _sync()
    tm["iter_s"] = time.perf_counter() - t0
    if stats is not None:
        stats.update({"outer": it, "n_solve": n_solve, "rhs_cols": n_solve * nb, "nb": nb, "deg": deg,
                      "tau": tau, **tm, "max_res_rel": float((res[:, :k] / theta[:, k - 1:k]).max()),
                      "converged": bool(conv.all())})
    return [(theta[b, :k], Q[b, :nvb, :k] * dinv[b, :nvb, None]) for b, nvb in enumerate(geo["nv"])]


def _cholqr_t(Wt: torch.Tensor) -> torch.Tensor:
    """Like _cholqr but on the transposed blocks Wt (B, m, n) (rows = vectors): CholeskyQR2 in fp64."""
    Wt = Wt / torch.linalg.norm(Wt, dim=2, keepdim=True).clamp_min(1e-300)
    for _ in range(2):
        G = _inner(Wt, Wt)
        R, info = torch.linalg.cholesky_ex(G)                      # G = R R^T, R lower triangular
        # explicit R^-1 (b x b) and bmm: batched trsm with n right-hand sides is very slow on cuBLAS
        eye = torch.eye(R.shape[-1], dtype=R.dtype, device=R.device).expand_as(R)
        bad = info != 0
        Wn = torch.linalg.solve_triangular(R, eye, upper=False) @ Wt
        if bool(bad.any()):                  # Householder on the block BEFORE R^-1 (R is garbage)
            Wn[bad] = torch.linalg.qr(Wt[bad].transpose(1, 2))[0].transpose(1, 2)
        Wt = Wn
    return Wt


def eig_bk(geo: dict, k: int, bs: int = 16, m: int | None = None, tau: float = 1.0, tol: float = 1e-5,
           max_restart: int = 2, seed: int = 0, reorder: str = "default", host_threads: int = 8,
           stats: dict | None = None):
    """(c2) shift-invert + block Krylov: orthonormal basis of K_s(S, S X0) = [S X0, ..., S^s X0]
    with blocks of ``bs`` columns (CGS2 against the whole basis), then Rayleigh-Ritz on A. ``m`` = total
    columns (default max(4k, k + 256): with bs 16 it converges in one pass on ICT 9.4k-24k and BFM 60k, for
    k 64 and 128; at equal columns the small blocks give a polynomial of higher degree, so they
    converge better). tol 1e-5: below ~2e-6 the residual hits the fp64 floor with lambda_max ~1e8
    (measured on ICT up60k: residuals 1-6e-6 even on the first pairs, well separated).
    If the first k pairs do not converge (||A q - theta q|| <= tol * theta_k),
    it restarts keeping the first ~k + bs Ritz vectors and fills the rest of the basis with new Krylov
    blocks, starting from S applied to the last bs vectors kept.
    The basis is stored transposed, Qt (B, m, n): every slice Qt[:, :j] is contiguous for the GEMMs."""
    m = m or max(4 * k, k + 256)
    m = math.ceil(m / bs) * bs
    A, dinv, solver, tm = shift_factor(geo, tau, reorder, host_threads)
    B, n = dinv.shape
    N = B * n
    dev = A.device
    t0 = time.perf_counter()
    nvt = torch.tensor(geo["nv"], device=dev)
    mask = (torch.arange(n, device=dev)[None, :] < nvt[:, None]).double()[:, None, :]   # (B, 1, n)
    g = torch.Generator(device=dev).manual_seed(seed)
    prof = {"solve_s": 0.0, "orth_s": 0.0, "rr_s": 0.0}
    profile = stats is not None and stats.get("profile")

    def tick(key, t):
        if profile:
            _sync()
            prof[key] += time.perf_counter() - t

    def S(Wt):          # (B, b, n) -> (B, b, n); cuDSS wants (b, B*n) = (B*n) x b column-major
        t = time.perf_counter()
        out = solver.solve(Wt.transpose(0, 1).reshape(Wt.shape[1], N)).view(-1, B, n).transpose(0, 1)
        tick("solve_s", t)
        return out

    Qt = torch.zeros(B, m, n, dtype=torch.float64, device=dev)
    j0 = 0                                                  # rows already in the basis (restart: Ritz)
    # first block S X0, not X0: a random block would bring into the basis the high frequencies (up to
    # lambda_max ~ 1e8) without contributing to the first k
    Wt = S(torch.randn(B, bs, n, dtype=torch.float64, device=dev, generator=g) * mask)
    n_solve, rhs_cols, restarts = 1, bs, 0
    while True:
        j = j0
        while j < m:
            t = time.perf_counter()
            if j > 0:
                P = Qt[:, :j]
                for _ in range(2):          # CGS2 against the basis
                    Wt = Wt - _inner(Wt, P) @ P
            Wt = _cholqr_t(Wt) * mask
            Qt[:, j:j + bs] = Wt
            tick("orth_s", t)
            j += bs
            if j < m:
                Wt = S(Wt)
                n_solve += 1
                rhs_cols += bs
        t = time.perf_counter()
        theta, X, res = _ritz(A, Qt.transpose(1, 2), m)    # X (B, n, m)
        tick("rr_s", t)
        conv = (res[:, :k] <= tol * theta[:, k - 1:k]).all(1)
        if bool(conv.all()) or restarts >= max_restart:
            break
        # restart: the first j0 Ritz vectors stay, the next block is S applied to the last bs
        restarts += 1
        j0 = min(m - bs, math.ceil((k + bs) / bs) * bs)
        Qt[:, :j0] = X[:, :, :j0].transpose(1, 2)
        Wt = S(Qt[:, j0 - bs:j0])
        n_solve += 1
        rhs_cols += bs
    solver.close()
    _sync()
    tm["iter_s"] = time.perf_counter() - t0
    if stats is not None:
        stats.update({"n_solve": n_solve, "rhs_cols": rhs_cols, "bs": bs, "m": m, "tau": tau, "restarts": restarts,
                      **tm, **(prof if profile else {}),
                      "max_res_rel": float((res[:, :k] / theta[:, k - 1:k]).max()),
                      "converged": bool(conv.all())})
    return [(theta[b, :k], X[b, :nvb, :k] * dinv[b, :nvb, None]) for b, nvb in enumerate(geo["nv"])]


EIG = {"dense": eig_dense, "lobpcg": eig_lobpcg, "clobpcg": eig_clobpcg, "chfsi": eig_chfsi, "si": eig_si,
       "bk": eig_bk}


# --- all together ------------------------------------------------------------------------------

def compute_batch(meshes: list[dict], k: int, method: str = "bk", dev: torch.device | None = None,
                  eig_opts: dict | None = None, timings: dict | None = None) -> list[dict]:
    """Operators of B prepared meshes (``prepare``): list of dicts with the keys of the ops_areanorm npz."""
    dev = dev or torch.device("cuda")
    sync = _sync if dev.type == "cuda" else (lambda: None)
    t0 = time.perf_counter()
    geo = geometry_batch(meshes, dev)
    sync()
    t1 = time.perf_counter()
    eig = EIG[method](geo, k, **(eig_opts or {}))
    sync()
    t2 = time.perf_counter()
    # copy to host in one go per tensor (local indices computed on the GPU), then numpy slices
    off, nv = geo["off"], geo["nv"]
    li, gi = geo["L"].indices(), geo["G"].indices()
    sl, sg = _seg(li, off), _seg(gi, off)
    offt = torch.tensor(off[:-1], device=dev)
    loc = lambda idx, seg: (idx - torch.repeat_interleave(offt, torch.tensor(np.diff(seg), device=dev))).int()  # noqa: E731
    h = {"L_idx": loc(li, sl), "G_idx": loc(gi, sg), "L_val": geo["L"].values().float(),
         "G_val": geo["G"].values().float(), "mass": geo["mass"].float(),
         "evals": torch.stack([w.clamp_min(0.0) for w, _ in eig]).float(),
         "evecs": torch.cat([U for _, U in eig]).float()}
    h = {key: v.cpu().numpy() for key, v in h.items()}
    out = []
    for b, m in enumerate(meshes):
        o, nvb = int(off[b]), nv[b]
        shape = np.array([nvb, nvb])
        Gidx = h["G_idx"][:, sg[b]:sg[b + 1]]
        out.append({"verts": m["verts"], "faces": m["faces"], "mass": h["mass"][o:o + nvb],
                    "evals": h["evals"][b], "evecs": h["evecs"][o:o + nvb],
                    "L_indices": h["L_idx"][:, sl[b]:sl[b + 1]], "L_values": h["L_val"][sl[b]:sl[b + 1]],
                    "L_shape": shape,
                    "gradX_indices": Gidx, "gradX_values": h["G_val"][sg[b]:sg[b + 1], 0], "gradX_shape": shape,
                    "gradY_indices": Gidx, "gradY_values": h["G_val"][sg[b]:sg[b + 1], 1], "gradY_shape": shape})
    if timings is not None:
        sync()
        timings.update({"geom_s": t1 - t0, "eig_s": t2 - t1, "d2h_s": time.perf_counter() - t2})
    return out
