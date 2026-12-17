"""Eigenvectors of L phi = lambda M phi on GPU in fp32: shift-invert with cuDSS + block Krylov, Ritz on S.

Same standard form as ``experiments/evidence/e10_gpu_ops/gpu_ops.py`` (A = M^-1/2 (L + eps I) M^-1/2, B meshes in a padded
layout, phi = M^-1/2 psi M-orthonormal like eigsh) and same Krylov basis as ``eig_bk`` (blocks of ``bs`` columns of
S = (A + tau I)^-1, CGS2, first block S X0), but:
  * Krylov basis and orthogonalization in fp32 (``dtype``): on the L40S/A10 fp64 runs at 1/64 of fp32 and
    the orthogonalization and the fp64 Ritz were ~70% of the time of eig_bk (gpu_pipeline/exp_bk). Factorization and
    cuDSS solves stay in fp64 (``solve_dtype``): in fp32 on the up60k (V ~24k) lambda_0 comes out at -0.4 and the
    eigenvalues are off by 3% (measured), and the solves are a small part of the time;
  * Rayleigh-Ritz (generalized, with Q^T Q) on S instead of A, in fp64, and Ritz vectors in fp64: S is bounded by 1/tau, A reaches ~1e8 (tiny triangles), so in fp32
    Q^T A Q would lose everything while Q^T S Q does not. S Q comes for free from the recurrence (the next block before
    orthogonalization is S Q_j), plus one solve for the last block;
  * ``Chol``: the symbolic analysis (on the host, the most expensive part of the factorization) is done ONCE per sparsity
    structure; with ``cache`` (dict) and a topology key the following meshes with the same topology redo
    only the numerical factorization.
Convergence (``check``): relative residual per vector ||S x_i - theta_i x_i|| / |theta_i| for the first k pairs
(x_i of norm 1; one extra solve with k columns).
"""
from __future__ import annotations

import ctypes as C
import glob
import threading
import math
import os
import sys
import time
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
_E10 = REPO_ROOT / "experiments" / "evidence" / "e10_gpu_ops"
if str(_E10) not in sys.path:
    sys.path.insert(0, str(_E10))

import gpu_ops as G  # noqa: E402  (geometry, standard form and CuDSS.lib of E10, unchanged)

R_32F, R_64F, R_32I = 0, 1, 10
MTYPE_SPD, MVIEW_UPPER, BASE_ZERO, COL_MAJOR = 3, 2, 0, 0
PHASE_ANALYSIS, PHASE_FACTORIZATION, PHASE_REFACTORIZATION, PHASE_SOLVE = 3, 4, 8, 0x3F0
CFG_HOST_NTHREADS = 14
DT = {torch.float32: R_32F, torch.float64: R_64F}
FP32_SOLVE_MAX_V = 15000


class Chol:
    """Sparse Cholesky of cuDSS on a fixed CSR structure (upper triangle, int32 indices): ``analyze`` once,
    ``factor(values)`` for every new set of values in the same CSR order, ``solve`` with several right-hand sides."""

    _locks: dict = {}
    _shared: dict = {}      # (device, cuDSS threads, thread) -> (handle, config): not one per matrix
    # (with one handle and one threading layer per matrix the producer died with "free(): invalid pointer" after ~60 entries)

    def __init__(self, crow: torch.Tensor, col: torch.Tensor, n: int, dtype=torch.float32, host_threads: int = 8):
        L = G.CuDSS.lib()
        self.L, self.n, self.dtype = L, int(n), dtype
        vp = C.c_void_p
        self.data, self.A = vp(), vp()
        # one handle per thread: with a handle shared by two threads on different streams -> "illegal memory access" (measured)
        hk = (torch.cuda.current_device(), int(host_threads), threading.get_ident())
        if hk not in Chol._shared:
            h, cfg = vp(), vp()
            self._ok(L.cudssCreate(C.byref(h)), "create")
            self._ok(L.cudssConfigCreate(C.byref(cfg)), "config")
            if host_threads:
                mt = glob.glob(os.path.join(os.path.dirname(L._name), "libcudss_mtlayer_gomp.so*"))[0]
                self._ok(L.cudssSetThreadingLayer(h, mt.encode()), "threading layer")
                v = C.c_int(host_threads)
                self._ok(L.cudssConfigSet(cfg, C.c_int(CFG_HOST_NTHREADS), C.byref(v), C.c_size_t(4)), "nthreads")
            Chol._shared[hk] = (h, cfg)
            Chol._locks[hk] = threading.RLock()
        self.h, self.cfg, self.hk = *Chol._shared[hk], hk
        self._ok(L.cudssDataCreate(self.h, C.byref(self.data)), "data")
        self.crow, self.col = crow.int().contiguous(), col.int().contiguous()
        self.val = torch.zeros(self.col.numel(), dtype=dtype, device=crow.device)
        self._ok(L.cudssMatrixCreateCsr(
            C.byref(self.A), C.c_int64(self.n), C.c_int64(self.n), C.c_int64(self.col.numel()),
            vp(self.crow.data_ptr()), vp(None), vp(self.col.data_ptr()), vp(self.val.data_ptr()), C.c_int(R_32I),
            C.c_int(R_32I), C.c_int(DT[dtype]), C.c_int(MTYPE_SPD), C.c_int(MVIEW_UPPER), C.c_int(BASE_ZERO)), "matrix")
        self.x, self.b, self.nrhs = vp(), vp(), 0
        self.analyzed = self.factored = False

    @staticmethod
    def _ok(st, what):
        if st != 0:
            raise RuntimeError(f"cuDSS {what}: status {st}")

    def _stream(self) -> None:
        self._ok(self.L.cudssSetStream(self.h, C.c_void_p(torch.cuda.current_stream().cuda_stream)), "stream")

    def _dense(self, nrhs: int, xb: torch.Tensor, bb: torch.Tensor) -> None:
        if self.nrhs:
            self.L.cudssMatrixDestroy(self.x)
            self.L.cudssMatrixDestroy(self.b)
        for m, t in ((self.x, xb), (self.b, bb)):
            self._ok(self.L.cudssMatrixCreateDn(C.byref(m), C.c_int64(self.n), C.c_int64(nrhs), C.c_int64(self.n),
                                                C.c_void_p(t.data_ptr()), C.c_int(DT[self.dtype]), C.c_int(COL_MAJOR)),
                     "dense")
        self.nrhs = nrhs

    def _exec(self, phase: int, what: str) -> None:
        self._ok(self.L.cudssExecute(self.h, C.c_int(phase), self.cfg, self.data, self.A, self.x, self.b), what)

    def factor(self, values: torch.Tensor) -> None:
        with Chol._locks[self.hk]:      # the handle is shared among the threads: stream and call together
            self._factor(values)

    def solve(self, Bt: torch.Tensor) -> torch.Tensor:
        """Bt (nrhs, n) contiguous = n x nrhs column-major; returns K^-1 B in the same format."""
        with Chol._locks[self.hk]:
            return self._solve(Bt)

    def _factor(self, values: torch.Tensor) -> None:
        self._stream()
        self.val.copy_(values)
        if not self.nrhs:
            self._dummy = torch.zeros(self.n, 1, dtype=self.dtype, device=self.val.device)
            self._dense(1, self._dummy, self._dummy)
        if not self.analyzed:
            self._exec(PHASE_ANALYSIS, "analysis")
            self.analyzed = True
        self._exec(PHASE_REFACTORIZATION if self.factored else PHASE_FACTORIZATION, "factorization")
        self.factored = True

    def _solve(self, Bt: torch.Tensor) -> torch.Tensor:
        self._stream()
        Bt = Bt.contiguous()
        Xt = torch.empty_like(Bt)
        if self.nrhs != Bt.shape[0]:
            self._dense(Bt.shape[0], Xt, Bt)
        else:
            self._ok(self.L.cudssMatrixSetValues(self.x, C.c_void_p(Xt.data_ptr())), "set x")
            self._ok(self.L.cudssMatrixSetValues(self.b, C.c_void_p(Bt.data_ptr())), "set b")
        self._exec(PHASE_SOLVE, "solve")
        return Xt

    def close(self) -> None:
        with Chol._locks[self.hk]:
            self._close()

    def _close(self) -> None:
        L = self.L
        if self.nrhs:
            L.cudssMatrixDestroy(self.x)
            L.cudssMatrixDestroy(self.b)
        L.cudssMatrixDestroy(self.A)
        L.cudssDataDestroy(self.h, self.data)


def shifted_upper(geo: dict, tau: float):
    """A (fp64 standard form, padded CSR), dinv, and K = A + tau I as (crow, col, val fp64) of the upper triangle,
    padding rows = identity (as gpu_ops.shift_factor). For a fixed topology crow/col do not change."""
    A, dinv, _ = G.standard_form(geo, dtype=torch.float64)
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
    return dinv, K.crow_indices(), K.col_indices(), K.values()


REFINE_MAX, REFINE_TOL = 10, 1e-12
# Threshold on the relative residual PER VECTOR of step 2 (max_i ||S x_i - theta_i x_i|| / |theta_i|): above it, the fp32 basis is not
# enough and it is redone with the fp64 solves; above it also in fp64 the batch is an error. Calibration (experiments/gpu_pipeline/calib_res.py,
# job <job>, A10, 21 HIFI3D/ICT/FLAME meshes of all discretizations): good ones 6e-7 - 2.1e-6 (angle <= 0.019 degrees from
# eigsh); with TF32 3.4e-4 - 1.3e-3 (angle up to 0.43 degrees); short Krylov basis (m 256) >= 0.068; fp32 solves on the
# up60k >= 7.7e-3.
RES_FALLBACK = 1e-4


def tf32_active() -> bool:
    """TF32 allowed by torch's effective settings, also with the container override."""
    try:
        return bool(torch.backends.cuda.matmul.allow_tf32) or torch.get_float32_matmul_precision() != "highest"
    except (AttributeError, RuntimeError):
        return True                         # settings not readable: prefer the fp64 basis


def eig_bk32(geo: dict, k: int, solve_dtype=None, cache: dict | None = None, key=None, stats: dict | None = None,
             **kw):
    """First k pairs (fp64 eigenvalues, M-orthonormal fp32 eigenvectors) of B meshes: list of (w, phi) like eig_bk.
    ``cache``/``key``: the cuDSS factorization (with the analysis) is reused for the same key; the caller guarantees
    that the key identifies the structure (topologies and order of the meshes of the batch).
    If with the fp32 solves the maximum per-vector residual ||S x_i - theta_i x_i|| / |theta_i| exceeds ``RES_FALLBACK``
    (1e-4, x_i of norm 1) or the basis is degenerate (Cholesky of the Gram failed), the batch is redone with the fp64 solves
    (key ``(key, "f64")``): measured on the up60k of FLAME
    and ICT; the good views have per-vector residuals ~1e-6."""
    sdt = solve_dtype or (torch.float64 if max(geo["nv"]) > FP32_SOLVE_MAX_V else torch.float32)
    st = {} if stats is None else stats
    if kw.get("dtype", torch.float32) == torch.float32 and tf32_active():
        # on NGC nv24.10 TF32 can be disabled also after startup through torch's settings, even with
        # TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1. If it stays active, the eigenvectors come out 0.43 degrees from eigsh
        # (measured): basis in fp64
        kw["dtype"] = torch.float64
        st["tf32_guard"] = True
    if sdt == torch.float32:
        try:
            out, res = _bk32(geo, k, sdt, cache, key, st, **kw)
            if res <= RES_FALLBACK:          # NaN (degenerate basis) does not pass
                return out
        except (torch.linalg.LinAlgError, ValueError):      # Cholesky of the Gram, NaN in eigh
            res = float("inf")
        st["fallback_res"] = res
    out, res = _bk32(geo, k, torch.float64, cache, None if key is None else (key, "f64"), st, **kw)
    if not res <= RES_FALLBACK:                 # the fp64 branch is checked too: the batch is discarded (the caller
        raise RuntimeError(f"eigenvectors not converged: residual {res:.2e} > {RES_FALLBACK:g}")  # repeats it view by view)
    return out


def _bk32(geo: dict, k: int, sdt, cache: dict | None, key, stats: dict, bs: int = 16, m: int | None = None,
          tau: float = 1.0, dtype=torch.float32, pad: int = 48, seed: int = 0, cpu_eigh: bool = False, eigh_pool=None,
          check: bool = False, host_threads: int = 8):
    m = m or max(4 * k, k + 256)
    m = math.ceil(m / bs) * bs
    tm = {}
    t0 = time.perf_counter()
    dinv, crow, col, val = shifted_upper(geo, tau)
    B, n = dinv.shape
    N = B * n
    dev = dinv.device
    solvers = cache.get(key) if cache is not None and key is not None else None
    if solvers is not None and (solvers[0].n != N or solvers[0].col.numel() != col.numel() or solvers[0].dtype != sdt):
        raise ValueError(f"cuDSS cache: the key {key!r} has another structure")
    if solvers is None:
        s0 = Chol(crow, col, N, dtype=sdt, host_threads=host_threads)
        solvers = (s0, s0)
        if cache is not None and key is not None:
            cache[key] = solvers
    solver = solvers[0]
    fresh = not solver.analyzed
    solver.factor(val.to(sdt))
    G._sync()
    tm["factor_s"] = time.perf_counter() - t0
    tm["analysis"] = fresh
    t0 = time.perf_counter()
    nvt = torch.tensor(geo["nv"], device=dev)
    mask = (torch.arange(n, device=dev)[None, :] < nvt[:, None]).to(dtype)[:, None, :]   # (B, 1, n)
    g = torch.Generator(device=dev).manual_seed(seed)

    def S(Wt):          # (B, b, n) -> (B, b, n)
        out = solver.solve(Wt.transpose(0, 1).reshape(Wt.shape[1], N).to(sdt)).view(-1, B, n).transpose(0, 1)
        return out.to(dtype)

    eye_bs = torch.eye(bs, dtype=dtype, device=dev).expand(B, bs, bs)

    def orth(Wt):       # CholeskyQR2 on the rows (gpu_ops._cholqr_t, in dtype with bmm); where Cholesky fails (nearly
        # dependent block: small meshes, m close to V) Householder. Without the fallback (or with a shift) the FLAME views
        # came out 0.05-0.09 degrees from eigsh instead of 0.02 (measured); the per-block synchronization costs little
        Wt = Wt / torch.linalg.norm(Wt, dim=2, keepdim=True).clamp_min(1e-30)
        for _ in range(2):
            R, info = torch.linalg.cholesky_ex(Wt @ Wt.transpose(1, 2))
            Wn = torch.linalg.solve_triangular(R, eye_bs, upper=False) @ Wt
            bad = info != 0
            if bool(bad.any()):
                Wn[bad] = torch.linalg.qr(Wt[bad].transpose(1, 2))[0].transpose(1, 2)
            Wt = Wn
        return Wt

    prof = {"solve_s": 0.0, "orth_s": 0.0, "rr_s": 0.0, "eigh_cpu_s": 0.0}
    profile = bool(stats.get("profile"))

    def tick(key, t):
        if profile:
            G._sync()
            prof[key] += time.perf_counter() - t
        return time.perf_counter()

    Qt = torch.zeros(B, m, n, dtype=dtype, device=dev)
    SQt = torch.zeros(B, m, n, dtype=dtype, device=dev)
    Wt = S(torch.randn(B, bs, n, dtype=dtype, device=dev, generator=g) * mask)
    t = tick("solve_s", time.perf_counter())
    for j in range(0, m, bs):
        if j > 0:
            P = Qt[:, :j]
            for _ in range(2):          # CGS2 against the basis
                Wt = Wt - (Wt @ P.transpose(1, 2)) @ P
        Wt = orth(Wt) * mask
        Qt[:, j:j + bs] = Wt
        t = tick("orth_s", t)
        Wt = S(Wt)
        SQt[:, j:j + bs] = Wt
        t = tick("solve_s", t)
    # Ritz in two steps. (1) on the whole basis, in fp32: H = Q^T S Q and Gm = Q^T Q (the fp32 basis is not orthonormal at the
    # level needed), generalized Ritz; (2) on the first k + ``pad`` Ritz vectors V, still generalized but in
    # fp64, with S V from one extra solve: in fp32 the accumulation over n terms (~sqrt(n) eps ||S||) exceeds the gaps between
    # the theta close to theta_k and mixes the eigenvectors (measured on ICT 9.4k: 1.3 degrees in fp32/TF32, 0.01 with fp64);
    # step (2) costs ~(k/m)^2 of the full fp64 Ritz.
    def gram(X, Y, dt):     # X_b Y_b^T per mesh: one mm per mesh (batched fp64 GEMM with long n ~12x slower, E10)
        out = torch.empty(B, X.shape[1], Y.shape[1], dtype=dt, device=dev)
        for b in range(B):
            torch.mm(X[b].to(dt), Y[b].to(dt).T, out=out[b])
        return out

    def ritz(Qb, SQb, keep, dt, generalized=True):
        Hm = gram(Qb, SQb, dt)
        Cm = (Hm + Hm.transpose(1, 2)) / 2
        Ci = None
        if generalized:
            Gb = gram(Qb, Qb, dt)
            Lc = torch.linalg.cholesky((Gb + Gb.transpose(1, 2)) / 2)
            eye = torch.eye(Lc.shape[-1], dtype=dt, device=dev).expand_as(Lc)
            Ci = torch.linalg.solve_triangular(Lc, eye, upper=False)
            Cm = Ci @ Cm @ Ci.transpose(1, 2)
        if cpu_eigh:                    # dense m x m eigh: on the GPU ~18 ms at m 512 (A10, latency), on the CPU in a thread
            # torch and not scipy: scipy.linalg.eigh(driver evr) cost ~73 ms per matrix in the container, torch ~18
            te = time.perf_counter()
            Cc = Cm.cpu().double()           # eigh in fp64 (same cost on the CPU): in fp32 the final eigenvalues at 8e-7
            fn = lambda c: torch.linalg.eigh(c)  # noqa: E731
            res = list(eigh_pool.map(fn, Cc)) if eigh_pool is not None else [fn(c) for c in Cc]
            th = torch.stack([r[0][-keep:] for r in res]).to(dev, Cm.dtype)
            Z = torch.stack([r[1][:, -keep:] for r in res]).to(dev, Cm.dtype)
            prof["eigh_cpu_s"] += time.perf_counter() - te
        else:
            th, Z = torch.linalg.eigh(Cm)
            th, Z = th[:, -keep:], Z[:, :, -keep:]
        Yb = (Z if Ci is None else Ci.transpose(1, 2) @ Z).flip(-1)   # decreasing theta: the wanted pairs first
        return th.flip(-1), Yb, Yb.transpose(1, 2).to(Qb.dtype) @ Qb

    # ``pad`` 48 and not 16: the fp32 Ritz of step (1) leaves out of the first k + pad vectors part of the eigenvectors
    # close to k (FLAME: eigenvalues at 4e-7 with 16, 5e-8 with 48; measured), which step (2) cannot recover.
    # step (1) with the Gram: without it, on the FLAME/FaMoS views the final eigenvectors come out 0.09 degrees from eigsh and the d_F
    # of the embedding at 2e-3 instead of 2e-4 (measured, check_gpu_views): the fp32 basis is not orthonormal enough
    _, _, V = ritz(Qt, SQt, k + pad, dtype)
    V = V.double()
    # S V in fp64 for the exact Ritz: with the fp32 factor, iterative refinement with the fp64 residual (K V' = V): no
    # second fp64 factorization in cache is needed
    Vf = V.transpose(0, 1).reshape(k + pad, N)
    if sdt == torch.float64:
        SVf = solver.solve(Vf)
    else:
        # full K (cuDSS receives only its upper triangle)
        rows = torch.repeat_interleave(torch.arange(N, device=dev), crow[1:] - crow[:-1])
        off = rows != col
        Kd = torch.sparse_coo_tensor(torch.stack([torch.cat([rows, col[off]]), torch.cat([col, rows[off]])]),
                                     torch.cat([val, val[off]]), (N, N)).coalesce().to_sparse_csr()
        SVf = solver.solve(Vf.float()).double()
        for it in range(REFINE_MAX):        # until relative correction < REFINE_TOL (2 fixed steps were not enough: FLAME 1e-6)
            Rf = Vf - (Kd @ SVf.T).T
            Cf = solver.solve(Rf.float()).double()
            SVf = SVf + Cf
            if float(torch.linalg.norm(Cf) / torch.linalg.norm(SVf)) < REFINE_TOL:
                break
        tm["refine_steps"] = it + 1
    SV = SVf.view(-1, B, n).transpose(0, 1)
    theta, Y2, X = ritz(V, SV, k, torch.float64)
    # residual in S of the result, for free: S X = Y2^T S V. Relative PER VECTOR, ||S x_i - theta_i x_i|| / |theta_i| (x_i
    # of norm 1): with theta_k in the denominator (before) the residual of the constant mode counted (theta_0 ~ 1/tau, 1500 times
    # theta_k) and it passed 5e-3 even on exact eigenvectors (HIFI3D of the cost per comparison: 0.03-0.30 with TF32, 4-7e-4
    # without; per vector 1-2e-6). ``res_thk``: the earlier measure, only for the logs.
    R = Y2.transpose(1, 2) @ SV - X * theta[:, :, None]
    rn = torch.linalg.norm(R, dim=2) / torch.linalg.norm(X, dim=2)
    res = float((rn / theta.abs()).max())
    tm["res_s"] = res
    tm["res_thk"] = float((rn / theta[:, k - 1:k]).max())
    w = 1.0 / theta - tau
    tick("rr_s", t)
    G._sync()
    tm["iter_s"] = time.perf_counter() - t0
    tm.update(prof)         # eigh_cpu_s always; solve/orth/rr only with ``profile`` (they synchronize)
    if check:
        R = solver.solve(X.transpose(0, 1).reshape(k, N).to(sdt)).double().view(-1, B, n).transpose(0, 1) - X * theta[:, :, None]
        rc = (torch.linalg.norm(R, dim=2) / torch.linalg.norm(X, dim=2) / theta.abs()).amax(1)
        tm["max_res_rel"] = float(rc.max())
        tm["orth_err"] = float((X @ X.transpose(1, 2) - torch.eye(k, dtype=X.dtype, device=dev)).abs().max())
    stats.update({"bs": bs, "m": m, "tau": tau, "dtype": str(dtype), "solve_dtype": str(sdt), **tm})
    out = []
    for b, nvb in enumerate(geo["nv"]):
        phi = (X[b, :, :nvb] * dinv[b, None, :nvb]).T
        out.append((w[b], phi.to(dtype)))
    return out, res


def close_cache(cache: dict) -> None:
    for solvers in cache.values():
        for s in {id(x): x for x in solvers}.values():
            s.close()
    cache.clear()
