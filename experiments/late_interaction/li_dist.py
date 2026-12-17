"""Late-interaction distances between sets of tokens (f_i, a_i): weighted symmetric Chamfer and entropic OT.

Torch functions on GPU, used by ``li_tokens.py run`` (whole sets) and ``li_cost.py`` (one pair at a time).
Ground cost c(f, g) = ||f - g||_2 on the raw features (no L2 normalization: RULES.md, sect. 2), computed
as sqrt(max(|f|^2 + |g|^2 - 2 f.g, 0)) in float32 WITHOUT TF32 (the process starts with
``TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0``: the NGC container sets it to 1 and would force TF32 in every cuBLAS product;
here ``tf32(False)`` around every product), on the features centred on the mean of the set (the distances do not change,
the cancellation error is reduced). Check in float64 on CPU: ``check_pairs``.

  * ``chamfer``: d(A, B) = 1/2 [sum_i a_i min_j c(f_i, g_j) + sum_j b_j min_i c(f_i, g_j)], weights a, b summing to 1;
  * ``sinkhorn``: entropic OT with masses a, b, cost c, fixed epsilon; value = <P, C> of the entropic plan (without the
    entropy term, like the entropic GW of ``gp_gw``). Sinkhorn-Knopp in blocks of pairs (``sinkhorn_batch``:
    the iteration of ``ot.sinkhorn``; fallback in the log domain, ``sinkhorn_log_batch``, where the kernel
    underflows), checked against ``ot.sinkhorn(..., method="sinkhorn_log")`` in float64 (``check_pot``); stop
    when the L1 error on the row marginal is below ``SK_TOL`` (columns exact after the update of v) or at
    ``SK_MAX_ITER`` iterations (the pair stays, counted as non-convergent).
"""

from __future__ import annotations

import contextlib
import time

import numpy as np
import torch

import li_common as lc


@contextlib.contextmanager
def tf32(on: bool):
    """TF32 of cuBLAS and cuDNN on / off in the block (requires ``TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0``)."""
    prev = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = on
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = prev


def check_no_tf32(device) -> float:
    """Relative error of a float32 product versus float64 with TF32 off: ~1e-7 (TF32 would give ~1e-3)."""
    g = torch.Generator(device="cpu").manual_seed(0)
    A, B = torch.randn(512, 256, generator=g, dtype=torch.float64), torch.randn(256, 512, generator=g, dtype=torch.float64)
    with tf32(False):
        P = (A.float().to(device) @ B.float().to(device)).double().cpu()
    err = float(((P - A @ B).abs().max() / (A @ B).abs().max()))
    if err > 1e-5:
        raise SystemExit(f"float32 product with error {err:.2e}: TF32 still active (TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0?)")
    return err


# ------------------------------------------------------------------------------------------ Chamfer

def half_sqdist(X: torch.Tensor, Y: torch.Tensor, sqY: torch.Tensor) -> torch.Tensor:
    """|y|^2 - 2 x.y (n, m) in a single product (|x|^2 is missing, constant per row: it is added after the row minimum)."""
    with tf32(False):
        return torch.addmm(sqY[None, :].expand(len(X), -1), X, Y.T, alpha=-2.0)


def chamfer_pair(X: torch.Tensor, a: torch.Tensor, Y: torch.Tensor, b: torch.Tensor, rows: int = 8192) -> float:
    """Weighted symmetric Chamfer between two sets (one pair; ``li_cost`` and check of ``chamfer_set``)."""
    sqX, sqY = (X * X).sum(1), (Y * Y).sum(1)
    colmin = torch.full((len(Y),), float("inf"), device=Y.device)
    s = torch.zeros((), dtype=torch.float64, device=X.device)
    for r in range(0, len(X), rows):
        H = half_sqdist(X[r:r + rows], Y, sqY)
        s += (a[r:r + rows].double() * (H.amin(1) + sqX[r:r + rows]).clamp_(min=0.0).sqrt().double()).sum()
        colmin = torch.minimum(colmin, H.add_(sqX[r:r + rows, None]).amin(0))
    return float(0.5 * (s + (b.double() * colmin.clamp_(min=0.0).sqrt().double()).sum()))


def chamfer_set(T: torch.Tensor, w: torch.Tensor, off: np.ndarray, subj: np.ndarray, stop: np.ndarray | None = None,
                rows: int = 8192, cols: int = 262144, log=None) -> np.ndarray:
    """Chamfer of ALL the pairs of meshes of different subjects of a set (concatenated tokens ``T`` (N, d), weights ``w``
    (N) summing to 1 per mesh, ``off`` (M + 1) starts of the meshes, ``subj`` (M) subjects, meshes of the same subject
    contiguous). For mesh A, the meshes B of the following subjects (up to ``stop[A]`` excluded, if
    given: e.g. the generator of the held-out set) are a contiguous slice of ``T``: a block product (``rows`` rows of
    A x ``cols`` columns, whole meshes) gives both directions. Output (M, M), NaN where not computed, diagonal 0."""
    M = len(off) - 1
    out = np.full((M, M), np.nan)
    np.fill_diagonal(out, 0.0)
    sq = (T * T).sum(1)
    cut = np.flatnonzero(subj[1:] != subj[:-1]) + 1                # end of the blocks of the same subject
    if len(set(subj[np.r_[0, cut]])) != len(cut) + 1:
        raise SystemExit("chamfer_set: meshes of the same subject not contiguous")
    t0 = time.time()
    for k in range(M):
        nxt = int(cut[np.searchsorted(cut, k, side="right")]) if k < (cut[-1] if len(cut) else 0) else M
        end = M if stop is None else int(stop[k])
        if nxt >= end:
            continue
        X, a, sqX = T[off[k]:off[k + 1]], w[off[k]:off[k + 1]], sq[off[k]:off[k + 1]]
        acc_ab = torch.zeros(end - nxt, dtype=torch.float64, device=T.device)
        acc_ba = torch.zeros(end - nxt, dtype=torch.float64, device=T.device)
        l0 = nxt
        while l0 < end:                                             # blocks of columns = whole meshes
            l1 = l0 + 1
            while l1 < end and off[l1 + 1] - off[l0] <= cols:
                l1 += 1
            c0, c1 = int(off[l0]), int(off[l1])
            colmin = torch.full((c1 - c0,), float("inf"), device=T.device)
            rowmin = torch.empty((len(X), l1 - l0), device=T.device)
            for r in range(0, len(X), rows):
                H = half_sqdist(X[r:r + rows], T[c0:c1], sq[c0:c1])
                for q, l in enumerate(range(l0, l1)):
                    rowmin[r:r + rows, q] = H[:, off[l] - c0:off[l + 1] - c0].amin(1)
                rowmin[r:r + rows] += sqX[r:r + rows, None]
                colmin = torch.minimum(colmin, H.add_(sqX[r:r + rows, None]).amin(0))
                del H
            acc_ab[l0 - nxt:l1 - nxt] = (a.double()[:, None] * rowmin.clamp_(min=0.0).sqrt().double()).sum(0)
            cw = w[c0:c1].double() * colmin.clamp_(min=0.0).sqrt().double()
            seg = torch.as_tensor(np.repeat(np.arange(l1 - l0), np.diff(off[l0:l1 + 1])), device=T.device)
            acc_ba[l0 - nxt:l1 - nxt] = torch.zeros(l1 - l0, dtype=torch.float64, device=T.device).index_add_(0, seg, cw)
            l0 = l1
        d = (0.5 * (acc_ab + acc_ba)).cpu().numpy()
        out[k, nxt:end] = out[nxt:end, k] = d
        if log and (k % 50 == 0 or k == M - 1):
            log(f"chamfer: mesh {k + 1}/{M}, {time.time() - t0:.0f}s")
    return out


# ------------------------------------------------------------------------------- subsample and OT

def cost_batch(X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
    """Cost c (B, n, m) between the tokens of a block of pairs (X (B, n, d), Y (B, m, d))."""
    with tf32(False):
        G = torch.bmm(X, Y.transpose(1, 2))
    sqX, sqY = (X * X).sum(2), (Y * Y).sum(2)
    return G.mul_(-2.0).add_(sqX[:, :, None]).add_(sqY[:, None, :]).clamp_(min=0.0).sqrt_()


def chamfer_batch(C: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return 0.5 * ((a.double() * C.amin(2).double()).sum(1) + (b.double() * C.amin(1).double()).sum(1))


def sinkhorn_log_batch(C: torch.Tensor, a: torch.Tensor, b: torch.Tensor, eps: float, tol: float = lc.SK_TOL,
                       max_iter: int = lc.SK_MAX_ITER, check: int = lc.SK_CHECK):
    """Fallback in the log domain (``ot.bregman.sinkhorn_log``) for the pairs where the kernel underflows:
    (<P, C> (B,), iterations (B,), final L1 error on the rows (B,)). Potentials divided by eps."""
    K = C / (-eps)
    la, lb = a.log(), b.log()
    f, g = torch.zeros_like(la), torch.zeros_like(lb)
    it_done, err = np.full(len(C), max_iter), np.full(len(C), np.nan)
    active = torch.ones(len(C), dtype=torch.bool, device=C.device)
    for it in range(1, max_iter + 1):
        f = torch.where(active[:, None], -torch.logsumexp(K + (g + lb)[:, None, :], dim=2), f)
        g = torch.where(active[:, None], -torch.logsumexp(K + (f + la)[:, :, None], dim=1), g)
        if it % check == 0 or it == max_iter:
            e = ((torch.logsumexp(K + (g + lb)[:, None, :], dim=2) + f + la).exp() - a).abs().sum(1)
            err = e.cpu().numpy()
            it_done[(active & (e < tol)).cpu().numpy()] = it
            active &= ~(e < tol)
            if not bool(active.any()):
                break
    val = ((K + (f + la)[:, :, None] + (g + lb)[:, None, :]).exp().double() * C.double()).sum((1, 2))
    return val, it_done, err


def sinkhorn_batch(C: torch.Tensor, a: torch.Tensor, b: torch.Tensor, eps: float, tol: float = lc.SK_TOL,
                   max_iter: int = lc.SK_MAX_ITER, check: int = lc.SK_CHECK) -> tuple[torch.Tensor, np.ndarray, np.ndarray]:
    """Entropic OT of a block of pairs: (<P, C> (B,), iterations (B,), final L1 error on the rows (B,)).
    Sinkhorn-Knopp on the kernel K = exp(-C / eps) (``ot.sinkhorn``, method ``sinkhorn``): u = a / K v, v = b / K^T u,
    P = diag(u) K diag(v); the converged pairs stop at their iteration (updates frozen). Pairs with
    non-finite values (underflow of the kernel): fallback ``sinkhorn_log_batch``, marked with negative iterations."""
    K = torch.exp(C / (-eps))
    u, v = torch.ones_like(a), torch.ones_like(b)
    it_done, err = np.full(len(C), max_iter), np.full(len(C), np.nan)
    active = torch.ones(len(C), dtype=torch.bool, device=C.device)
    with tf32(False):
        for it in range(1, max_iter + 1):
            u = torch.where(active[:, None], a / torch.bmm(K, v[:, :, None])[:, :, 0], u)
            v = torch.where(active[:, None], b / torch.bmm(u[:, None, :], K)[:, 0, :], v)
            if it % check == 0 or it == max_iter:
                e = (u * torch.bmm(K, v[:, :, None])[:, :, 0] - a).abs().sum(1)
                e = torch.where(torch.isfinite(e), e, torch.zeros_like(e))   # the non-finite ones are picked up afterwards
                err = e.cpu().numpy()
                it_done[(active & (e < tol)).cpu().numpy()] = it
                active &= ~(e < tol)
                if not bool(active.any()):
                    break
    val = ((u[:, :, None] * K * v[:, None, :]).double() * C.double()).sum((1, 2))
    bad = ~torch.isfinite(val) | ~torch.isfinite(u).all(1) | ~torch.isfinite(v).all(1)
    if bool(bad.any()):
        k = torch.nonzero(bad)[:, 0]
        v2, it2, e2 = sinkhorn_log_batch(C[k], a[k], b[k], eps, tol, max_iter, check)
        val[k] = v2
        kk = k.cpu().numpy()
        it_done[kk], err[kk] = -it2, e2
    return val, it_done, err


def sub_pairs(S: torch.Tensor, m: torch.Tensor, i: np.ndarray, j: np.ndarray, eps: float, block: int = 128,
              variants=("chamfer_sub", "sinkhorn"), log=None) -> dict:
    """Variants on the subsample for the pairs (i, j): tokens ``S`` (M, n, d), masses ``m`` (M, n). Outputs per pair:
    ``chamfer_sub``, ``sinkhorn``, ``sk_iter``, ``sk_err``; total seconds per variant (``seconds``)."""
    out = {v: np.full(len(i), np.nan) for v in variants}
    out.update(sk_iter=np.zeros(len(i), np.int64), sk_err=np.full(len(i), np.nan))
    sec = {v: 0.0 for v in variants}
    t0 = time.time()
    for s in range(0, len(i), block):
        ii = torch.as_tensor(i[s:s + block], device=S.device)
        jj = torch.as_tensor(j[s:s + block], device=S.device)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        C = cost_batch(S[ii], S[jj])
        torch.cuda.synchronize()
        tc = time.perf_counter() - t1
        if "chamfer_sub" in variants:
            t1 = time.perf_counter()
            out["chamfer_sub"][s:s + block] = chamfer_batch(C, m[ii], m[jj]).cpu().numpy()
            torch.cuda.synchronize()
            sec["chamfer_sub"] += tc + time.perf_counter() - t1
        if "sinkhorn" in variants:
            t1 = time.perf_counter()
            v, it, e = sinkhorn_batch(C, m[ii], m[jj], eps)
            out["sinkhorn"][s:s + block], out["sk_iter"][s:s + block], out["sk_err"][s:s + block] = v.cpu().numpy(), it, e
            torch.cuda.synchronize()
            sec["sinkhorn"] += tc + time.perf_counter() - t1
        del C
        if log and (s // block) % 100 == 0:
            log(f"subsample: {s + len(ii)}/{len(i)} pairs, {time.time() - t0:.0f}s")
    out["seconds"] = sec
    return out


# ------------------------------------------------------------------------------------------ checks

def chamfer_f64(X: np.ndarray, a: np.ndarray, Y: np.ndarray, b: np.ndarray) -> float:
    """Exact Chamfer in float64 on CPU (in blocks), for the check."""
    ra, cb = np.empty(len(X)), np.full(len(Y), np.inf)
    for r in range(0, len(X), 2048):
        D = ((X[r:r + 2048, None, :] - Y[None, :, :]) ** 2).sum(-1) if len(Y) <= 4096 else \
            np.maximum((X[r:r + 2048] ** 2).sum(1)[:, None] + (Y ** 2).sum(1)[None] - 2 * X[r:r + 2048] @ Y.T, 0)
        ra[r:r + 2048] = D.min(1)
        cb = np.minimum(cb, D.min(0))
    return float(0.5 * ((a * np.sqrt(ra)).sum() + (b * np.sqrt(cb)).sum()))


def check_pot(C: np.ndarray, a: np.ndarray, b: np.ndarray, eps: float) -> float:
    """<P, C> of ``ot.sinkhorn`` (``sinkhorn_log``, float64, CPU) with a very tight stop: the POT reference."""
    import ot
    P = ot.sinkhorn(a, b, C, eps, method="sinkhorn_log", numItermax=20000, stopThr=1e-9)
    return float((P * C).sum())
