"""D3 (``experiments/runs/evidence/diagnostics/PROTOCOL_D3.md`` sect. 4-5, amendment 1 sect. 4): linear metric head (i), CV
over subjects, within-subject Mahalanobis (ii), Ledoit-Wolf, CORAL. Only numpy and scipy, no data: used by
d3_stats.py and test_d3.py.

Head: d_h(i, j)^2 = alpha^2 ||x_i - x_j||^2 + ||W (x_i - x_j)||^2, alpha = e^a, W (r, p): d_P plus a rank-r
correction (Mahalanobis M = alpha^2 I + W^T W). Loss on the distances (stress) with the ridge towards d_P:

    L = sum_p w_p (d_p - g_p)^2 / sum_p w_p g_p^2 + lambda ||W||_F^2 / alpha0^2

on the pairs of a ``Block`` (a generator): different subjects, different labels; every generator weighs the same.
Closed-form gradient: with C_ij = 2 w_ij e_ij / (Z d_ij) on the ordered pairs, dL/dW = 2 V^T (diag(C 1) - C) X
(V = X W^T) and dL/da = sum C alpha^2 ||dx||^2: O(n^2 r) per evaluation, no pair materialized.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

R_GRID = (2, 4, 8, 16, 32, 64)
LAMBDAS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)
CONFIGS = [(0, 0.0)] + [(r, lam) for r in R_GRID for lam in LAMBDAS]   # r = 0: d_P alone (alpha0)
N_FOLD, N_REPEAT = 5, 3
SEED_CV = 20261121
INIT_SCALE = 0.1                 # initial W = 0.1 alpha0 V_r (W = 0 is stationary in W)
MAXITER = 2000
TIE = 1e-3                       # choice: within 1e-3 of the maximum, smaller r and then larger lambda


@dataclass
class Block:
    """The meshes of a generator: x (n, p) in units of d_P, subject (index in G) and label per mesh, G (s, s) GT
    d_P between subjects."""
    X: np.ndarray
    subj: np.ndarray
    lab: np.ndarray
    G: np.ndarray
    name: str = ""

    def take(self, subjects: np.ndarray) -> "Block":
        """The block restricted to the meshes of the subjects ``subjects`` (indices of G, which stays whole)."""
        keep = np.isin(self.subj, subjects)
        return Block(self.X[keep], self.subj[keep], self.lab[keep], self.G, self.name)

    def pairs(self) -> np.ndarray:
        """Symmetric (n, n) mask of the pairs: different subjects, different labels."""
        return (self.subj[:, None] != self.subj[None, :]) & (self.lab[:, None] != self.lab[None, :])


def sqdist(X: np.ndarray) -> np.ndarray:
    n2 = (X * X).sum(1)
    return np.clip(n2[:, None] + n2[None, :] - 2.0 * X @ X.T, 0.0, None)


class Problem:
    """The fixed quantities of a fit: per block ||dx||^2, weighted mask w, GT g; alpha0 and the basis V_r."""

    def __init__(self, blocks: list[Block]) -> None:
        self.blocks = blocks
        self.p = blocks[0].X.shape[1]
        self.Dx2, self.Om, self.Gm = [], [], []
        for b in blocks:
            M = b.pairs()
            npairs = M.sum() / 2.0
            if npairs == 0:
                raise ValueError(f"{b.name}: no pair")
            self.Dx2.append(sqdist(b.X))
            self.Om.append(M / (len(blocks) * npairs))              # w_p, ordered pairs (each twice)
            self.Gm.append(b.G[np.ix_(b.subj, b.subj)])
        self.Z = float(sum((O * G * G).sum() for O, G in zip(self.Om, self.Gm)))
        num = sum((O * G * np.sqrt(D)).sum() for O, G, D in zip(self.Om, self.Gm, self.Dx2))
        den = sum((O * D).sum() for O, D in zip(self.Om, self.Dx2))
        self.alpha0 = float(num / den)

    def basis(self, r: int) -> np.ndarray:
        """The first r principal directions of the x, centred per block (r, p)."""
        Xc = np.concatenate([b.X - b.X.mean(0) for b in self.blocks])
        return np.linalg.svd(Xc, full_matrices=False)[2][:r]

    def loss(self, theta: np.ndarray, r: int, lam: float) -> tuple[float, np.ndarray]:
        a, W = theta[0], theta[1:].reshape(r, self.p)
        al2 = np.exp(2.0 * a)
        L, ga, gW = 0.0, 0.0, np.zeros_like(W)
        for b, Dx2, O, G in zip(self.blocks, self.Dx2, self.Om, self.Gm):
            V = b.X @ W.T
            d = np.sqrt(np.maximum(al2 * Dx2 + sqdist(V), 1e-24))
            e = d - G
            L += float((O * e * e).sum())
            C = 2.0 * O * e / (self.Z * d)
            ga += float((C * Dx2).sum()) * al2
            Lc = np.diag(C.sum(1)) - C
            gW += 2.0 * (V.T @ Lc) @ b.X
        L = L / self.Z + lam * float((W * W).sum()) / self.alpha0 ** 2
        gW += 2.0 * lam * W / self.alpha0 ** 2
        return L, np.concatenate([[ga], gW.ravel()])


@dataclass
class Head:
    alpha: float
    W: np.ndarray
    r: int
    lam: float
    alpha0: float
    nit: int = 0
    success: bool = True
    loss: float = float("nan")

    def dist(self, Xa: np.ndarray, Xb: np.ndarray) -> np.ndarray:
        """d_h between the rows of Xa and Xb (same shapes)."""
        dx = Xa - Xb
        d2 = self.alpha ** 2 * (dx * dx).sum(1)
        if self.r:
            v = dx @ self.W.T
            d2 = d2 + (v * v).sum(1)
        return np.sqrt(d2)


def fit(blocks: list[Block], r: int, lam: float, maxiter: int = MAXITER) -> Head:
    """The head on the given blocks (only the arrays of the training domain). r = 0: alpha0, no optimization."""
    from scipy.optimize import minimize
    P = Problem(blocks)
    if r == 0:
        return Head(P.alpha0, np.zeros((0, P.p)), 0, 0.0, P.alpha0)
    W0 = INIT_SCALE * P.alpha0 * P.basis(r)
    th0 = np.concatenate([[np.log(P.alpha0)], W0.ravel()])
    res = minimize(P.loss, th0, args=(r, lam), jac=True, method="L-BFGS-B", options={"maxiter": maxiter})
    return Head(float(np.exp(res.x[0])), res.x[1:].reshape(r, P.p), r, lam, P.alpha0, int(res.nit),
                bool(res.success), float(res.fun))


def pair_index(b: Block) -> tuple[np.ndarray, np.ndarray]:
    """Pairs i < j of the block (different subjects, different labels)."""
    i, j = np.triu_indices(len(b.subj), 1)
    keep = (b.subj[i] != b.subj[j]) & (b.lab[i] != b.lab[j])
    return i[keep], j[keep]


def score(head: Head, blocks: list[Block]) -> float:
    """Spearman of d_h with the GT d_P on the pairs of every block, mean over the blocks."""
    from scipy.stats import spearmanr
    out = []
    for b in blocks:
        i, j = pair_index(b)
        out.append(spearmanr(head.dist(b.X[i], b.X[j]), b.G[b.subj[i], b.subj[j]]).correlation)
    return float(np.mean(out))


def folds(n_subjects: list[int], q: int, keys: list[int]) -> list[np.ndarray]:
    """Folds of the (sorted) subjects of every block for repetition q (amendment 1): the block with key j (index
    of the source) uses ``SeedSequence([SEED_CV, q, j])``, so it has the same folds whatever the other blocks."""
    return [np.random.default_rng(np.random.SeedSequence([SEED_CV, q, j])).permutation(n) % N_FOLD
            for n, j in zip(n_subjects, keys)]


def split(blocks: list[Block], fold_of: list[np.ndarray], f: int) -> tuple[list[Block], list[Block]]:
    """(fit blocks, validation blocks) of fold f; disjoint subjects by construction (verified)."""
    fit_b, val_b = [], []
    for b, fo in zip(blocks, fold_of):
        tr, va = np.flatnonzero(fo != f), np.flatnonzero(fo == f)
        if np.intersect1d(tr, va).size or len(tr) + len(va) != len(b.G):
            raise RuntimeError(f"{b.name}: folds not disjoint")
        fit_b.append(b.take(tr))
        val_b.append(b.take(va))
    for fb, vb in zip(fit_b, val_b):
        if np.intersect1d(np.unique(fb.subj), np.unique(vb.subj)).size:
            raise RuntimeError("validation subjects in the fit")
    return fit_b, val_b


def choose(scores: dict) -> tuple[int, float]:
    """{(r, lambda): mean score} -> the chosen configuration (maximum; within TIE, smaller r then larger lambda)."""
    best = max(scores.values())
    near = [k for k, v in scores.items() if v >= best - TIE]
    return min(near, key=lambda k: (k[0], -k[1]))


def wmedian(x: np.ndarray, w: np.ndarray) -> float:
    """Weighted median; with all weights equal it is ``np.median``."""
    x, w = np.asarray(x, np.float64), np.asarray(w, np.float64)
    if np.ptp(w) == 0:
        return float(np.median(x))
    o = np.argsort(x)
    x, cw = x[o], np.cumsum(w[o]) / w.sum()
    k = int(np.searchsorted(cw, 0.5))
    return float(0.5 * (x[k] + x[k + 1])) if np.isclose(cw[k], 0.5) and k + 1 < len(x) else float(x[k])


def calib_c(dist, blocks: list[Block]) -> float:
    """c = weighted median of the GT / weighted median of the model on the pairs (rule of fact_calib.calib_one);
    ``dist(b, i, j)`` -> distances of the model on the pairs (i, j) of block b."""
    g, m, w = [], [], []
    for b in blocks:
        i, j = pair_index(b)
        g.append(b.G[b.subj[i], b.subj[j]])
        m.append(dist(b, i, j))
        w.append(np.full(len(i), 1.0 / (len(blocks) * len(i))))
    g, m, w = np.concatenate(g), np.concatenate(m), np.concatenate(w)
    return wmedian(g, w) / wmedian(m, w)


# ------------------------------------------------------------------- (ii), CORAL: Ledoit-Wolf and fixed linear metrics

@dataclass
class Linear:
    """d = ||A (x_i - x_j)||, fixed A (within-subject Mahalanobis, CORAL)."""
    A: np.ndarray

    def dist(self, Xa: np.ndarray, Xb: np.ndarray) -> np.ndarray:
        return np.linalg.norm((Xa - Xb) @ self.A.T, axis=1)


def within_cov(blocks: list[Block]) -> np.ndarray:
    """Within-subject covariance (amendment 1, head ii), without GT: per block the residuals of the x from the mean of their
    subject, Ledoit-Wolf; mean over the blocks (equal weights)."""
    covs = []
    for b in blocks:
        R = b.X.copy()
        for s in np.unique(b.subj):
            k = b.subj == s
            R[k] -= R[k].mean(0)
        covs.append(ledoit_wolf(R)[0])
    return np.mean(covs, axis=0)


def ledoit_wolf(X: np.ndarray) -> tuple[np.ndarray, float]:
    """(shrunk covariance, coefficient) like ``sklearn.covariance.ledoit_wolf`` (data centred on the mean,
    maximum-likelihood covariance shrunk towards mu I), formula copied."""
    X = np.asarray(X, np.float64)
    X = X - X.mean(0)
    n, p = X.shape
    S = X.T @ X / n
    X2 = X ** 2
    tr = X2.sum(0) / n
    mu = tr.sum() / p
    beta_ = float((X2.T @ X2).sum())
    delta_ = float(((X.T @ X) ** 2).sum()) / n ** 2
    beta = (beta_ / n - delta_) / (p * n)
    delta = (delta_ - 2.0 * mu * tr.sum() + p * mu ** 2) / p
    beta = min(beta, delta)
    k = 0.0 if beta == 0 else beta / delta
    return (1.0 - k) * S + k * mu * np.eye(p), float(k)


def sym_pow(S: np.ndarray, e: float) -> np.ndarray:
    """S^e of a symmetric positive definite matrix (spectral decomposition)."""
    lam, V = np.linalg.eigh(0.5 * (S + S.T))
    if lam.min() <= 0:
        raise ValueError(f"covariance not positive definite (minimum eigenvalue {lam.min():.3e})")
    return (V * lam ** e) @ V.T


def coral(S_ref: np.ndarray, S_D: np.ndarray) -> np.ndarray:
    """A_D = S_ref^{1/2} S_D^{-1/2}: x -> A_D x brings the covariance of the domain onto the reference one."""
    return sym_pow(S_ref, 0.5) @ sym_pow(S_D, -0.5)


def whiten(S_D: np.ndarray) -> np.ndarray:
    return sym_pow(S_D, -0.5)
