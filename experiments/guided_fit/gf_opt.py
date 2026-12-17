"""Objective of the guided fit (sec. A4 of the plan) in torch float64 and optimization with resume (POST HOC).

Per identity i (pose and similarity fixed by vB, only beta_i; neutral view):
  E_i(beta) = (beta' H_i beta + 2 q_i' beta + c0_i) / sum_m w_m,
the quadratic of ``gf_vb.quadratic`` (data + prior sigma^2 ||beta||^2 of vB) divided by the sum of the weights: same minimum
as vB, units mm^2 (the "mean over vertices" of A4, with lambda_p = sigma^2 / sum w, the one of vB).
Relational term on the pairs P (i < j):
  E_rel = mean_P Huber_delta(FR_fit(i, j) - d_hat(i, j)),  FR_fit = sqrt(sum_v W_v ||a_i,v - a_j,v||^2),
  a_i = R_i (u R_d p_i(beta_i) + t_d) + t_i,  p_i = M0 + beta_i @ Bm (1,478 canonical points, ``Judge.linear``),
(R_i, t_i) = ``Canon.rigid_robust`` towards mu, recomputed every ``REALIGN`` steps WITHOUT gradient.
Total: mean_i E_i + lam_r E_rel. Whitened parametrization beta = sigma * z with sigma = 1 (GNM bases already at +1 sigma,
``loaders.py:326-327``): z = beta. Adam lr 1e-2, ``STEPS`` steps, full batch, fixed seed, z, Adam state and rigid
saved every ``CKPT_EVERY`` steps (resume after preemption).

Options (off by default): ``w_rel`` = weights of E_rel only (e.g. W restricted to the points covered by the fit region and
renormalized, ``Judge.inside``); ``anchors`` = (frozen aligned points (m, 1,478, 3), d_hat (n, m)): pairs
(free identity, anchor) instead of the internal pairs (C_anchor, not transductive); ``schedule`` = "cosine" (lr
decaying to 0 over ``steps``, deviation to be proposed) instead of "const".
The checkpoint carries the fingerprint of the configuration (``config_hash``): one from another configuration is an error.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

STEPS, LR, REALIGN, CKPT_EVERY, SEED = 800, 1e-2, 50, 100, 20261031
CODE_SHA = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
torch.set_default_dtype(torch.float64)


def sha(*arrays) -> str:
    """sha256 of the content (contiguous float64) of one or more arrays."""
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(np.asarray(a, np.float64)).tobytes())
    return h.hexdigest()


class Problem:
    def __init__(self, vb: dict, judge, d_hat: np.ndarray | None, delta: float = 1.0, w_rel: np.ndarray | None = None,
                 anchors: tuple[np.ndarray, np.ndarray] | None = None):
        self.H = torch.as_tensor(vb["H"])
        self.q = torch.as_tensor(vb["q"])
        self.c0 = torch.as_tensor(vb["c0"])
        self.sw = torch.as_tensor(vb["sw"])
        self.judge, self.cn = judge, judge.cn
        M0, Bm = judge.linear()
        f = self.cn.frames["gnm"]
        Rd, td = f["u"] * np.asarray(f["R"]), np.asarray(f["t"])          # to_F: u R_d p + t_d
        self.M0F = M0 @ Rd.T + td                                          # (v, 3) in the GT-F frame
        self.BmF = torch.as_tensor(np.einsum("kvd,ed->kve", Bm, Rd))      # (k, v, 3)
        self.M0F_t = torch.as_tensor(self.M0F)
        self.W = torch.as_tensor(self.cn.W)
        wr = self.cn.W if w_rel is None else np.asarray(w_rel, np.float64) / np.sum(w_rel)
        self.W_rel = torch.as_tensor(wr)
        n = len(vb["H"])
        if anchors is None:
            self.iu = np.triu_indices(n, 1)
            self.anchor_pts = None
            dh = None if d_hat is None else np.asarray(d_hat)[self.iu]
        else:
            A, dh = anchors
            m = len(A)
            self.iu = (np.repeat(np.arange(n), m), np.tile(np.arange(m), n))
            self.anchor_pts = torch.as_tensor(A)
            dh = np.asarray(dh).ravel()
        self.d_hat = None if dh is None else torch.as_tensor(dh)
        self.delta = delta
        self.R = self.t = None
        # fingerprint of the problem for the checkpoint: vB fit, teacher, weights of E_rel, anchors, delta, canonical geometry,
        # alignment, code of this file
        self.fingerprint = {"vb": sha(vb["H"], vb["q"], vb["c0"], vb["sw"], vb["beta"]),
                            "d_hat": sha(dh) if dh is not None else "", "w_rel": sha(wr), "delta": delta,
                            "anchors": sha(anchors[0]) if anchors is not None else "",
                            "geom": sha(self.M0F, self.BmF.numpy(), self.cn.W, self.cn.mu),
                            "allineamento": f"periodico ogni {REALIGN} steps, rigid_robust", "codice": CODE_SHA}

    def e_data(self, z: torch.Tensor) -> torch.Tensor:
        """(n,) E_i in mm^2."""
        return (torch.einsum("nk,nkl,nl->n", z, self.H, z) + 2 * (self.q * z).sum(1) + self.c0) / self.sw

    def points_F(self, z: torch.Tensor) -> torch.Tensor:
        return self.M0F_t[None] + torch.einsum("nk,kve->nve", z, self.BmF)

    def realign(self, z: torch.Tensor) -> None:
        """Robust rigid towards mu at the current betas, without gradient (Canon.rigid_robust)."""
        rb = self.cn.rigid_robust(self.points_F(z.detach()).numpy())
        self.R, self.t = torch.as_tensor(rb["R"]), torch.as_tensor(rb["t"])

    def aligned(self, z: torch.Tensor) -> torch.Tensor:
        return torch.einsum("nvb,nab->nva", self.points_F(z), self.R) + self.t[:, None]

    def fr_pairs(self, z: torch.Tensor) -> torch.Tensor:
        a = self.aligned(z)
        i, j = self.iu
        b = a[j] if self.anchor_pts is None else self.anchor_pts[j]
        return torch.sqrt((self.W_rel[None] * ((a[i] - b) ** 2).sum(-1)).sum(1))

    def e_rel(self, z: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.huber_loss(self.fr_pairs(z), self.d_hat, delta=self.delta, reduction="mean")

    def total(self, z: torch.Tensor, lam_r: float) -> torch.Tensor:
        e = self.e_data(z).mean()
        return e if lam_r == 0 else e + lam_r * self.e_rel(z)


def config_hash(prob: Problem, z0: np.ndarray, lam_r: float, steps: int, lr: float, schedule: str, arm: str) -> str:
    cfg = {"arm": arm, "lam_r": float(lam_r), "z0": sha(z0), "steps": int(steps), "lr": float(lr), "schedule": schedule,
           "realign": REALIGN, "seed": SEED, **prob.fingerprint}
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()


def lr_factor(schedule: str, step: int, steps: int) -> float:
    if schedule == "const":
        return 1.0
    if schedule == "cosine":
        return 0.5 * (1.0 + math.cos(math.pi * step / steps))
    raise ValueError(f"unknown schedule: {schedule}")


def optimize(prob: Problem, z0: np.ndarray, lam_r: float, ckpt: Path | None = None, steps: int = STEPS,
             lr: float = LR, schedule: str = "const", arm: str = "", stop_after: int | None = None) -> dict:
    """Full-batch Adam from z0; checkpoint (z, Adam state, rigid, step, fingerprint) every CKPT_EVERY steps in ``ckpt`` and
    resume, only if the fingerprint matches (otherwise ValueError). ``stop_after``: stops after that step like a
    preemption (only for the resume test)."""
    torch.manual_seed(SEED)
    key = config_hash(prob, z0, lam_r, steps, lr, schedule, arm)
    z = torch.tensor(np.asarray(z0, np.float64), requires_grad=True)
    opt = torch.optim.Adam([z], lr=lr)
    start, hist = 0, []
    if ckpt is not None and ckpt.exists():
        s = torch.load(ckpt, weights_only=False)
        if s.get("config") != key:
            raise ValueError(f"{ckpt}: checkpoint of another configuration ({str(s.get('config'))[:12]} versus {key[:12]})")
        with torch.no_grad():
            z.copy_(s["z"])
        opt.load_state_dict(s["opt"])
        start, hist, prob.R, prob.t = s["step"], s["hist"], s["R"], s["t"]
    for step in range(start, steps):
        if lam_r and step % REALIGN == 0:
            prob.realign(z)
        for g in opt.param_groups:
            g["lr"] = lr * lr_factor(schedule, step, steps)
        opt.zero_grad()
        loss = prob.total(z, lam_r)
        loss.backward()
        opt.step()
        hist.append(float(loss))
        last = step + 1 == steps or (stop_after is not None and step + 1 == stop_after)
        if ckpt is not None and ((step + 1) % CKPT_EVERY == 0 or last):
            tmp = ckpt.with_name(f".{ckpt.name}.tmp")
            torch.save({"z": z.detach().clone(), "opt": opt.state_dict(), "step": step + 1, "hist": hist, "R": prob.R,
                        "t": prob.t, "config": key}, tmp)
            tmp.replace(ckpt)
        if stop_after is not None and step + 1 == stop_after:
            break
    return {"z": z.detach().numpy().copy(), "loss": np.asarray(hist), "config": key, "passo_iniziale": start}


def ckpt_path(root: Path, arm: str, lam_r: float, steps: int, schedule: str = "const") -> Path:
    return root / f"{arm}_lam{lam_r:g}_s{steps}_{schedule}.pt"


def grad_check(prob: Problem, Z: np.ndarray, h: float = 1e-6) -> dict:
    """Gradient of E_rel (autograd) against central finite differences on ALL coordinates, rigid fixed at the given Z:
    relative error ||g_ad - g_fd|| / ||g_fd|| and maximum per-coordinate gap relative to max |g_fd|."""
    prob.realign(torch.as_tensor(Z))
    z = torch.tensor(Z, requires_grad=True)
    prob.e_rel(z).backward()
    g = z.grad.numpy()
    fd = np.zeros_like(Z)
    with torch.no_grad():
        zz = torch.tensor(Z)
        for n in range(Z.shape[0]):
            for k in range(Z.shape[1]):
                zz[n, k] = Z[n, k] + h
                fp = float(prob.e_rel(zz))
                zz[n, k] = Z[n, k] - h
                fm = float(prob.e_rel(zz))
                zz[n, k] = Z[n, k]
                fd[n, k] = (fp - fm) / (2 * h)
    return {"rel": float(np.linalg.norm(g - fd) / np.linalg.norm(fd)),
            "max_coord_rel": float(np.abs(g - fd).max() / np.abs(fd).max()), "norm_fd": float(np.linalg.norm(fd)),
            "frac_huber_lineare": float((torch.abs(prob.fr_pairs(torch.as_tensor(Z)) - prob.d_hat) > prob.delta)
                                        .double().mean())}


# --------------------------------------------------------------------------- shape term (amendment E5)

class ShapeProblem(Problem):
    """Relational term on the unit-size shape only (C_*-SR, amendment E5 of 31/10; choices in E5_CHOICES.md):
      d_SR(i, j) = sqrt(sum_v W_rel,v ||z_i,v - z_j,v||^2),  z_i = pre-shape of p_i (GT-F frame):
    centred (W), divided by the centroid size (W) WITH gradient, rotated towards mu with the closed-form weighted rotation
    (SVD, determinant correction, differentiable) with weights W psi_i, where psi_i are the Tukey weights of
    ``Canon.rigid_robust`` at the vB betas, frozen: at vB z_i is the pre-shape of the SR judge (train_fr_sr). No
    periodic realignment. E_rel = ``scale2`` x mean Huber_delta(d_SR - target), scale2 = CS(mu)^2 (units mm^2 like
    E_data). Invariant to translation and scale of each identity."""

    def __init__(self, vb: dict, judge, target: np.ndarray | None, delta: float, w_rel: np.ndarray | None = None,
                 anchors: tuple[np.ndarray, np.ndarray] | None = None, scale2: float = 1.0):
        super().__init__(vb, judge, None, delta, w_rel)
        self.mu_t = torch.as_tensor(self.cn.mu)
        self.psiW = torch.as_tensor(self.robust_weights(vb["beta"]))
        self.scale2 = float(scale2)
        if anchors is None:
            self.anchor_s, dh = None, np.asarray(target)[self.iu]
        else:
            za, dh = anchors
            n, m = len(vb["H"]), len(za)
            self.iu = (np.repeat(np.arange(n), m), np.tile(np.arange(m), n))
            with torch.no_grad():
                self.anchor_s = self.preshape(self.points_F(torch.as_tensor(za)),
                                              torch.as_tensor(self.robust_weights(za)))
            dh = np.asarray(dh).ravel()
        self.d_hat = torch.as_tensor(dh)
        self.fingerprint.update(d_hat=sha(dh), anchors=sha(anchors[0]) if anchors is not None else "", scale2=self.scale2,
                                allineamento=f"Procrustes in forma chiusa direction mu, pesi W psi congelati a vB "
                                             f"({sha(self.psiW.numpy())[:16]})")

    def robust_weights(self, beta: np.ndarray) -> np.ndarray:
        """W psi (n, v): Tukey weights of ``Canon.rigid_robust`` (cgt.py:131-134) at the robust solution of the given betas."""
        import cgt
        a = self.cn.rigid_robust(self.points_F(torch.as_tensor(beta)).detach().numpy())["a"]
        r = np.linalg.norm(a - self.cn.mu[None], axis=-1)
        c = np.maximum(cgt.TUKEY_C * cgt.weighted_median(r, self.cn.W), 1e-12)
        return self.cn.W[None] * np.clip(1.0 - (r / c[:, None]) ** 2, 0.0, None) ** 2

    def realign(self, z: torch.Tensor) -> None:
        return None                                   # no periodic realignment: Procrustes inside the loss

    def preshape(self, P: torch.Tensor, psiW: torch.Tensor) -> torch.Tensor:
        c = torch.einsum("v,nvd->nd", self.W, P)
        X = P - c[:, None]
        S = torch.sqrt(torch.einsum("v,nv->n", self.W, (X ** 2).sum(-1)))
        x = X / S[:, None, None]
        wn = psiW / psiW.sum(1, keepdim=True)
        mx = torch.einsum("nv,nvd->nd", wn, x)
        my = wn @ self.mu_t
        Cm = torch.einsum("nv,nva,nvb->nab", wn, self.mu_t[None] - my[:, None], x - mx[:, None])
        U, _, Vh = torch.linalg.svd(Cm)
        d = torch.sign(torch.linalg.det(U @ Vh))
        D = torch.diag_embed(torch.stack([torch.ones_like(d), torch.ones_like(d), d], 1))
        R = U @ D @ Vh
        return torch.einsum("nvb,nab->nva", x, R)

    def shapes(self, z: torch.Tensor) -> torch.Tensor:
        return self.preshape(self.points_F(z), self.psiW)

    def dsr(self, s: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
        i, j = self.iu
        b = s[j] if self.anchor_s is None else self.anchor_s[j]
        return torch.sqrt((W[None] * ((s[i] - b) ** 2).sum(-1)).sum(1))

    def fr_pairs(self, z: torch.Tensor) -> torch.Tensor:
        """d_SR on the pairs with W_rel (the name is needed by ``grad_check``)."""
        return self.dsr(self.shapes(z), self.W_rel)

    def e_rel(self, z: torch.Tensor) -> torch.Tensor:
        return self.scale2 * torch.nn.functional.huber_loss(self.fr_pairs(z), self.d_hat, delta=self.delta,
                                                            reduction="mean")

    def e_rel_points(self, P: torch.Tensor) -> torch.Tensor:
        """E_rel as a function of the points (n, v, 3) (check of the scale invariance)."""
        return self.scale2 * torch.nn.functional.huber_loss(self.dsr(self.preshape(P, self.psiW), self.W_rel),
                                                            self.d_hat, delta=self.delta, reduction="mean")


def scale_invariance(prob: ShapeProblem, Z: np.ndarray) -> dict:
    """Directional derivative of E_rel along the scale (P_i - c_i) and the translation of each identity, relative to
    |grad_i| |direction|: must be ~0."""
    P = prob.points_F(torch.as_tensor(Z)).detach().requires_grad_(True)
    prob.e_rel_points(P).backward()
    g = P.grad
    X = P.detach() - torch.einsum("v,nvd->nd", prob.W, P.detach())[:, None]
    gn = g.flatten(1).norm(dim=1)
    sc = (g * X).flatten(1).sum(1) / (gn * X.flatten(1).norm(dim=1))
    tr = g.sum(1).norm(dim=1) / (gn * np.sqrt(P.shape[1]))
    return {"scala_rel_max": float(sc.abs().max()), "traslazione_rel_max": float(tr.max())}
