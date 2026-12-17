"""Factorized size + shape embedding (``--head factorized``): z = (s, u).

  * s: scalar, log of the predicted centroid size (mm) of the face region, from a small head on the same
    aggregated features as u (area-weighted mean and max, or attention);
  * u: shape embedding (the usual projection, ``pool_proj``).
The model returns [s, u] (1 + latent_dim) in training; with ``output(model, "u")`` only u, which is what
the online eval and the eval scripts read (shape GT, maxabs or shape).

Loss (``factorized_loss``): the shape loss chosen by ``--loss`` (v2: stress + rank + id) on u with the "shape" GT
(tools/build_factorized_targets.py: kappa * dP, dP = chord between pre-shapes at unit centroid size), plus
``--lambda-size`` * MSE between s and log S_i + log a (S_i true centroid size of the identity on the common region, the
same for every mesh, crop and expressions included; a = factor of the scale augmentation of the mesh).

Scale augmentation (``--scale-aug lo,hi``): every mesh of the step is multiplied by a, log-uniform in [lo, hi],
BEFORE the noise (the noise stays in absolute units); target s + log a, u unchanged. The draws depend
only on (seed, rank, step): the resume from checkpoint reproduces them.

Form distance (Dryden & Mardia 2016, Riemannian size-and-shape distance; ``ssriemdist`` of the R package shapes):
    d_F^2 = (S_i - S_j)^2 + S_i S_j dP_ij^2,   S = exp(s),   dP = 2 sin(rho / 2) = ||u_i - u_j|| * dp_per_unit
equivalent to S_i^2 + S_j^2 - 2 S_i S_j cos(rho). With dP computed WITHOUT per-identity rotation (the shape GT of
this trainer, in the canonical frame) d_F coincides with the ``F_centered`` GT of E12; with the rotation
optimized per pair it is the Procrustes size-and-shape distance (checks in build_factorized_targets.py).
"""
from __future__ import annotations

import contextlib
import dataclasses
import math
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn

from common import domain_of
from losses_v3 import StepBatch, compute_loss
from model_v3 import EncoderV3

HEADS = ("embed", "factorized", "factorized2", "dual")
FACTORIZED = ("factorized", "factorized2")


class FactorizedEncoderV3(EncoderV3):
    """EncoderV3 (area pooling) with the size head: forward -> [s, u] or u (``out_mode``)."""

    def __init__(self, latent_dim=256, width=128, n_blocks=4, dropout=0.1, pooling="area_meanmax", attn_heads=1,
                 attn_hidden=64, area_weights="mass", size_hidden=64, size_init=0.0):
        super().__init__(latent_dim=latent_dim, width=width, n_blocks=n_blocks, dropout=dropout, pooling=pooling,
                         attn_heads=attn_heads, attn_hidden=attn_hidden, area_weights=area_weights)
        n_in = (2 if pooling == "area_meanmax" else 1 + self.attn_heads) * latent_dim
        # inside fork_rng: encoder and pool_proj start identical to EncoderV3 with the same seed
        with torch.random.fork_rng(devices=[]):
            self.size_head = nn.Sequential(nn.Linear(n_in, size_hidden), nn.SiLU(), nn.Linear(size_hidden, 1))
            nn.init.zeros_(self.size_head[-1].weight)
            nn.init.constant_(self.size_head[-1].bias, float(size_init))    # at the start s = training mean
        self.out_mode = "full"

    def pool(self, Z: torch.Tensor, mass: torch.Tensor, w_raw: torch.Tensor | None = None) -> torch.Tensor:
        """As EncoderV3.pool, with s from the same aggregated features."""
        w = (mass if w_raw is None else w_raw).reshape(-1).clamp_min(0)
        w = (w / w.sum().clamp_min(1e-30)).to(Z.dtype)
        z_mean = (w.unsqueeze(1) * Z).sum(dim=0, keepdim=True)
        if self.pooling == "area_meanmax":
            feat = torch.cat([z_mean, Z.max(dim=0, keepdim=True).values], dim=1)
        else:
            logits = self.attn(Z) + torch.log(w.clamp_min(1e-30)).unsqueeze(1)
            alpha = torch.softmax(logits, dim=0)
            feat = torch.cat([z_mean, (alpha.transpose(0, 1) @ Z).reshape(1, -1)], dim=1)
        u = self.pool_proj(feat)
        if self.out_mode == "u":
            return u
        return torch.cat([self.size_head(feat), u], dim=1)


class FactorizedNormEncoderV3(FactorizedEncoderV3):
    """``--head factorized2``: factorization by CONSTRUCTION. From the global input X: c, R = barycentre and centroid
    size weighted with the pooling weights (robust areas, ``smooth`` with --area robust), Xn = (X - c) / R;
        u = pool_proj(feature(Xn))                       exactly invariant to translation and scale of X;
        s = log(R x L0) + delta(feature(Xn))             s(aX) = s(X) + log a exactly;
    delta (the size head, last layer at zero) corrects for the support (crop, whole head) relative to the
    face region. Weights, c and R without gradient, in float64."""

    def __init__(self, *a, unit_mm: float = 100.0, **kw):
        super().__init__(*a, **kw)
        self.unit_mm = float(unit_mm)
        with torch.no_grad():
            self.size_head[-1].bias.zero_()

    def group_normalize(self, it: dict, faces: torch.Tensor) -> dict:
        """For ``--forward groups`` (model_v3.embed_groups): the normalization of ``forward`` on a mesh, already
        perturbed: verts -> Xn, pooling weights, ``s_shift`` = log(R L0) to add to s after the pooling."""
        import area_v3
        V = it["verts"]
        with torch.no_grad():
            w = area_v3.pool_weights(self.area_weights, V.detach().double(), faces, it["mass"].double(),
                                     it["evecs"].double())
            wn = w / w.sum()
            c = (wn.unsqueeze(1) * V.double()).sum(0, keepdim=True)
            R = torch.sqrt((wn * ((V.double() - c) ** 2).sum(1)).sum())
        out = dict(it)
        out["verts"] = ((V.double() - c) / R).to(V.dtype)
        out["pool_w"] = w.to(V.dtype)
        out["s_shift"] = float(torch.log(R * self.unit_mm))
        return out

    def forward(self, V, mass, L, evals, evecs, faces, gradX, gradY, return_per_vertex: bool = False,
                add_noise: bool = True):
        import area_v3
        with torch.no_grad():
            w = area_v3.pool_weights(self.area_weights, V.detach().double(), faces, mass.double(), evecs.double())
            wn = w / w.sum()
            c = (wn.unsqueeze(1) * V.double()).sum(0, keepdim=True)
            R = torch.sqrt((wn * ((V.double() - c) ** 2).sum(1)).sum())
        Vn = ((V.double() - c) / R).to(V.dtype)
        Z = self.encoder(Vn, mass, L, evals, evecs, faces=faces, gradX=gradX, gradY=gradY)
        Z = self.vertex_bottleneck(Z)
        if add_noise:
            Z = Z + 0.01 * torch.randn_like(Z)
        out = self.pool(Z, mass, w.to(Z.dtype))
        if self.out_mode != "u":
            out = torch.cat([out[:, :1] + float(torch.log(R * self.unit_mm)), out[:, 1:]], dim=1)
        if return_per_vertex:
            return Z, out
        return out


class DualEncoderV3(EncoderV3):
    """``--head dual``: shared backbone, two projections from the same aggregated features: z_F (``pool_proj``, shape
    loss on GT-FR, like ctrlfr) and u (``pool_proj_u``, shape loss on GT-SR, like factorized). forward -> [z_F, u]
    (``full``), z_F (``zf``) or u (``u``). pool_proj_u is created in fork_rng: encoder and pool_proj identical to EncoderV3."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        with torch.random.fork_rng(devices=[]):
            self.pool_proj_u = nn.Linear(self.pool_proj.in_features, self.pool_proj.out_features)
        self.out_mode = "full"

    def pool(self, Z: torch.Tensor, mass: torch.Tensor, w_raw: torch.Tensor | None = None) -> torch.Tensor:
        w = (mass if w_raw is None else w_raw).reshape(-1).clamp_min(0)
        w = (w / w.sum().clamp_min(1e-30)).to(Z.dtype)
        z_mean = (w.unsqueeze(1) * Z).sum(dim=0, keepdim=True)
        if self.pooling == "area_meanmax":
            feat = torch.cat([z_mean, Z.max(dim=0, keepdim=True).values], dim=1)
        else:
            logits = self.attn(Z) + torch.log(w.clamp_min(1e-30)).unsqueeze(1)
            alpha = torch.softmax(logits, dim=0)
            feat = torch.cat([z_mean, (alpha.transpose(0, 1) @ Z).reshape(1, -1)], dim=1)
        if self.out_mode == "zf":
            return self.pool_proj(feat)
        if self.out_mode == "u":
            return self.pool_proj_u(feat)
        return torch.cat([self.pool_proj(feat), self.pool_proj_u(feat)], dim=1)


def build(args, device: torch.device) -> nn.Module:
    if str(getattr(args, "head", "factorized")) == "dual":
        md = DualEncoderV3(latent_dim=args.latent_dim, width=args.width, n_blocks=args.n_blocks, dropout=args.dropout,
                           pooling=str(args.pooling), attn_heads=int(getattr(args, "attn_heads", 1)),
                           area_weights=str(getattr(args, "area_weights", "mass")))
        return md.to(device)
    if str(getattr(args, "head", "factorized")) == "factorized2":
        m2 = FactorizedNormEncoderV3(latent_dim=args.latent_dim, width=args.width, n_blocks=args.n_blocks,
                                     dropout=args.dropout, pooling=str(args.pooling),
                                     attn_heads=int(getattr(args, "attn_heads", 1)),
                                     area_weights=str(getattr(args, "area_weights", "mass")),
                                     size_hidden=int(getattr(args, "size_hidden", 64)),
                                     unit_mm=float(getattr(args, "global_unit_mm", 100.0)))
        return m2.to(device)
    m = FactorizedEncoderV3(latent_dim=args.latent_dim, width=args.width, n_blocks=args.n_blocks, dropout=args.dropout,
                            pooling=str(args.pooling), attn_heads=int(getattr(args, "attn_heads", 1)),
                            area_weights=str(getattr(args, "area_weights", "mass")),
                            size_hidden=int(getattr(args, "size_hidden", 64)),
                            size_init=float(getattr(args, "size_init", 0.0)))
    return m.to(device)


def set_output(model: nn.Module, mode: str) -> None:
    """``full``, ``u`` (shape); ``eval`` = the output of the online eval (u for the factorized ones, z_F for dual); ``zf`` only
    dual. No effect on the models without multiple heads."""
    if mode not in ("full", "u", "zf", "eval"):
        raise ValueError(f"output {mode!r} (full|u|zf|eval)")
    if isinstance(model, DualEncoderV3):
        model.out_mode = "zf" if mode == "eval" else mode
    elif isinstance(model, FactorizedEncoderV3):
        if mode == "zf":
            raise ValueError("output zf only with --head dual")
        model.out_mode = "u" if mode == "eval" else mode


@contextlib.contextmanager
def output(model: nn.Module, mode: str):
    """Temporary output (online eval: only u); no effect on the non-factorized models."""
    prev = getattr(model, "out_mode", None)
    set_output(model, mode)
    try:
        yield model
    finally:
        if prev is not None:
            model.out_mode = prev


# --- training ----------------------------------------------------------------------------------------

def load_log_cs(path) -> Dict[str, float]:
    """subject id -> log S (mm). Formats: size.npz of build_factorized_targets (``names``, ``log_cs_mm``) or
    centroid_size_*.npz of E12 (``names`` as the GT, ``S`` in mm)."""
    import re
    with np.load(path, allow_pickle=True) as z:
        names = [n.decode() if isinstance(n, bytes) else str(n) for n in z["names"]]
        v = np.asarray(z["log_cs_mm"], np.float64) if "log_cs_mm" in z.files else np.log(np.asarray(z["S"], np.float64))
    ids = [re.search(r"(id\d+)", n, re.IGNORECASE).group(1).lower() for n in names]
    if not np.isfinite(v).all():
        raise ValueError(f"{path}: non-finite centroid sizes")
    return dict(zip(ids, v.tolist()))


def parse_scale_aug(spec: str) -> Tuple[float, float] | None:
    if not spec:
        return None
    lo, hi = (float(x) for x in spec.split(","))
    if not 0 < lo <= 1 <= hi:
        raise SystemExit(f"--scale-aug {spec}: 0 < lo <= 1 <= hi is required")
    return lo, hi


def draw_log_scales(spec: str, n: int, seed: int, rank: int, step: int) -> np.ndarray | None:
    """log a for the n meshes of the step, log-uniform in [log lo, log hi]; None if the augmentation is off."""
    r = parse_scale_aug(spec)
    if r is None:
        return None
    rng = np.random.default_rng([int(seed), 7_103, int(rank), int(step)])
    return rng.uniform(math.log(r[0]), math.log(r[1]), size=n)


def factorized_loss(args, batch: StepBatch, log_cs: Dict[str, float], log_a: np.ndarray | None):
    """Shape loss on u + lambda_size * MSE(s, log S + log a)."""
    Z = batch.Z
    s, u = Z[:, 0], Z[:, 1:]
    loss, terms = compute_loss(args.loss, dataclasses.replace(batch, Z=u), args)
    t = np.asarray([log_cs[sid] for sid in batch.mesh_subjects], dtype=np.float64)
    if log_a is not None:
        t = t + log_a
    target = torch.as_tensor(t, dtype=Z.dtype, device=Z.device)
    err = s - target
    # --size-mask-domains: identities with unreliable size (BFM REMESH, normalized by similarity one by one)
    # out of the MSE; s stays in the graph (weight 0), u does not change
    masked = {d for d in str(getattr(args, "size_mask_domains", "")).split(",") if d}
    w = torch.as_tensor([0.0 if domain_of(sid) in masked else 1.0 for sid in batch.mesh_subjects],
                        dtype=Z.dtype, device=Z.device)
    l_size = (w * err ** 2).sum() / w.sum().clamp_min(1.0)
    loss = loss + float(args.lambda_size) * l_size
    terms = dict(terms)
    terms["size_mse"] = float(l_size.item())
    terms["size_mae"] = float(((w * err.abs()).sum() / w.sum().clamp_min(1.0)).item())
    return loss, terms


def dual_loss(args, batch: StepBatch, gt_shape, n2i_shape):
    """lambda_form x shape loss on z_F (GT of --dist_npz, FR) + lambda_shape x loss on u (GT-SR, --dist-npz-shape)."""
    L = batch.Z.shape[1] // 2
    lf, tf = compute_loss(args.loss, dataclasses.replace(batch, Z=batch.Z[:, :L]), args)
    ls, ts = compute_loss(args.loss, dataclasses.replace(batch, Z=batch.Z[:, L:], gt=gt_shape, name_to_idx=n2i_shape), args)
    terms = dict(tf)
    terms.update({f"shape_{k}": v for k, v in ts.items() if k in ("stress", "rank", "id")})
    terms["form_loss"], terms["shape_loss"] = float(lf.item()), float(ls.item())
    return float(args.lambda_form) * lf + float(args.lambda_shape) * ls, terms


def model_distances(Z, i, j, head: str, dp_per_unit: float = float("nan")) -> Dict[str, np.ndarray]:
    """Model distances for the pairs (i, j) of rows of Z, according to the head: factorized -> form (d_F, mm) and
    shape (d_P); dual -> zf and u; otherwise z."""
    Z = np.asarray(Z, dtype=np.float64)
    if head in FACTORIZED:
        d = pair_distances(Z, i, j, dp_per_unit)
        return {"form": d["form_mm"], "shape": d["dP"]}
    if head == "dual":
        L = Z.shape[1] // 2
        return {"zf": np.linalg.norm(Z[i, :L] - Z[j, :L], axis=1), "u": np.linalg.norm(Z[i, L:] - Z[j, L:], axis=1)}
    return {"z": np.linalg.norm(Z[i] - Z[j], axis=1)}


# --- evaluation ---------------------------------------------------------------------------------------

def split(Z: np.ndarray | torch.Tensor):
    """z = (s, u): s [n], u [n, d]."""
    return Z[:, 0], Z[:, 1:]


def form_distance(S_i, S_j, dP):
    """d_F = sqrt((S_i - S_j)^2 + S_i S_j dP^2), in the units of S (mm)."""
    return np.sqrt((np.asarray(S_i) - np.asarray(S_j)) ** 2 + np.asarray(S_i) * np.asarray(S_j) * np.asarray(dP) ** 2)


def pair_distances(Z: np.ndarray, i: np.ndarray, j: np.ndarray, dp_per_unit: float) -> Dict[str, np.ndarray]:
    """For the pairs (i, j) of rows of Z = [s, u]: form (mm), dP, rho (rad), |delta s|, ||delta u||."""
    Z = np.asarray(Z, dtype=np.float64)
    s, u = split(Z)
    du = np.linalg.norm(u[i] - u[j], axis=1)
    dP = du * float(dp_per_unit)
    S = np.exp(s)
    rho = 2.0 * np.arcsin(np.clip(dP / 2.0, 0.0, 1.0))
    return {"form_mm": form_distance(S[i], S[j], dP), "dP": dP, "rho_rad": rho, "size_abs": np.abs(s[i] - s[j]),
            "u": du}
