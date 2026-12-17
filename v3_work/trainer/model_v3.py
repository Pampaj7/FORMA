"""Model of the v3 trainer and the two ways of computing the embeddings of a step.

Pooling (``--pooling``):
  * ``meanmax`` (default, v2): per-vertex mean + max, then pool_proj. The model is the v1 class
    DiffusionEncoderOnly as it is: same initial weights, same checkpoint, same eval tools.
  * ``area_meanmax``: mass-weighted mean (area of the vertices) + max. Only the term that depends
    on the mesh density changes.
  * ``area_attn``: mass-weighted mean + mass-weighted attention (softmax of log(mass) + learned
    score): both approximate integrals over the surface, so they do not depend on the density. The
    score starts from zero, so at the start the attention is the weighted mean.
  The variants are subclasses of DiffusionEncoderOnly with the same forward: the frozen v1 eval
  (forward_model does isinstance) uses them without changes. The new modules are created inside fork_rng: the
  CPU generator does not advance, so encoder and projection start IDENTICAL to the control with the same seed.

Embedding of a step (``--forward``):
  * ``sequential`` (default, v2): one forward per mesh, perturbation and forward interleaved in the same
    order as train_runner._train_epoch_mixed (also the order of the draws from the CUDA generator).
  * ``groups``: the path of v2_work/fastio/batched.py (copied and extended to training and to the new poolings):
    groups of meshes of almost equal size (max/min <= 1 + ``pad_slack``, default 0.05), one forward [B,N,C]
    per group with masked padding. Measured by E9 (experiments/runs/evidence/e9/tables.md) as the best
    with V <= 10k (170 against 93 meshes/s on the step of 64 meshes); with V from 2k to 60k no gain.
  * ``packed``: all the meshes of the step concatenated in ONE forward. gradX/gradY become a block-diagonal
    sparse matrix (a single spmm instead of one per mesh); the spectral diffusion, which
    wants one basis per mesh, runs per size bucket (max/min <= ``bucket_ratio``) with zero padding
    (zero rows of evecs and mass: the padding does not contribute, see v2_work/fastio/batched.py). Same
    mathematics as the sequential one; dropout and latent noise draw random numbers in another order.
  ``groups`` also applies to the factorized heads (factorized_v3.py, added on 10 October): s from the size
  head on the same aggregated features; factorized2 normalizes each mesh before the group
  (``group_normalize``) and adds log(R L0) to s afterwards. Deviations from the sequential one: numerical noise (accepted).
"""
from __future__ import annotations

import math
from typing import Dict, List, Sequence

import torch
import torch.nn as nn

import common  # noqa: F401  (path of the frozen package)

from diffusion_autoencoder import DiffusionEncoderOnly  # noqa: E402
from robustness.data_utils import sample_to_device  # noqa: E402
from robustness.model_helpers import build_model as build_model_v1  # noqa: E402
from robustness.model_helpers import forward_model  # noqa: E402
from robustness.noise import apply_xyz_perturbation_with_params  # noqa: E402

import area_v3  # noqa: E402

POOLINGS = ("meanmax", "area_meanmax", "area_attn")
# v2 ablation of the backbone (experiments/backbone_ablation/PLAN_v2.md): factorized DiffusionNet without one component
DN_ABLATIONS = ("dn_nodiff", "dn_nograd", "dn_identity", "dn_logt")
LOGT_INIT = (0.1, 20.0)     # dn_logt: initial t log-uniform, forward units (eigenvalues / lambda_128)


class SpectralProjection(nn.Module):
    """``dn_nodiff``: the spectral diffusion of LearnedTimeDiffusion with t = 0 FIXED, not learned. In the spectral
    form e^(-lambda t) = 1 on all the K eigenvectors: x -> Phi Phi^T M x, the M-orthogonal projection onto the
    TRUNCATED spectrum (K = 128), not the identity. No parameters (the learned time, clamped at 1e-8, disappears)."""

    def forward(self, x, L, mass, evals, evecs):
        from diffusion_net.geometry import from_basis, to_basis
        return from_basis(to_basis(x, evecs, mass), evecs)


class IdentityDiffusion(nn.Module):
    """``dn_identity``: x_diffuse = x, no spectral projection (the gradients are computed on x). No parameters."""

    def forward(self, x, L, mass, evals, evecs):
        return x


class LogTimeDiffusion(nn.Module):
    """``dn_logt``: the spectral diffusion of LearnedTimeDiffusion with t = exp(log_time) per channel, in the graph (no
    clamp of the .data). With linear t from 0 and lr 1e-4 the times stay below 0.1 even after 330k steps, while halving
    the modes 128, 50 and 10 needs t 0.69, 1.8 and 11 (experiments/runs/evidence/dn_operator/summary.md): log_time starts
    log-uniform in LOGT_INIT, so the channels cover from the start filters from almost none up to mode 10."""

    def __init__(self, C: int) -> None:
        super().__init__()
        lo, hi = math.log(LOGT_INIT[0]), math.log(LOGT_INIT[1])
        self.log_time = nn.Parameter(torch.empty(C).uniform_(lo, hi))

    def forward(self, x, L, mass, evals, evecs):
        from diffusion_net.geometry import from_basis, to_basis
        coefs = torch.exp(-evals.unsqueeze(-1) * torch.exp(self.log_time).unsqueeze(0))
        return from_basis(coefs * to_basis(x, evecs, mass), evecs)


def ablate_dn(model: nn.Module, args) -> nn.Module:
    """``dn_nodiff``: diffusion -> SpectralProjection in each block (does the learned time matter?). ``dn_identity``: ->
    IdentityDiffusion (does the spectral projection matter?). ``dn_logt``: -> LogTimeDiffusion (times on a log scale, inside
    fork_rng like dn_nograd). ``dn_nograd``: encoder rebuilt with with_gradient_features=False (rest identical;
    inside fork_rng: after the build the generator is that of S)."""
    if args.backbone in ("dn_nodiff", "dn_identity"):
        for b in model.encoder.blocks:
            b.diffusion = SpectralProjection() if args.backbone == "dn_nodiff" else IdentityDiffusion()
    elif args.backbone == "dn_logt":
        with torch.random.fork_rng(devices=[]):
            for b in model.encoder.blocks:
                b.diffusion = LogTimeDiffusion(b.C_width)
    else:
        from diffusion_net.layers import DiffusionNet
        with torch.random.fork_rng(devices=[]):
            model.encoder = DiffusionNet(C_in=3, C_out=args.latent_dim, C_width=args.width, N_block=args.n_blocks,
                                         with_gradient_features=False, dropout=0.0)
    return model


def _area_weights(mass: torch.Tensor) -> torch.Tensor:
    w = mass.reshape(-1).clamp_min(0)
    return w / w.sum().clamp_min(1e-30)


class EncoderV3(DiffusionEncoderOnly):
    """DiffusionEncoderOnly with area-weighted pooling (``area_meanmax`` or ``area_attn``)."""

    def __init__(self, latent_dim=256, width=128, n_blocks=4, dropout=0.1, pooling="area_attn",
                 attn_heads=1, attn_hidden=64, area_weights="mass"):
        if pooling not in ("area_meanmax", "area_attn"):
            raise ValueError(f"EncoderV3: pooling {pooling!r}")
        if area_weights not in area_v3.AREA_WEIGHTS:
            raise ValueError(f"EncoderV3: area_weights {area_weights!r}")
        super().__init__(latent_dim=latent_dim, width=width, n_blocks=n_blocks, dropout=dropout, pool_mode="meanmax")
        self.pooling = str(pooling)
        self.area_weights = str(area_weights)   # pooling weights: mass (mass of the operators), smooth, winsor
        self.attn_heads = int(attn_heads)
        if pooling == "area_attn":
            with torch.random.fork_rng(devices=[]):
                self.attn = nn.Sequential(nn.Linear(latent_dim, attn_hidden), nn.Tanh(),
                                          nn.Linear(attn_hidden, self.attn_heads))
                nn.init.zeros_(self.attn[-1].weight)
                nn.init.zeros_(self.attn[-1].bias)
                if self.attn_heads != 1:
                    self.pool_proj = nn.Linear((1 + self.attn_heads) * latent_dim, latent_dim)

    def pool(self, Z: torch.Tensor, mass: torch.Tensor, w_raw: torch.Tensor | None = None) -> torch.Tensor:
        """Z [N, D], mass [N] (or already computed weights ``w_raw``) -> [1, D]."""
        w = _area_weights(mass if w_raw is None else w_raw).to(Z.dtype)
        z_mean = (w.unsqueeze(1) * Z).sum(dim=0, keepdim=True)
        if self.pooling == "area_meanmax":
            return self.pool_proj(torch.cat([z_mean, Z.max(dim=0, keepdim=True).values], dim=1))
        logits = self.attn(Z) + torch.log(w.clamp_min(1e-30)).unsqueeze(1)     # [N, H]
        alpha = torch.softmax(logits, dim=0)
        z_att = (alpha.transpose(0, 1) @ Z).reshape(1, -1)                    # [1, H*D]
        return self.pool_proj(torch.cat([z_mean, z_att], dim=1))

    def forward(self, V, mass, L, evals, evecs, faces, gradX, gradY, return_per_vertex: bool = False,
                add_noise: bool = True):
        Z = self.encoder(V, mass, L, evals, evecs, faces=faces, gradX=gradX, gradY=gradY)
        Z = self.vertex_bottleneck(Z)
        if add_noise:
            Z = Z + 0.01 * torch.randn_like(Z)
        with torch.no_grad():
            w = area_v3.pool_weights(self.area_weights, V.detach(), faces, mass, evecs)
        Z_global = self.pool(Z, mass, w)
        if return_per_vertex:
            return Z, Z_global
        return Z_global


def build_model_v3(args, device: torch.device) -> nn.Module:
    """``meanmax``: the v1 build (DiffusionEncoderOnly). Otherwise EncoderV3 with the same width.
    ``--head factorized``: factorized_v3.FactorizedEncoderV3 (EncoderV3 + size head).
    ``--backbone dgcnn|pointnet[_pure]``: point_v3.PointEncoderV3 (same factorized head, point encoder).
    ``--backbone dn_nodiff|dn_identity|dn_nograd|dn_logt``: the factorized one with DiffusionNet at fixed t = 0, without
    spectral projection, without gradients or with the times on a log scale (ablate_dn)."""
    if str(args.model) != "xyz_dn":
        raise SystemExit("the v3 trainer supports only --model xyz_dn")
    backbone = str(getattr(args, "backbone", "diffusionnet"))
    if backbone not in ("diffusionnet",) + DN_ABLATIONS:
        import point_v3
        return point_v3.build(args, device)
    pooling = str(getattr(args, "pooling", "meanmax"))
    if str(getattr(args, "head", "embed")) in ("factorized", "factorized2", "dual"):
        if pooling == "meanmax":
            raise SystemExit("--head factorized requires an area pooling (--area on|robust or --pooling area_*)")
        import factorized_v3
        m = factorized_v3.build(args, device)
        return ablate_dn(m, args).to(device) if backbone in DN_ABLATIONS else m
    if backbone != "diffusionnet":
        raise SystemExit(f"--backbone {backbone}: only --head factorized")
    if pooling == "meanmax":
        if str(args.pool_mode) != "meanmax":
            raise SystemExit("--pooling meanmax requires --pool_mode meanmax (the v2 control)")
        return build_model_v1(args, device)
    m = EncoderV3(latent_dim=args.latent_dim, width=args.width, n_blocks=args.n_blocks, dropout=args.dropout,
                  pooling=pooling, attn_heads=int(getattr(args, "attn_heads", 1)),
                  area_weights=str(getattr(args, "area_weights", "mass")))
    return m.to(device)


def checkpoint_blocks(model: nn.Module) -> None:
    """Gradient checkpointing per DiffusionNet block (train_v3 --grad-ckpt, training only): the activations of a
    block are recomputed in the backward instead of staying in memory. Only the ``blocks`` LIST that
    DiffusionNet.forward walks is replaced (the modules stay registered as block_i: same parameters and state_dict); with
    dropout 0 the gradients are the same. Without gradient (eval) the block is called directly."""
    from functools import partial
    from torch.utils.checkpoint import checkpoint

    def call(blk, *a):
        return checkpoint(blk, *a, use_reentrant=False) if torch.is_grad_enabled() else blk(*a)
    enc = model.encoder
    enc.blocks = [partial(call, b) for b in enc.blocks]


def model_from_checkpoint_args(args, device) -> nn.Module:
    """For the eval: rebuilds the model of a v3 (or v1) checkpoint from its ``args``."""
    return build_model_v3(args, device)


# --- embedding of a step ---------------------------------------------------------------------------

def _perturb(V: torch.Tensor, sigma: float, mode: str, perturbation) -> torch.Tensor:
    if sigma > 0.0:
        return apply_xyz_perturbation_with_params(V=V, mode=mode, sigma=sigma, params=perturbation)
    return V


def to_device(sample: Dict, device, fast: bool, need_faces: bool = False) -> Dict:
    """sample_to_device of v1 (8 tensors), or with ``fast`` only the 6 that the spectral forward reads: L and the
    faces stay None (DiffusionNet ignores them with spectral diffusion and outputs at the vertices). The faces are
    copied if the pooling uses them ('smooth' areas)."""
    if not fast:
        return sample_to_device(sample, device=device)
    out = {k: sample[k].to(device) for k in ("verts", "mass", "evals", "evecs", "gradX", "gradY")}
    out["L"] = None
    out["faces"] = sample["faces"].to(device) if need_faces else None
    return out


class StepEmbedder(nn.Module):
    """Embedding of all the meshes of a step in ONE module call: it is what DDP wraps
    (one forward and one backward per step, whatever the number of meshes)."""

    def __init__(self, model: nn.Module, forward_mode: str = "sequential", bucket_ratio: float = 1.5,
                 pad_slack: float = 0.05) -> None:
        super().__init__()
        self.pad_slack = float(pad_slack)
        self.fast_data = False
        if forward_mode not in ("sequential", "groups", "packed"):
            raise ValueError(f"forward {forward_mode!r}")
        self.model = model
        self.forward_mode = forward_mode
        self.bucket_ratio = float(bucket_ratio)
        # Python objects, not module state
        self.__dict__["dataset"] = None
        self.__dict__["perturbation"] = None
        self.__dict__["log_scales"] = None    # --scale-aug: log a per mesh of the step (None = off, as in v2)

    def bind(self, dataset, perturbation) -> None:
        self.__dict__["dataset"] = dataset
        self.__dict__["perturbation"] = perturbation

    def forward(self, entries: List[tuple], sigma: float, add_noise: bool) -> torch.Tensor:
        device = next(self.model.parameters()).device
        log_a = self.__dict__.get("log_scales")
        if hasattr(self.model, "embed_points"):     # point backbone (point_v3): N points per mesh, one forward
            P = []
            pure = getattr(self.model, "pure", False)       # _pure: mass and eigenvectors never read
            for k, (_sid, idx, _topo, mode) in enumerate(entries):
                s = self.dataset[int(idx)]
                V = s["verts"].to(device) if log_a is None else s["verts"].to(device) * math.exp(float(log_a[k]))
                F = s["faces"].to(device)
                if pure:                                     # centre on the clean mesh, the noise stays
                    V = V - self.model.surface_center(V, F)
                P.append(self.model.sample_points(_perturb(V, sigma, mode, self.perturbation), F,
                                                  None if pure else s["mass"].to(device),
                                                  None if pure else s["evecs"].to(device), centered=pure))
            return self.model.embed_points(torch.stack(P), add_noise)
        if self.forward_mode == "sequential":
            zs = []
            for k, (_sid, idx, _topo, mode) in enumerate(entries):
                sample_d = to_device(self.dataset[int(idx)], device, self.fast_data,
                                     getattr(self.model, "area_weights", "mass") == "smooth")
                V0 = sample_d["verts"] if log_a is None else sample_d["verts"] * math.exp(float(log_a[k]))
                V_in = _perturb(V0, sigma, mode, self.perturbation)
                z, _ = forward_model(model=self.model, sample_dict=sample_d, V_in=V_in,
                                     return_gate_info=False, add_noise=add_noise)
                zs.append(z.squeeze(0))
            return torch.stack(zs, dim=0)
        items = []
        for k, (_sid, idx, _topo, mode) in enumerate(entries):
            s = self.dataset[int(idx)]
            V = s["verts"].to(device) if log_a is None else s["verts"].to(device) * math.exp(float(log_a[k]))
            it = {"verts": _perturb(V, sigma, mode, self.perturbation), "mass": s["mass"].to(device),
                  "evals": s["evals"].to(device), "evecs": s["evecs"].to(device),
                  "gradX": s["gradX"], "gradY": s["gradY"]}
            aw = getattr(self.model, "area_weights", None)
            if hasattr(self.model, "group_normalize"):     # factorized2: input normalized per mesh, as in forward
                it = self.model.group_normalize(it, s["faces"].to(device))
            elif aw is not None:   # area pooling weights, as in EncoderV3.forward
                with torch.no_grad():
                    it["pool_w"] = area_v3.pool_weights(aw, it["verts"], s["faces"].to(device) if aw == "smooth"
                                                        else None, it["mass"], it["evecs"])
            items.append(it)
        if self.forward_mode == "groups":
            return embed_groups(self.model, items, device, add_noise=add_noise, pad_slack=self.pad_slack)
        return embed_packed(self.model, items, device, add_noise=add_noise, bucket_ratio=self.bucket_ratio)


# --- grouped forward (v2_work/fastio/batched.py) ------------------------------------------------------

class _SparseBatch:
    """The sparse operand [B,N,N] as DiffusionNetBlock uses it (only ``gradX[b,...]``): copy of batched.py.
    The padding is expressed by redeclaring each matrix [n_pad, n_pad], without adding entries."""

    __slots__ = ("mats",)

    def __init__(self, mats, n_pad: int, device) -> None:
        self.mats = []
        for m in mats:
            m = m.to(device).coalesce()
            if m.shape[-1] != n_pad:
                m = torch.sparse_coo_tensor(m.indices(), m.values(), (n_pad, n_pad)).coalesce()
            self.mats.append(m)

    def __getitem__(self, key):
        return self.mats[key[0] if isinstance(key, tuple) else key]


def size_groups(ns: Sequence[int], pad_slack: float) -> List[List[int]]:
    """Indices grouped by size, max(N) <= (1 + pad_slack) * min(N) within the group (batched.size_groups)."""
    order = sorted(range(len(ns)), key=lambda i: ns[i])
    groups: List[List[int]] = []
    cur: List[int] = []
    for i in order:
        if cur and ns[i] > (1.0 + pad_slack) * ns[cur[0]]:
            groups.append(cur)
            cur = []
        cur.append(i)
    if cur:
        groups.append(cur)
    return groups


def _pool_masked(model, x: torch.Tensor, mask: torch.Tensor, mass: torch.Tensor) -> torch.Tensor:
    """Pooling of the model on [B,N,D] with the padding rows excluded (mask False, mass 0)."""
    m = mask.unsqueeze(-1)
    pooling = getattr(model, "pooling", "meanmax")
    if pooling == "meanmax":
        z_mean = (x * m).sum(dim=-2) / mask.sum(dim=-1, keepdim=True)
    else:
        w = mass.clamp_min(0) * mask
        w = (w / w.sum(dim=-1, keepdim=True).clamp_min(1e-30)).to(x.dtype)
        z_mean = (w.unsqueeze(-1) * x).sum(dim=-2)
    size_head = getattr(model, "size_head", None)      # factorized head: [s, u] from the same features
    full = size_head is not None and getattr(model, "out_mode", "u") != "u"
    if pooling in ("meanmax", "area_meanmax"):
        if getattr(model, "pool_mode", "meanmax") != "meanmax" and size_head is None:
            return model.pool_proj(z_mean)
        z_max = x.masked_fill(~m, float("-inf")).max(dim=-2).values
        feat = torch.cat([z_mean, z_max], dim=-1)
        u = model.pool_proj(feat)
        return torch.cat([size_head(feat), u], dim=-1) if full else u
    logits = (model.attn(x) + torch.log(w.clamp_min(1e-30)).unsqueeze(-1)).masked_fill(~m, float("-inf"))
    alpha = torch.softmax(logits, dim=-2)                                   # [B, N, H]
    z_att = torch.einsum("bnh,bnd->bhd", alpha, x).reshape(x.shape[0], -1)  # [B, H*D]
    feat = torch.cat([z_mean, z_att], dim=-1)
    u = model.pool_proj(feat)
    return torch.cat([size_head(feat), u], dim=-1) if full else u


def embed_groups(model, items: Sequence[Dict], device, add_noise: bool, pad_slack: float = 0.05) -> torch.Tensor:
    """Embeddings [M, latent] by size groups, in the input order (verts already perturbed)."""
    enc = model.encoder
    if enc.diffusion_method != "spectral" or enc.outputs_at != "vertices":
        raise ValueError("grouped forward: spectral diffusion and outputs at the vertices are required")
    device = torch.device(device)
    ns = [int(it["verts"].shape[0]) for it in items]
    K = int(items[0]["evals"].numel())
    outs, order = [], []
    for g in size_groups(ns, pad_slack):
        B, N = len(g), max(ns[i] for i in g)
        verts = torch.zeros(B, N, 3, device=device)
        mass = torch.zeros(B, N, device=device)
        evecs = torch.zeros(B, N, K, device=device)
        evals = torch.zeros(B, K, device=device)
        mask = torch.zeros(B, N, dtype=torch.bool, device=device)
        poolw = torch.zeros(B, N, device=device)
        for b, i in enumerate(g):
            n = ns[i]
            verts[b, :n] = items[i]["verts"].to(verts.dtype)
            mass[b, :n] = items[i]["mass"].reshape(-1)
            poolw[b, :n] = items[i].get("pool_w", items[i]["mass"]).reshape(-1)
            evecs[b, :n] = items[i]["evecs"]
            evals[b] = items[i]["evals"].reshape(-1)
            mask[b, :n] = True
        gx = _SparseBatch([items[i]["gradX"] for i in g], N, device)
        gy = _SparseBatch([items[i]["gradY"] for i in g], N, device)
        x = enc(verts, mass, None, evals, evecs, gradX=gx, gradY=gy)
        x = model.vertex_bottleneck(x)
        if add_noise:
            x = x + 0.01 * torch.randn_like(x)
        out = _pool_masked(model, x, mask, poolw)
        if "s_shift" in items[g[0]] and getattr(model, "out_mode", "u") != "u":     # factorized2: s += log(R L0)
            shift = torch.as_tensor([float(items[i]["s_shift"]) for i in g], dtype=out.dtype, device=out.device)
            out = torch.cat([out[:, :1] + shift.unsqueeze(1), out[:, 1:]], dim=1)
        outs.append(out)
        order += g
    z = torch.cat(outs, dim=0)
    inv = torch.empty(len(order), dtype=torch.long, device=z.device)
    inv[torch.as_tensor(order, device=z.device)] = torch.arange(len(order), device=z.device)
    return z.index_select(0, inv)


# --- packed forward -----------------------------------------------------------------------------------

class _Packed:
    """Concatenated layout of M meshes sorted by size, block operators and spectral buckets."""

    def __init__(self, items: Sequence[Dict], device: torch.device, bucket_ratio: float) -> None:
        ns = [int(it["verts"].shape[0]) for it in items]
        self.order = sorted(range(len(items)), key=lambda i: ns[i])
        n_sorted = [ns[i] for i in self.order]
        self.M = len(items)
        offs = [0]
        for n in n_sorted:
            offs.append(offs[-1] + n)
        self.N = offs[-1]
        self.verts = torch.cat([items[i]["verts"] for i in self.order], dim=0)
        self.mass = torch.cat([items[i]["mass"].reshape(-1) for i in self.order], dim=0)
        self.poolw = torch.cat([items[i].get("pool_w", items[i]["mass"]).reshape(-1) for i in self.order], dim=0)
        self.seg = torch.repeat_interleave(torch.arange(self.M, device=device),
                                           torch.as_tensor(n_sorted, device=device))
        self.gradX = self._block_diag([items[i]["gradX"] for i in self.order], offs, device)
        self.gradY = self._block_diag([items[i]["gradY"] for i in self.order], offs, device)
        # consecutive size buckets in the size order
        self.buckets = []
        start = 0
        K = int(items[self.order[0]]["evals"].numel())
        for j in range(1, self.M + 1):
            if j == self.M or n_sorted[j] > bucket_ratio * n_sorted[start]:
                members = list(range(start, j))
                Ng = max(n_sorted[m] for m in members)
                pad_index = torch.cat([torch.arange(n_sorted[m], device=device) + b * Ng
                                       for b, m in enumerate(members)])
                Bg = len(members)
                evecs = torch.cat([items[self.order[m]]["evecs"] for m in members], dim=0)
                if evecs.shape[-1] != K:
                    raise ValueError(f"different k_eig in the step: {evecs.shape[-1]} against {K}")
                evecs_pad = evecs.new_zeros(Bg * Ng, K).index_copy(0, pad_index, evecs).view(Bg, Ng, K)
                mass_pad = self.mass.new_zeros(Bg * Ng).index_copy(
                    0, pad_index, self.mass[offs[start]:offs[j]]).view(Bg, Ng)
                evals = torch.stack([items[self.order[m]]["evals"].reshape(-1) for m in members], dim=0)
                self.buckets.append({"a": offs[start], "b": offs[j], "Bg": Bg, "Ng": Ng, "pad_index": pad_index,
                                     "evecs": evecs_pad, "mass": mass_pad, "evals": evals})
                start = j

    @staticmethod
    def _block_diag(mats, offs, device) -> torch.Tensor:
        idx, val = [], []
        for m, o in zip(mats, offs):
            c = m.coalesce()
            idx.append(c.indices().to(device) + o)
            val.append(c.values().to(device))
        n = offs[-1]
        return torch.sparse_coo_tensor(torch.cat(idx, dim=1), torch.cat(val), (n, n)).coalesce()

    def spectral_diffuse(self, x: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
        """LearnedTimeDiffusion 'spectral' per mesh: evecs (coef * evecs^T (mass * x))."""
        outs = []
        for bk in self.buckets:
            C = x.shape[-1]
            Xp = x.new_zeros(bk["Bg"] * bk["Ng"], C).index_copy(0, bk["pad_index"], x[bk["a"]:bk["b"]])
            Xp = Xp.view(bk["Bg"], bk["Ng"], C)
            x_spec = torch.matmul(bk["evecs"].transpose(-2, -1), Xp * bk["mass"].unsqueeze(-1))
            coefs = torch.exp(-bk["evals"].unsqueeze(-1) * time.unsqueeze(0))
            xd = torch.matmul(bk["evecs"], coefs * x_spec)
            outs.append(xd.reshape(bk["Bg"] * bk["Ng"], C).index_select(0, bk["pad_index"]))
        return torch.cat(outs, dim=0)


def _packed_block(blk, x_in: torch.Tensor, P: _Packed) -> torch.Tensor:
    """DiffusionNetBlock.forward (diffusion-net/src/diffusion_net/layers.py) on the concatenated layout."""
    if x_in.shape[-1] != blk.C_width:
        raise ValueError(f"channels {x_in.shape[-1]} != {blk.C_width}")
    diff = blk.diffusion
    if not hasattr(diff, "diffusion_time"):
        raise ValueError("packed forward: diffusion at fixed t = 0 (dn_nodiff) not supported: sequential or groups")
    if diff.method != "spectral":
        raise ValueError("packed forward: only 'spectral' diffusion")
    with torch.no_grad():
        diff.diffusion_time.data = torch.clamp(diff.diffusion_time, min=1e-8)
    x_diffuse = P.spectral_diffuse(x_in, diff.diffusion_time)
    if blk.with_gradient_features:
        x_grad = torch.stack((torch.mm(P.gradX, x_diffuse), torch.mm(P.gradY, x_diffuse)), dim=-1)
        feature_combined = torch.cat((x_in, x_diffuse, blk.gradient_features(x_grad)), dim=-1)
    else:
        feature_combined = torch.cat((x_in, x_diffuse), dim=-1)
    return blk.mlp(feature_combined) + x_in


def _segment_softmax_pool(logits: torch.Tensor, x: torch.Tensor, seg: torch.Tensor, M: int) -> torch.Tensor:
    """Per-segment sum of softmax_segment(logits)[:, h] * x -> [M, H*D]."""
    H, D = logits.shape[1], x.shape[1]
    seg_max = torch.full((M, H), -math.inf, device=x.device, dtype=x.dtype).scatter_reduce(
        0, seg.unsqueeze(1).expand(-1, H), logits.detach(), reduce="amax", include_self=True)
    e = torch.exp(logits - seg_max[seg])
    den = x.new_zeros(M, H).index_add(0, seg, e)
    alpha = e / den[seg]
    att = x.new_zeros(M, H, D).index_add(0, seg, alpha.unsqueeze(-1) * x.unsqueeze(1))
    return att.reshape(M, H * D)


def _packed_pool(model, x: torch.Tensor, P: _Packed) -> torch.Tensor:
    M, D = P.M, x.shape[1]
    seg = P.seg
    pooling = getattr(model, "pooling", "meanmax")
    if pooling == "meanmax":
        cnt = torch.bincount(seg, minlength=M).to(x.dtype)
        z_mean = x.new_zeros(M, D).index_add(0, seg, x) / cnt.unsqueeze(1)
    else:
        wsum = P.poolw.new_zeros(M).index_add(0, seg, P.poolw.clamp_min(0))
        w = (P.poolw.clamp_min(0) / wsum.clamp_min(1e-30)[seg]).to(x.dtype)
        z_mean = x.new_zeros(M, D).index_add(0, seg, w.unsqueeze(1) * x)
    if pooling in ("meanmax", "area_meanmax"):
        if getattr(model, "pool_mode", "meanmax") != "meanmax":
            return model.pool_proj(z_mean)
        z_max = torch.full((M, D), -math.inf, device=x.device, dtype=x.dtype).scatter_reduce(
            0, seg.unsqueeze(1).expand(-1, D), x, reduce="amax", include_self=True)
        return model.pool_proj(torch.cat([z_mean, z_max], dim=1))
    logits = model.attn(x) + torch.log(w.clamp_min(1e-30)).unsqueeze(1)
    return model.pool_proj(torch.cat([z_mean, _segment_softmax_pool(logits, x, seg, M)], dim=1))


def embed_packed(model, items: Sequence[Dict], device, add_noise: bool, bucket_ratio: float = 1.5) -> torch.Tensor:
    """Embeddings [M, latent] of M samples (verts already perturbed) in one forward, in the input order."""
    if hasattr(model, "size_head") or hasattr(model, "embed_points"):     # _packed_pool calls only pool_proj
        raise ValueError("packed forward: no factorized head [s, u] nor point backbone (sequential or groups)")
    enc = model.encoder
    if enc.outputs_at != "vertices" or enc.last_activation is not None:
        raise ValueError("packed forward: outputs_at='vertices' without last_activation is required")
    P = _Packed(items, torch.device(device), bucket_ratio)
    x = enc.first_lin(P.verts)
    for blk in enc.blocks:
        x = _packed_block(blk, x, P)
    x = enc.last_lin(x)
    x = model.vertex_bottleneck(x)
    if add_noise:
        x = x + 0.01 * torch.randn_like(x)
    z_sorted = _packed_pool(model, x, P)
    inv = torch.empty(P.M, dtype=torch.long, device=z_sorted.device)
    inv[torch.as_tensor(P.order, device=z_sorted.device)] = torch.arange(P.M, device=z_sorted.device)
    return z_sorted.index_select(0, inv)
