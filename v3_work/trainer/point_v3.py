"""Point backbones for the backbone ablation (``--backbone dgcnn|pointnet``, experiments/backbone_ablation/).

Same factorized head as FactorizedEncoderV3 (vertex_bottleneck, latent noise, mean + max, pool_proj for u and
size_head for s), same embedding dimension, same loss: only the per-point encoder changes.
  * ``dgcnn``: the PointEncoder of the v1 trial (v2_work/pointnet/model_point.py, DGCNN, Wang et al. 2019): three EdgeConvs
    on a k-NN graph rebuilt in feature space at each layer (widths w/2, w/2, w), concatenated features,
    fusion 2w -> latent_dim. The v1 BatchNorm removed: with single-domain batches the BN in training removes mean and
    scale of the batch (the size, which the s head must read) and in eval uses the running statistics, copied and not
    averaged by the EMA; DiffusionNet has no normalizations.
  * ``pointnet``: shared per-point MLP 3 -> w -> w -> 2w -> latent_dim (ReLU) and global pooling; no neighbourhood.
Input: ``N_POINTS`` points sampled UNIFORMLY ON THE SURFACE (triangle with probability proportional
to the area, uniform barycentric point), with the areas of the pooling weights of the DiffusionNet arm (``smooth``: areas
of the low-pass geometry, area_v3; the points lie on the true, perturbed mesh). Fixed number of points: the network does not
see the tessellation, and the uniform mean over the samples estimates the area mean. No operator in the network:
eigenvectors and mass are needed only for the ``smooth`` weights, as for the pooling and the input centre of the other arms.
  * ``dgcnn_pure`` / ``pointnet_pure`` (v2 ablation, experiments/backbone_ablation/PLAN_v2.md): NO eigenvector and no
    mass. Triangles with probability proportional to the TRUE area of the input mesh (the one the model receives,
    already perturbed), uniform pooling over the points (= true-area mean). Centre: true-area barycentre
    (``surface_center``, barycentric areas of the vertices) of the CLEAN mesh, before the perturbation: in training it is
    removed by StepEmbedder before the noise (``centered=True``), so translation and rotation of the noise stay as
    in the other arms (around a centre without operators); in eval the input is clean and it is removed by
    ``sample_points``. The centre with the ``smooth`` weights of the serving (global_v3) cancels out: the output does not depend on the
    operators (tests/test_backbone.py, [7] and [12]).
In eval (``model.eval()``) the sample is deterministic (fixed-seed generator per mesh), in training from the
global generator.
  * variants without operators (experiments/point_variants/PREREG_point.md), all ``_pure`` (true areas, same centre), same
    head and width 328:
    - ``pnstrat_pure``: PointNet on ``N_POINTS_STRAT`` STRATIFIED points: triangles in Morton order of the
      barycentres, one draw per stratum 1/N of the cumulative area (``stratified_sample``), hence uniform coverage
      of the surface without the holes or clumps of the i.i.d. sample;
    - ``pnfourier_pure``: PointNet on the Fourier features of the metric coordinates (x, sin and cos of 2^j pi x for
      j < ``FOURIER_OCTAVES``: wavelengths from 200 to 6 mm with L0 = 100 mm), same sample as pointnet_pure;
    - ``bps_pure``: basis point set (Prokudin et al. 2019): ``N_BASIS`` FIXED basis points (seed ``BPS_SEED``,
      in the ball of radius ``BPS_RADIUS`` of the recentred metric canonical frame, uniform radius: ``bps_basis``); for
      each basis point the closest point on the SURFACE (exact point-triangle, ``bps_features``: it does not depend
      on the discretization) and the token [b, q - b, |q - b|] goes to the PointNet (7 inputs). No random sample.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

import area_v3
from factorized_v3 import FactorizedEncoderV3

BACKBONES = ("diffusionnet", "dgcnn", "pointnet", "dgcnn_pure", "pointnet_pure", "pnstrat_pure", "pnfourier_pure",
             "bps_pure")
N_POINTS = 2048      # as in v1
K_NN = 20            # as in v1 (and DGCNN)
EVAL_SEED = 0
N_POINTS_STRAT = 4096
FOURIER_OCTAVES = 6
N_BASIS = 1024
BPS_RADIUS = 1.7     # L0 units (100 mm): maximum over the training domains of the 99.9% quantile (ICT 1.67), PREREG_point.md
BPS_SEED = 0
BPS_K = (32, 1024)   # candidate triangles per basis point (lower bound from the barycentre), then exact check


def surface_sample(V: torch.Tensor, F: torch.Tensor, Vw: torch.Tensor, n: int,
                   generator: torch.Generator | None = None) -> torch.Tensor:
    """n uniform points on the surface: triangles with probability proportional to the area on ``Vw`` (the areas of the
    weights), uniform barycentric points on the triangles of ``V``. [n, 3]."""
    F = F.long()
    e1, e2 = Vw[F[:, 1]] - Vw[F[:, 0]], Vw[F[:, 2]] - Vw[F[:, 0]]
    a = 0.5 * torch.linalg.cross(e1, e2, dim=-1).norm(dim=-1)
    if not torch.isfinite(a).all() or float(a.sum()) <= 0:
        raise ValueError("point backbone: degenerate triangle areas")
    t = torch.multinomial(a, n, replacement=True, generator=generator)
    r = torch.rand(n, 2, generator=generator, device=V.device, dtype=V.dtype)
    s = r[:, 0].sqrt()
    tri = V[F[t]]                                                  # [n, 3 vertices, 3]
    return (1 - s)[:, None] * tri[:, 0] + (s * (1 - r[:, 1]))[:, None] * tri[:, 1] + (s * r[:, 1])[:, None] * tri[:, 2]


def _part1by2(x: torch.Tensor) -> torch.Tensor:
    """10 bits -> bits with stride 3 (Morton code)."""
    x = (x | (x << 16)) & 0x030000FF
    x = (x | (x << 8)) & 0x0300F00F
    x = (x | (x << 4)) & 0x030C30C3
    return (x | (x << 2)) & 0x09249249


def stratified_sample(V: torch.Tensor, F: torch.Tensor, n: int,
                      generator: torch.Generator | None = None) -> torch.Tensor:
    """n points on the surface, stratified: triangles in Morton order of the barycentres (1024^3 grid on the box),
    cumulative area divided into n equal strata, one uniform point per stratum. Each point stays uniform by area; the
    neighbours in Morton order are neighbours in space, so the coverage is low-discrepancy. [n, 3]."""
    F = F.long()
    tri = V[F]
    a = 0.5 * torch.linalg.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], dim=-1).norm(dim=-1)
    if not torch.isfinite(a).all() or float(a.sum()) <= 0:
        raise ValueError("point backbone: degenerate triangle areas")
    c = tri.mean(1)
    lo, hi = c.amin(0), c.amax(0)
    q = ((c - lo) / (hi - lo).clamp_min(1e-12) * 1023).round().long().clamp(0, 1023)
    order = torch.argsort(_part1by2(q[:, 0]) | (_part1by2(q[:, 1]) << 1) | (_part1by2(q[:, 2]) << 2), stable=True)
    cum = torch.cumsum(a[order].double(), 0)
    u = (torch.arange(n, device=V.device, dtype=torch.float64)
         + torch.rand(n, generator=generator, device=V.device, dtype=torch.float64)) / n * cum[-1]
    t = order[torch.searchsorted(cum, u).clamp(max=len(a) - 1)]
    r = torch.rand(n, 2, generator=generator, device=V.device, dtype=V.dtype)
    s = r[:, 0].sqrt()
    tri = tri[t]
    return (1 - s)[:, None] * tri[:, 0] + (s * (1 - r[:, 1]))[:, None] * tri[:, 1] + (s * r[:, 1])[:, None] * tri[:, 2]


def closest_on_triangles(p: torch.Tensor, a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Closest point to p on the triangle (a, b, c), broadcast over [..., 3]: the closest among the three edges
    (segments, parameter clamped to [0, 1]) and the projection onto the plane if it falls inside (barycentric coordinates of
    Ericson, Real-Time Collision Detection 5.1.5, all >= 0). It also holds for degenerate triangles (segment or point),
    where the region-based Ericson returns a wrong vertex."""
    def dot(x, y):
        return (x * y).sum(-1, keepdim=True)

    def seg(x, y):
        e = y - x
        return x + e * (dot(p - x, e) / dot(e, e).clamp_min(1e-30)).clamp(0, 1)
    ab, ac = b - a, c - a
    d1, d2 = dot(ab, p - a), dot(ac, p - a)
    d3, d4 = dot(ab, p - b), dot(ac, p - b)
    d5, d6 = dot(ab, p - c), dot(ac, p - c)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    den = va + vb + vc                                            # |ab x ac|^2
    inside = (va >= 0) & (vb >= 0) & (vc >= 0) & (den > 1e-30 * dot(ab, ab) * dot(ac, ac))
    face = a + ab * (vb / den.clamp_min(1e-30)) + ac * (vc / den.clamp_min(1e-30))
    Q = torch.stack(torch.broadcast_tensors(seg(a, b), seg(b, c), seg(c, a), face), dim=-2)    # [..., 4, 3]
    d = (Q - p.unsqueeze(-2)).norm(dim=-1)
    d[..., 3] = torch.where(inside[..., 0], d[..., 3], torch.full_like(d[..., 3], float("inf")))
    return Q.gather(-2, d.argmin(-1)[..., None, None].expand(*d.shape[:-1], 1, 3)).squeeze(-2)


def bps_basis(n: int = N_BASIS, radius: float = BPS_RADIUS, seed: int = BPS_SEED) -> torch.Tensor:
    """n points in the ball of radius ``radius``, fixed seed: uniform direction, UNIFORM radius in [0, radius] (not
    r u^(1/3), uniform in volume: with the radius covering the ICT heads only 1/8 of the points would fall within the face,
    r < 0.85). [n, 3]."""
    g = torch.Generator().manual_seed(int(seed))
    d = torch.randn(n, 3, generator=g, dtype=torch.float64)
    d = d / d.norm(dim=1, keepdim=True)
    return (d * radius * torch.rand(n, 1, generator=g, dtype=torch.float64)).float()


def bps_features(V: torch.Tensor, F: torch.Tensor, basis: torch.Tensor, k: tuple = BPS_K,
                 chunk: int = 256) -> torch.Tensor:
    """For each basis point b the closest point q on the surface (exact point-triangle): token [b, q - b,
    |q - b|], [n_basis, 7]. Candidates: the k triangles with the lowest lower bound |b - c_t| - r_t (c_t barycentre,
    r_t maximum distance from the vertices); if the k-th bound is below the found distance it retries with the next k
    (far points: the bound is loose by ~r_t on many small triangles), then on all the triangles. Exact."""
    tri = V[F.long()]
    ctr = tri.mean(1)
    rad = (tri - ctr[:, None]).norm(dim=-1).amax(1)
    m = tri.shape[0]
    tri64 = tri.double()        # point-triangle in float64: in float32 the barycentrics cancel (small triangles)
    c64, rad64 = ctr.double(), rad.double()
    cc = (c64 * c64).sum(1)
    Q = []
    for b in basis.split(chunk):
        # bounds with |b|^2 + |c|^2 - 2 b.c in float64 (matrix product: no TF32 nor float32 cancellation;
        # the direct cdist is exact but on GPU costs ~100 ms per mesh); margin 1e-6 for c and r rounded in float32
        b64 = b.double()
        lbs = ((b64 * b64).sum(1, keepdim=True) + cc - 2 * b64 @ c64.T).clamp_min(0).sqrt() - rad64 - 1e-6
        q = b64.new_empty(len(b), 3)
        todo = torch.arange(len(b), device=b.device)
        for kk in (*(min(int(x), m) for x in k), m):
            if kk == m and m > k[-1]:                                          # rare: all the triangles, row by row
                for i in todo.tolist():
                    qa = closest_on_triangles(b64[i], tri64[:, 0], tri64[:, 1], tri64[:, 2])
                    q[i] = qa[(qa - b64[i]).norm(dim=-1).argmin()]
                break
            lb, idx = lbs[todo].topk(kk, dim=1, largest=False)
            t, bt = tri64[idx], b64[todo, None]                                # [n, k, 3, 3], [n, 1, 3]
            qq = closest_on_triangles(bt, t[:, :, 0], t[:, :, 1], t[:, :, 2])
            d, j = (qq - bt).norm(dim=-1).min(1)
            q[todo] = qq[torch.arange(len(todo), device=b.device), j]
            todo = todo[(lb[:, -1] < d) & (kk < m)]
            if not len(todo):
                break
        Q.append(q)
    D = (torch.cat(Q) - basis.double()).to(V.dtype)
    return torch.cat([basis, D, D.norm(dim=1, keepdim=True)], dim=1)


class Fourier(nn.Module):
    """x -> [x, sin(2^j pi x), cos(2^j pi x)] for j < octaves (no parameters)."""

    def __init__(self, octaves: int) -> None:
        super().__init__()
        self.register_buffer("freq", math.pi * 2.0 ** torch.arange(int(octaves), dtype=torch.float32), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = (x.unsqueeze(-1) * self.freq).flatten(-2)
        return torch.cat([x, xf.sin(), xf.cos()], dim=-1)


class EdgeConv(nn.Module):
    """EdgeConv of v1 without BN: max_j LeakyReLU(W [x_i, x_j - x_i] + b) over the k neighbours (in the space of x).
    With W = [W1 | W2] it is LeakyReLU(a_i + max_j c_j), a = x (W1 - W2)^T + b, c = x W2^T (LeakyReLU monotone):
    same function and same parameters, without the [B, N, k, 2C] tensor of the edges."""

    def __init__(self, c_in: int, c_out: int, k: int) -> None:
        super().__init__()
        self.k = int(k)
        self.lin = nn.Linear(2 * c_in, c_out)
        self.act = nn.LeakyReLU(0.2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x [B, N, C] -> [B, N, c_out]."""
        with torch.no_grad():
            d = torch.cdist(x, x)
            d.diagonal(dim1=-2, dim2=-1).fill_(float("inf"))
            idx = d.topk(self.k, dim=-1, largest=False).indices           # [B, N, k]
        C = x.shape[-1]
        W1, W2 = self.lin.weight[:, :C], self.lin.weight[:, C:]
        a = x @ (W1 - W2).T + self.lin.bias
        c = x @ W2.T
        B, N, k = idx.shape
        cj = torch.gather(c, 1, idx.reshape(B, N * k, 1).expand(-1, -1, c.shape[-1])).reshape(B, N, k, -1)
        return self.act(a + cj.amax(dim=2))


class DGCNN(nn.Module):
    def __init__(self, width: int, latent_dim: int, k: int = K_NN) -> None:
        super().__init__()
        w = int(width)
        self.ec1, self.ec2, self.ec3 = EdgeConv(3, w // 2, k), EdgeConv(w // 2, w // 2, k), EdgeConv(w // 2, w, k)
        self.fuse = nn.Sequential(nn.Linear(2 * (w // 2) + w, latent_dim), nn.LeakyReLU(0.2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h1 = self.ec1(x)
        h2 = self.ec2(h1)
        h3 = self.ec3(h2)
        return self.fuse(torch.cat([h1, h2, h3], dim=-1))


class PointNet(nn.Module):
    def __init__(self, width: int, latent_dim: int, c_in: int = 3) -> None:
        super().__init__()
        w = int(width)
        self.mlp = nn.Sequential(nn.Linear(c_in, w), nn.ReLU(), nn.Linear(w, w), nn.ReLU(), nn.Linear(w, 2 * w), nn.ReLU(),
                                 nn.Linear(2 * w, latent_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)


class PointEncoderV3(FactorizedEncoderV3):
    """FactorizedEncoderV3 with the per-point encoder in place of DiffusionNet (``self.encoder``). It remains a subclass
    of DiffusionEncoderOnly: forward_model, set_output and the eval scripts use it without changes."""

    def __init__(self, backbone: str, latent_dim=256, width=128, dropout=0.1, area_weights="mass", size_hidden=64,
                 size_init=0.0):
        super().__init__(latent_dim=latent_dim, width=width, n_blocks=1, dropout=dropout, pooling="area_meanmax",
                         area_weights=area_weights, size_hidden=size_hidden, size_init=size_init)
        self.backbone = str(backbone)
        self.pure = self.backbone.endswith("_pure")
        self.kind = kind = self.backbone.removesuffix("_pure")
        if kind == "dgcnn":
            self.encoder = DGCNN(width, latent_dim)
        elif kind == "pnfourier":
            self.encoder = nn.Sequential(Fourier(FOURIER_OCTAVES), PointNet(width, latent_dim, 3 + 6 * FOURIER_OCTAVES))
        elif kind == "bps":
            self.register_buffer("basis", bps_basis())
            self.encoder = PointNet(width, latent_dim, 7)
        else:
            self.encoder = PointNet(width, latent_dim)
        print(f"[point_v3] backbone {backbone}: width {width}, "
              + (f"{N_BASIS} basis points (radius {BPS_RADIUS:g})" if kind == "bps" else
                 f"{N_POINTS_STRAT if kind == 'pnstrat' else N_POINTS} points by area"
                 + (" stratified" if kind == "pnstrat" else ""))
              + (f", k {K_NN}" if kind == "dgcnn" else "") + (f", Fourier {FOURIER_OCTAVES} octaves" if kind == "pnfourier" else "")
              + ", no operator in the network"
              + (" nor in the sampling (true areas, recentred)" if self.pure else ""))

    @staticmethod
    def surface_center(V: torch.Tensor, faces: torch.Tensor) -> torch.Tensor:
        """True-area barycentre of the surface (barycentric areas of the vertices), [1, 3]; no operator."""
        w = area_v3.lumped_areas(V.detach(), faces)
        return (w.unsqueeze(1) * V.detach()).sum(0, keepdim=True) / w.sum()

    def sample_points(self, V, faces, mass, evecs, centered: bool = False) -> torch.Tensor:
        """``N_POINTS`` points on the surface of V (already perturbed), areas of the pooling weights (pure: true areas of V,
        mass and evecs not read; V recentred on its true-area barycentre, unless ``centered``: StepEmbedder has
        already recentred it on the clean mesh, before the noise). [N_POINTS, 3]; pnstrat [N_POINTS_STRAT, 3]; bps the tokens
        [N_BASIS, 7] (the input of the PointNet, not points)."""
        if faces is None:
            raise ValueError("point backbone: the faces are needed (smooth weights)")
        with torch.no_grad():
            Vd = V.detach()
            if self.pure:
                if not centered:
                    Vd = Vd - self.surface_center(Vd, faces)
                Vw = Vd
            else:
                Vw = area_v3.lowpass(Vd, mass, evecs) if self.area_weights == "smooth" else Vd
            if self.kind == "bps":                      # deterministic: tokens [b, q - b, |q - b|], [N_BASIS, 7]
                return bps_features(Vd, faces, self.basis)
            g = None if self.training else torch.Generator(device=V.device).manual_seed(EVAL_SEED)
            if self.kind == "pnstrat":
                return stratified_sample(Vd, faces, N_POINTS_STRAT, g)
            return surface_sample(Vd, faces, Vw, N_POINTS, g)

    def embed_points(self, P: torch.Tensor, add_noise: bool) -> torch.Tensor:
        """P [B, N, 3] -> [B, 1 + latent] ([s, u]) or [B, latent] (u)."""
        Z = self.vertex_bottleneck(self.encoder(P))
        if add_noise:
            Z = Z + 0.01 * torch.randn_like(Z)
        feat = torch.cat([Z.mean(dim=1), Z.amax(dim=1)], dim=-1)       # points by area: uniform mean
        u = self.pool_proj(feat)
        return u if self.out_mode == "u" else torch.cat([self.size_head(feat), u], dim=-1)

    def forward(self, V, mass, L, evals, evecs, faces, gradX, gradY, return_per_vertex: bool = False,
                add_noise: bool = True):
        if return_per_vertex:
            raise NotImplementedError("point backbone: no per-vertex field (it encodes a sample)")
        return self.embed_points(self.sample_points(V, faces, mass, evecs).unsqueeze(0), add_noise)


def build(args, device: torch.device) -> nn.Module:
    m = PointEncoderV3(str(args.backbone), latent_dim=args.latent_dim, width=args.width, dropout=args.dropout,
                       area_weights=str(getattr(args, "area_weights", "mass")),
                       size_hidden=int(getattr(args, "size_hidden", 64)),
                       size_init=float(getattr(args, "size_init", 0.0)))
    return m.to(device)
