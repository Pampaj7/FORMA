"""Per-vertex area weights, plain or robust to noise, for the input centre, the scale and the pooling.

Why (E3, experiments/runs/evidence/e3/summary.md): 74% of the recognition errors on HIFI3D fall on pairs
with down8k, because both the loader's input centre and the mean pooling are PER-VERTEX means and depend
on the density. Weighting both by area (at test time only) brings original<->down8k to 1.00 but noisy drops to ~0.7:
the noise inflates the areas (on a BFM mesh the total area of the noisy one is 2.3 times the original,
v2_work/fastio/area_norm_data.py), and with them the weights and the sqrt(area) scale.

Modes (``--area-weights``):
  * ``mass``    barycentric areas of the vertices (1/3 of the incident faces) of the mesh as it is;
  * ``smooth``  the same areas computed on the LOW-PASS geometry: V projected onto the first ``k`` eigenvectors of the
                Laplacian of the sample (V_s = Phi_k Phi_k^T M V, Phi M-orthonormal as in diffusion-net). The
                eigenfunctions do not depend on the discretization, so the filter removes the high-frequency noise
                in the same way on dense and sparse meshes (a uniform iterative Laplacian smoothing does not:
                its step is the edge length);
  * ``winsor``  ``mass`` areas clipped to the ``lo``-``hi`` percentile of the mesh (default 1-99).
All the functions are torch and run the same on CPU (serving of the samples) and GPU (pooling, eval).
"""
from __future__ import annotations

import torch

AREA_WEIGHTS = ("mass", "smooth", "winsor")
CFG = {"k": 64, "lo": 1.0, "hi": 99.0}   # set by the trainer (--area-smooth-k, --winsor-pct)


def lumped_areas(V: torch.Tensor, F: torch.Tensor) -> torch.Tensor:
    """Barycentric area per vertex: 1/3 of the area of each incident face. V [n,3], F [m,3] -> [n]."""
    F = F.long()
    tri = V[F]
    a = 0.5 * torch.linalg.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], dim=-1).norm(dim=-1)
    w = V.new_zeros(V.shape[0])
    for j in range(3):
        w = w.index_add(0, F[:, j], a / 3.0)
    return w


def lowpass(V: torch.Tensor, mass: torch.Tensor, evecs: torch.Tensor, k: int | None = None) -> torch.Tensor:
    """M-orthogonal projection of V onto the first k eigenfunctions."""
    phi = evecs[:, : (k or CFG["k"])].to(V.dtype)
    return phi @ (phi.transpose(0, 1) @ (mass.reshape(-1, 1).to(V.dtype) * V))


def area_weights(mode: str, V: torch.Tensor, F: torch.Tensor, mass: torch.Tensor,
                 evecs: torch.Tensor) -> torch.Tensor:
    """Per-vertex weights (not normalized) according to ``mode``."""
    if mode == "mass":
        return lumped_areas(V, F)
    if mode == "smooth":
        return lumped_areas(lowpass(V, mass, evecs), F)
    if mode == "winsor":
        w = lumped_areas(V, F)
        q = torch.quantile(w, torch.tensor([CFG["lo"] / 100.0, CFG["hi"] / 100.0], dtype=w.dtype, device=w.device))
        return w.clamp(q[0], q[1])
    raise ValueError(f"area-weights {mode!r}")


def pool_weights(mode: str, V: torch.Tensor, F: torch.Tensor | None, mass: torch.Tensor,
                 evecs: torch.Tensor) -> torch.Tensor:
    """Pooling weights: ``mass`` = the mass of the operators (as in E3); ``winsor`` clips it to the percentiles;
    ``smooth`` = areas of the low-pass geometry (needs F)."""
    m = mass.reshape(-1)
    if mode == "mass":
        return m
    if mode == "winsor":
        q = torch.quantile(m, torch.tensor([CFG["lo"] / 100.0, CFG["hi"] / 100.0], dtype=m.dtype, device=m.device))
        return m.clamp(q[0], q[1])
    if F is None:
        raise ValueError("pooling with 'smooth' areas: the faces are needed (do not use --fast-data)")
    return area_weights("smooth", V, F, mass, evecs)


def area_frame(mode: str, V: torch.Tensor, F: torch.Tensor, mass: torch.Tensor, evecs: torch.Tensor) -> torch.Tensor:
    """Weighted centre and sqrt(sum of the weights) scale with the weights of ``mode``: (V - c) / sqrt(A).

    With ``mass`` it coincides with data_v3.reframe_sqrt_area. Like that one, it does not depend on the input frame (the areas
    scale with the square, the low-pass commutes with translation and uniform scale)."""
    w = area_weights(mode, V, F, mass, evecs)
    tot = w.sum()
    if not torch.isfinite(tot) or float(tot) <= 0:
        raise ValueError("degenerate areas: the area frame is impossible")
    c = (w.unsqueeze(1) * V).sum(0, keepdim=True) / tot
    return (V - c) / torch.sqrt(tot)
